package dev._54k.farlight.net;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.FrameCodec;
import dev._54k.farlight.proto.ProtocolConstants;
import dev._54k.farlight.proto.WorldContextPayload;
import io.netty.bootstrap.Bootstrap;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import io.netty.channel.Channel;
import io.netty.channel.ChannelFutureListener;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInitializer;
import io.netty.channel.ChannelOption;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.SimpleChannelInboundHandler;
import io.netty.channel.epoll.Epoll;
import io.netty.channel.epoll.EpollDomainSocketChannel;
import io.netty.channel.epoll.EpollEventLoopGroup;
import io.netty.channel.epoll.EpollSocketChannel;
import io.netty.channel.nio.NioEventLoopGroup;
import io.netty.channel.socket.nio.NioSocketChannel;
import io.netty.channel.unix.DomainSocketAddress;
import net.minecraft.Util;

import java.net.InetSocketAddress;
import java.net.SocketAddress;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * Plane A Netty client connecting the Minecraft Server (JVM) to the external Rust worker backend.
 *
 * <p>Supports TCP (Epoll/NIO) and Unix Domain Sockets (Epoll/KQueue), asynchronous request
 * multiplexing via {@code req_id}, bounded in-flight backpressure that drops Prefetch requests
 * when saturated, exponential backoff reconnect, and clean timeout failure for vanilla fallback.
 */
public final class PlaneAClient implements AutoCloseable {
    private static final long INITIAL_BACKOFF_MS = 500L;
    private static final long MAX_BACKOFF_MS = 30_000L;

    private final FarlightConfig.BackendTransport transport;
    private final String host;
    private final int port;
    private final String udsPath;
    private final int inFlightLimit;
    private final long immediateTimeoutMs;

    private final AtomicInteger nextReqId = new AtomicInteger(1);
    private final AtomicInteger inFlightChunks = new AtomicInteger(0);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final AtomicBoolean reconnecting = new AtomicBoolean(false);

    private final ConcurrentHashMap<Integer, CompletableFuture<FrameCodec.Frame>> pendingFrames = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<ChunkKey, PendingChunk> pendingChunks = new ConcurrentHashMap<>();

    private static final class PendingChunk {
        final CompletableFuture<ChunkPayload> future = new CompletableFuture<>();
        final AtomicBoolean immediateClaimed;

        PendingChunk(boolean immediate) {
            this.immediateClaimed = new AtomicBoolean(immediate);
        }
    }

    private final ScheduledExecutorService scheduler = Executors.newSingleThreadScheduledExecutor(r -> {
        Thread t = new Thread(r, "farlight-plane-a-scheduler");
        t.setDaemon(true);
        return t;
    });

    private volatile EventLoopGroup eventLoopGroup;
    private volatile Channel channel;
    private volatile long currentBackoffMs = INITIAL_BACKOFF_MS;
    private volatile Runnable onConnectedCallback = () -> {};
    private volatile Consumer<ChunkPayload> unsolicitedChunkListener = payload -> {};

    public record ChunkKey(int worldCtxId, int chunkX, int chunkZ) {
    }

    public record ChunkGenItem(int chunkX, int chunkZ, int[] biomesOrNull) {
    }

    public PlaneAClient(
            FarlightConfig.BackendTransport transport,
            String host,
            int port,
            String udsPath,
            int inFlightLimit,
            long immediateTimeoutMs
    ) {
        this.transport = transport;
        this.host = host;
        this.port = port;
        this.udsPath = udsPath;
        this.inFlightLimit = Math.max(4, inFlightLimit);
        this.immediateTimeoutMs = Math.max(100L, immediateTimeoutMs);
    }

    public void setOnConnectedCallback(Runnable callback) {
        this.onConnectedCallback = callback != null ? callback : () -> {};
    }

    public void setUnsolicitedChunkListener(Consumer<ChunkPayload> listener) {
        this.unsolicitedChunkListener = listener != null ? listener : payload -> {};
    }

    public boolean isConnected() {
        Channel ch = this.channel;
        return ch != null && ch.isActive() && !closed.get();
    }

    public int getInFlightChunks() {
        return inFlightChunks.get();
    }

    public int getInFlightLimit() {
        return inFlightLimit;
    }

    public boolean hasPendingChunk(int worldCtxId, int chunkX, int chunkZ) {
        return pendingChunks.containsKey(new ChunkKey(worldCtxId, chunkX, chunkZ));
    }

    public void start() {
        if (closed.get()) {
            return;
        }
        initEventLoopGroup();
        connectAsync();
    }

    private void initEventLoopGroup() {
        if (eventLoopGroup != null) {
            return;
        }
        if (transport == FarlightConfig.BackendTransport.UDS) {
            if (Epoll.isAvailable()) {
                eventLoopGroup = new EpollEventLoopGroup(2);
            } else {
                FarlightMod.LOGGER.warn("UDS requested but Epoll native transport is not available on this OS; falling back to NIO TCP");
                eventLoopGroup = new NioEventLoopGroup(2);
            }
        } else {
            eventLoopGroup = Epoll.isAvailable() ? new EpollEventLoopGroup(2) : new NioEventLoopGroup(2);
        }
    }

    private void connectAsync() {
        if (closed.get()) {
            return;
        }

        Bootstrap bootstrap = new Bootstrap();
        bootstrap.group(eventLoopGroup);

        final SocketAddress remoteAddress;
        if (transport == FarlightConfig.BackendTransport.UDS && Epoll.isAvailable()) {
            bootstrap.channel(EpollDomainSocketChannel.class);
            remoteAddress = new DomainSocketAddress(udsPath);
        } else {
            bootstrap.channel(Epoll.isAvailable() ? EpollSocketChannel.class : NioSocketChannel.class);
            bootstrap.option(ChannelOption.TCP_NODELAY, true);
            bootstrap.option(ChannelOption.SO_KEEPALIVE, true);
            remoteAddress = new InetSocketAddress(host, port);
        }

        bootstrap.option(ChannelOption.CONNECT_TIMEOUT_MILLIS, 3000);
        bootstrap.handler(new ChannelInitializer<>() {
            @Override
            protected void initChannel(Channel ch) {
                ch.pipeline().addLast(
                        new FrameCodec.Decoder(),
                        new FrameCodec.Encoder(),
                        new InboundHandler()
                );
            }
        });

        bootstrap.connect(remoteAddress).addListener((ChannelFutureListener) future -> {
            if (future.isSuccess()) {
                Channel ch = future.channel();
                this.channel = ch;
                this.currentBackoffMs = INITIAL_BACKOFF_MS;
                this.reconnecting.set(false);
                FarlightMod.LOGGER.info("Connected Plane A to Rust backend at {}", remoteAddress);
                sendHello();
                onConnectedCallback.run();

                ch.closeFuture().addListener((ChannelFutureListener) closeFuture -> {
                    this.channel = null;
                    failAllPending("Plane A connection closed");
                    scheduleReconnect();
                });
            } else {
                FarlightMod.LOGGER.debug("Plane A connect failed ({}): {}", remoteAddress, future.cause().getMessage());
                scheduleReconnect();
            }
        });
    }

    private void scheduleReconnect() {
        if (closed.get() || !reconnecting.compareAndSet(false, true)) {
            return;
        }
        long delay = currentBackoffMs;
        currentBackoffMs = Math.min(MAX_BACKOFF_MS, currentBackoffMs * 2L);
        scheduler.schedule(() -> {
            reconnecting.set(false);
            if (!closed.get()) {
                connectAsync();
            }
        }, delay, TimeUnit.MILLISECONDS);
    }

    private void failAllPending(String reason) {
        IllegalStateException ex = new IllegalStateException(reason);
        pendingFrames.forEach((id, fut) -> {
            if (pendingFrames.remove(id, fut)) {
                fut.completeExceptionally(ex);
            }
        });
        pendingChunks.forEach((key, entry) -> {
            if (pendingChunks.remove(key, entry)) {
                inFlightChunks.updateAndGet(v -> Math.max(0, v - 1));
                entry.future.completeExceptionally(ex);
            }
        });
    }

    private void sendHello() {
        ByteBuf buf = Unpooled.buffer(64);
        try {
            buf.writeIntLE(ProtocolConstants.PROTOCOL_VERSION);
            FrameCodec.writeString(buf, ProtocolConstants.MINECRAFT_VERSION);
            buf.writeByte(ProtocolConstants.COMP_CAP_ALL);
            byte[] payload = toByteArray(buf);
            sendOneWay(ProtocolConstants.MSG_HELLO, ProtocolConstants.FLAG_NONE, payload);
        } finally {
            buf.release();
        }
    }

    /**
     * Sends RegisterWorldContext (0x02) and awaits WorldContextAck (0x03).
     */
    public CompletableFuture<WorldContextPayload.AckResponse> registerWorldContext(
            WorldContextPayload.RegisterRequest request
    ) {
        byte[] payload = request.toBytes();
        byte flags = payload.length >= ProtocolConstants.COMPRESSION_THRESHOLD_BYTES
                ? ProtocolConstants.FLAG_LZ4
                : ProtocolConstants.FLAG_NONE;
        return sendRequest(ProtocolConstants.MSG_REGISTER_WORLD_CONTEXT, flags, payload, 10_000L)
                .thenApply(frame -> {
                    if (frame.msgId() != ProtocolConstants.MSG_WORLD_CONTEXT_ACK) {
                        throw new IllegalStateException("Expected WorldContextAck (0x03), got 0x"
                                + Integer.toHexString(frame.msgId() & 0xFF));
                    }
                    return WorldContextPayload.AckResponse.fromBytes(frame.payload());
                });
    }

    /**
     * Requests a single Immediate chunk generation. Fails cleanly on disconnect or timeout
     * so callers can fall back to vanilla generation via {@code exceptionallyCompose}.
     */
    public CompletableFuture<ChunkPayload> requestImmediateChunk(
            int worldCtxId,
            int chunkX,
            int chunkZ,
            int[] biomesOrNull
    ) {
        if (!isConnected()) {
            return CompletableFuture.failedFuture(new IllegalStateException("Plane A backend not connected"));
        }

        ChunkKey key = new ChunkKey(worldCtxId, chunkX, chunkZ);
        PendingChunk existing = pendingChunks.get(key);
        if (existing != null) {
            existing.immediateClaimed.set(true);
            return existing.future;
        }

        PendingChunk entry = new PendingChunk(true);
        PendingChunk prev = pendingChunks.putIfAbsent(key, entry);
        if (prev != null) {
            prev.immediateClaimed.set(true);
            return prev.future;
        }

        inFlightChunks.incrementAndGet();
        List<ChunkGenItem> batch = List.of(new ChunkGenItem(chunkX, chunkZ, biomesOrNull));
        sendGenerateChunkBatch(worldCtxId, ProtocolConstants.PRIORITY_IMMEDIATE, batch);

        scheduler.schedule(() -> {
            if (pendingChunks.remove(key, entry)) {
                inFlightChunks.updateAndGet(v -> Math.max(0, v - 1));
                entry.future.completeExceptionally(new TimeoutException(
                        "Immediate chunk (" + chunkX + "," + chunkZ + ") timed out after " + immediateTimeoutMs + "ms"
                ));
            }
        }, immediateTimeoutMs, TimeUnit.MILLISECONDS);

        return entry.future;
    }

    /**
     * Submits a bounded Prefetch batch. Silently drops the batch if the channel is disconnected
     * or the in-flight chunk limit is already reached.
     *
     * @return true if the batch was dispatched, false if dropped due to backpressure/disconnection.
     */
    public boolean submitPrefetchBatch(int worldCtxId, List<ChunkGenItem> items) {
        if (!isConnected() || items.isEmpty()) {
            return false;
        }
        int batchSize = Math.min(items.size(), ProtocolConstants.MAX_CHUNK_BATCH_SIZE);
        if (inFlightChunks.get() + batchSize > inFlightLimit) {
            return false;
        }

        List<ChunkGenItem> bounded = items.size() <= batchSize ? items : items.subList(0, batchSize);
        List<ChunkGenItem> toSend = new java.util.ArrayList<>(bounded.size());
        for (ChunkGenItem item : bounded) {
            ChunkKey key = new ChunkKey(worldCtxId, item.chunkX(), item.chunkZ());
            PendingChunk entry = new PendingChunk(false);
            if (pendingChunks.putIfAbsent(key, entry) == null) {
                inFlightChunks.incrementAndGet();
                toSend.add(item);
                // Prefetch timeout cleans up in-flight counter without throwing to server thread
                scheduler.schedule(() -> {
                    if (pendingChunks.remove(key, entry)) {
                        inFlightChunks.updateAndGet(v -> Math.max(0, v - 1));
                        entry.future.cancel(false);
                    }
                }, Math.max(5000L, immediateTimeoutMs * 4L), TimeUnit.MILLISECONDS);
            }
        }

        if (toSend.isEmpty()) {
            return false;
        }
        sendGenerateChunkBatch(worldCtxId, ProtocolConstants.PRIORITY_PREFETCH, toSend);
        return true;
    }

    private void sendGenerateChunkBatch(int worldCtxId, byte priority, List<ChunkGenItem> items) {
        ByteBuf buf = Unpooled.buffer(16 + items.size() * 16);
        try {
            buf.writeIntLE(worldCtxId);
            buf.writeByte(priority);
            buf.writeShortLE(items.size());
            for (ChunkGenItem item : items) {
                buf.writeIntLE(item.chunkX());
                buf.writeIntLE(item.chunkZ());
                int[] biomes = item.biomesOrNull();
                if (biomes != null && biomes.length > 0) {
                    buf.writeByte(1);
                    buf.writeIntLE(biomes.length);
                    for (int b : biomes) {
                        buf.writeIntLE(b);
                    }
                } else {
                    buf.writeByte(0);
                }
            }
            byte[] payload = toByteArray(buf);
            byte flags = payload.length >= ProtocolConstants.COMPRESSION_THRESHOLD_BYTES
                    ? ProtocolConstants.FLAG_LZ4
                    : ProtocolConstants.FLAG_NONE;
            sendOneWay(ProtocolConstants.MSG_GENERATE_CHUNK_BATCH, flags, payload);
        } finally {
            buf.release();
        }
    }

    /**
     * Sends a BlockDeltaBatch (msg_id 0x20) containing deduplicated block mutations.
     */
    public void sendBlockDeltaBatch(int worldCtxId, List<BlockDelta> deltas) {
        if (!isConnected() || deltas.isEmpty()) {
            return;
        }
        ByteBuf buf = Unpooled.buffer(8 + deltas.size() * 16);
        try {
            buf.writeIntLE(worldCtxId);
            buf.writeIntLE(deltas.size());
            for (BlockDelta d : deltas) {
                buf.writeIntLE(d.x());
                buf.writeIntLE(d.y());
                buf.writeIntLE(d.z());
                buf.writeIntLE(d.blockStateId());
            }
            byte[] payload = toByteArray(buf);
            byte flags = payload.length >= ProtocolConstants.COMPRESSION_THRESHOLD_BYTES
                    ? ProtocolConstants.FLAG_LZ4
                    : ProtocolConstants.FLAG_NONE;
            sendOneWay(ProtocolConstants.MSG_BLOCK_DELTA_BATCH, flags, payload);
        } finally {
            buf.release();
        }
    }

    public record BlockDelta(int x, int y, int z, int blockStateId) {
    }

    /**
     * Sends RotateAuthKey (msg_id 0x30) to sync a new HMAC-SHA256 signing key to the Rust backend.
     */
    public void sendRotateAuthKey(int keyId, byte[] hmacSecret, long expiresAtUnixSec) {
        if (!isConnected()) {
            return;
        }
        if (hmacSecret == null || hmacSecret.length != 32) {
            throw new IllegalArgumentException("hmacSecret must be 32 bytes");
        }
        ByteBuf buf = Unpooled.buffer(44);
        try {
            buf.writeIntLE(keyId);
            buf.writeBytes(hmacSecret, 0, 32);
            buf.writeLongLE(expiresAtUnixSec);
            sendOneWay(ProtocolConstants.MSG_ROTATE_AUTH_KEY, ProtocolConstants.FLAG_NONE, toByteArray(buf));
        } finally {
            buf.release();
        }
    }

    private CompletableFuture<FrameCodec.Frame> sendRequest(byte msgId, byte flags, byte[] payload, long timeoutMs) {
        Channel ch = this.channel;
        if (ch == null || !ch.isActive()) {
            return CompletableFuture.failedFuture(new IllegalStateException("Plane A backend not connected"));
        }
        int reqId = nextReqId.getAndIncrement();
        CompletableFuture<FrameCodec.Frame> future = new CompletableFuture<>();
        pendingFrames.put(reqId, future);

        ch.writeAndFlush(new FrameCodec.Frame(msgId, flags, reqId, payload))
                .addListener((ChannelFutureListener) writeFuture -> {
                    if (!writeFuture.isSuccess()) {
                        if (pendingFrames.remove(reqId, future)) {
                            future.completeExceptionally(writeFuture.cause());
                        }
                    }
                });

        scheduler.schedule(() -> {
            if (pendingFrames.remove(reqId, future)) {
                future.completeExceptionally(new TimeoutException("Plane A request " + reqId + " timed out"));
            }
        }, timeoutMs, TimeUnit.MILLISECONDS);

        return future;
    }

    private void sendOneWay(byte msgId, byte flags, byte[] payload) {
        Channel ch = this.channel;
        if (ch == null || !ch.isActive()) {
            return;
        }
        int reqId = nextReqId.getAndIncrement();
        ch.writeAndFlush(new FrameCodec.Frame(msgId, flags, reqId, payload));
    }

    private static byte[] toByteArray(ByteBuf buf) {
        byte[] out = new byte[buf.readableBytes()];
        buf.readBytes(out);
        return out;
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        failAllPending("Plane A client shutting down");
        Channel ch = this.channel;
        if (ch != null) {
            ch.close();
        }
        scheduler.shutdownNow();
        EventLoopGroup group = this.eventLoopGroup;
        if (group != null) {
            group.shutdownGracefully(0, 1, TimeUnit.SECONDS);
        }
    }

    private final class InboundHandler extends SimpleChannelInboundHandler<FrameCodec.Frame> {
        @Override
        protected void channelRead0(ChannelHandlerContext ctx, FrameCodec.Frame frame) {
            if (frame.isError()) {
                CompletableFuture<FrameCodec.Frame> pending = pendingFrames.remove(frame.reqId());
                RuntimeException err = new IllegalStateException("Backend error: " + frame.readErrorMessage());
                if (pending != null) {
                    pending.completeExceptionally(err);
                } else {
                    FarlightMod.LOGGER.warn("Plane A backend error (req_id={}): {}", frame.reqId(), frame.readErrorMessage());
                }
                return;
            }

            if (frame.msgId() == ProtocolConstants.MSG_CHUNK_PAYLOAD) {
                ChunkPayload chunk = ChunkPayload.fromBytes(frame.payload());
                ChunkKey key = new ChunkKey(chunk.worldCtxId(), chunk.chunkX(), chunk.chunkZ());
                PendingChunk entry = pendingChunks.remove(key);
                if (entry != null) {
                    inFlightChunks.updateAndGet(v -> Math.max(0, v - 1));
                    if (entry.immediateClaimed.get()) {
                        // Complete off the Netty I/O thread so PalettedContainer injection and
                        // downstream Minecraft ChunkStep callbacks never stall socket reads.
                        Util.backgroundExecutor().execute(() -> entry.future.complete(chunk));
                    } else {
                        unsolicitedChunkListener.accept(chunk);
                        entry.future.complete(chunk);
                    }
                } else {
                    unsolicitedChunkListener.accept(chunk);
                }
                return;
            }

            CompletableFuture<FrameCodec.Frame> pending = pendingFrames.remove(frame.reqId());
            if (pending != null) {
                pending.complete(frame);
            }
        }

        @Override
        public void exceptionCaught(ChannelHandlerContext ctx, Throwable cause) {
            FarlightMod.LOGGER.warn("Plane A channel exception: {}", cause.getMessage());
            ctx.close();
        }
    }
}
