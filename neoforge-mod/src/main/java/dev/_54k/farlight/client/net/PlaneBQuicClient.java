package dev._54k.farlight.client.net;

import com.github.luben.zstd.ZstdInputStream;
import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.proto.ProtocolConstants;
import io.netty.bootstrap.Bootstrap;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import io.netty.channel.Channel;
import io.netty.channel.ChannelHandler;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInboundHandlerAdapter;
import io.netty.channel.ChannelInitializer;
import io.netty.channel.nio.NioEventLoopGroup;
import io.netty.channel.socket.nio.NioDatagramChannel;
import io.netty.handler.codec.ByteToMessageDecoder;
import io.netty.handler.ssl.util.InsecureTrustManagerFactory;
import io.netty.incubator.codec.quic.QuicChannel;
import io.netty.incubator.codec.quic.QuicClientCodecBuilder;
import io.netty.incubator.codec.quic.QuicSslContext;
import io.netty.incubator.codec.quic.QuicSslContextBuilder;
import io.netty.incubator.codec.quic.QuicStreamChannel;
import io.netty.incubator.codec.quic.QuicStreamType;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Plane B Netty QUIC (BoringSSL) client for streaming distant LOD tiles directly from the Rust worker.
 *
 * <p>Protocol framing strictly follows {@code PROTOCOL.md} (10-byte little-endian header:
 * {@code payload_len(u32), msg_id(u8), flags(u8), req_id(u32)}).</p>
 */
public final class PlaneBQuicClient {
    private static final Logger LOGGER = LoggerFactory.getLogger(PlaneBQuicClient.class);

    public static final int HEADER_SIZE = 10;
    public static final int MAX_FRAME_BYTES = 16 * 1024 * 1024;
    public static final int MAX_CONCURRENT_TILE_STREAMS = 32;
    public static final String ALPN_PROTOCOL = "farlight-lod/1";

    public static final int STATUS_OK = 0;
    public static final int STATUS_NOT_MODIFIED = 1;
    public static final int STATUS_NOT_FOUND = 2;

    public enum ConnectionState {
        DISCONNECTED,
        CONNECTING,
        CONNECTED,
        AUTH_FAILED
    }

    public record Frame(int msgId, int flags, int reqId, byte[] payload) {}

    public record TileResponse(int status, long revision, long[] quads) {
        public static TileResponse notModified(long revision) {
            return new TileResponse(STATUS_NOT_MODIFIED, revision, new long[0]);
        }

        public static TileResponse notFound(long revision) {
            return new TileResponse(STATUS_NOT_FOUND, revision, new long[0]);
        }
    }

    private final AtomicInteger reqIdGenerator = new AtomicInteger(1);
    private final AtomicReference<ConnectionState> state = new AtomicReference<>(ConnectionState.DISCONNECTED);
    private final AtomicReference<String> lastError = new AtomicReference<>("");
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final Semaphore streamPermits = new Semaphore(MAX_CONCURRENT_TILE_STREAMS);

    private volatile NioEventLoopGroup eventLoopGroup;
    private volatile Channel datagramChannel;
    private volatile QuicChannel quicChannel;
    private volatile QuicStreamChannel controlStream;

    private volatile byte[] authToken;
    private volatile byte[] paletteHash;
    private volatile String quicEndpoint;
    private volatile int worldCtxId;

    private final AtomicInteger reconnectAttempt = new AtomicInteger(0);
    private volatile ScheduledFuture<?> pendingReconnect;

    public ConnectionState getState() {
        return state.get();
    }

    public String getLastError() {
        return lastError.get();
    }

    public String getEndpoint() {
        return quicEndpoint != null ? quicEndpoint : "";
    }

    public int getWorldCtxId() {
        return worldCtxId;
    }

    public boolean isAuthenticated() {
        return state.get() == ConnectionState.CONNECTED
                && quicChannel != null
                && quicChannel.isActive();
    }

    public int getInFlightStreams() {
        return MAX_CONCURRENT_TILE_STREAMS - streamPermits.availablePermits();
    }

    /**
     * Updates authentication credentials and endpoint from {@code LodAuthSyncPayload}.
     * Reconnects if the endpoint changed or the channel is not currently active; otherwise re-authenticates.
     */
    public synchronized void updateAuth(byte[] token, byte[] paletteHash, String endpoint, int worldCtxId) {
        if (token == null || paletteHash == null || endpoint == null || endpoint.isBlank()) {
            LOGGER.warn("Ignoring incomplete LodAuthSyncPayload");
            return;
        }
        boolean endpointChanged = !endpoint.equals(this.quicEndpoint);
        this.authToken = Arrays.copyOf(token, token.length);
        this.paletteHash = Arrays.copyOf(paletteHash, paletteHash.length);
        this.quicEndpoint = endpoint;
        this.worldCtxId = worldCtxId;
        this.closed.set(false);
        this.reconnectAttempt.set(0);

        cancelPendingReconnect();

        if (!endpointChanged && quicChannel != null && quicChannel.isActive()) {
            authenticateOverControlStream(quicChannel);
        } else {
            closeChannelsOnly();
            connectAsync();
        }
    }

    private synchronized void ensureEventLoop() {
        if (eventLoopGroup == null || eventLoopGroup.isShuttingDown() || eventLoopGroup.isShutdown()) {
            eventLoopGroup = new NioEventLoopGroup(2, r -> {
                Thread t = new Thread(r, "Farlight-PlaneB-QUIC");
                t.setDaemon(true);
                return t;
            });
        }
    }

    private void connectAsync() {
        if (closed.get() || quicEndpoint == null || authToken == null) {
            return;
        }
        ensureEventLoop();
        state.set(ConnectionState.CONNECTING);
        lastError.set("");

        InetSocketAddress remoteAddr;
        try {
            remoteAddr = parseEndpoint(quicEndpoint);
        } catch (IllegalArgumentException e) {
            LOGGER.error("Invalid Plane B QUIC endpoint '{}': {}", quicEndpoint, e.getMessage());
            state.set(ConnectionState.DISCONNECTED);
            lastError.set("Invalid endpoint: " + e.getMessage());
            return;
        }

        try {
            QuicSslContextBuilder sslBuilder = QuicSslContextBuilder.forClient()
                    .applicationProtocols(ALPN_PROTOCOL);
            if (!FarlightConfig.CLIENT.quicVerifyTls.get()) {
                sslBuilder.trustManager(InsecureTrustManagerFactory.INSTANCE);
            }
            QuicSslContext sslContext = sslBuilder.build();

            ChannelHandler codec = new QuicClientCodecBuilder()
                    .sslContext(sslContext)
                    .maxIdleTimeout(30_000L, TimeUnit.MILLISECONDS)
                    .initialMaxData(16L * 1024L * 1024L)
                    .initialMaxStreamDataBidirectionalLocal(4L * 1024L * 1024L)
                    .initialMaxStreamDataBidirectionalRemote(4L * 1024L * 1024L)
                    .initialMaxStreamsBidirectional(256L)
                    .build();

            Bootstrap bs = new Bootstrap();
            bs.group(eventLoopGroup)
                    .channel(NioDatagramChannel.class)
                    .handler(codec)
                    .bind(0)
                    .addListener(bindFuture -> {
                        if (!bindFuture.isSuccess()) {
                            LOGGER.warn("Failed to bind UDP socket for Plane B QUIC: {}", bindFuture.cause().getMessage());
                            scheduleReconnect();
                            return;
                        }
                        Channel udpCh = ((io.netty.channel.ChannelFuture) bindFuture).channel();
                        this.datagramChannel = udpCh;

                        QuicChannel.newBootstrap(udpCh)
                                .streamHandler(new ChannelInboundHandlerAdapter() {
                                    @Override
                                    public void channelActive(ChannelHandlerContext ctx) {
                                        // Server-initiated streams are not expected in Phase 1; close gracefully.
                                        ctx.close();
                                    }
                                })
                                .remoteAddress(remoteAddr)
                                .connect()
                                .addListener(quicFuture -> {
                                    if (!quicFuture.isSuccess()) {
                                        LOGGER.warn("Plane B QUIC handshake failed to {}: {}",
                                                remoteAddr, quicFuture.cause().getMessage());
                                        udpCh.close();
                                        scheduleReconnect();
                                        return;
                                    }
                                    QuicChannel ch = (QuicChannel) quicFuture.getNow();
                                    this.quicChannel = ch;
                                    ch.closeFuture().addListener(cf -> {
                                        if (!closed.get() && this.quicChannel == ch) {
                                            LOGGER.info("Plane B QUIC connection closed; scheduling reconnect");
                                            state.set(ConnectionState.DISCONNECTED);
                                            scheduleReconnect();
                                        }
                                    });
                                    authenticateOverControlStream(ch);
                                });
                    });
        } catch (Exception e) {
            LOGGER.error("Failed to initialize Netty QUIC client", e);
            state.set(ConnectionState.DISCONNECTED);
            lastError.set(e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName());
            scheduleReconnect();
        }
    }

    private void authenticateOverControlStream(QuicChannel channel) {
        byte[] token = this.authToken;
        byte[] hash = this.paletteHash;
        if (token == null || hash == null || hash.length != 32) {
            state.set(ConnectionState.AUTH_FAILED);
            lastError.set("Missing auth token or invalid 32-byte palette hash");
            return;
        }

        int reqId = reqIdGenerator.getAndIncrement();
        ByteBuf authPayload = Unpooled.buffer(2 + token.length + 32);
        authPayload.writeShortLE(token.length);
        authPayload.writeBytes(token);
        authPayload.writeBytes(hash);
        byte[] payloadBytes = new byte[authPayload.readableBytes()];
        authPayload.readBytes(payloadBytes);
        authPayload.release();

        channel.createStream(QuicStreamType.BIDIRECTIONAL, new ChannelInitializer<QuicStreamChannel>() {
            @Override
            protected void initChannel(QuicStreamChannel ch) {
                ch.pipeline().addLast(new FrameDecoder());
                ch.pipeline().addLast(new ChannelInboundHandlerAdapter() {
                    @Override
                    public void channelRead(ChannelHandlerContext ctx, Object msg) {
                        if (!(msg instanceof Frame frame)) {
                            return;
                        }
                        handleAuthAck(frame);
                    }

                    @Override
                    public void exceptionCaught(ChannelHandlerContext ctx, Throwable cause) {
                        LOGGER.warn("Plane B control stream error: {}", cause.getMessage());
                        state.set(ConnectionState.DISCONNECTED);
                        ctx.close();
                    }
                });
            }
        }).addListener(streamFuture -> {
            if (!streamFuture.isSuccess()) {
                LOGGER.warn("Failed to open Plane B control stream: {}", streamFuture.cause().getMessage());
                scheduleReconnect();
                return;
            }
            QuicStreamChannel stream = (QuicStreamChannel) streamFuture.getNow();
            this.controlStream = stream;
            ByteBuf frameBuf = encodeFrame(ProtocolConstants.MSG_CLIENT_AUTH, 0, reqId, payloadBytes);
            stream.writeAndFlush(frameBuf);
        });
    }

    private void handleAuthAck(Frame frame) {
        if ((frame.flags() & ProtocolConstants.FLAG_ERROR) != 0) {
            String err = readUtf8String(frame.payload());
            LOGGER.error("Plane B auth error frame: {}", err);
            state.set(ConnectionState.AUTH_FAILED);
            lastError.set(err);
            return;
        }
        if (frame.msgId() != ProtocolConstants.MSG_CLIENT_AUTH_ACK) {
            LOGGER.warn("Unexpected message id 0x{} on control stream", Integer.toHexString(frame.msgId()));
            return;
        }
        ByteBuffer buf = ByteBuffer.wrap(frame.payload()).order(ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 3) {
            state.set(ConnectionState.AUTH_FAILED);
            lastError.set("Malformed ClientAuthAck");
            return;
        }
        int ok = buf.get() & 0xFF;
        int reasonLen = buf.getShort() & 0xFFFF;
        String reason = "";
        if (reasonLen > 0 && buf.remaining() >= reasonLen) {
            byte[] reasonBytes = new byte[reasonLen];
            buf.get(reasonBytes);
            reason = new String(reasonBytes, StandardCharsets.UTF_8);
        }
        if (ok == 1) {
            reconnectAttempt.set(0);
            lastError.set("");
            state.set(ConnectionState.CONNECTED);
            LOGGER.info("Plane B QUIC authenticated with {}", quicEndpoint);
        } else {
            state.set(ConnectionState.AUTH_FAILED);
            lastError.set(reason);
            LOGGER.error("Plane B QUIC authentication rejected: {}", reason);
        }
    }

    /**
     * Requests a single LOD tile over a dedicated concurrent bidirectional QUIC stream.
     * Supports Zstd decompression ({@code FLAG_ZSTD = 0x02}) and {@code NotModified} responses.
     */
    public CompletableFuture<TileResponse> requestTile(int worldCtxId, int lodLevel, int tileX, int tileZ, long knownRevision) {
        CompletableFuture<TileResponse> result = new CompletableFuture<>();
        QuicChannel ch = this.quicChannel;
        if (!isAuthenticated() || ch == null) {
            result.completeExceptionally(new IllegalStateException("Plane B QUIC client is not authenticated"));
            return result;
        }
        if (!streamPermits.tryAcquire()) {
            result.completeExceptionally(new IllegalStateException("Max concurrent QUIC tile streams reached"));
            return result;
        }

        int reqId = reqIdGenerator.getAndIncrement();
        ByteBuffer reqPayload = ByteBuffer.allocate(21).order(ByteOrder.LITTLE_ENDIAN);
        reqPayload.putInt(worldCtxId);
        reqPayload.put((byte) (lodLevel & 0xFF));
        reqPayload.putInt(tileX);
        reqPayload.putInt(tileZ);
        reqPayload.putLong(knownRevision);

        AtomicBoolean released = new AtomicBoolean(false);
        Runnable releasePermit = () -> {
            if (released.compareAndSet(false, true)) {
                streamPermits.release();
            }
        };

        ch.createStream(QuicStreamType.BIDIRECTIONAL, new ChannelInitializer<QuicStreamChannel>() {
            @Override
            protected void initChannel(QuicStreamChannel stream) {
                stream.pipeline().addLast(new FrameDecoder());
                stream.pipeline().addLast(new ChannelInboundHandlerAdapter() {
                    @Override
                    public void channelRead(ChannelHandlerContext ctx, Object msg) {
                        if (!(msg instanceof Frame frame)) {
                            return;
                        }
                        try {
                            TileResponse parsed = parseTileResponse(frame);
                            result.complete(parsed);
                        } catch (Exception e) {
                            result.completeExceptionally(e);
                        } finally {
                            releasePermit.run();
                            ctx.close();
                        }
                    }

                    @Override
                    public void channelInactive(ChannelHandlerContext ctx) {
                        if (!result.isDone()) {
                            result.completeExceptionally(new IOException("QUIC tile stream closed before response"));
                        }
                        releasePermit.run();
                    }

                    @Override
                    public void exceptionCaught(ChannelHandlerContext ctx, Throwable cause) {
                        result.completeExceptionally(cause);
                        releasePermit.run();
                        ctx.close();
                    }
                });
            }
        }).addListener(streamFuture -> {
            if (!streamFuture.isSuccess()) {
                releasePermit.run();
                result.completeExceptionally(streamFuture.cause());
                return;
            }
            QuicStreamChannel stream = (QuicStreamChannel) streamFuture.getNow();
            ByteBuf frameBuf = encodeFrame(ProtocolConstants.MSG_LOD_TILE_REQUEST, 0, reqId, reqPayload.array());
            stream.writeAndFlush(frameBuf).addListener(wf -> {
                if (wf.isSuccess()) {
                    stream.shutdownOutput();
                } else {
                    releasePermit.run();
                    result.completeExceptionally(wf.cause());
                    stream.close();
                }
            });
        });

        return result;
    }

    private TileResponse parseTileResponse(Frame frame) throws IOException {
        if ((frame.flags() & ProtocolConstants.FLAG_ERROR) != 0) {
            throw new IOException("Rust worker error: " + readUtf8String(frame.payload()));
        }
        if (frame.msgId() != ProtocolConstants.MSG_LOD_TILE_RESPONSE) {
            throw new IOException("Unexpected Plane B response msg_id: 0x" + Integer.toHexString(frame.msgId()));
        }

        byte[] rawPayload = frame.payload();
        if ((frame.flags() & ProtocolConstants.FLAG_ZSTD) != 0) {
            rawPayload = decompressZstd(rawPayload);
        }

        ByteBuffer buf = ByteBuffer.wrap(rawPayload).order(ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 13) {
            throw new IOException("Truncated LodTileResponse (" + buf.remaining() + " bytes)");
        }
        int status = buf.get() & 0xFF;
        long revision = buf.getLong();
        int quadCount = buf.getInt();

        if (status == STATUS_NOT_MODIFIED) {
            return TileResponse.notModified(revision);
        }
        if (status == STATUS_NOT_FOUND) {
            return TileResponse.notFound(revision);
        }
        if (quadCount < 0 || buf.remaining() < (long) quadCount * 8L) {
            throw new IOException("Invalid quad_count=" + quadCount + " for remaining=" + buf.remaining());
        }

        long[] quads = new long[quadCount];
        for (int i = 0; i < quadCount; i++) {
            quads[i] = buf.getLong();
        }
        return new TileResponse(STATUS_OK, revision, quads);
    }

    private static byte[] decompressZstd(byte[] compressed) throws IOException {
        try (ZstdInputStream zin = new ZstdInputStream(new ByteArrayInputStream(compressed));
             ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(1024, compressed.length * 3))) {
            byte[] tmp = new byte[8192];
            int n;
            while ((n = zin.read(tmp)) != -1) {
                out.write(tmp, 0, n);
            }
            return out.toByteArray();
        }
    }

    private static ByteBuf encodeFrame(int msgId, int flags, int reqId, byte[] payload) {
        ByteBuf buf = Unpooled.buffer(HEADER_SIZE + payload.length);
        buf.writeIntLE(payload.length);
        buf.writeByte(msgId & 0xFF);
        buf.writeByte(flags & 0xFF);
        buf.writeIntLE(reqId);
        buf.writeBytes(payload);
        return buf;
    }

    private static String readUtf8String(byte[] bytes) {
        if (bytes.length < 2) {
            return "";
        }
        ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        int len = buf.getShort() & 0xFFFF;
        int actual = Math.min(len, buf.remaining());
        byte[] strBytes = new byte[actual];
        buf.get(strBytes);
        return new String(strBytes, StandardCharsets.UTF_8);
    }

    private synchronized void scheduleReconnect() {
        if (closed.get() || eventLoopGroup == null || eventLoopGroup.isShuttingDown()) {
            return;
        }
        cancelPendingReconnect();
        int attempt = reconnectAttempt.getAndIncrement();
        long delaySec = Math.min(30L, 1L << Math.min(attempt, 5));
        LOGGER.info("Scheduling Plane B QUIC reconnect in {}s (attempt {})", delaySec, attempt + 1);
        pendingReconnect = eventLoopGroup.schedule(this::connectAsync, delaySec, TimeUnit.SECONDS);
    }

    private void cancelPendingReconnect() {
        ScheduledFuture<?> future = pendingReconnect;
        if (future != null) {
            future.cancel(false);
            pendingReconnect = null;
        }
    }

    private void closeChannelsOnly() {
        QuicStreamChannel ctrl = this.controlStream;
        this.controlStream = null;
        if (ctrl != null) {
            ctrl.close();
        }
        QuicChannel qch = this.quicChannel;
        this.quicChannel = null;
        if (qch != null) {
            qch.close(true, 0, Unpooled.EMPTY_BUFFER);
        }
        Channel udp = this.datagramChannel;
        this.datagramChannel = null;
        if (udp != null) {
            udp.close();
        }
        state.set(ConnectionState.DISCONNECTED);
    }

    /**
     * Gracefully closes the QUIC connection and shuts down the Netty event loop.
     */
    public synchronized void shutdown() {
        closed.set(true);
        cancelPendingReconnect();
        closeChannelsOnly();
        NioEventLoopGroup group = this.eventLoopGroup;
        this.eventLoopGroup = null;
        if (group != null) {
            group.shutdownGracefully(0, 2, TimeUnit.SECONDS);
        }
    }

    private static InetSocketAddress parseEndpoint(String endpoint) {
        String trimmed = endpoint.trim();
        if (!trimmed.contains("://")) {
            trimmed = "quic://" + trimmed;
        }
        URI uri = URI.create(trimmed);
        String host = uri.getHost();
        int port = uri.getPort();
        if (host == null || host.isBlank() || port <= 0) {
            throw new IllegalArgumentException("Expected host:port or quic://host:port, got: " + endpoint);
        }
        return new InetSocketAddress(host, port);
    }

    /**
     * Decodes 10-byte little-endian frames per {@code PROTOCOL.md}.
     */
    private static final class FrameDecoder extends ByteToMessageDecoder {
        @Override
        protected void decode(ChannelHandlerContext ctx, ByteBuf in, List<Object> out) {
            if (in.readableBytes() < HEADER_SIZE) {
                return;
            }
            in.markReaderIndex();
            int payloadLen = in.readIntLE();
            int msgId = in.readUnsignedByte();
            int flags = in.readUnsignedByte();
            int reqId = in.readIntLE();

            if (payloadLen < 0 || payloadLen > MAX_FRAME_BYTES) {
                ctx.close();
                throw new IllegalStateException("Frame payload_len out of bounds: " + payloadLen);
            }
            if (in.readableBytes() < payloadLen) {
                in.resetReaderIndex();
                return;
            }
            byte[] payload = new byte[payloadLen];
            in.readBytes(payload);
            out.add(new Frame(msgId, flags, reqId, payload));
        }
    }
}
