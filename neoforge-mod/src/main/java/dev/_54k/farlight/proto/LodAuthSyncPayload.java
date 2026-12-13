package dev._54k.farlight.proto;

import dev._54k.farlight.FarlightMod;
import io.netty.buffer.ByteBuf;
import net.minecraft.network.codec.ByteBufCodecs;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.common.custom.CustomPacketPayload;
import net.minecraft.resources.ResourceLocation;
import org.jetbrains.annotations.NotNull;

import java.util.Arrays;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * NeoForge S2C CustomPacketPayload carrying the short-lived Plane B QUIC auth token,
 * synced block palette hash, QUIC endpoint, and active dimension worldCtxId.
 */
public record LodAuthSyncPayload(
        byte[] token,
        byte[] paletteHash,
        String quicEndpoint,
        int worldCtxId
) implements CustomPacketPayload {

    public static final CustomPacketPayload.Type<LodAuthSyncPayload> TYPE =
            new CustomPacketPayload.Type<>(ResourceLocation.fromNamespaceAndPath(FarlightMod.MOD_ID, "lod_auth_sync"));

    public static final StreamCodec<ByteBuf, LodAuthSyncPayload> STREAM_CODEC = StreamCodec.composite(
            ByteBufCodecs.byteArray(4096), LodAuthSyncPayload::token,
            ByteBufCodecs.byteArray(32), LodAuthSyncPayload::paletteHash,
            ByteBufCodecs.stringUtf8(512), LodAuthSyncPayload::quicEndpoint,
            ByteBufCodecs.VAR_INT, LodAuthSyncPayload::worldCtxId,
            LodAuthSyncPayload::new
    );

    private static volatile Consumer<LodAuthSyncPayload> clientHandler = payload -> {};

    public LodAuthSyncPayload {
        Objects.requireNonNull(token, "token");
        Objects.requireNonNull(paletteHash, "paletteHash");
        Objects.requireNonNull(quicEndpoint, "quicEndpoint");
        token = Arrays.copyOf(token, token.length);
        paletteHash = Arrays.copyOf(paletteHash, paletteHash.length);
    }

    /**
     * Registers the client-side consumer invoked on the render/main thread when
     * a LodAuthSyncPayload arrives from the server.
     */
    public static void setClientHandler(Consumer<LodAuthSyncPayload> handler) {
        clientHandler = Objects.requireNonNull(handler, "handler");
    }

    public static void dispatchClient(LodAuthSyncPayload payload) {
        clientHandler.accept(payload);
    }

    @Override
    public @NotNull Type<? extends CustomPacketPayload> type() {
        return TYPE;
    }

    @Override
    public byte[] token() {
        return Arrays.copyOf(token, token.length);
    }

    @Override
    public byte[] paletteHash() {
        return Arrays.copyOf(paletteHash, paletteHash.length);
    }
}
