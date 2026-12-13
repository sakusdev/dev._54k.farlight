package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.net.PlaneAClient;
import dev._54k.farlight.proto.FrameCodec;
import dev._54k.farlight.proto.LodAuthSyncPayload;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.neoforged.neoforge.network.PacketDistributor;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import java.security.GeneralSecurityException;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Manages 256-bit HMAC-SHA256 signing keys, rotates keys to the Rust backend via
 * {@code RotateAuthKey (0x30)}, mints short-lived Plane B tokens matching {@code PROTOCOL.md},
 * and pushes {@link LodAuthSyncPayload} to players on login, dimension change, and prior to expiry.
 */
public final class AuthTokenManager {
    private static final String HMAC_ALGORITHM = "HmacSHA256";
    private static final long KEY_ROTATION_MARGIN_SEC = 180L;

    private final SecureRandom secureRandom = new SecureRandom();
    private final AtomicInteger keyIdSeq = new AtomicInteger(1);
    private final Map<UUID, Long> playerTokenExpirySec = new ConcurrentHashMap<>();

    private volatile KeyRecord activeKey;

    private record KeyRecord(int keyId, byte[] secret, long expiresAtUnixSec) {
    }

    public AuthTokenManager() {
        this.activeKey = generateKey();
    }

    private KeyRecord generateKey() {
        byte[] secret = new byte[32];
        secureRandom.nextBytes(secret);
        long ttl = Math.max(300L, FarlightConfig.SERVER.tokenTtlSeconds.get() * 2L);
        long exp = Instant.now().getEpochSecond() + ttl;
        return new KeyRecord(keyIdSeq.getAndIncrement(), secret, exp);
    }

    /**
     * Syncs the active key to the Rust backend (e.g. immediately after Plane A connects).
     */
    public void syncActiveKey(PlaneAClient client) {
        KeyRecord key = this.activeKey;
        if (key == null || Instant.now().getEpochSecond() + KEY_ROTATION_MARGIN_SEC >= key.expiresAtUnixSec()) {
            key = generateKey();
            this.activeKey = key;
        }
        client.sendRotateAuthKey(key.keyId(), key.secret(), key.expiresAtUnixSec());
    }

    /**
     * Periodic tick handler: rotates signing keys before expiry and refreshes player tokens
     * before they expire.
     */
    public void tick(MinecraftServer server, PlaneAClient client, FarlightServerManager manager) {
        long now = Instant.now().getEpochSecond();
        KeyRecord key = this.activeKey;
        if (key == null || now + KEY_ROTATION_MARGIN_SEC >= key.expiresAtUnixSec()) {
            key = generateKey();
            this.activeKey = key;
            client.sendRotateAuthKey(key.keyId(), key.secret(), key.expiresAtUnixSec());
            FarlightMod.LOGGER.debug("Rotated Farlight Plane B HMAC auth key (key_id={})", key.keyId());
        }

        long refreshThreshold = Math.max(60L, FarlightConfig.SERVER.tokenTtlSeconds.get() / 4L);
        for (ServerPlayer player : server.getPlayerList().getPlayers()) {
            Long exp = playerTokenExpirySec.get(player.getUUID());
            if (exp == null || now + refreshThreshold >= exp) {
                pushAuthToken(player, manager);
            }
        }
    }

    /**
     * Mints and sends a {@link LodAuthSyncPayload} to the given player for their current dimension.
     */
    public void pushAuthToken(ServerPlayer player, FarlightServerManager manager) {
        FarlightServerManager.WorldContextState ctx = manager.getContext(player.serverLevel().dimension());
        if (ctx == null || !ctx.isRegistered()) {
            return;
        }
        String endpoint = FarlightConfig.SERVER.quicPublicEndpoint.get();
        long ttl = FarlightConfig.SERVER.tokenTtlSeconds.get();
        long expUnixSec = Instant.now().getEpochSecond() + ttl;

        byte[] token = mintToken(player.getUUID(), ctx.worldCtxId(), expUnixSec, endpoint);
        LodAuthSyncPayload payload = new LodAuthSyncPayload(
                token,
                ctx.paletteHash(),
                endpoint,
                ctx.worldCtxId()
        );
        PacketDistributor.sendToPlayer(player, payload);
        playerTokenExpirySec.put(player.getUUID(), expUnixSec);
    }

    public void onPlayerLogout(UUID playerId) {
        playerTokenExpirySec.remove(playerId);
    }

    /**
     * Mints a raw HMAC-SHA256 token matching PROTOCOL.md:
     * {@code [key_id: u32][uuid_hi: u64][uuid_lo: u64][world_ctx_id: u32][exp_unix_sec: u64][endpoint: str][hmac_sha256: [u8; 32]]}
     */
    public byte[] mintToken(UUID playerUuid, int worldCtxId, long expUnixSec, String endpoint) {
        KeyRecord key = this.activeKey;
        ByteBuf buf = Unpooled.buffer(128);
        try {
            buf.writeIntLE(key.keyId());
            buf.writeLongLE(playerUuid.getMostSignificantBits());
            buf.writeLongLE(playerUuid.getLeastSignificantBits());
            buf.writeIntLE(worldCtxId);
            buf.writeLongLE(expUnixSec);
            FrameCodec.writeString(buf, endpoint);

            byte[] body = new byte[buf.readableBytes()];
            buf.readBytes(body);
            byte[] mac = computeHmacSha256(key.secret(), body);

            byte[] token = new byte[body.length + 32];
            System.arraycopy(body, 0, token, 0, body.length);
            System.arraycopy(mac, 0, token, body.length, 32);
            return token;
        } finally {
            buf.release();
        }
    }

    private static byte[] computeHmacSha256(byte[] secret, byte[] data) {
        try {
            Mac mac = Mac.getInstance(HMAC_ALGORITHM);
            mac.init(new SecretKeySpec(secret, HMAC_ALGORITHM));
            return mac.doFinal(data);
        } catch (GeneralSecurityException e) {
            throw new IllegalStateException("Failed to compute HMAC-SHA256 auth token", e);
        }
    }
}
