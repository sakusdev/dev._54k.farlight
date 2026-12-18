package dev._54k.farlight.server;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.net.PlaneAClient;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.ProtocolConstants;
import dev._54k.farlight.proto.WorldOffloadMode;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ChunkMap;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.phys.Vec3;

import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Predictive chunk prefetcher running every 5 server ticks.
 *
 * <p>Projects player velocity 3–5 seconds ahead ({@code prefetchHorizonSeconds}), skips chunks
 * already loaded or recently requested, submits bounded {@code Prefetch} batches to Plane A,
 * and caches completed {@link ChunkPayload}s in a bounded Caffeine cache keyed by
 * {@code (worldCtxId, chunkPosLong)}.
 */
public final class PrefetchManager {
    private static final int TICK_INTERVAL = 5;
    private static final double MIN_SPEED_BLOCKS_PER_SEC = 4.0;
    private static final int CONE_HALF_WIDTH_CHUNKS = 2;
    private static final int MAX_PREFETCH_BATCH_PER_TICK = 16;

    public record PrefetchKey(int worldCtxId, long chunkPosLong) {
    }

    private final Cache<PrefetchKey, ChunkPayload> cache = Caffeine.newBuilder()
            .maximumSize(512)
            .expireAfterWrite(Duration.ofSeconds(30))
            .build();

    private final Cache<PrefetchKey, Boolean> recentlySubmitted = Caffeine.newBuilder()
            .maximumSize(2048)
            .expireAfterWrite(Duration.ofSeconds(15))
            .build();

    private final Map<UUID, Vec3> lastPlayerPos = new ConcurrentHashMap<>();
    private int tickCounter = 0;

    /**
     * Called by {@link PlaneAClient} when any {@link ChunkPayload} arrives.
     */
    public void onChunkPayloadReceived(ChunkPayload payload) {
        long chunkLong = ChunkPos.asLong(payload.chunkX(), payload.chunkZ());
        cache.put(new PrefetchKey(payload.worldCtxId(), chunkLong), payload);
    }

    /**
     * Retrieves and removes a prefetched {@link ChunkPayload} if present in the cache.
     */
    public ChunkPayload takePrefetched(int worldCtxId, long chunkPosLong) {
        PrefetchKey key = new PrefetchKey(worldCtxId, chunkPosLong);
        ChunkPayload payload = cache.getIfPresent(key);
        if (payload != null) {
            cache.invalidate(key);
        }
        return payload;
    }

    public void tick(MinecraftServer server, PlaneAClient client, FarlightServerManager manager) {
        if (!FarlightConfig.SERVER.prefetchEnabled.get() || !client.isConnected()) {
            return;
        }
        if (++tickCounter % TICK_INTERVAL != 0) {
            return;
        }

        double horizonSeconds = FarlightConfig.SERVER.prefetchHorizonSeconds.get();
        double dtSeconds = TICK_INTERVAL / 20.0;

        for (ServerPlayer player : server.getPlayerList().getPlayers()) {
            ServerLevel level = player.serverLevel();
            FarlightServerManager.WorldContextState ctx = manager.getContext(level.dimension());
            if (ctx == null || !ctx.isRegistered() || ctx.mode() != WorldOffloadMode.FULL_OFFLOAD) {
                continue;
            }

            Vec3 currentPos = player.position();
            Vec3 prevPos = lastPlayerPos.put(player.getUUID(), currentPos);
            Vec3 velocityPerSec;
            if (prevPos != null) {
                velocityPerSec = currentPos.subtract(prevPos).scale(1.0 / dtSeconds);
            } else {
                velocityPerSec = player.getDeltaMovement().scale(20.0);
            }

            double horizSpeed = Math.hypot(velocityPerSec.x, velocityPerSec.z);
            if (horizSpeed < MIN_SPEED_BLOCKS_PER_SEC) {
                continue;
            }

            int viewDist = server.getPlayerList().getViewDistance();
            double dirX = velocityPerSec.x / horizSpeed;
            double dirZ = velocityPerSec.z / horizSpeed;
            double perpX = -dirZ;
            double perpZ = dirX;

            double lookaheadBlocks = Math.min(256.0, horizSpeed * horizonSeconds);
            int startDistChunks = Math.max(2, viewDist - 1);
            int endDistChunks = startDistChunks + Math.max(2, (int) Math.ceil(lookaheadBlocks / 16.0));

            int baseChunkX = player.chunkPosition().x;
            int baseChunkZ = player.chunkPosition().z;
            ChunkMap chunkMap = level.getChunkSource().chunkMap;

            Set<Long> seen = new HashSet<>();
            int maxBatch = Math.min(MAX_PREFETCH_BATCH_PER_TICK, ProtocolConstants.MAX_CHUNK_BATCH_SIZE);
            List<PlaneAClient.ChunkGenItem> batch = new ArrayList<>(maxBatch);

            for (int d = startDistChunks; d <= endDistChunks && batch.size() < maxBatch; d++) {
                for (int w = -CONE_HALF_WIDTH_CHUNKS; w <= CONE_HALF_WIDTH_CHUNKS; w++) {
                    int cx = baseChunkX + (int) Math.round(dirX * d + perpX * w);
                    int cz = baseChunkZ + (int) Math.round(dirZ * d + perpZ * w);
                    long chunkLong = ChunkPos.asLong(cx, cz);
                    if (!seen.add(chunkLong)) {
                        continue;
                    }
                    PrefetchKey key = new PrefetchKey(ctx.worldCtxId(), chunkLong);
                    if (cache.getIfPresent(key) != null || recentlySubmitted.getIfPresent(key) != null) {
                        continue;
                    }
                    // Skip chunks already loaded or actively generating on the server
                    if (chunkMap.getVisibleChunkIfPresent(chunkLong) != null
                            || chunkMap.getUpdatingChunkIfPresent(chunkLong) != null) {
                        continue;
                    }
                    // Skip chunks already persisted in region files when fast region check confirms
                    if (chunkMap.isOldChunkAround(new ChunkPos(cx, cz), 0)) {
                        continue;
                    }

                    recentlySubmitted.put(key, Boolean.TRUE);
                    batch.add(new PlaneAClient.ChunkGenItem(cx, cz, null));
                    if (batch.size() >= maxBatch) {
                        break;
                    }
                }
            }

            if (!batch.isEmpty()) {
                client.submitPrefetchBatch(ctx.worldCtxId(), batch);
            }
        }
    }

    public void onPlayerLogout(UUID playerId) {
        lastPlayerPos.remove(playerId);
    }

    public void clear() {
        cache.invalidateAll();
        recentlySubmitted.invalidateAll();
        lastPlayerPos.clear();
    }
}
