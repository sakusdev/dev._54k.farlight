package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.net.PlaneAClient;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.ProtocolConstants;
import dev._54k.farlight.proto.WorldOffloadMode;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ChunkHolder;
import net.minecraft.server.level.ChunkMap;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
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
    private static final int TICK_INTERVAL = 2;
    private static final double MIN_SPEED_BLOCKS_PER_SEC = 4.0;
    private static final int CONE_HALF_WIDTH_CHUNKS = 3;
    private static final int MAX_PREFETCH_BATCH_PER_TICK = 24;

    public record PrefetchKey(int worldCtxId, long chunkPosLong) {
    }

    private record TimedEntry<V>(V value, long expiresAtMs) {
        boolean isExpired(long nowMs) {
            return nowMs >= expiresAtMs;
        }
    }

    private static final class BoundedTtlCache<K, V> {
        private final long ttlMs;
        private final Map<K, TimedEntry<V>> map;

        BoundedTtlCache(int maxSize, long ttlMs) {
            this.ttlMs = ttlMs;
            this.map = Collections.synchronizedMap(new LinkedHashMap<>(Math.min(maxSize, 256), 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<K, TimedEntry<V>> eldest) {
                    return size() > maxSize;
                }
            });
        }

        void put(K key, V value) {
            map.put(key, new TimedEntry<>(value, System.currentTimeMillis() + ttlMs));
        }

        V getIfPresent(K key) {
            TimedEntry<V> entry = map.get(key);
            if (entry == null) {
                return null;
            }
            if (entry.isExpired(System.currentTimeMillis())) {
                map.remove(key);
                return null;
            }
            return entry.value();
        }

        V take(K key) {
            TimedEntry<V> entry = map.remove(key);
            if (entry == null || entry.isExpired(System.currentTimeMillis())) {
                return null;
            }
            return entry.value();
        }

        void invalidateAll() {
            map.clear();
        }
    }

    private final BoundedTtlCache<PrefetchKey, ChunkPayload> cache = new BoundedTtlCache<>(1024, 45_000L);
    private final BoundedTtlCache<PrefetchKey, Boolean> recentlySubmitted = new BoundedTtlCache<>(4096, 20_000L);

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
     * Returns true if a prefetched {@link ChunkPayload} is currently cached.
     */
    public boolean hasCached(int worldCtxId, long chunkPosLong) {
        return cache.getIfPresent(new PrefetchKey(worldCtxId, chunkPosLong)) != null;
    }

    /**
     * Retrieves and removes a prefetched {@link ChunkPayload} if present in the cache.
     */
    public ChunkPayload takePrefetched(int worldCtxId, long chunkPosLong) {
        return cache.take(new PrefetchKey(worldCtxId, chunkPosLong));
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
            // Prefetch works in both NOISE_ONLY and FULL_OFFLOAD since Rust NoiseOnly needs no biomes.
            if (ctx == null || !ctx.isRegistered() || !ctx.mode().isOffloadable()) {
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

            int viewDist = server.getPlayerList().getViewDistance();
            int baseChunkX = player.chunkPosition().x;
            int baseChunkZ = player.chunkPosition().z;
            ChunkMap chunkMap = level.getChunkSource().chunkMap;

            Set<Long> seen = new HashSet<>();
            int maxBatch = Math.min(MAX_PREFETCH_BATCH_PER_TICK, ProtocolConstants.MAX_CHUNK_BATCH_SIZE);
            List<PlaneAClient.ChunkGenItem> batch = new ArrayList<>(maxBatch);

            double horizSpeed = Math.hypot(velocityPerSec.x, velocityPerSec.z);
            if (horizSpeed >= MIN_SPEED_BLOCKS_PER_SEC) {
                // Velocity-projected lookahead cone ahead of moving players
                double dirX = velocityPerSec.x / horizSpeed;
                double dirZ = velocityPerSec.z / horizSpeed;
                double perpX = -dirZ;
                double perpZ = dirX;

                double lookaheadBlocks = Math.min(256.0, horizSpeed * horizonSeconds);
                int startDistChunks = Math.max(2, viewDist - 2);
                int endDistChunks = startDistChunks + Math.max(3, (int) Math.ceil(lookaheadBlocks / 16.0));

                for (int d = startDistChunks; d <= endDistChunks && batch.size() < maxBatch; d++) {
                    for (int w = -CONE_HALF_WIDTH_CHUNKS; w <= CONE_HALF_WIDTH_CHUNKS && batch.size() < maxBatch; w++) {
                        int cx = baseChunkX + (int) Math.round(dirX * d + perpX * w);
                        int cz = baseChunkZ + (int) Math.round(dirZ * d + perpZ * w);
                        tryAddPrefetchCandidate(ctx.worldCtxId(), cx, cz, chunkMap, seen, batch);
                    }
                }
            }

            // Expanding radial ring prefetch for newly joined / slow players so Rust pre-generates
            // upcoming rings while the JVM finishes BIOMES/SURFACE/FEATURES/LIGHT on earlier rings.
            int ringCap = Math.min(viewDist + 1, 24);
            for (int r = 1; r <= ringCap && batch.size() < maxBatch; r++) {
                for (int dx = -r; dx <= r && batch.size() < maxBatch; dx++) {
                    tryAddPrefetchCandidate(ctx.worldCtxId(), baseChunkX + dx, baseChunkZ - r, chunkMap, seen, batch);
                    if (batch.size() < maxBatch) {
                        tryAddPrefetchCandidate(ctx.worldCtxId(), baseChunkX + dx, baseChunkZ + r, chunkMap, seen, batch);
                    }
                }
                for (int dz = -r + 1; dz <= r - 1 && batch.size() < maxBatch; dz++) {
                    tryAddPrefetchCandidate(ctx.worldCtxId(), baseChunkX - r, baseChunkZ + dz, chunkMap, seen, batch);
                    if (batch.size() < maxBatch) {
                        tryAddPrefetchCandidate(ctx.worldCtxId(), baseChunkX + r, baseChunkZ + dz, chunkMap, seen, batch);
                    }
                }
            }

            if (!batch.isEmpty()) {
                client.submitPrefetchBatch(ctx.worldCtxId(), batch);
            }
        }
    }

    private void tryAddPrefetchCandidate(
            int worldCtxId,
            int cx,
            int cz,
            ChunkMap chunkMap,
            Set<Long> seen,
            List<PlaneAClient.ChunkGenItem> batch
    ) {
        long chunkLong = ChunkPos.asLong(cx, cz);
        if (!seen.add(chunkLong)) {
            return;
        }
        PrefetchKey key = new PrefetchKey(worldCtxId, chunkLong);
        if (cache.getIfPresent(key) != null || recentlySubmitted.getIfPresent(key) != null) {
            return;
        }
        // Never call `chunkMap.isOldChunkAround` on the main server thread (it calls `.join()` on disk I/O
        // and can stall C2ME/server ticks). Instead, only prefetch chunks that Minecraft/C2ME has actively
        // queued for fresh generation (status present and strictly before ChunkStatus.NOISE), guaranteeing
        // zero disk I/O and zero wasted work on already-persisted chunks.
        ChunkHolder holder = chunkMap.getUpdatingChunkIfPresent(chunkLong);
        if (holder == null) {
            holder = chunkMap.getVisibleChunkIfPresent(chunkLong);
        }
        if (holder == null) {
            return;
        }
        ChunkStatus latest = holder.getLatestStatus();
        if (latest == null || latest.isOrAfter(ChunkStatus.NOISE)) {
            return;
        }
        recentlySubmitted.put(key, Boolean.TRUE);
        batch.add(new PlaneAClient.ChunkGenItem(cx, cz, null));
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
