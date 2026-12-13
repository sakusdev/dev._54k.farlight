package dev._54k.farlight.client.lod;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.client.net.PlaneBQuicClient;
import dev._54k.farlight.client.render.LodSsboRenderer;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.world.phys.AABB;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Manages client-side LOD quadtree tiles across levels {@code 0..=4}.
 *
 * <p>Each tile is normalized to 32x32 horizontal voxels covering {@code 2^lod * 2} chunks per side:
 * <ul>
 *   <li>LOD 0: 2x2 chunks (vanilla edge .. 32 chunks)</li>
 *   <li>LOD 1: 4x4 chunks (32 .. 64 chunks)</li>
 *   <li>LOD 2: 8x8 chunks (64 .. 128 chunks)</li>
 *   <li>LOD 3: 16x16 chunks (128 .. 256 chunks)</li>
 *   <li>LOD 4: 32x32 chunks (256 .. 512 chunks)</li>
 * </ul>
 * Tracks {@code known_revision} per tile key and schedules missing/stale tile fetches via
 * {@link PlaneBQuicClient}.</p>
 */
public final class LodQuadTree {
    private static final Logger LOGGER = LoggerFactory.getLogger(LodQuadTree.class);

    public static final int MIN_LOD = 0;
    public static final int MAX_LOD = 4;

    // Outer radius of each LOD ring in chunks
    private static final int[] LOD_OUTER_CHUNKS = {32, 64, 128, 256, 512};
    private static final int MAX_NEW_REQUESTS_PER_TICK = 8;
    private static final long REVALIDATE_INTERVAL_MS = 30_000L;
    private static final long RETRY_BACKOFF_MS = 5_000L;

    public record TileKey(int lod, int tileX, int tileZ) {
        /**
         * Packs (lod, tileX, tileZ) into a 64-bit key for lock-free map indexing.
         * Supports tile coordinates in [-268,435,456 .. +268,435,455].
         */
        public long pack() {
            long l = (lod & 0x7L) << 60;
            long x = ((long) tileX & 0x3FFFFFFFL) << 30;
            long z = ((long) tileZ & 0x3FFFFFFFL);
            return l | x | z;
        }

        public int chunksPerTile() {
            return 2 << lod;
        }

        public int blocksPerTile() {
            return 32 << lod;
        }

        public AABB worldBounds(int minY) {
            int blocks = blocksPerTile();
            double x0 = (double) tileX * blocks;
            double z0 = (double) tileZ * blocks;
            return new AABB(x0, minY, z0, x0 + blocks, minY + 512.0, z0 + blocks);
        }
    }

    private static final class TileEntry {
        volatile long knownRevision = 0L;
        volatile boolean inFlight = false;
        volatile long lastRequestedMs = 0L;
        volatile long lastUpdatedMs = 0L;
        volatile boolean hasData = false;
    }

    private final Map<TileKey, TileEntry> tiles = new ConcurrentHashMap<>();
    private volatile int worldCtxId = 0;
    private volatile int lastTargetTileCount = 0;

    public void setWorldCtxId(int worldCtxId) {
        if (this.worldCtxId != worldCtxId) {
            this.worldCtxId = worldCtxId;
            tiles.clear();
        }
    }

    public int getLoadedTileCount() {
        int loaded = 0;
        for (TileEntry e : tiles.values()) {
            if (e.hasData) {
                loaded++;
            }
        }
        return loaded;
    }

    public int getTargetTileCount() {
        return lastTargetTileCount;
    }

    public void clear(LodSsboRenderer renderer) {
        tiles.clear();
        lastTargetTileCount = 0;
        if (renderer != null) {
            renderer.clearAllTiles();
        }
    }

    /**
     * Evaluates visible LOD rings around the player, evicts out-of-range tiles,
     * and dispatches missing or stale tile fetches over QUIC.
     */
    public void tick(
            ClientLevel level,
            LocalPlayer player,
            Frustum frustum,
            PlaneBQuicClient quicClient,
            LodSsboRenderer renderer
    ) {
        if (!FarlightConfig.CLIENT.lodEnabled.get()
                || level == null
                || player == null
                || quicClient == null
                || !quicClient.isAuthenticated()) {
            return;
        }

        int ctxId = this.worldCtxId;
        if (ctxId == 0) {
            ctxId = quicClient.getWorldCtxId();
            if (ctxId == 0) {
                return;
            }
            this.worldCtxId = ctxId;
        }

        int maxDistChunks = Math.max(32, Math.min(512, FarlightConfig.CLIENT.lodMaxDistanceChunks.get()));
        int vanillaRenderChunks = Minecraft.getInstance().options.getEffectiveRenderDistance();
        int minY = level.getMinBuildHeight();

        double playerChunkX = player.getX() / 16.0;
        double playerChunkZ = player.getZ() / 16.0;

        Set<TileKey> desiredTiles = new HashSet<>();
        List<TileKey> fetchCandidates = new ArrayList<>();
        long nowMs = System.currentTimeMillis();

        for (int lod = MIN_LOD; lod <= MAX_LOD; lod++) {
            int innerChunks = (lod == 0) ? Math.max(0, vanillaRenderChunks - 2) : LOD_OUTER_CHUNKS[lod - 1];
            int outerChunks = Math.min(LOD_OUTER_CHUNKS[lod], maxDistChunks);
            if (innerChunks >= outerChunks) {
                continue;
            }

            int chunksPerTile = 2 << lod;
            int minTileX = (int) Math.floor((playerChunkX - outerChunks) / chunksPerTile);
            int maxTileX = (int) Math.floor((playerChunkX + outerChunks) / chunksPerTile);
            int minTileZ = (int) Math.floor((playerChunkZ - outerChunks) / chunksPerTile);
            int maxTileZ = (int) Math.floor((playerChunkZ + outerChunks) / chunksPerTile);

            double innerSq = (double) innerChunks * innerChunks;
            double outerSq = (double) outerChunks * outerChunks;

            for (int tx = minTileX; tx <= maxTileX; tx++) {
                double centerChunkX = (tx + 0.5) * chunksPerTile;
                double dx = centerChunkX - playerChunkX;
                for (int tz = minTileZ; tz <= maxTileZ; tz++) {
                    double centerChunkZ = (tz + 0.5) * chunksPerTile;
                    double dz = centerChunkZ - playerChunkZ;
                    double distSq = dx * dx + dz * dz;

                    // Keep slight overlap with inner ring to prevent cracks at LOD transitions
                    double overlapInner = Math.max(0.0, innerChunks - chunksPerTile);
                    if (distSq < overlapInner * overlapInner || distSq > outerSq) {
                        continue;
                    }

                    TileKey key = new TileKey(lod, tx, tz);
                    desiredTiles.add(key);

                    TileEntry entry = tiles.computeIfAbsent(key, k -> new TileEntry());
                    if (entry.inFlight) {
                        continue;
                    }

                    boolean needsInitialFetch = !entry.hasData && (nowMs - entry.lastRequestedMs >= RETRY_BACKOFF_MS);
                    boolean needsRevalidate = entry.hasData && (nowMs - entry.lastUpdatedMs >= REVALIDATE_INTERVAL_MS);

                    if ((needsInitialFetch || needsRevalidate)
                            && (frustum == null || frustum.isVisible(key.worldBounds(minY)))) {
                        fetchCandidates.add(key);
                    }
                }
            }
        }

        lastTargetTileCount = desiredTiles.size();

        // Evict out-of-range tiles from map and GPU slab allocator
        Iterator<Map.Entry<TileKey, TileEntry>> it = tiles.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<TileKey, TileEntry> e = it.next();
            if (!desiredTiles.contains(e.getKey())) {
                it.remove();
                if (renderer != null) {
                    renderer.evictTile(e.getKey().pack());
                }
            }
        }

        if (fetchCandidates.isEmpty()) {
            return;
        }

        // Prioritize closer / lower-LOD tiles first
        fetchCandidates.sort(Comparator.comparingInt(TileKey::lod).thenComparingDouble(k -> {
            double cx = (k.tileX() + 0.5) * k.chunksPerTile() - playerChunkX;
            double cz = (k.tileZ() + 0.5) * k.chunksPerTile() - playerChunkZ;
            return cx * cx + cz * cz;
        }));

        int dispatched = 0;
        final int activeCtxId = ctxId;
        for (TileKey key : fetchCandidates) {
            if (dispatched >= MAX_NEW_REQUESTS_PER_TICK) {
                break;
            }
            TileEntry entry = tiles.get(key);
            if (entry == null || entry.inFlight) {
                continue;
            }
            entry.inFlight = true;
            entry.lastRequestedMs = nowMs;
            dispatched++;

            quicClient.requestTile(activeCtxId, key.lod(), key.tileX(), key.tileZ(), entry.knownRevision)
                    .whenComplete((resp, err) -> {
                        entry.inFlight = false;
                        long doneMs = System.currentTimeMillis();
                        if (err != null) {
                            LOGGER.debug("LOD tile request failed for {}: {}", key, err.getMessage());
                            return;
                        }
                        entry.lastUpdatedMs = doneMs;
                        if (resp.status() == PlaneBQuicClient.STATUS_OK) {
                            entry.knownRevision = resp.revision();
                            entry.hasData = true;
                            if (renderer != null && tiles.containsKey(key)) {
                                renderer.enqueueTileUpload(
                                        key.pack(),
                                        key.lod(),
                                        key.tileX(),
                                        key.tileZ(),
                                        minY,
                                        resp.quads()
                                );
                            }
                        } else if (resp.status() == PlaneBQuicClient.STATUS_NOT_MODIFIED) {
                            entry.knownRevision = resp.revision();
                            entry.hasData = true;
                        } else if (resp.status() == PlaneBQuicClient.STATUS_NOT_FOUND) {
                            entry.hasData = false;
                        }
                    });
        }
    }
}
