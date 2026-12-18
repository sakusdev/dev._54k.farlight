package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import it.unimi.dsi.fastutil.objects.Reference2BooleanOpenHashMap;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.boss.enderdragon.EnderDragon;
import net.minecraft.world.entity.boss.wither.WitherBoss;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.Projectile;
import net.minecraft.world.entity.vehicle.AbstractMinecart;
import net.minecraft.world.entity.vehicle.Boat;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.chunk.LevelChunk;

import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Zero-allocation, distance-tiered chunk &amp; entity tick throttler tuned for
 * locked 20.0 TPS at 32-chunk view/simulation distance on 4-core / 8GB servers.
 *
 * <p>All config values are snapshotted into primitive fields once per tick, and
 * {@link EntityType} boss lookups are cached in an O(1) identity map so the per-chunk
 * and per-entity hot paths allocate zero objects and perform no registry lookups.</p>
 */
public final class ServerTickOptimizer {
    private static final class LevelPlayerSnapshot {
        final int[] chunkX;
        final int[] chunkZ;

        LevelPlayerSnapshot(int[] chunkX, int[] chunkZ) {
            this.chunkX = chunkX;
            this.chunkZ = chunkZ;
        }

        int minChebyshevDist(int cx, int cz) {
            int best = Integer.MAX_VALUE;
            for (int i = 0; i < chunkX.length; i++) {
                int dx = cx - chunkX[i];
                if (dx < 0) dx = -dx;
                int dz = cz - chunkZ[i];
                if (dz < 0) dz = -dz;
                int d = dx > dz ? dx : dz;
                if (d < best) {
                    best = d;
                }
            }
            return best;
        }
    }

    private static final LevelPlayerSnapshot EMPTY_SNAPSHOT = new LevelPlayerSnapshot(new int[0], new int[0]);

    private final Map<ResourceKey<Level>, LevelPlayerSnapshot> playerSnapshots = new ConcurrentHashMap<>();
    private final Reference2BooleanOpenHashMap<EntityType<?>> protectedTypeCache = new Reference2BooleanOpenHashMap<>();

    // Cached per-tick config primitives (zero ModConfigSpec lookups in hot loops)
    private boolean enabled = true;
    private int fullTickChunkRadius = 10;
    private int midTickChunkRadius = 20;
    private int midChunkTickInterval = 3;
    private int farChunkTickInterval = 8;
    private int entityFullTickRadius = 10;
    private int entityFarTickInterval = 4;
    private double targetMspt = 36.0;

    private long tickStartNs = 0L;
    private double emaMspt = 15.0;
    private int adaptiveMultiplier = 1;
    private int currentTick = 0;

    // Live per-second telemetry counters (for /farlight status)
    private long chunkTicksExecutedWindow = 0L;
    private long chunkTicksSkippedWindow = 0L;
    private long entityTicksExecutedWindow = 0L;
    private long entityTicksSkippedWindow = 0L;
    private long lastChunkTicksExecuted = 0L;
    private long lastChunkTicksSkipped = 0L;
    private long lastEntityTicksExecuted = 0L;
    private long lastEntityTicksSkipped = 0L;

    public void onServerTickPre(MinecraftServer server) {
        this.tickStartNs = System.nanoTime();
        this.currentTick = server.getTickCount();

        // Refresh cached config primitives once per tick
        this.enabled = FarlightConfig.SERVER.adaptiveSimulationEnabled.get();
        if (!this.enabled) {
            return;
        }
        this.fullTickChunkRadius = FarlightConfig.SERVER.fullTickChunkRadius.get();
        this.midTickChunkRadius = FarlightConfig.SERVER.midTickChunkRadius.get();
        this.midChunkTickInterval = FarlightConfig.SERVER.midChunkTickInterval.get();
        this.farChunkTickInterval = FarlightConfig.SERVER.farChunkTickInterval.get();
        this.entityFullTickRadius = FarlightConfig.SERVER.entityFullTickRadius.get();
        this.entityFarTickInterval = FarlightConfig.SERVER.entityFarTickInterval.get();
        this.targetMspt = FarlightConfig.SERVER.targetMspt.get();

        // Roll 1-second (20-tick) telemetry window
        if (currentTick % 20 == 0) {
            lastChunkTicksExecuted = chunkTicksExecutedWindow;
            lastChunkTicksSkipped = chunkTicksSkippedWindow;
            lastEntityTicksExecuted = entityTicksExecutedWindow;
            lastEntityTicksSkipped = entityTicksSkippedWindow;
            chunkTicksExecutedWindow = 0L;
            chunkTicksSkippedWindow = 0L;
            entityTicksExecutedWindow = 0L;
            entityTicksSkippedWindow = 0L;
        }

        for (ServerLevel level : server.getAllLevels()) {
            List<ServerPlayer> players = level.players();
            int n = players.size();
            if (n == 0) {
                playerSnapshots.put(level.dimension(), EMPTY_SNAPSHOT);
            } else {
                int[] xs = new int[n];
                int[] zs = new int[n];
                for (int i = 0; i < n; i++) {
                    ChunkPos cp = players.get(i).chunkPosition();
                    xs[i] = cp.x;
                    zs[i] = cp.z;
                }
                playerSnapshots.put(level.dimension(), new LevelPlayerSnapshot(xs, zs));
            }
        }
    }

    public void onServerTickPost() {
        if (tickStartNs == 0L) {
            return;
        }
        double tickMs = (System.nanoTime() - tickStartNs) / 1_000_000.0;
        emaMspt = emaMspt * 0.85 + tickMs * 0.15;

        if (emaMspt > targetMspt + 6.0) {
            adaptiveMultiplier = 3;
        } else if (emaMspt > targetMspt) {
            adaptiveMultiplier = 2;
        } else if (emaMspt < targetMspt - 4.0) {
            adaptiveMultiplier = 1;
        }
    }

    public double getEmaMspt() {
        return emaMspt;
    }

    public double getEstimatedTps() {
        return emaMspt <= 50.0 ? 20.0 : (1000.0 / emaMspt);
    }

    public int getAdaptiveMultiplier() {
        return adaptiveMultiplier;
    }

    public long getLastChunkTicksExecuted() {
        return lastChunkTicksExecuted;
    }

    public long getLastChunkTicksSkipped() {
        return lastChunkTicksSkipped;
    }

    public long getLastEntityTicksExecuted() {
        return lastEntityTicksExecuted;
    }

    public long getLastEntityTicksSkipped() {
        return lastEntityTicksSkipped;
    }

    public void clear() {
        playerSnapshots.clear();
        protectedTypeCache.clear();
        emaMspt = 15.0;
        adaptiveMultiplier = 1;
        tickStartNs = 0L;
        chunkTicksExecutedWindow = 0L;
        chunkTicksSkippedWindow = 0L;
        entityTicksExecutedWindow = 0L;
        entityTicksSkippedWindow = 0L;
    }

    /**
     * Returns {@code true} if {@code chunk} should execute {@code ServerLevel#tickChunk} this tick.
     */
    public boolean shouldTickChunk(ServerLevel level, LevelChunk chunk) {
        if (!enabled) {
            return true;
        }
        LevelPlayerSnapshot snap = playerSnapshots.get(level.dimension());
        if (snap == null || snap.chunkX.length == 0) {
            chunkTicksExecutedWindow++;
            return true;
        }

        ChunkPos pos = chunk.getPos();
        int dist = snap.minChebyshevDist(pos.x, pos.z);
        if (dist <= fullTickChunkRadius) {
            chunkTicksExecutedWindow++;
            return true;
        }

        int interval = (dist <= midTickChunkRadius)
                ? midChunkTickInterval
                : farChunkTickInterval * adaptiveMultiplier;

        if (interval <= 1) {
            chunkTicksExecutedWindow++;
            return true;
        }
        int phase = Math.floorMod(pos.x * 31 + pos.z * 17, interval);
        boolean run = Math.floorMod(currentTick + phase, interval) == 0;
        if (run) {
            chunkTicksExecutedWindow++;
        } else {
            chunkTicksSkippedWindow++;
        }
        return run;
    }

    /**
     * Returns {@code true} if {@code entity} should execute {@code ServerLevel#tickNonPassenger} this tick.
     */
    public boolean shouldTickEntity(ServerLevel level, Entity entity) {
        if (!enabled) {
            return true;
        }
        if (isAlwaysActiveEntity(entity)) {
            entityTicksExecutedWindow++;
            return true;
        }

        LevelPlayerSnapshot snap = playerSnapshots.get(level.dimension());
        if (snap == null || snap.chunkX.length == 0) {
            entityTicksExecutedWindow++;
            return true;
        }

        ChunkPos cp = entity.chunkPosition();
        int dist = snap.minChebyshevDist(cp.x, cp.z);
        if (dist <= entityFullTickRadius) {
            entityTicksExecutedWindow++;
            return true;
        }

        int interval = (dist <= midTickChunkRadius)
                ? entityFarTickInterval
                : entityFarTickInterval * 2 * adaptiveMultiplier;

        if (interval <= 1) {
            entityTicksExecutedWindow++;
            return true;
        }
        int phase = Math.floorMod(entity.getId(), interval);
        boolean run = Math.floorMod(currentTick + phase, interval) == 0;
        if (run) {
            entityTicksExecutedWindow++;
        } else {
            entityTicksSkippedWindow++;
        }
        return run;
    }

    /**
     * Protects players, vanilla &amp; Twilight Forest bosses, projectiles, vehicles, and custom
     * high-HP entities so gameplay and boss fights remain 100% responsive.
     */
    private boolean isAlwaysActiveEntity(Entity entity) {
        if (entity instanceof Player
                || entity instanceof Projectile
                || entity instanceof AbstractMinecart
                || entity instanceof Boat
                || entity instanceof EnderDragon
                || entity instanceof WitherBoss) {
            return true;
        }
        if (entity.hasCustomName() || entity.isVehicle() || entity.isPassenger()) {
            return true;
        }
        if (entity instanceof LivingEntity living && living.getMaxHealth() >= 100.0f) {
            return true;
        }

        EntityType<?> type = entity.getType();
        if (protectedTypeCache.containsKey(type)) {
            return protectedTypeCache.getBoolean(type);
        }
        boolean isProtected = computeProtectedEntityType(type);
        protectedTypeCache.put(type, isProtected);
        return isProtected;
    }

    private static boolean computeProtectedEntityType(EntityType<?> type) {
        ResourceLocation key = BuiltInRegistries.ENTITY_TYPE.getKey(type);
        String ns = key.getNamespace();
        // Always protect physics/contraption/sublevel entities (Sable, Create Aeronautics, Create, Valkyrien Skies)
        if ("sable".equals(ns)
                || "aeronautics".equals(ns)
                || "createaeronautics".equals(ns)
                || "create".equals(ns)
                || "valkyrienskies".equals(ns)) {
            return true;
        }
        if ("twilightforest".equals(ns)) {
            String path = key.getPath();
            return path.contains("naga") || path.contains("lich") || path.contains("hydra")
                    || path.contains("ur_ghast") || path.contains("snow_queen")
                    || path.contains("minoshroom") || path.contains("knight_phantom")
                    || path.contains("alpha_yeti");
        }
        return false;
    }
}
