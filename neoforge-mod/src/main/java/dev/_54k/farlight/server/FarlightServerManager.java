package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.net.PlaneAClient;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.ProtocolConstants;
import dev._54k.farlight.proto.WorldContextPayload;
import dev._54k.farlight.proto.WorldOffloadMode;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.event.entity.player.PlayerEvent;
import net.neoforged.neoforge.event.level.LevelEvent;
import net.neoforged.neoforge.event.server.ServerAboutToStartEvent;
import net.neoforged.neoforge.event.server.ServerStoppingEvent;
import net.neoforged.neoforge.event.tick.ServerTickEvent;

import java.util.Arrays;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Central server-side coordinator managing the {@link PlaneAClient}, per-dimension
 * {@link WorldContextState} registrations, {@link PrefetchManager}, {@link BlockDeltaTracker},
 * and {@link AuthTokenManager}.
 */
public final class FarlightServerManager {
    private static final FarlightServerManager INSTANCE = new FarlightServerManager();

    private final Map<ResourceKey<Level>, WorldContextState> contextsByDimension = new ConcurrentHashMap<>();
    private final Map<NoiseBasedChunkGenerator, WorldContextState> contextsByGenerator = new ConcurrentHashMap<>();
    private final Map<ResourceKey<Level>, ServerLevel> loadedLevels = new ConcurrentHashMap<>();

    private final PrefetchManager prefetchManager = new PrefetchManager();
    private final BlockDeltaTracker blockDeltaTracker = new BlockDeltaTracker();
    private final AuthTokenManager authTokenManager = new AuthTokenManager();

    private volatile PlaneAClient planeAClient;
    private volatile MinecraftServer activeServer;

    private FarlightServerManager() {
    }

    public static FarlightServerManager getInstance() {
        return INSTANCE;
    }

    public static void registerEvents(IEventBus eventBus) {
        eventBus.addListener(INSTANCE::onServerAboutToStart);
        eventBus.addListener(INSTANCE::onLevelLoad);
        eventBus.addListener(INSTANCE::onServerStopping);
        eventBus.addListener(INSTANCE::onServerTickPost);
        eventBus.addListener(INSTANCE::onPlayerLoggedIn);
        eventBus.addListener(INSTANCE::onPlayerLoggedOut);
        eventBus.addListener(INSTANCE::onPlayerChangedDimension);
    }

    /**
     * Per-dimension offload state negotiated with the Rust backend.
     */
    public static final class WorldContextState {
        private final ResourceKey<Level> dimension;
        private final NoiseBasedChunkGenerator generator;
        private final WorldGenContextExporter.ExportResult exportResult;
        private final Set<Long> fullOffloadCompletedChunks = ConcurrentHashMap.newKeySet();

        private volatile boolean registered = false;
        private volatile int worldCtxId = -1;
        private volatile WorldOffloadMode mode = WorldOffloadMode.UNSUPPORTED;
        private volatile byte[] paletteHash = new byte[32];

        WorldContextState(
                ResourceKey<Level> dimension,
                NoiseBasedChunkGenerator generator,
                WorldGenContextExporter.ExportResult exportResult
        ) {
            this.dimension = dimension;
            this.generator = generator;
            this.exportResult = exportResult;
        }

        public ResourceKey<Level> dimension() {
            return dimension;
        }

        public NoiseBasedChunkGenerator generator() {
            return generator;
        }

        public WorldGenContextExporter.SyncedPalette palette() {
            return exportResult.palette();
        }

        public WorldGenContextExporter.ExportResult exportResult() {
            return exportResult;
        }

        public boolean isRegistered() {
            return registered;
        }

        public int worldCtxId() {
            return worldCtxId;
        }

        public WorldOffloadMode mode() {
            return mode;
        }

        public byte[] paletteHash() {
            return Arrays.copyOf(paletteHash, paletteHash.length);
        }

        void applyAck(WorldContextPayload.AckResponse ack) {
            this.worldCtxId = ack.worldCtxId();
            this.mode = ack.mode();
            this.paletteHash = ack.paletteHash();
            this.registered = true;
        }

        void resetRegistration() {
            this.registered = false;
            this.mode = WorldOffloadMode.UNSUPPORTED;
        }

        public void markFullOffloadCompleted(long chunkPosLong) {
            fullOffloadCompletedChunks.add(chunkPosLong);
        }

        public boolean consumeFullOffloadCompleted(long chunkPosLong) {
            return fullOffloadCompletedChunks.remove(chunkPosLong);
        }
    }

    private void onServerAboutToStart(ServerAboutToStartEvent event) {
        this.activeServer = event.getServer();
        contextsByDimension.clear();
        contextsByGenerator.clear();
        loadedLevels.clear();
        prefetchManager.clear();
        blockDeltaTracker.clear();

        PlaneAClient client = new PlaneAClient(
                FarlightConfig.SERVER.backendTransport.get(),
                FarlightConfig.SERVER.backendHost.get(),
                FarlightConfig.SERVER.backendPort.get(),
                FarlightConfig.SERVER.backendUdsPath.get(),
                FarlightConfig.SERVER.inFlightLimit.get(),
                FarlightConfig.SERVER.immediateTimeoutMs.get()
        );
        client.setUnsolicitedChunkListener(prefetchManager::onChunkPayloadReceived);
        client.setOnConnectedCallback(() -> {
            authTokenManager.syncActiveKey(client);
            for (WorldContextState state : contextsByDimension.values()) {
                registerContextWithBackend(client, state);
            }
        });
        this.planeAClient = client;
        client.start();
    }

    private void onLevelLoad(LevelEvent.Load event) {
        if (!(event.getLevel() instanceof ServerLevel serverLevel)) {
            return;
        }
        loadedLevels.put(serverLevel.dimension(), serverLevel);

        ChunkGenerator generator = serverLevel.getChunkSource().getGenerator();
        if (!(generator instanceof NoiseBasedChunkGenerator noiseGen)) {
            FarlightMod.LOGGER.info("Skipping Farlight offload for dimension {} (non-noise generator: {})",
                    serverLevel.dimension().location(), generator.getClass().getSimpleName());
            return;
        }

        WorldGenContextExporter.ExportResult exported = WorldGenContextExporter.export(serverLevel, noiseGen);
        WorldContextState state = new WorldContextState(serverLevel.dimension(), noiseGen, exported);
        contextsByDimension.put(serverLevel.dimension(), state);
        contextsByGenerator.put(noiseGen, state);

        if (exported.hasUnsupportedDensityNodes()) {
            FarlightMod.LOGGER.warn("Dimension {} has unsupported DensityFunction nodes ({}); backend will mark Unsupported",
                    serverLevel.dimension().location(), exported.unsupportedReasons());
        }

        PlaneAClient client = this.planeAClient;
        if (client != null && client.isConnected()) {
            registerContextWithBackend(client, state);
        }
    }

    private void registerContextWithBackend(PlaneAClient client, WorldContextState state) {
        if (state.exportResult().hasUnsupportedDensityNodes()) {
            state.resetRegistration();
            return;
        }
        client.registerWorldContext(state.exportResult().request())
                .whenComplete((ack, err) -> {
                    if (err != null) {
                        FarlightMod.LOGGER.warn("RegisterWorldContext failed for {}: {}",
                                state.dimension().location(), err.getMessage());
                        state.resetRegistration();
                        return;
                    }
                    state.applyAck(ack);
                    FarlightMod.LOGGER.info("Registered Farlight world context for {} -> ctx_id={}, mode={}",
                            state.dimension().location(), ack.worldCtxId(), ack.mode());

                    MinecraftServer srv = this.activeServer;
                    if (srv != null) {
                        srv.execute(() -> {
                            for (ServerPlayer player : srv.getPlayerList().getPlayers()) {
                                if (player.serverLevel().dimension().equals(state.dimension())) {
                                    authTokenManager.pushAuthToken(player, this);
                                }
                            }
                        });
                    }
                });
    }

    private void onServerStopping(ServerStoppingEvent event) {
        PlaneAClient client = this.planeAClient;
        if (client != null) {
            blockDeltaTracker.flushNow(client, this);
            client.close();
            this.planeAClient = null;
        }
        prefetchManager.clear();
        blockDeltaTracker.clear();
        contextsByDimension.clear();
        contextsByGenerator.clear();
        loadedLevels.clear();
        this.activeServer = null;
    }

    private void onServerTickPost(ServerTickEvent.Post event) {
        PlaneAClient client = this.planeAClient;
        if (client == null) {
            return;
        }
        MinecraftServer server = event.getServer();
        prefetchManager.tick(server, client, this);
        blockDeltaTracker.tickFlush(client, this);
        if (server.getTickCount() % 200 == 0 && client.isConnected()) {
            authTokenManager.tick(server, client, this);
        }
    }

    private void onPlayerLoggedIn(PlayerEvent.PlayerLoggedInEvent event) {
        if (event.getEntity() instanceof ServerPlayer player) {
            authTokenManager.pushAuthToken(player, this);
        }
    }

    private void onPlayerLoggedOut(PlayerEvent.PlayerLoggedOutEvent event) {
        if (event.getEntity() instanceof ServerPlayer player) {
            authTokenManager.onPlayerLogout(player.getUUID());
            prefetchManager.onPlayerLogout(player.getUUID());
        }
    }

    private void onPlayerChangedDimension(PlayerEvent.PlayerChangedDimensionEvent event) {
        if (event.getEntity() instanceof ServerPlayer player) {
            authTokenManager.pushAuthToken(player, this);
        }
    }

    public WorldContextState getContext(ResourceKey<Level> dimension) {
        return contextsByDimension.get(dimension);
    }

    public WorldContextState getContext(NoiseBasedChunkGenerator generator) {
        return contextsByGenerator.get(generator);
    }

    public PlaneAClient getPlaneAClient() {
        return planeAClient;
    }

    public PrefetchManager getPrefetchManager() {
        return prefetchManager;
    }

    public BlockDeltaTracker getBlockDeltaTracker() {
        return blockDeltaTracker;
    }

    /**
     * Called by {@code ServerLevelMixin} when a block state changes in a loaded dimension.
     */
    public void onBlockStateChange(ServerLevel level, BlockPos pos, BlockState oldState, BlockState newState) {
        blockDeltaTracker.recordChange(level.dimension(), pos, oldState, newState);
    }

    /**
     * Attempts to fulfill {@code fillFromNoise} via Prefetch cache or Immediate Plane A request.
     * Returns {@code null} if offload is unavailable for this generator (caller should run vanilla).
     */
    public CompletableFuture<ChunkAccess> tryOffloadFillFromNoise(
            NoiseBasedChunkGenerator generator,
            ChunkAccess chunk
    ) {
        WorldContextState ctx = contextsByGenerator.get(generator);
        PlaneAClient client = this.planeAClient;
        if (ctx == null || !ctx.isRegistered() || !ctx.mode().isOffloadable() || client == null || !client.isConnected()) {
            return null;
        }

        ChunkPos pos = chunk.getPos();
        long chunkLong = pos.toLong();

        // 1. Fast path: check PrefetchManager Caffeine cache
        ChunkPayload prefetched = prefetchManager.takePrefetched(ctx.worldCtxId(), chunkLong);
        if (prefetched != null) {
            applyChunkPayload(ctx, chunk, prefetched);
            return CompletableFuture.completedFuture(chunk);
        }

        // 2. Collect NoiseOnly biome array (4x4x4 quart grid, 1536 cells) when in NOISE_ONLY mode
        int[] biomes = ctx.mode() == WorldOffloadMode.NOISE_ONLY
                ? extractQuartBiomes(chunk, ctx.palette())
                : null;

        // 3. Submit Immediate request on Plane A
        return client.requestImmediateChunk(ctx.worldCtxId(), pos.x, pos.z, biomes)
                .thenApply(payload -> {
                    applyChunkPayload(ctx, chunk, payload);
                    return chunk;
                });
    }

    private void applyChunkPayload(WorldContextState ctx, ChunkAccess chunk, ChunkPayload payload) {
        PalettedContainerInjector.inject(chunk, payload, ctx.palette());
        if (ctx.mode() == WorldOffloadMode.FULL_OFFLOAD && payload.biomeIncluded()) {
            ctx.markFullOffloadCompleted(chunk.getPos().toLong());
        }
    }

    /**
     * Extracts 1,536 quart-resolution biome IDs (4 x 96 x 4) from a ProtoChunk for NoiseOnly mode.
     */
    private static int[] extractQuartBiomes(ChunkAccess chunk, WorldGenContextExporter.SyncedPalette palette) {
        int[] out = new int[ProtocolConstants.NOISE_ONLY_BIOME_CELLS];
        int minQuartY = chunk.getMinBuildHeight() >> 2;
        int quartHeight = Math.min(96, chunk.getHeight() >> 2);
        int idx = 0;
        for (int qy = 0; qy < quartHeight; qy++) {
            for (int qz = 0; qz < 4; qz++) {
                for (int qx = 0; qx < 4; qx++) {
                    Holder<Biome> biome = chunk.getNoiseBiome(qx, minQuartY + qy, qz);
                    out[idx++] = palette.getBiomeId(biome);
                }
            }
        }
        return out;
    }
}
