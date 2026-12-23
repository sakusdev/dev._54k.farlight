package dev._54k.farlight.server;

import dev._54k.farlight.FarlightConfig;
import dev._54k.farlight.FarlightMod;
import dev._54k.farlight.net.PlaneAClient;
import dev._54k.farlight.proto.ChunkPayload;
import dev._54k.farlight.proto.ProtocolConstants;
import dev._54k.farlight.proto.WorldContextPayload;
import dev._54k.farlight.proto.WorldOffloadMode;
import net.minecraft.core.Holder;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.event.RegisterCommandsEvent;
import net.neoforged.neoforge.event.entity.player.PlayerEvent;
import net.neoforged.neoforge.event.level.LevelEvent;
import net.neoforged.neoforge.event.server.ServerAboutToStartEvent;
import net.neoforged.neoforge.event.server.ServerStoppingEvent;
import net.neoforged.neoforge.event.tick.ServerTickEvent;

import java.util.Arrays;
import java.util.Collection;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Central server-side coordinator managing the {@link PlaneAClient}, per-dimension
 * {@link WorldContextState} registrations, {@link PrefetchManager}, and
 * {@link ServerTickOptimizer} for 64-128 chunk server operation.
 */
public final class FarlightServerManager {
    private static final FarlightServerManager INSTANCE = new FarlightServerManager();

    private final Map<ResourceKey<Level>, WorldContextState> contextsByDimension = new ConcurrentHashMap<>();
    private final Map<NoiseBasedChunkGenerator, WorldContextState> contextsByGenerator = new ConcurrentHashMap<>();
    private final Map<ResourceKey<Level>, ServerLevel> loadedLevels = new ConcurrentHashMap<>();

    private final PrefetchManager prefetchManager = new PrefetchManager();
    private final ServerTickOptimizer tickOptimizer = new ServerTickOptimizer();
    private final EmbeddedWorkerManager embeddedWorkerManager = new EmbeddedWorkerManager();

    private volatile PlaneAClient planeAClient;

    private FarlightServerManager() {
    }

    public static FarlightServerManager getInstance() {
        return INSTANCE;
    }

    public static void registerEvents(IEventBus eventBus) {
        eventBus.addListener(INSTANCE::onServerAboutToStart);
        eventBus.addListener(INSTANCE::onLevelLoad);
        eventBus.addListener(INSTANCE::onServerStopping);
        eventBus.addListener(INSTANCE::onServerTickPre);
        eventBus.addListener(INSTANCE::onServerTickPost);
        eventBus.addListener(INSTANCE::onPlayerLoggedOut);
        eventBus.addListener(INSTANCE::onRegisterCommands);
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
        contextsByDimension.clear();
        contextsByGenerator.clear();
        loadedLevels.clear();
        prefetchManager.clear();
        tickOptimizer.clear();

        if (!FarlightConfig.SERVER.backendEnabled.get()) {
            FarlightMod.LOGGER.info("Farlight Rust Plane A backend disabled by config; running adaptive simulation throttling only");
            this.planeAClient = null;
            return;
        }

        if (FarlightConfig.SERVER.embeddedWorkerEnabled.get()) {
            embeddedWorkerManager.start(event.getServer().getServerDirectory());
        }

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
        if (!(generator instanceof NoiseBasedChunkGenerator noiseGen)
                || generator.getClass() != NoiseBasedChunkGenerator.class) {
            // Safely skip custom/modded generators (e.g. Twilight Forest's ChunkGeneratorTwilight)
            // so custom structures, hollow hills, and biomes generate unmodified.
            FarlightMod.LOGGER.info("Skipping Farlight worldgen offload for dimension {} (custom generator: {})",
                    serverLevel.dimension().location(), generator.getClass().getName());
            return;
        }

        WorldGenContextExporter.ExportResult exported = WorldGenContextExporter.export(serverLevel, noiseGen);
        WorldContextState state = new WorldContextState(serverLevel.dimension(), noiseGen, exported);
        contextsByDimension.put(serverLevel.dimension(), state);
        contextsByGenerator.put(noiseGen, state);

        if (exported.hasUnsupportedDensityNodes()) {
            FarlightMod.LOGGER.warn("Dimension {} has unsupported DensityFunction nodes ({}); falling back to vanilla generation",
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
                    FarlightMod.LOGGER.info("Registered Farlight world context for {} -> ctx_id={}, mode={} ({})",
                            state.dimension().location(), ack.worldCtxId(), ack.mode(), ack.message());
                });
    }

    private void onServerStopping(ServerStoppingEvent event) {
        PlaneAClient client = this.planeAClient;
        if (client != null) {
            client.close();
            this.planeAClient = null;
        }
        embeddedWorkerManager.stop();
        prefetchManager.clear();
        tickOptimizer.clear();
        contextsByDimension.clear();
        contextsByGenerator.clear();
        loadedLevels.clear();
    }

    private void onServerTickPre(ServerTickEvent.Pre event) {
        tickOptimizer.onServerTickPre(event.getServer());
    }

    private void onServerTickPost(ServerTickEvent.Post event) {
        tickOptimizer.onServerTickPost();
        PlaneAClient client = this.planeAClient;
        if (client != null) {
            MinecraftServer server = event.getServer();
            prefetchManager.tick(server, client, this);
        }
    }

    private void onPlayerLoggedOut(PlayerEvent.PlayerLoggedOutEvent event) {
        if (event.getEntity() instanceof ServerPlayer player) {
            prefetchManager.onPlayerLogout(player.getUUID());
        }
    }

    private void onRegisterCommands(RegisterCommandsEvent event) {
        FarlightCommand.register(event.getDispatcher());
    }

    public Collection<WorldContextState> getRegisteredContexts() {
        return contextsByDimension.values();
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

    public ServerTickOptimizer getTickOptimizer() {
        return tickOptimizer;
    }

    /**
     * Proactively dispatches a non-blocking Prefetch request to Rust when a chunk enters
     * {@code createBiomes}, overlapping Rust 3D noise computation with JVM TerraBlender biome work.
     */
    public void prefetchBeforeNoise(NoiseBasedChunkGenerator generator, ChunkAccess chunk) {
        if (!FarlightConfig.SERVER.prefetchEnabled.get()) {
            return;
        }
        WorldContextState ctx = contextsByGenerator.get(generator);
        PlaneAClient client = this.planeAClient;
        if (ctx == null || !ctx.isRegistered() || !ctx.mode().isOffloadable() || client == null || !client.isConnected()) {
            return;
        }
        ChunkPos pos = chunk.getPos();
        if (prefetchManager.hasCached(ctx.worldCtxId(), pos.toLong())
                || client.hasPendingChunk(ctx.worldCtxId(), pos.x, pos.z)) {
            return;
        }
        client.submitPrefetchBatch(ctx.worldCtxId(), java.util.List.of(new PlaneAClient.ChunkGenItem(pos.x, pos.z, null)));
    }

    /**
     * Attempts to fulfill {@code fillFromNoise} via Prefetch cache or Immediate Plane A request.
     * Returns {@code null} if offload is unavailable or worker queue is saturated (overflows cleanly to local JVM/C2ME).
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

        // 1. Fast path: check PrefetchManager cache (often already populated during createBiomes!)
        ChunkPayload prefetched = prefetchManager.takePrefetched(ctx.worldCtxId(), chunkLong);
        if (prefetched != null) {
            applyChunkPayload(ctx, chunk, prefetched);
            return CompletableFuture.completedFuture(chunk);
        }

        // 2. Hybrid overflow protection for C2ME bursts: if Rust worker is already at inFlightLimit
        //    and this chunk isn't already in-flight, let local C2ME threads generate it instead of queueing.
        if (!client.hasPendingChunk(ctx.worldCtxId(), pos.x, pos.z)
                && client.getInFlightChunks() >= client.getInFlightLimit()) {
            return null;
        }

        // 3. Submit Immediate request on Plane A (joins in-flight Prefetch seamlessly if already sent)
        return client.requestImmediateChunk(ctx.worldCtxId(), pos.x, pos.z, null)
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
