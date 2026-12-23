package dev._54k.farlight;

import net.neoforged.neoforge.common.ModConfigSpec;
import org.apache.commons.lang3.tuple.Pair;

/**
 * NeoForge server-side configuration specification for Farlight Plane A worldgen offload
 * and 64-128 chunk adaptive simulation throttling.
 */
public final class FarlightConfig {
    public static final ServerConfig SERVER;
    public static final ModConfigSpec SERVER_SPEC;

    static {
        Pair<ServerConfig, ModConfigSpec> serverPair = new ModConfigSpec.Builder().configure(ServerConfig::new);
        SERVER = serverPair.getLeft();
        SERVER_SPEC = serverPair.getRight();
    }

    private FarlightConfig() {
    }

    public enum BackendTransport {
        TCP,
        UDS
    }

    public static final class ServerConfig {
        public final ModConfigSpec.BooleanValue backendEnabled;
        public final ModConfigSpec.BooleanValue embeddedWorkerEnabled;
        public final ModConfigSpec.EnumValue<BackendTransport> backendTransport;
        public final ModConfigSpec.ConfigValue<String> backendHost;
        public final ModConfigSpec.IntValue backendPort;
        public final ModConfigSpec.ConfigValue<String> backendUdsPath;
        public final ModConfigSpec.IntValue inFlightLimit;
        public final ModConfigSpec.IntValue immediateTimeoutMs;
        public final ModConfigSpec.BooleanValue prefetchEnabled;
        public final ModConfigSpec.DoubleValue prefetchHorizonSeconds;

        // 64-128 chunk simulation scaling
        public final ModConfigSpec.BooleanValue adaptiveSimulationEnabled;
        public final ModConfigSpec.IntValue fullTickChunkRadius;
        public final ModConfigSpec.IntValue midTickChunkRadius;
        public final ModConfigSpec.IntValue midChunkTickInterval;
        public final ModConfigSpec.IntValue farChunkTickInterval;
        public final ModConfigSpec.IntValue entityFullTickRadius;
        public final ModConfigSpec.IntValue entityFarTickInterval;
        public final ModConfigSpec.DoubleValue targetMspt;

        ServerConfig(ModConfigSpec.Builder builder) {
            builder.push("backend");
            backendEnabled = builder
                    .comment("Enable Plane A external Rust worker offload for chunk noise generation.")
                    .define("backendEnabled", true);
            embeddedWorkerEnabled = builder
                    .comment("Automatically extract and launch the bundled farlight-worker binary from the mod JAR on server start.")
                    .define("embeddedWorkerEnabled", false);
            backendTransport = builder
                    .comment("Transport used for Plane A (MC Server <-> Rust backend): TCP or UDS (Unix Domain Socket).")
                    .defineEnum("backendTransport", BackendTransport.TCP);
            backendHost = builder
                    .comment("Hostname or IP of the Rust worker backend when backendTransport is TCP.")
                    .define("backendHost", "192.168.1.24");
            backendPort = builder
                    .comment("TCP port of the Rust worker backend for Plane A.")
                    .defineInRange("backendPort", 25580, 1, 65535);
            backendUdsPath = builder
                    .comment("Unix Domain Socket path when backendTransport is UDS (lowest latency on Linux).")
                    .define("backendUdsPath", "/tmp/farlight-worker.sock");
            inFlightLimit = builder
                    .comment("Maximum number of in-flight chunk requests before dropping new Prefetch batches.")
                    .defineInRange("inFlightLimit", 128, 4, 4096);
            immediateTimeoutMs = builder
                    .comment("Timeout in milliseconds for Immediate chunk generation before falling back to vanilla.")
                    .defineInRange("immediateTimeoutMs", 1200, 100, 30000);
            builder.pop();

            builder.push("prefetch");
            prefetchEnabled = builder
                    .comment("Enable predictive velocity-based chunk prefetching.")
                    .define("prefetchEnabled", true);
            prefetchHorizonSeconds = builder
                    .comment("Lookahead time horizon in seconds (3.0 - 5.0 recommended) for player movement prediction.")
                    .defineInRange("prefetchHorizonSeconds", 4.0, 1.0, 15.0);
            builder.pop();

            builder.push("simulation");
            adaptiveSimulationEnabled = builder
                    .comment("Enable distance-tiered chunk & entity tick throttling for 64-128 chunk simulation distance.")
                    .define("adaptiveSimulationEnabled", true);
            fullTickChunkRadius = builder
                    .comment("Chunks within this Chebyshev radius of any player tick every tick (100% vanilla).")
                    .defineInRange("fullTickChunkRadius", 5, 2, 64);
            midTickChunkRadius = builder
                    .comment("Outer radius of the mid-tier chunk tick ring; chunks beyond this use farChunkTickInterval.")
                    .defineInRange("midTickChunkRadius", 8, 4, 128);
            midChunkTickInterval = builder
                    .comment("Tick interval for chunks in the mid ring (staggered evenly across ticks).")
                    .defineInRange("midChunkTickInterval", 3, 1, 32);
            farChunkTickInterval = builder
                    .comment("Tick interval for distant chunks beyond midTickChunkRadius (staggered evenly across ticks).")
                    .defineInRange("farChunkTickInterval", 6, 1, 64);
            entityFullTickRadius = builder
                    .comment("Non-critical entities within this chunk radius of any player tick every tick.")
                    .defineInRange("entityFullTickRadius", 4, 2, 64);
            entityFarTickInterval = builder
                    .comment("Tick interval for distant non-critical mobs/animals/items beyond entityFullTickRadius (bosses/players/Create/Sable always tick at 100%).")
                    .defineInRange("entityFarTickInterval", 4, 1, 32);
            targetMspt = builder
                    .comment("Target server MSPT budget (30ms leaves 20ms headroom for locked 20.0 TPS).")
                    .defineInRange("targetMspt", 30.0, 15.0, 50.0);
            builder.pop();
        }
    }
}
