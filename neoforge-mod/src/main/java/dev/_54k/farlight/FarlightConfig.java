package dev._54k.farlight;

import net.neoforged.neoforge.common.ModConfigSpec;
import org.apache.commons.lang3.tuple.Pair;

/**
 * NeoForge configuration specifications for Farlight server offload and client LOD rendering.
 */
public final class FarlightConfig {
    public static final ServerConfig SERVER;
    public static final ModConfigSpec SERVER_SPEC;

    public static final ClientConfig CLIENT;
    public static final ModConfigSpec CLIENT_SPEC;

    static {
        Pair<ServerConfig, ModConfigSpec> serverPair = new ModConfigSpec.Builder().configure(ServerConfig::new);
        SERVER = serverPair.getLeft();
        SERVER_SPEC = serverPair.getRight();

        Pair<ClientConfig, ModConfigSpec> clientPair = new ModConfigSpec.Builder().configure(ClientConfig::new);
        CLIENT = clientPair.getLeft();
        CLIENT_SPEC = clientPair.getRight();
    }

    private FarlightConfig() {
    }

    public enum BackendTransport {
        TCP,
        UDS
    }

    public static final class ServerConfig {
        public final ModConfigSpec.EnumValue<BackendTransport> backendTransport;
        public final ModConfigSpec.ConfigValue<String> backendHost;
        public final ModConfigSpec.IntValue backendPort;
        public final ModConfigSpec.ConfigValue<String> backendUdsPath;
        public final ModConfigSpec.IntValue inFlightLimit;
        public final ModConfigSpec.IntValue immediateTimeoutMs;
        public final ModConfigSpec.BooleanValue prefetchEnabled;
        public final ModConfigSpec.DoubleValue prefetchHorizonSeconds;
        public final ModConfigSpec.IntValue blockDeltaFlushMs;
        public final ModConfigSpec.ConfigValue<String> quicPublicEndpoint;
        public final ModConfigSpec.IntValue tokenTtlSeconds;

        ServerConfig(ModConfigSpec.Builder builder) {
            builder.push("backend");
            backendTransport = builder
                    .comment("Transport used for Plane A (MC Server <-> Rust backend): TCP or UDS (Unix Domain Socket).")
                    .defineEnum("backendTransport", BackendTransport.TCP);
            backendHost = builder
                    .comment("Hostname or IP of the Rust worker backend when backendTransport is TCP.")
                    .define("backendHost", "127.0.0.1");
            backendPort = builder
                    .comment("TCP port of the Rust worker backend for Plane A.")
                    .defineInRange("backendPort", 25600, 1, 65535);
            backendUdsPath = builder
                    .comment("Unix Domain Socket path when backendTransport is UDS.")
                    .define("backendUdsPath", "/run/farlight/plane-a.sock");
            inFlightLimit = builder
                    .comment("Maximum number of in-flight chunk requests before dropping new Prefetch batches.")
                    .defineInRange("inFlightLimit", 64, 4, 4096);
            immediateTimeoutMs = builder
                    .comment("Timeout in milliseconds for Immediate chunk generation before falling back to vanilla.")
                    .defineInRange("immediateTimeoutMs", 1500, 100, 30000);
            builder.pop();

            builder.push("prefetch");
            prefetchEnabled = builder
                    .comment("Enable predictive velocity-based chunk prefetching.")
                    .define("prefetchEnabled", true);
            prefetchHorizonSeconds = builder
                    .comment("Lookahead time horizon in seconds (3.0 - 5.0 recommended) for player movement prediction.")
                    .defineInRange("prefetchHorizonSeconds", 4.0, 1.0, 15.0);
            builder.pop();

            builder.push("sync");
            blockDeltaFlushMs = builder
                    .comment("Flush interval in milliseconds for BlockDeltaBatch updates to the Rust LOD cache.")
                    .defineInRange("blockDeltaFlushMs", 500, 50, 10000);
            quicPublicEndpoint = builder
                    .comment("Public host:port endpoint of the Rust QUIC LOD server sent to clients in auth tokens.")
                    .define("quicPublicEndpoint", "127.0.0.1:25601");
            tokenTtlSeconds = builder
                    .comment("Lifetime in seconds of HMAC-SHA256 client Plane B auth tokens (default 900s = 15 min).")
                    .defineInRange("tokenTtlSeconds", 900, 60, 86400);
            builder.pop();
        }
    }

    public static final class ClientConfig {
        public final ModConfigSpec.BooleanValue lodEnabled;
        public final ModConfigSpec.IntValue lodMaxDistanceChunks;
        public final ModConfigSpec.IntValue ssboInitialMb;
        public final ModConfigSpec.BooleanValue quicVerifyTls;

        ClientConfig(ModConfigSpec.Builder builder) {
            builder.push("lod");
            lodEnabled = builder
                    .comment("Enable Farlight server-streamed distant LOD rendering.")
                    .define("lodEnabled", true);
            lodMaxDistanceChunks = builder
                    .comment("Maximum distant LOD render distance in chunks.")
                    .defineInRange("lodMaxDistanceChunks", 256, 16, 1024);
            ssboInitialMb = builder
                    .comment("Initial GPU SSBO slab size in MiB for PackedLodQuad storage.")
                    .defineInRange("ssboInitialMb", 128, 16, 2048);
            quicVerifyTls = builder
                    .comment("Verify TLS certificate of the Plane B QUIC LOD server (disable only for local self-signed dev certs).")
                    .define("quicVerifyTls", true);
            builder.pop();
        }
    }
}
