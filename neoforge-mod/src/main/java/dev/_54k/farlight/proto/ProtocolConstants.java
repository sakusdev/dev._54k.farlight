package dev._54k.farlight.proto;

/**
 * Shared wire protocol constants matching PROTOCOL.md (v1).
 */
public final class ProtocolConstants {
    public static final int PROTOCOL_VERSION = 1;
    public static final String MINECRAFT_VERSION = "1.21.1";

    // Common frame header size: payload_len(4) + msg_id(1) + flags(1) + req_id(4)
    public static final int FRAME_HEADER_BYTES = 10;
    public static final int MAX_FRAME_PAYLOAD_BYTES = 32 * 1024 * 1024; // 32 MiB safety cap

    // Frame flags
    public static final byte FLAG_NONE = 0x00;
    public static final byte FLAG_LZ4 = 0x01;
    public static final byte FLAG_ZSTD = 0x02;
    public static final byte FLAG_ERROR = 0x04;

    // Compression capability bitmask (Hello)
    public static final byte COMP_CAP_LZ4 = 0x01;
    public static final byte COMP_CAP_ZSTD = 0x02;
    public static final byte COMP_CAP_ALL = COMP_CAP_LZ4 | COMP_CAP_ZSTD;

    // Plane A message IDs (MC Server <-> Rust Backend)
    public static final byte MSG_HELLO = 0x01;
    public static final byte MSG_REGISTER_WORLD_CONTEXT = 0x02;
    public static final byte MSG_WORLD_CONTEXT_ACK = 0x03;
    public static final byte MSG_GENERATE_CHUNK_BATCH = 0x10;
    public static final byte MSG_CHUNK_PAYLOAD = 0x11;
    public static final byte MSG_BLOCK_DELTA_BATCH = 0x20;
    public static final byte MSG_ROTATE_AUTH_KEY = 0x30;

    // Plane B message IDs (MC Client <-> Rust Backend over QUIC)
    public static final byte MSG_CLIENT_AUTH = 0x40;
    public static final byte MSG_CLIENT_AUTH_ACK = 0x41;
    public static final byte MSG_LOD_TILE_REQUEST = 0x50;
    public static final byte MSG_LOD_TILE_RESPONSE = 0x51;

    // GenerateChunkBatch priority values
    public static final byte PRIORITY_IMMEDIATE = 0;
    public static final byte PRIORITY_PREFETCH = 1;
    public static final int MAX_CHUNK_BATCH_SIZE = 64;

    // NoiseOnly biome array cell count: 4 x 96 x 4 = 1536 quart cells (for 384-block height)
    public static final int NOISE_ONLY_BIOME_CELLS = 1536;

    // LodTileResponse status codes
    public static final byte LOD_STATUS_OK = 0;
    public static final byte LOD_STATUS_NOT_MODIFIED = 1;
    public static final byte LOD_STATUS_NOT_FOUND = 2;

    // LOD level bounds
    public static final int LOD_MIN_LEVEL = 0;
    public static final int LOD_MAX_LEVEL = 4;

    // Compression threshold for outbound frames
    public static final int COMPRESSION_THRESHOLD_BYTES = 512;

    private ProtocolConstants() {
    }
}
