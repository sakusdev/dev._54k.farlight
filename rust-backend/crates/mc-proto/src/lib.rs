//! Farlight binary protocol framing, Plane A (server <-> worker), Plane B (client <-> worker),
//! shared wire IR helpers, and HMAC-SHA256 client authentication tokens.

pub mod frame;
pub mod ir;
pub mod plane_a;
pub mod plane_b;
pub mod token;

pub use frame::{
    decode_frame, encode_frame, try_decode_frame, Compression, ErrorPayload, Frame, FrameError,
    FrameHeader, FLAG_ERROR, FLAG_LZ4, FLAG_ZSTD, HEADER_LEN, MAX_PAYLOAD_LEN,
};
pub use ir::{compute_palette_hash, BiomePaletteEntry, BlockPaletteEntry};
pub use plane_a::{
    BlockDelta, BlockDeltaBatch, ChunkPayload, ChunkPriority, ChunkRequest, GenerateChunkBatch,
    Hello, PlaneAMessage, RegisterWorldContext, RotateAuthKey, SectionPayload, WorldContextAck,
    WorldContextMode, MAX_BATCH_CHUNKS, MSG_BLOCK_DELTA_BATCH, MSG_CHUNK_PAYLOAD,
    MSG_GENERATE_CHUNK_BATCH, MSG_HELLO, MSG_REGISTER_WORLD_CONTEXT, MSG_ROTATE_AUTH_KEY,
    MSG_WORLD_CONTEXT_ACK, PROTOCOL_VERSION,
};
pub use plane_b::{
    ClientAuth, ClientAuthAck, ClientAuthStatus, LodFace, LodTileKey, LodTileRequest,
    LodTileResponse, LodTileStatus, PackedLodQuad, PlaneBMessage, MSG_CLIENT_AUTH,
    MSG_CLIENT_AUTH_ACK, MSG_LOD_TILE_REQUEST, MSG_LOD_TILE_RESPONSE,
};
pub use token::{mint_token, verify_token, AuthTokenClaims, TokenError};
