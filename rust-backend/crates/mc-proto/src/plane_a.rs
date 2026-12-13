//! Plane A protocol messages (Minecraft server <-> Rust backend worker).

use bytes::{BufMut, BytesMut};

use crate::frame::{
    read_bool, read_bytes_u32, read_fixed_32, read_i16, read_i32, read_i64, read_str_u16, read_u16,
    read_u32, read_u32_vec, read_u64, read_u64_vec, read_u8, write_bytes_u32, write_str_u16,
    write_u32_vec, write_u64_vec, FrameError,
};
use crate::ir::{BiomePaletteEntry, BlockPaletteEntry};

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_BATCH_CHUNKS: usize = 64;
/// Default quart biome count for a standard 384-block-high Overworld chunk (4 * 96 * 4 = 1536).
pub const STANDARD_CHUNK_BIOME_QUARTS: usize = 1536;

pub const MSG_HELLO: u8 = 0x01;
pub const MSG_REGISTER_WORLD_CONTEXT: u8 = 0x02;
pub const MSG_WORLD_CONTEXT_ACK: u8 = 0x03;
pub const MSG_GENERATE_CHUNK_BATCH: u8 = 0x10;
pub const MSG_CHUNK_PAYLOAD: u8 = 0x11;
pub const MSG_BLOCK_DELTA_BATCH: u8 = 0x20;
pub const MSG_ROTATE_AUTH_KEY: u8 = 0x30;

/// `0x01` Hello (MC Server -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    pub protocol_version: u32,
    pub mc_version: String,
    /// Bitmask of supported compression flags (`FLAG_LZ4 | FLAG_ZSTD`).
    pub supported_compression: u8,
}

impl Hello {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.protocol_version);
        write_str_u16(dst, &self.mc_version);
        dst.put_u8(self.supported_compression);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        Ok(Self {
            protocol_version: read_u32(src)?,
            mc_version: read_str_u16(src)?,
            supported_compression: read_u8(src)?,
        })
    }
}

/// `0x02` RegisterWorldContext (MC Server -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterWorldContext {
    pub dimension_id: String,
    pub seed: i64,
    pub min_y: i32,
    pub height: u32,
    pub cell_width: u32,
    pub cell_height: u32,
    pub default_block_state: u32,
    pub default_fluid_state: u32,
    pub sea_level: i32,
    pub aquifers_enabled: bool,
    pub use_legacy_random: bool,
    pub density_router_ir: Vec<u8>,
    pub biome_source_ir: Vec<u8>,
    pub surface_rules_ir: Vec<u8>,
    pub block_palette: Vec<BlockPaletteEntry>,
    pub biome_palette: Vec<BiomePaletteEntry>,
}

impl RegisterWorldContext {
    pub fn encode(&self, dst: &mut BytesMut) {
        write_str_u16(dst, &self.dimension_id);
        dst.put_i64_le(self.seed);
        dst.put_i32_le(self.min_y);
        dst.put_u32_le(self.height);
        dst.put_u32_le(self.cell_width);
        dst.put_u32_le(self.cell_height);
        dst.put_u32_le(self.default_block_state);
        dst.put_u32_le(self.default_fluid_state);
        dst.put_i32_le(self.sea_level);
        dst.put_u8(u8::from(self.aquifers_enabled));
        dst.put_u8(u8::from(self.use_legacy_random));
        write_bytes_u32(dst, &self.density_router_ir);
        write_bytes_u32(dst, &self.biome_source_ir);
        write_bytes_u32(dst, &self.surface_rules_ir);
        dst.put_u32_le(self.block_palette.len() as u32);
        for entry in &self.block_palette {
            entry.encode(dst);
        }
        dst.put_u32_le(self.biome_palette.len() as u32);
        for entry in &self.biome_palette {
            entry.encode(dst);
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let dimension_id = read_str_u16(src)?;
        let seed = read_i64(src)?;
        let min_y = read_i32(src)?;
        let height = read_u32(src)?;
        let cell_width = read_u32(src)?;
        let cell_height = read_u32(src)?;
        let default_block_state = read_u32(src)?;
        let default_fluid_state = read_u32(src)?;
        let sea_level = read_i32(src)?;
        let aquifers_enabled = read_bool(src)?;
        let use_legacy_random = read_bool(src)?;
        let density_router_ir = read_bytes_u32(src)?;
        let biome_source_ir = read_bytes_u32(src)?;
        let surface_rules_ir = read_bytes_u32(src)?;

        let block_count = read_u32(src)? as usize;
        let mut block_palette = Vec::with_capacity(block_count.min(65536));
        for _ in 0..block_count {
            block_palette.push(BlockPaletteEntry::decode(src)?);
        }

        let biome_count = read_u32(src)? as usize;
        let mut biome_palette = Vec::with_capacity(biome_count.min(4096));
        for _ in 0..biome_count {
            biome_palette.push(BiomePaletteEntry::decode(src)?);
        }

        Ok(Self {
            dimension_id,
            seed,
            min_y,
            height,
            cell_width,
            cell_height,
            default_block_state,
            default_fluid_state,
            sea_level,
            aquifers_enabled,
            use_legacy_random,
            density_router_ir,
            biome_source_ir,
            surface_rules_ir,
            block_palette,
            biome_palette,
        })
    }
}

/// Operating offload mode negotiated for a registered dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WorldContextMode {
    Unsupported = 0,
    NoiseOnly = 1,
    FullOffload = 2,
}

impl TryFrom<u8> for WorldContextMode {
    type Error = FrameError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Unsupported),
            1 => Ok(Self::NoiseOnly),
            2 => Ok(Self::FullOffload),
            _ => Err(FrameError::InvalidDiscriminant {
                kind: "WorldContextMode",
                value,
            }),
        }
    }
}

/// `0x03` WorldContextAck (Rust -> MC Server).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldContextAck {
    pub world_ctx_id: u32,
    pub mode: WorldContextMode,
    pub palette_hash: [u8; 32],
    pub message: String,
}

impl WorldContextAck {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.world_ctx_id);
        dst.put_u8(self.mode as u8);
        dst.put_slice(&self.palette_hash);
        write_str_u16(dst, &self.message);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let world_ctx_id = read_u32(src)?;
        let mode = WorldContextMode::try_from(read_u8(src)?)?;
        let palette_hash = read_fixed_32(src)?;
        let message = read_str_u16(src)?;
        Ok(Self {
            world_ctx_id,
            mode,
            palette_hash,
            message,
        })
    }
}

/// Scheduling priority for chunk generation requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ChunkPriority {
    Immediate = 0,
    Prefetch = 1,
}

impl TryFrom<u8> for ChunkPriority {
    type Error = FrameError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Immediate),
            1 => Ok(Self::Prefetch),
            _ => Err(FrameError::InvalidDiscriminant {
                kind: "ChunkPriority",
                value,
            }),
        }
    }
}

/// Single chunk generation request inside [`GenerateChunkBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRequest {
    pub chunk_x: i32,
    pub chunk_z: i32,
    /// Optional precomputed 4x4x4 quart biomes (typically 1536 entries for 384-block worlds)
    /// attached by the JVM when running in `NoiseOnly` mode.
    pub precomputed_biomes: Option<Vec<u32>>,
}

impl ChunkRequest {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_i32_le(self.chunk_x);
        dst.put_i32_le(self.chunk_z);
        match &self.precomputed_biomes {
            Some(biomes) => {
                dst.put_u8(1);
                write_u32_vec(dst, biomes);
            }
            None => {
                dst.put_u8(0);
            }
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let chunk_x = read_i32(src)?;
        let chunk_z = read_i32(src)?;
        let has_biomes = read_bool(src)?;
        let precomputed_biomes = if has_biomes {
            Some(read_u32_vec(src)?)
        } else {
            None
        };
        Ok(Self {
            chunk_x,
            chunk_z,
            precomputed_biomes,
        })
    }
}

/// `0x10` GenerateChunkBatch (MC Server -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateChunkBatch {
    pub world_ctx_id: u32,
    pub priority: ChunkPriority,
    pub chunks: Vec<ChunkRequest>,
}

impl GenerateChunkBatch {
    pub fn encode(&self, dst: &mut BytesMut) -> Result<(), FrameError> {
        if self.chunks.len() > MAX_BATCH_CHUNKS {
            return Err(FrameError::ProtocolViolation(format!(
                "GenerateChunkBatch has {} chunks, exceeding limit {}",
                self.chunks.len(),
                MAX_BATCH_CHUNKS
            )));
        }
        dst.put_u32_le(self.world_ctx_id);
        dst.put_u8(self.priority as u8);
        dst.put_u16_le(self.chunks.len() as u16);
        for req in &self.chunks {
            req.encode(dst);
        }
        Ok(())
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let world_ctx_id = read_u32(src)?;
        let priority = ChunkPriority::try_from(read_u8(src)?)?;
        let count = read_u16(src)? as usize;
        if count > MAX_BATCH_CHUNKS {
            return Err(FrameError::ProtocolViolation(format!(
                "GenerateChunkBatch count {count} exceeds limit {MAX_BATCH_CHUNKS}"
            )));
        }
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            chunks.push(ChunkRequest::decode(src)?);
        }
        Ok(Self {
            world_ctx_id,
            priority,
            chunks,
        })
    }
}

/// Single 16x16x16 chunk section ready for zero-copy `PalettedContainer` injection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionPayload {
    pub section_y: i16,
    /// `1` if the section consists entirely of air and `block_storage` is omitted; `0` otherwise.
    pub is_empty: u8,
    pub non_empty_block_count: u16,
    pub block_palette: Vec<u32>,
    /// `0` = SingleValue, `4..=8` = Indirect, `15` = Direct.
    pub bits_per_entry: u8,
    pub block_storage: Vec<u64>,
    pub biome_palette: Vec<u32>,
    pub biome_bits_per_entry: u8,
    pub biome_storage: Vec<u64>,
}

impl SectionPayload {
    pub fn encode(&self, biome_included: bool, dst: &mut BytesMut) {
        dst.put_i16_le(self.section_y);
        dst.put_u8(self.is_empty);
        dst.put_u16_le(self.non_empty_block_count);
        if self.is_empty == 0 {
            write_u32_vec(dst, &self.block_palette);
            dst.put_u8(self.bits_per_entry);
            write_u64_vec(dst, &self.block_storage);
        }
        if biome_included {
            write_u32_vec(dst, &self.biome_palette);
            dst.put_u8(self.biome_bits_per_entry);
            write_u64_vec(dst, &self.biome_storage);
        }
    }

    pub fn decode(biome_included: bool, src: &mut &[u8]) -> Result<Self, FrameError> {
        let section_y = read_i16(src)?;
        let is_empty = read_u8(src)?;
        let non_empty_block_count = read_u16(src)?;
        let (block_palette, bits_per_entry, block_storage) = if is_empty == 0 {
            (read_u32_vec(src)?, read_u8(src)?, read_u64_vec(src)?)
        } else {
            (Vec::new(), 0, Vec::new())
        };
        let (biome_palette, biome_bits_per_entry, biome_storage) = if biome_included {
            (read_u32_vec(src)?, read_u8(src)?, read_u64_vec(src)?)
        } else {
            (Vec::new(), 0, Vec::new())
        };
        Ok(Self {
            section_y,
            is_empty,
            non_empty_block_count,
            block_palette,
            bits_per_entry,
            block_storage,
            biome_palette,
            biome_bits_per_entry,
            biome_storage,
        })
    }
}

/// `0x11` ChunkPayload (Rust -> MC Server).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkPayload {
    pub world_ctx_id: u32,
    pub chunk_x: i32,
    pub chunk_z: i32,
    pub biome_included: bool,
    pub sections: Vec<SectionPayload>,
    pub heightmap_world_surface_wg: Vec<u64>,
    pub heightmap_ocean_floor_wg: Vec<u64>,
}

impl ChunkPayload {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.world_ctx_id);
        dst.put_i32_le(self.chunk_x);
        dst.put_i32_le(self.chunk_z);
        dst.put_u8(u8::from(self.biome_included));
        dst.put_u16_le(self.sections.len() as u16);
        for sec in &self.sections {
            sec.encode(self.biome_included, dst);
        }
        write_u64_vec(dst, &self.heightmap_world_surface_wg);
        write_u64_vec(dst, &self.heightmap_ocean_floor_wg);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let world_ctx_id = read_u32(src)?;
        let chunk_x = read_i32(src)?;
        let chunk_z = read_i32(src)?;
        let biome_included = read_bool(src)?;
        let section_count = read_u16(src)? as usize;
        let mut sections = Vec::with_capacity(section_count);
        for _ in 0..section_count {
            sections.push(SectionPayload::decode(biome_included, src)?);
        }
        let heightmap_world_surface_wg = read_u64_vec(src)?;
        let heightmap_ocean_floor_wg = read_u64_vec(src)?;
        Ok(Self {
            world_ctx_id,
            chunk_x,
            chunk_z,
            biome_included,
            sections,
            heightmap_world_surface_wg,
            heightmap_ocean_floor_wg,
        })
    }
}

/// Single block mutation reported from the live Minecraft server for LOD invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDelta {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub block_state_id: u32,
}

/// `0x20` BlockDeltaBatch (MC Server -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockDeltaBatch {
    pub world_ctx_id: u32,
    pub deltas: Vec<BlockDelta>,
}

impl BlockDeltaBatch {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.world_ctx_id);
        dst.put_u32_le(self.deltas.len() as u32);
        for d in &self.deltas {
            dst.put_i32_le(d.x);
            dst.put_i32_le(d.y);
            dst.put_i32_le(d.z);
            dst.put_u32_le(d.block_state_id);
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let world_ctx_id = read_u32(src)?;
        let count = read_u32(src)? as usize;
        let mut deltas = Vec::with_capacity(count.min(65536));
        for _ in 0..count {
            deltas.push(BlockDelta {
                x: read_i32(src)?,
                y: read_i32(src)?,
                z: read_i32(src)?,
                block_state_id: read_u32(src)?,
            });
        }
        Ok(Self {
            world_ctx_id,
            deltas,
        })
    }
}

/// `0x30` RotateAuthKey (MC Server -> Rust).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RotateAuthKey {
    pub key_id: u32,
    pub secret: [u8; 32],
    pub valid_until_unix_sec: u64,
}

impl RotateAuthKey {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.key_id);
        dst.put_slice(&self.secret);
        dst.put_u64_le(self.valid_until_unix_sec);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        Ok(Self {
            key_id: read_u32(src)?,
            secret: read_fixed_32(src)?,
            valid_until_unix_sec: read_u64(src)?,
        })
    }
}

/// Typed envelope for all Plane A messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaneAMessage {
    Hello(Hello),
    RegisterWorldContext(RegisterWorldContext),
    WorldContextAck(WorldContextAck),
    GenerateChunkBatch(GenerateChunkBatch),
    ChunkPayload(ChunkPayload),
    BlockDeltaBatch(BlockDeltaBatch),
    RotateAuthKey(RotateAuthKey),
}

impl PlaneAMessage {
    pub fn msg_id(&self) -> u8 {
        match self {
            Self::Hello(_) => MSG_HELLO,
            Self::RegisterWorldContext(_) => MSG_REGISTER_WORLD_CONTEXT,
            Self::WorldContextAck(_) => MSG_WORLD_CONTEXT_ACK,
            Self::GenerateChunkBatch(_) => MSG_GENERATE_CHUNK_BATCH,
            Self::ChunkPayload(_) => MSG_CHUNK_PAYLOAD,
            Self::BlockDeltaBatch(_) => MSG_BLOCK_DELTA_BATCH,
            Self::RotateAuthKey(_) => MSG_ROTATE_AUTH_KEY,
        }
    }

    pub fn encode(&self, dst: &mut BytesMut) -> Result<(), FrameError> {
        match self {
            Self::Hello(m) => m.encode(dst),
            Self::RegisterWorldContext(m) => m.encode(dst),
            Self::WorldContextAck(m) => m.encode(dst),
            Self::GenerateChunkBatch(m) => m.encode(dst)?,
            Self::ChunkPayload(m) => m.encode(dst),
            Self::BlockDeltaBatch(m) => m.encode(dst),
            Self::RotateAuthKey(m) => m.encode(dst),
        }
        Ok(())
    }

    pub fn decode(msg_id: u8, src: &mut &[u8]) -> Result<Self, FrameError> {
        match msg_id {
            MSG_HELLO => Ok(Self::Hello(Hello::decode(src)?)),
            MSG_REGISTER_WORLD_CONTEXT => Ok(Self::RegisterWorldContext(
                RegisterWorldContext::decode(src)?,
            )),
            MSG_WORLD_CONTEXT_ACK => Ok(Self::WorldContextAck(WorldContextAck::decode(src)?)),
            MSG_GENERATE_CHUNK_BATCH => {
                Ok(Self::GenerateChunkBatch(GenerateChunkBatch::decode(src)?))
            }
            MSG_CHUNK_PAYLOAD => Ok(Self::ChunkPayload(ChunkPayload::decode(src)?)),
            MSG_BLOCK_DELTA_BATCH => Ok(Self::BlockDeltaBatch(BlockDeltaBatch::decode(src)?)),
            MSG_ROTATE_AUTH_KEY => Ok(Self::RotateAuthKey(RotateAuthKey::decode(src)?)),
            other => Err(FrameError::UnknownMessageId(other)),
        }
    }
}
