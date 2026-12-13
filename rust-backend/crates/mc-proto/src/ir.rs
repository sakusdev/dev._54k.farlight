//! Shared wire-level palette entries and deterministic SHA-256 palette hashing.

use bytes::{BufMut, BytesMut};
use sha2::{Digest, Sha256};

use crate::frame::{read_str_u16, read_u32, read_u8, write_str_u16, FrameError};

/// Flag bit: block is air / empty for `non_empty_block_count` and `WORLD_SURFACE_WG`.
pub const BLOCK_FLAG_AIR: u8 = 1 << 0;
/// Flag bit: block is fluid (water/lava), ignored by `OCEAN_FLOOR_WG`.
pub const BLOCK_FLAG_FLUID: u8 = 1 << 1;
/// Flag bit: block is solid / motion-blocking.
pub const BLOCK_FLAG_SOLID: u8 = 1 << 2;
/// Flag bit: block is transparent / non-occluding for LOD meshing.
pub const BLOCK_FLAG_TRANSPARENT: u8 = 1 << 3;

/// Entry in the synchronized global BlockState palette dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockPaletteEntry {
    /// Global BlockState ID assigned by the server for this world context.
    pub state_id: u32,
    /// Canonical Minecraft block state string (e.g. `minecraft:stone` or `minecraft:water[level=0]`).
    pub name: String,
    /// Bitmask of `BLOCK_FLAG_*`.
    pub flags: u8,
}

impl BlockPaletteEntry {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.state_id);
        write_str_u16(dst, &self.name);
        dst.put_u8(self.flags);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let state_id = read_u32(src)?;
        let name = read_str_u16(src)?;
        let flags = read_u8(src)?;
        Ok(Self {
            state_id,
            name,
            flags,
        })
    }

    #[inline]
    pub fn is_air(&self) -> bool {
        (self.flags & BLOCK_FLAG_AIR) != 0
    }

    #[inline]
    pub fn is_fluid(&self) -> bool {
        (self.flags & BLOCK_FLAG_FLUID) != 0
    }
}

/// Entry in the synchronized global Biome palette dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BiomePaletteEntry {
    pub biome_id: u32,
    pub name: String,
}

impl BiomePaletteEntry {
    pub fn encode(&self, dst: &mut BytesMut) {
        dst.put_u32_le(self.biome_id);
        write_str_u16(dst, &self.name);
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, FrameError> {
        let biome_id = read_u32(src)?;
        let name = read_str_u16(src)?;
        Ok(Self { biome_id, name })
    }
}

/// Computes a deterministic SHA-256 hash over the synchronized block palette dictionary.
///
/// Clients receive this hash from the Minecraft server at login and send it in `ClientAuth`
/// so Plane B can verify material palette compatibility.
pub fn compute_palette_hash(entries: &[BlockPaletteEntry]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((entries.len() as u32).to_le_bytes());
    for entry in entries {
        hasher.update(entry.state_id.to_le_bytes());
        hasher.update((entry.name.len() as u16).to_le_bytes());
        hasher.update(entry.name.as_bytes());
        hasher.update([entry.flags]);
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}
