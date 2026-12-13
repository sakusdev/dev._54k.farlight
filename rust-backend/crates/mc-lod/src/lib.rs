//! Farlight LOD downsampling, greedy meshing, and incremental tile management.
//!
//! Each LOD tile is normalized to a horizontal `32x32` voxel grid across LOD levels `0..=4`:
//! - LOD 0: 1 block/voxel  (2x2 chunks per tile)
//! - LOD 1: 2 blocks/voxel (4x4 chunks per tile)
//! - LOD 2: 4 blocks/voxel (8x8 chunks per tile)
//! - LOD 3: 8 blocks/voxel (16x16 chunks per tile)
//! - LOD 4: 16 blocks/voxel (32x32 chunks per tile)

pub mod downsample;
pub mod greedy;
pub mod tile;

pub use downsample::{
    downsample_chunks, BlockMaterialInfo, ChunkBlockView, DenseChunkBlocks, LodLevel,
    PaletteLookup, VoxelCell, VoxelGrid,
};
pub use greedy::{greedy_mesh_grid, pack_quad, unpack_quad, FaceDir, UnpackedLodQuad};
pub use tile::{BlockDelta, LodTile, LodTileKey, TileBuildError};

/// Horizontal resolution (X and Z) of every normalized LOD tile in voxels.
pub const TILE_SIZE_XZ: usize = 32;

/// Maximum quantized vertical height supported by the 9-bit `y` field of `PackedLodQuad` (`0..=511`).
pub const MAX_TILE_HEIGHT: usize = 512;

/// `PackedLodQuad` flag bitmask for 2-bit ambient occlusion (`bits 0..2`).
pub const FLAG_AO_MASK: u8 = 0x03;

/// `PackedLodQuad` flag bit indicating a water surface (`bit 2`).
pub const FLAG_WATER: u8 = 1 << 2;

/// `PackedLodQuad` flag bit indicating biome color tinting (`bit 3`).
pub const FLAG_BIOME_TINT: u8 = 1 << 3;

/// `PackedLodQuad` flag bit indicating a translucent material (`bit 4`).
pub const FLAG_TRANSLUCENT: u8 = 1 << 4;
