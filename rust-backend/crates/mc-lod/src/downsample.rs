use std::collections::HashMap;

use crate::{
    FLAG_BIOME_TINT, FLAG_TRANSLUCENT, FLAG_WATER, MAX_TILE_HEIGHT, TILE_SIZE_XZ,
};

/// Validated LOD level (`0..=4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LodLevel(u8);

impl LodLevel {
    pub const MIN: u8 = 0;
    pub const MAX: u8 = 4;

    /// Creates a new `LodLevel` if `level <= 4`.
    pub fn new(level: u8) -> Option<Self> {
        if level <= Self::MAX {
            Some(Self(level))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Edge length of one LOD voxel in Minecraft blocks (`1, 2, 4, 8, 16`).
    #[inline]
    pub const fn voxel_size(self) -> usize {
        1usize << self.0
    }

    /// Horizontal span of one 32x32-voxel tile in Minecraft blocks (`32, 64, 128, 256, 512`).
    #[inline]
    pub const fn tile_blocks(self) -> i32 {
        (TILE_SIZE_XZ * self.voxel_size()) as i32
    }

    /// Number of chunks along one side of a tile (`2, 4, 8, 16, 32`).
    #[inline]
    pub const fn chunks_per_side(self) -> usize {
        2usize << self.0
    }
}

/// Classification metadata for a single global `BlockState` ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMaterialInfo {
    pub is_air: bool,
    pub is_opaque: bool,
    pub is_water: bool,
    pub is_foliage: bool,
    pub is_translucent: bool,
}

impl Default for BlockMaterialInfo {
    fn default() -> Self {
        Self {
            is_air: false,
            is_opaque: true,
            is_water: false,
            is_foliage: false,
            is_translucent: false,
        }
    }
}

impl BlockMaterialInfo {
    pub const AIR: Self = Self {
        is_air: true,
        is_opaque: false,
        is_water: false,
        is_foliage: false,
        is_translucent: false,
    };

    /// Heuristically classifies a Minecraft block state string (e.g. `"minecraft:water[level=0]"`).
    pub fn from_block_name(name: &str) -> Self {
        let base = name.split('[').next().unwrap_or(name);
        let short = base.rsplit(':').next().unwrap_or(base);

        if matches!(short, "air" | "cave_air" | "void_air") {
            return Self::AIR;
        }
        if short == "water" || short == "bubble_column" {
            return Self {
                is_air: false,
                is_opaque: false,
                is_water: true,
                is_foliage: true,
                is_translucent: true,
            };
        }
        let is_foliage = short.contains("leaves")
            || matches!(
                short,
                "grass_block"
                    | "short_grass"
                    | "tall_grass"
                    | "fern"
                    | "large_fern"
                    | "vine"
                    | "lily_pad"
                    | "sugar_cane"
            );
        let is_translucent = short.contains("glass")
            || short.contains("ice")
            || short == "slime_block"
            || short == "honey_block";

        Self {
            is_air: false,
            is_opaque: !is_translucent,
            is_water: false,
            is_foliage,
            is_translucent,
        }
    }

    /// Converts static material properties into `PackedLodQuad` base flag bits (excluding AO).
    #[inline]
    pub const fn to_base_flags(self) -> u8 {
        let mut f = 0u8;
        if self.is_water {
            f |= FLAG_WATER;
        }
        if self.is_foliage {
            f |= FLAG_BIOME_TINT;
        }
        if self.is_translucent {
            f |= FLAG_TRANSLUCENT;
        }
        f
    }
}

/// Fast lookup table from synced global `BlockState` IDs to `BlockMaterialInfo`.
#[derive(Debug, Clone, Default)]
pub struct PaletteLookup {
    entries: Vec<BlockMaterialInfo>,
}

impl PaletteLookup {
    pub fn from_block_names<S: AsRef<str>>(names: &[S]) -> Self {
        let entries = names
            .iter()
            .map(|s| BlockMaterialInfo::from_block_name(s.as_ref()))
            .collect();
        Self { entries }
    }

    pub fn from_infos(entries: Vec<BlockMaterialInfo>) -> Self {
        Self { entries }
    }

    #[inline]
    pub fn get(&self, state_id: u32) -> BlockMaterialInfo {
        if state_id == 0 && self.entries.is_empty() {
            return BlockMaterialInfo::AIR;
        }
        self.entries
            .get(state_id as usize)
            .copied()
            .unwrap_or_else(|| {
                if state_id == 0 {
                    BlockMaterialInfo::AIR
                } else {
                    BlockMaterialInfo::default()
                }
            })
    }
}

/// A single downsampled voxel inside a `32 x H x 32` LOD tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VoxelCell {
    /// Synced 16-bit BlockState/Material ID (`0` = empty/air).
    pub state: u16,
    /// Sky light level (`0..=15`).
    pub sky_light: u8,
    /// Block light level (`0..=15`).
    pub block_light: u8,
    /// Material flags (`FLAG_WATER`, `FLAG_BIOME_TINT`, `FLAG_TRANSLUCENT`).
    pub flags: u8,
}

impl VoxelCell {
    pub const AIR: Self = Self {
        state: 0,
        sky_light: 15,
        block_light: 0,
        flags: 0,
    };

    #[inline]
    pub const fn is_air(self) -> bool {
        self.state == 0
    }

    #[inline]
    pub const fn is_water(self) -> bool {
        (self.flags & FLAG_WATER) != 0
    }

    #[inline]
    pub const fn is_translucent(self) -> bool {
        (self.flags & FLAG_TRANSLUCENT) != 0
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        !self.is_air() && !self.is_translucent() && !self.is_water()
    }

    /// Returns `true` if `self` (as a neighbor) hides the face of `subject`.
    #[inline]
    pub const fn occludes(self, subject: Self) -> bool {
        if self.is_air() {
            return false;
        }
        if self.is_opaque() {
            return true;
        }
        // Translucent/water neighbors only cull matching translucent/water faces (e.g. water-to-water).
        (self.is_water() && subject.is_water()) || (self.state == subject.state && subject.is_translucent())
    }
}

/// Read-only view over a single `16 x height x 16` chunk block grid for LOD downsampling.
pub trait ChunkBlockView {
    fn chunk_x(&self) -> i32;
    fn chunk_z(&self) -> i32;
    fn min_y(&self) -> i32;
    fn height(&self) -> i32;
    fn get_block(&self, local_x: usize, world_y: i32, local_z: usize) -> u32;

    fn get_sky_light(&self, _local_x: usize, _world_y: i32, _local_z: usize) -> u8 {
        15
    }

    fn get_block_light(&self, _local_x: usize, _world_y: i32, _local_z: usize) -> u8 {
        0
    }
}

/// Simple dense chunk storage implementing `ChunkBlockView`.
#[derive(Debug, Clone)]
pub struct DenseChunkBlocks {
    pub chunk_x: i32,
    pub chunk_z: i32,
    pub min_y: i32,
    pub height: i32,
    /// Indexed as `((world_y - min_y) * 16 + local_z) * 16 + local_x`.
    pub blocks: Vec<u32>,
    pub sky_light: Option<Vec<u8>>,
    pub block_light: Option<Vec<u8>>,
}

impl DenseChunkBlocks {
    pub fn new_empty(chunk_x: i32, chunk_z: i32, min_y: i32, height: i32) -> Self {
        let len = (height.max(0) as usize) * 16 * 16;
        Self {
            chunk_x,
            chunk_z,
            min_y,
            height,
            blocks: vec![0; len],
            sky_light: None,
            block_light: None,
        }
    }

    #[inline]
    fn idx(&self, local_x: usize, world_y: i32, local_z: usize) -> Option<usize> {
        let ry = world_y - self.min_y;
        if ry < 0 || ry >= self.height || local_x >= 16 || local_z >= 16 {
            return None;
        }
        Some(((ry as usize) * 16 + local_z) * 16 + local_x)
    }

    pub fn set_block(&mut self, local_x: usize, world_y: i32, local_z: usize, state: u32) {
        if let Some(i) = self.idx(local_x, world_y, local_z) {
            self.blocks[i] = state;
        }
    }
}

impl ChunkBlockView for DenseChunkBlocks {
    fn chunk_x(&self) -> i32 {
        self.chunk_x
    }

    fn chunk_z(&self) -> i32 {
        self.chunk_z
    }

    fn min_y(&self) -> i32 {
        self.min_y
    }

    fn height(&self) -> i32 {
        self.height
    }

    fn get_block(&self, local_x: usize, world_y: i32, local_z: usize) -> u32 {
        self.idx(local_x, world_y, local_z)
            .map(|i| self.blocks[i])
            .unwrap_or(0)
    }

    fn get_sky_light(&self, local_x: usize, world_y: i32, local_z: usize) -> u8 {
        match (&self.sky_light, self.idx(local_x, world_y, local_z)) {
            (Some(arr), Some(i)) => arr[i].min(15),
            _ => 15,
        }
    }

    fn get_block_light(&self, local_x: usize, world_y: i32, local_z: usize) -> u8 {
        match (&self.block_light, self.idx(local_x, world_y, local_z)) {
            (Some(arr), Some(i)) => arr[i].min(15),
            _ => 0,
        }
    }
}

/// Normalized `32 x height_voxels x 32` voxel volume for a single LOD tile.
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    pub lod_level: LodLevel,
    pub min_y: i32,
    pub height_voxels: usize,
    /// Indexed as `(y * TILE_SIZE_XZ + z) * TILE_SIZE_XZ + x`.
    cells: Vec<VoxelCell>,
}

impl VoxelGrid {
    pub fn new(lod_level: LodLevel, min_y: i32, world_height: i32) -> Self {
        let vs = lod_level.voxel_size();
        let raw_h = ((world_height.max(1) as usize) + vs - 1) / vs;
        let height_voxels = raw_h.clamp(1, MAX_TILE_HEIGHT);
        Self {
            lod_level,
            min_y,
            height_voxels,
            cells: vec![VoxelCell::AIR; TILE_SIZE_XZ * TILE_SIZE_XZ * height_voxels],
        }
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (y * TILE_SIZE_XZ + z) * TILE_SIZE_XZ + x
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> VoxelCell {
        if x < TILE_SIZE_XZ && z < TILE_SIZE_XZ && y < self.height_voxels {
            self.cells[self.index(x, y, z)]
        } else {
            VoxelCell::AIR
        }
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, cell: VoxelCell) {
        if x < TILE_SIZE_XZ && z < TILE_SIZE_XZ && y < self.height_voxels {
            let idx = self.index(x, y, z);
            self.cells[idx] = cell;
        }
    }

    #[inline]
    pub fn cells(&self) -> &[VoxelCell] {
        &self.cells
    }
}

/// Downsamples a collection of chunks covering `(tile_x, tile_z)` at `lod_level` into a `32xHx32` `VoxelGrid`.
///
/// Representative block selection policy:
/// - Opaque blocks take priority over translucent/water blocks.
/// - Within the winning class, the majority block state wins (ties broken in favor of higher Y so
///   surface layers like grass/snow are preserved over subsurface dirt/stone).
/// - Water, foliage/biome-tint, and translucent flags are preserved from the winning block's palette entry.
/// - Sky light and block light take the maximum observed value within the voxel cell.
pub fn downsample_chunks<C: ChunkBlockView>(
    lod_level: LodLevel,
    tile_x: i32,
    tile_z: i32,
    min_y: i32,
    world_height: i32,
    chunks: &[&C],
    palette: &PaletteLookup,
) -> VoxelGrid {
    let mut grid = VoxelGrid::new(lod_level, min_y, world_height);
    if chunks.is_empty() {
        return grid;
    }

    let chunk_map: HashMap<(i32, i32), &C> = chunks
        .iter()
        .copied()
        .map(|c| ((c.chunk_x(), c.chunk_z()), c))
        .collect();

    let vs = lod_level.voxel_size() as i32;
    let origin_x = tile_x * lod_level.tile_blocks();
    let origin_z = tile_z * lod_level.tile_blocks();

    // Fast path for LOD 0 (1:1 block-to-voxel mapping).
    if vs == 1 {
        for vy in 0..grid.height_voxels {
            let wy = min_y + vy as i32;
            for vz in 0..TILE_SIZE_XZ {
                let wz = origin_z + vz as i32;
                let cz = wz.div_euclid(16);
                let lz = wz.rem_euclid(16) as usize;
                for vx in 0..TILE_SIZE_XZ {
                    let wx = origin_x + vx as i32;
                    let cx = wx.div_euclid(16);
                    let lx = wx.rem_euclid(16) as usize;
                    if let Some(chunk) = chunk_map.get(&(cx, cz)) {
                        let raw_state = chunk.get_block(lx, wy, lz);
                        let info = palette.get(raw_state);
                        if !info.is_air {
                            grid.set(
                                vx,
                                vy,
                                vz,
                                VoxelCell {
                                    state: raw_state.min(u16::MAX as u32) as u16,
                                    sky_light: chunk.get_sky_light(lx, wy, lz).min(15),
                                    block_light: chunk.get_block_light(lx, wy, lz).min(15),
                                    flags: info.to_base_flags(),
                                },
                            );
                        }
                    }
                }
            }
        }
        return grid;
    }

    // General downsampling path for LOD 1..=4.
    let mut opaque_counts: Vec<(u16, u32, i32, u8)> = Vec::with_capacity(16);
    let mut trans_counts: Vec<(u16, u32, i32, u8)> = Vec::with_capacity(8);

    for vy in 0..grid.height_voxels {
        let base_y = min_y + (vy as i32) * vs;
        let max_y = (base_y + vs).min(min_y + world_height);

        for vz in 0..TILE_SIZE_XZ {
            let base_z = origin_z + (vz as i32) * vs;
            for vx in 0..TILE_SIZE_XZ {
                let base_x = origin_x + (vx as i32) * vs;

                opaque_counts.clear();
                trans_counts.clear();
                let mut max_sky = 0u8;
                let mut max_blk = 0u8;

                for wy in base_y..max_y {
                    for dz in 0..vs {
                        let wz = base_z + dz;
                        let cz = wz.div_euclid(16);
                        let lz = wz.rem_euclid(16) as usize;
                        for dx in 0..vs {
                            let wx = base_x + dx;
                            let cx = wx.div_euclid(16);
                            let Some(chunk) = chunk_map.get(&(cx, cz)) else {
                                continue;
                            };
                            let lx = wx.rem_euclid(16) as usize;
                            let raw_state = chunk.get_block(lx, wy, lz);
                            max_sky = max_sky.max(chunk.get_sky_light(lx, wy, lz).min(15));
                            max_blk = max_blk.max(chunk.get_block_light(lx, wy, lz).min(15));

                            let info = palette.get(raw_state);
                            if info.is_air {
                                continue;
                            }

                            let state16 = raw_state.min(u16::MAX as u32) as u16;
                            let base_flags = info.to_base_flags();
                            let bucket = if info.is_opaque {
                                &mut opaque_counts
                            } else {
                                &mut trans_counts
                            };
                            if let Some(entry) = bucket.iter_mut().find(|e| e.0 == state16) {
                                entry.1 += 1;
                                if wy > entry.2 {
                                    entry.2 = wy;
                                }
                            } else {
                                bucket.push((state16, 1, wy, base_flags));
                            }
                        }
                    }
                }

                let winner = if !opaque_counts.is_empty() {
                    opaque_counts
                        .iter()
                        .copied()
                        .max_by_key(|&(_, count, highest_y, _)| (count, highest_y))
                } else {
                    trans_counts
                        .iter()
                        .copied()
                        .max_by_key(|&(_, count, highest_y, _)| (count, highest_y))
                };

                if let Some((state, _, _, flags)) = winner {
                    grid.set(
                        vx,
                        vy,
                        vz,
                        VoxelCell {
                            state,
                            sky_light: max_sky,
                            block_light: max_blk,
                            flags,
                        },
                    );
                }
            }
        }
    }

    grid
}
