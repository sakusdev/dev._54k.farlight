use mc_proto::PackedLodQuad;
use thiserror::Error;

use crate::downsample::{LodLevel, PaletteLookup, VoxelCell, VoxelGrid};
use crate::greedy::greedy_mesh_grid;
use crate::TILE_SIZE_XZ;

/// Unique key identifying a LOD tile in storage and cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LodTileKey {
    pub world_ctx_id: u32,
    pub lod_level: u8,
    pub tile_x: i32,
    pub tile_z: i32,
}

impl LodTileKey {
    /// Returns the tile coordinates `(tile_x, tile_z)` containing world block `(block_x, block_z)` at `lod_level`.
    #[inline]
    pub fn tile_coords_for_block(block_x: i32, block_z: i32, lod_level: LodLevel) -> (i32, i32) {
        let span = lod_level.tile_blocks();
        (block_x.div_euclid(span), block_z.div_euclid(span))
    }

    /// Returns the chunk coordinate range `(min_cx..max_cx, min_cz..max_cz)` covered by this tile.
    #[inline]
    pub fn chunk_bounds(&self) -> Option<(std::ops::Range<i32>, std::ops::Range<i32>)> {
        let lod = LodLevel::new(self.lod_level)?;
        let chunks = lod.chunks_per_side() as i32;
        let min_cx = self.tile_x * chunks;
        let min_cz = self.tile_z * chunks;
        Some((min_cx..(min_cx + chunks), min_cz..(min_cz + chunks)))
    }
}

/// World-space block override applied incrementally to a LOD tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockDelta {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub block_state_id: u32,
}

#[derive(Debug, Error)]
pub enum TileBuildError {
    #[error("invalid LOD level {0} (expected 0..=4)")]
    InvalidLodLevel(u8),
}

/// In-memory representation of a meshed LOD tile with revision tracking.
#[derive(Debug, Clone)]
pub struct LodTile {
    pub key: LodTileKey,
    pub revision: u64,
    pub grid: VoxelGrid,
    pub quads: Vec<PackedLodQuad>,
}

impl LodTile {
    /// Builds a new `LodTile` from a downsampled `VoxelGrid` and meshes it.
    pub fn from_grid(key: LodTileKey, revision: u64, grid: VoxelGrid) -> Self {
        let quads = greedy_mesh_grid(&grid);
        Self {
            key,
            revision,
            grid,
            quads,
        }
    }

    /// Applies world-space block deltas to this tile's voxel grid, re-meshing and bumping
    /// `self.revision` if at least one voxel within this tile changed.
    ///
    /// Returns `true` if the tile was modified and its revision incremented.
    pub fn apply_block_deltas(&mut self, deltas: &[BlockDelta], palette: &PaletteLookup) -> bool {
        let lod = self.grid.lod_level;
        let vs = lod.voxel_size() as i32;
        let span = lod.tile_blocks();
        let origin_x = self.key.tile_x * span;
        let origin_z = self.key.tile_z * span;

        let mut modified = false;
        for delta in deltas {
            let rel_x = delta.x - origin_x;
            let rel_z = delta.z - origin_z;
            let rel_y = delta.y - self.grid.min_y;

            if rel_x < 0 || rel_x >= span || rel_z < 0 || rel_z >= span || rel_y < 0 {
                continue;
            }

            let vx = (rel_x / vs) as usize;
            let vz = (rel_z / vs) as usize;
            let vy = (rel_y / vs) as usize;

            if vx >= TILE_SIZE_XZ || vz >= TILE_SIZE_XZ || vy >= self.grid.height_voxels {
                continue;
            }

            let info = palette.get(delta.block_state_id);
            let new_cell = if info.is_air {
                VoxelCell::AIR
            } else {
                let prev = self.grid.get(vx, vy, vz);
                VoxelCell {
                    state: delta.block_state_id.min(u16::MAX as u32) as u16,
                    sky_light: prev.sky_light,
                    block_light: prev.block_light,
                    flags: info.to_base_flags(),
                }
            };

            if self.grid.get(vx, vy, vz) != new_cell {
                self.grid.set(vx, vy, vz, new_cell);
                modified = true;
            }
        }

        if modified {
            self.quads = greedy_mesh_grid(&self.grid);
            self.revision = self.revision.saturating_add(1);
        }

        modified
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::downsample::{
        downsample_chunks, BlockMaterialInfo, DenseChunkBlocks, LodLevel, PaletteLookup, VoxelCell,
        VoxelGrid,
    };
    use crate::greedy::{greedy_mesh_grid, pack_quad, unpack_quad, FaceDir};
    use crate::{FLAG_BIOME_TINT, FLAG_TRANSLUCENT, FLAG_WATER};

    #[test]
    fn test_packed_lod_quad_roundtrip_and_bounds() {
        let q_max = pack_quad(31, 31, 511, 32, 32, FaceDir::NegZ, 65535, 15, 15, 0xFF);
        let u_max = unpack_quad(q_max);
        assert_eq!(u_max.x, 31);
        assert_eq!(u_max.z, 31);
        assert_eq!(u_max.y, 511);
        assert_eq!(u_max.width, 32);
        assert_eq!(u_max.height, 32);
        assert_eq!(u_max.face, FaceDir::NegZ as u8);
        assert_eq!(u_max.state, 65535);
        assert_eq!(u_max.sky_l, 15);
        assert_eq!(u_max.blk_l, 15);
        assert_eq!(u_max.flags, 0xFF);

        let q_min = pack_quad(0, 0, 0, 1, 1, FaceDir::PosX, 0, 0, 0, 0);
        let u_min = unpack_quad(q_min);
        assert_eq!(q_min.0, 0);
        assert_eq!(u_min.x, 0);
        assert_eq!(u_min.z, 0);
        assert_eq!(u_min.y, 0);
        assert_eq!(u_min.width, 1);
        assert_eq!(u_min.height, 1);
        assert_eq!(u_min.face, 0);
        assert_eq!(u_min.state, 0);
        assert_eq!(u_min.sky_l, 0);
        assert_eq!(u_min.blk_l, 0);
        assert_eq!(u_min.flags, 0);

        // Verify exact bit offsets per PROTOCOL.md
        let q_bit = pack_quad(3, 5, 129, 10, 12, FaceDir::PosY, 0x1234, 9, 6, 0x1D);
        let raw = q_bit.0;
        assert_eq!(raw & 0x1F, 3);
        assert_eq!((raw >> 5) & 0x1F, 5);
        assert_eq!((raw >> 10) & 0x1FF, 129);
        assert_eq!((raw >> 19) & 0x1F, 9); // 10 - 1
        assert_eq!((raw >> 24) & 0x1F, 11); // 12 - 1
        assert_eq!((raw >> 29) & 0x07, 2); // PosY
        assert_eq!((raw >> 32) & 0xFFFF, 0x1234);
        assert_eq!((raw >> 48) & 0x0F, 9);
        assert_eq!((raw >> 52) & 0x0F, 6);
        assert_eq!((raw >> 56) & 0xFF, 0x1D);
    }

    #[test]
    fn test_greedy_mesh_flat_plane_quad_reduction() {
        let lod = LodLevel::new(0).unwrap();
        let mut grid = VoxelGrid::new(lod, 0, 16);
        let stone = VoxelCell {
            state: 1,
            sky_light: 15,
            block_light: 0,
            flags: 0,
        };

        // Fill a solid 32x1x32 slab (1,024 voxels -> naive would emit 2,176 exposed faces).
        for z in 0..TILE_SIZE_XZ {
            for x in 0..TILE_SIZE_XZ {
                grid.set(x, 4, z, stone);
            }
        }

        let quads = greedy_mesh_grid(&grid);
        // Expected: 1 top (+Y), 1 bottom (-Y), 4 side strips (+X, -X, +Z, -Z) = 6 quads total!
        assert_eq!(quads.len(), 6, "32x1x32 slab should merge into 6 quads");

        let top = quads
            .iter()
            .map(|&q| unpack_quad(q))
            .find(|u| u.face == FaceDir::PosY as u8)
            .expect("missing +Y quad");
        assert_eq!(top.x, 0);
        assert_eq!(top.z, 0);
        assert_eq!(top.y, 4);
        assert_eq!(top.width, 32);
        assert_eq!(top.height, 32);
        assert_eq!(top.state, 1);
    }

    #[test]
    fn test_greedy_mesh_tall_wall_respects_32_voxel_height_cap() {
        let lod = LodLevel::new(0).unwrap();
        let mut grid = VoxelGrid::new(lod, 0, 80);
        let brick = VoxelCell {
            state: 2,
            sky_light: 15,
            block_light: 0,
            flags: 0,
        };

        // 1-thick, 8-wide, 64-tall wall along X at z=0.
        for y in 0..64 {
            for x in 0..8 {
                grid.set(x, y, 0, brick);
            }
        }

        let quads = greedy_mesh_grid(&grid);
        let pos_z_quads: Vec<_> = quads
            .iter()
            .map(|&q| unpack_quad(q))
            .filter(|u| u.face == FaceDir::PosZ as u8)
            .collect();
        // 64 height must split into two quads of height 32 each.
        assert_eq!(pos_z_quads.len(), 2);
        for q in pos_z_quads {
            assert_eq!(q.width, 8);
            assert_eq!(q.height, 32);
        }
    }

    #[test]
    fn test_downsample_majority_opaque_and_water_flags() {
        let palette = PaletteLookup::from_block_names(&[
            "minecraft:air",
            "minecraft:stone",
            "minecraft:grass_block",
            "minecraft:water",
        ]);

        let mut chunk = DenseChunkBlocks::new_empty(0, 0, 0, 16);
        // Voxel (0, 0, 0) at LOD 1 covers 2x2x2 blocks: 5 stone + 2 grass + 1 air -> stone wins.
        chunk.set_block(0, 0, 0, 1);
        chunk.set_block(1, 0, 0, 1);
        chunk.set_block(0, 0, 1, 1);
        chunk.set_block(1, 0, 1, 1);
        chunk.set_block(0, 1, 0, 1);
        chunk.set_block(1, 1, 0, 2);
        chunk.set_block(0, 1, 1, 2);

        // Voxel (1, 0, 0) at LOD 1 covers x=2..4, y=0..2, z=0..2: water only -> water flags preserved.
        chunk.set_block(2, 0, 0, 3);
        chunk.set_block(3, 0, 0, 3);

        let grid = downsample_chunks(
            LodLevel::new(1).unwrap(),
            0,
            0,
            0,
            16,
            &[&chunk],
            &palette,
        );

        let c0 = grid.get(0, 0, 0);
        assert_eq!(c0.state, 1);
        assert!(c0.is_opaque());

        let c1 = grid.get(1, 0, 0);
        assert_eq!(c1.state, 3);
        assert_ne!(c1.flags & FLAG_WATER, 0);
        assert_ne!(c1.flags & FLAG_BIOME_TINT, 0);
        assert_ne!(c1.flags & FLAG_TRANSLUCENT, 0);
    }

    #[test]
    fn test_apply_block_deltas_bumps_revision() {
        let palette = PaletteLookup::from_infos(vec![
            BlockMaterialInfo::AIR,
            BlockMaterialInfo::default(),
            BlockMaterialInfo::from_block_name("minecraft:grass_block"),
        ]);

        let lod = LodLevel::new(0).unwrap();
        let grid = VoxelGrid::new(lod, 0, 16);
        let key = LodTileKey {
            world_ctx_id: 1,
            lod_level: 0,
            tile_x: 0,
            tile_z: 0,
        };
        let mut tile = LodTile::from_grid(key, 1, grid);
        assert_eq!(tile.quads.len(), 0);
        assert_eq!(tile.revision, 1);

        // Out-of-bounds delta should not modify tile or bump revision.
        let changed = tile.apply_block_deltas(
            &[BlockDelta {
                x: 100,
                y: 4,
                z: 100,
                block_state_id: 1,
            }],
            &palette,
        );
        assert!(!changed);
        assert_eq!(tile.revision, 1);

        // In-bounds delta should place voxel, mesh 6 faces, and bump revision to 2.
        let changed = tile.apply_block_deltas(
            &[BlockDelta {
                x: 5,
                y: 4,
                z: 6,
                block_state_id: 2,
            }],
            &palette,
        );
        assert!(changed);
        assert_eq!(tile.revision, 2);
        assert_eq!(tile.quads.len(), 6);
    }
}
