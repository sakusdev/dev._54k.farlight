//! Minecraft 1.21.1 `Heightmap` computation and `SimpleBitStorage` packing
//! for `WORLD_SURFACE_WG` and `OCEAN_FLOOR_WG`.

use crate::bit_storage::SimpleBitStorage;
use crate::packer::BlockClassifier;

/// Number of columns per chunk (16 x 16).
pub const HEIGHTMAP_COLUMNS: usize = 256;

/// Worldgen heightmap types returned in `ChunkPayload`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightmapType {
    /// Highest non-air block + 1 (relative to `min_y`).
    WorldSurfaceWg,
    /// Highest motion-blocking (non-air, non-fluid) block + 1 (relative to `min_y`).
    OceanFloorWg,
}

/// Computes the exact Minecraft bit width for a world of `height` blocks:
/// `Mth.ceillog2(height + 1)`.
///
/// - 384-block Overworld: `ceillog2(385) = 9` bits (37 `u64`s).
/// - 512+ block world (e.g., 512..=1023): `ceillog2(513) = 10` bits (43 `u64`s).
#[inline]
pub const fn heightmap_bits_for_world_height(world_height: u32) -> u8 {
    let needed = world_height.saturating_add(1);
    let pow2 = needed.next_power_of_two();
    let bits = pow2.trailing_zeros() as u8;
    if bits == 0 {
        1
    } else {
        bits
    }
}

/// Packed heightmap matching `net.minecraft.world.level.levelgen.Heightmap`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Heightmap {
    min_y: i32,
    storage: SimpleBitStorage,
}

impl Heightmap {
    pub fn new(min_y: i32, world_height: u32) -> Self {
        let bits = heightmap_bits_for_world_height(world_height);
        Self {
            min_y,
            storage: SimpleBitStorage::new(bits, HEIGHTMAP_COLUMNS),
        }
    }

    #[inline]
    pub fn bits(&self) -> u8 {
        self.storage.bits()
    }

    /// Returns the first available Y coordinate above the highest matching block at `(local_x, local_z)`.
    #[inline]
    pub fn first_available(&self, local_x: usize, local_z: usize) -> i32 {
        let idx = (local_z << 4) | local_x;
        self.storage.get(idx) as i32 + self.min_y
    }

    /// Sets the relative height (`y - min_y`) at `(local_x, local_z)`.
    #[inline]
    pub fn set_relative(&mut self, local_x: usize, local_z: usize, rel_y: u32) {
        let idx = (local_z << 4) | local_x;
        self.storage.set(idx, rel_y);
    }

    #[inline]
    pub fn into_raw(self) -> Vec<u64> {
        self.storage.into_raw()
    }

    #[inline]
    pub fn raw(&self) -> &[u64] {
        self.storage.raw()
    }
}

/// Computes both `WORLD_SURFACE_WG` and `OCEAN_FLOOR_WG` from a chunk's flat block array.
///
/// Block indexing convention: `idx = ((rel_y * 16) + local_z) * 16 + local_x`
/// (Y-Z-X order matching Minecraft `LevelChunkSection` layout).
pub fn compute_heightmaps<C: BlockClassifier>(
    blocks: &[u32],
    min_y: i32,
    world_height: u32,
    classifier: &C,
) -> (Heightmap, Heightmap) {
    let height = world_height as usize;
    debug_assert_eq!(blocks.len(), height * 256);

    let mut world_surface = Heightmap::new(min_y, world_height);
    let mut ocean_floor = Heightmap::new(min_y, world_height);

    for z in 0..16 {
        for x in 0..16 {
            let mut found_surface = false;
            let mut found_ocean = false;
            for rel_y in (0..height).rev() {
                let state = blocks[((rel_y << 4) | z) << 4 | x];
                if !found_surface && !classifier.is_air(state) {
                    world_surface.set_relative(x, z, (rel_y + 1) as u32);
                    found_surface = true;
                }
                if !found_ocean && !classifier.is_air(state) && !classifier.is_fluid(state) {
                    ocean_floor.set_relative(x, z, (rel_y + 1) as u32);
                    found_ocean = true;
                }
                if found_surface && found_ocean {
                    break;
                }
            }
        }
    }

    (world_surface, ocean_floor)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SimpleClassifier;
    impl BlockClassifier for SimpleClassifier {
        fn is_air(&self, state_id: u32) -> bool {
            state_id == 0
        }
        fn is_fluid(&self, state_id: u32) -> bool {
            state_id == 2
        }
    }

    #[test]
    fn heightmap_bit_widths_match_vanilla() {
        assert_eq!(heightmap_bits_for_world_height(384), 9);
        assert_eq!(heightmap_bits_for_world_height(256), 9);
        assert_eq!(heightmap_bits_for_world_height(511), 9);
        assert_eq!(heightmap_bits_for_world_height(512), 10);
        assert_eq!(heightmap_bits_for_world_height(1024), 11);
    }

    #[test]
    fn heightmaps_distinguish_water_from_ocean_floor() {
        let min_y = -64;
        let height = 384u32;
        let mut blocks = vec![0u32; (height as usize) * 256];
        // Column (3, 5): stone at rel_y=100 (y=36), water up to rel_y=126 (y=62)
        for rel_y in 0..=100 {
            blocks[((rel_y << 4) | 5) << 4 | 3] = 1; // stone
        }
        for rel_y in 101..=126 {
            blocks[((rel_y << 4) | 5) << 4 | 3] = 2; // water
        }

        let (ws, of) = compute_heightmaps(&blocks, min_y, height, &SimpleClassifier);
        assert_eq!(ws.bits(), 9);
        assert_eq!(ws.raw().len(), 37); // 256 / (64/9 = 7) = ceil(256/7) = 37
        assert_eq!(ws.first_available(3, 5), -64 + 127);
        assert_eq!(of.first_available(3, 5), -64 + 101);
        assert_eq!(ws.first_available(0, 0), -64);
    }
}
