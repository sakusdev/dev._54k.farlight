//! `ChunkPacker`: converts flat generated block and biome grids into
//! [`mc_proto::ChunkPayload`] with vanilla-compatible `PalettedContainer` bit packing.

use ahash::AHashMap;
use mc_proto::{BlockPaletteEntry, ChunkPayload, SectionPayload};

use crate::bit_storage::SimpleBitStorage;
use crate::heightmap::compute_heightmaps;

/// Number of blocks in a 16x16x16 `LevelChunkSection`.
pub const SECTION_BLOCKS: usize = 4096;
/// Number of 4x4x4 quart biome cells in a `LevelChunkSection`.
pub const SECTION_BIOMES: usize = 64;
/// Direct palette bit width for Minecraft 1.21.1 block states.
pub const DIRECT_BLOCK_BITS: u8 = 15;
/// Direct palette bit width for biomes when a section exceeds 8 distinct biomes.
pub const DIRECT_BIOME_BITS: u8 = 6;

/// Classifies global BlockState IDs for air/fluid checks during section & heightmap packing.
pub trait BlockClassifier {
    fn is_air(&self, state_id: u32) -> bool;
    fn is_fluid(&self, state_id: u32) -> bool;
}

/// Fast table-backed [`BlockClassifier`] built from `RegisterWorldContext::block_palette`.
#[derive(Debug, Clone)]
pub struct PaletteBlockClassifier {
    air_flags: Vec<bool>,
    fluid_flags: Vec<bool>,
}

impl PaletteBlockClassifier {
    pub fn from_palette(entries: &[BlockPaletteEntry]) -> Self {
        let max_id = entries
            .iter()
            .map(|e| e.state_id as usize)
            .max()
            .unwrap_or(0);
        let mut air_flags = vec![false; max_id + 1];
        let mut fluid_flags = vec![false; max_id + 1];
        for e in entries {
            let idx = e.state_id as usize;
            air_flags[idx] = e.is_air();
            fluid_flags[idx] = e.is_fluid();
        }
        Self {
            air_flags,
            fluid_flags,
        }
    }
}

impl BlockClassifier for PaletteBlockClassifier {
    #[inline]
    fn is_air(&self, state_id: u32) -> bool {
        self.air_flags.get(state_id as usize).copied().unwrap_or(state_id == 0)
    }

    #[inline]
    fn is_fluid(&self, state_id: u32) -> bool {
        self.fluid_flags.get(state_id as usize).copied().unwrap_or(false)
    }
}

/// Packs generated chunk block and biome buffers into a wire-ready [`ChunkPayload`].
pub struct ChunkPacker;

impl ChunkPacker {
    /// Packs a chunk of dimensions `16 x world_height x 16` (Y-Z-X layout).
    ///
    /// - `blocks`: length `world_height * 256`, indexed as `((rel_y << 4) | z) << 4 | x`.
    /// - `biomes`: optional length `(world_height / 4) * 16`, indexed as `((qy << 2) | qz) << 2 | qx`.
    #[allow(clippy::too_many_arguments)]
    pub fn pack<C: BlockClassifier>(
        world_ctx_id: u32,
        chunk_x: i32,
        chunk_z: i32,
        min_y: i32,
        world_height: u32,
        blocks: &[u32],
        biomes: Option<&[u32]>,
        classifier: &C,
    ) -> ChunkPayload {
        assert_eq!(world_height % 16, 0, "world_height must be a multiple of 16");
        let section_count = (world_height / 16) as usize;
        assert_eq!(blocks.len(), section_count * SECTION_BLOCKS);
        if let Some(b) = biomes {
            assert_eq!(b.len(), section_count * SECTION_BIOMES);
        }

        let (world_surface, ocean_floor) =
            compute_heightmaps(blocks, min_y, world_height, classifier);

        let min_section_y = min_y.div_euclid(16) as i16;
        let biome_included = biomes.is_some();
        let mut sections = Vec::with_capacity(section_count);

        for sec_idx in 0..section_count {
            let section_y = min_section_y + sec_idx as i16;
            let block_slice = &blocks[sec_idx * SECTION_BLOCKS..(sec_idx + 1) * SECTION_BLOCKS];
            let biome_slice = biomes.map(|b| &b[sec_idx * SECTION_BIOMES..(sec_idx + 1) * SECTION_BIOMES]);
            sections.push(pack_section(section_y, block_slice, biome_slice, classifier));
        }

        ChunkPayload {
            world_ctx_id,
            chunk_x,
            chunk_z,
            biome_included,
            sections,
            heightmap_world_surface_wg: world_surface.into_raw(),
            heightmap_ocean_floor_wg: ocean_floor.into_raw(),
        }
    }
}

fn pack_section<C: BlockClassifier>(
    section_y: i16,
    blocks: &[u32],
    biomes: Option<&[u32]>,
    classifier: &C,
) -> SectionPayload {
    let mut non_empty_block_count: u16 = 0;
    for &state in blocks {
        if !classifier.is_air(state) {
            non_empty_block_count += 1;
        }
    }

    let (biome_palette, biome_bits_per_entry, biome_storage) = match biomes {
        Some(b) => pack_biomes(b),
        None => (Vec::new(), 0, Vec::new()),
    };

    if non_empty_block_count == 0 {
        return SectionPayload {
            section_y,
            is_empty: 1,
            non_empty_block_count: 0,
            block_palette: Vec::new(),
            bits_per_entry: 0,
            block_storage: Vec::new(),
            biome_palette,
            biome_bits_per_entry,
            biome_storage,
        };
    }

    // Build local palette in deterministic first-seen order
    let mut palette: Vec<u32> = Vec::with_capacity(32);
    let mut lookup: AHashMap<u32, u32> = AHashMap::with_capacity(32);
    for &state in blocks {
        if !lookup.contains_key(&state) {
            let local_id = palette.len() as u32;
            palette.push(state);
            lookup.insert(state, local_id);
        }
    }

    let (block_palette, bits_per_entry, block_storage) = if palette.len() == 1 {
        // SingleValue (0-bit)
        (palette, 0u8, Vec::new())
    } else if palette.len() <= 256 {
        // Indirect (4..=8 bits)
        let raw_bits = (palette.len() as u32).next_power_of_two().trailing_zeros() as u8;
        let bits = raw_bits.clamp(4, 8);
        let mut storage = SimpleBitStorage::new(bits, SECTION_BLOCKS);
        for (i, &state) in blocks.iter().enumerate() {
            let local_id = lookup[&state];
            storage.set(i, local_id);
        }
        (palette, bits, storage.into_raw())
    } else {
        // Direct (15-bit)
        let mut storage = SimpleBitStorage::new(DIRECT_BLOCK_BITS, SECTION_BLOCKS);
        for (i, &state) in blocks.iter().enumerate() {
            storage.set(i, state);
        }
        (Vec::new(), DIRECT_BLOCK_BITS, storage.into_raw())
    };

    SectionPayload {
        section_y,
        is_empty: 0,
        non_empty_block_count,
        block_palette,
        bits_per_entry,
        block_storage,
        biome_palette,
        biome_bits_per_entry,
        biome_storage,
    }
}

fn pack_biomes(biomes: &[u32]) -> (Vec<u32>, u8, Vec<u64>) {
    let mut palette: Vec<u32> = Vec::with_capacity(8);
    let mut lookup: AHashMap<u32, u32> = AHashMap::with_capacity(8);
    for &b in biomes {
        if !lookup.contains_key(&b) {
            let local_id = palette.len() as u32;
            palette.push(b);
            lookup.insert(b, local_id);
        }
    }

    if palette.len() == 1 {
        (palette, 0, Vec::new())
    } else if palette.len() <= 8 {
        let bits = ((palette.len() as u32).next_power_of_two().trailing_zeros() as u8).clamp(1, 3);
        let mut storage = SimpleBitStorage::new(bits, SECTION_BIOMES);
        for (i, &b) in biomes.iter().enumerate() {
            storage.set(i, lookup[&b]);
        }
        (palette, bits, storage.into_raw())
    } else {
        let mut storage = SimpleBitStorage::new(DIRECT_BIOME_BITS, SECTION_BIOMES);
        for (i, &b) in biomes.iter().enumerate() {
            storage.set(i, b);
        }
        (Vec::new(), DIRECT_BIOME_BITS, storage.into_raw())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestClassifier;
    impl BlockClassifier for TestClassifier {
        fn is_air(&self, state_id: u32) -> bool {
            state_id == 0
        }
        fn is_fluid(&self, state_id: u32) -> bool {
            state_id == 9
        }
    }

    #[test]
    fn chunk_packer_handles_empty_single_and_indirect_sections() {
        let min_y = -64;
        let height = 48u32; // 3 sections: -4, -3, -2
        let mut blocks = vec![0u32; 3 * SECTION_BLOCKS];
        // Section 0: all stone (SingleValue)
        blocks[0..SECTION_BLOCKS].fill(1);
        // Section 1: stone + dirt (Indirect, 4-bit)
        blocks[SECTION_BLOCKS..2 * SECTION_BLOCKS].fill(1);
        blocks[SECTION_BLOCKS + 10] = 2;
        blocks[SECTION_BLOCKS + 20] = 0;
        // Section 2: all air (is_empty = 1)

        let biomes = vec![5u32; 3 * SECTION_BIOMES];
        let payload = ChunkPacker::pack(1, 3, -4, min_y, height, &blocks, Some(&biomes), &TestClassifier);

        assert_eq!(payload.sections.len(), 3);
        assert_eq!(payload.sections[0].section_y, -4);
        assert_eq!(payload.sections[0].bits_per_entry, 0);
        assert_eq!(payload.sections[0].block_palette, vec![1]);
        assert!(payload.sections[0].block_storage.is_empty());

        assert_eq!(payload.sections[1].section_y, -3);
        assert_eq!(payload.sections[1].bits_per_entry, 4);
        assert_eq!(payload.sections[1].non_empty_block_count, 4095);
        let decoded = SimpleBitStorage::from_raw(
            payload.sections[1].bits_per_entry,
            SECTION_BLOCKS,
            payload.sections[1].block_storage.clone(),
        )
        .unwrap();
        assert_eq!(payload.sections[1].block_palette[decoded.get(10) as usize], 2);

        assert_eq!(payload.sections[2].section_y, -2);
        assert_eq!(payload.sections[2].is_empty, 1);
    }
}
