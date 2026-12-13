//! Minecraft 1.21.1 `SimpleBitStorage` bit-packer, `Heightmap` computation
//! (`WORLD_SURFACE_WG` & `OCEAN_FLOOR_WG`), and `ChunkPacker` producing
//! zero-copy-ready [`mc_proto::ChunkPayload`]s.

pub mod bit_storage;
pub mod heightmap;
pub mod packer;

pub use bit_storage::SimpleBitStorage;
pub use heightmap::{compute_heightmaps, heightmap_bits_for_world_height, Heightmap, HeightmapType};
pub use packer::{BlockClassifier, ChunkPacker};
