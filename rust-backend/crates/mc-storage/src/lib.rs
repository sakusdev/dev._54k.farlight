//! Persistent embedded storage for Farlight LOD tiles and block override deltas backed by `redb`.

pub mod store;

pub use store::{
    compress_quads_u64, decompress_quads_u64, LodStorage, StorageError, StoredBlockDelta,
    StoredTile,
};
