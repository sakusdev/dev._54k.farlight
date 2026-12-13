use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use redb::{Database, ReadableTable, TableDefinition};
use thiserror::Error;

/// `LOD_TILES`: `(world_ctx_id, lod_level, tile_x, tile_z) -> (revision, zstd_compressed_quads)`.
const LOD_TILES: TableDefinition<(u32, u8, i32, i32), (u64, &[u8])> =
    TableDefinition::new("lod_tiles");

/// `BLOCK_DELTAS`: `(world_ctx_id, chunk_x, chunk_z) -> serialized Vec<StoredBlockDelta>`.
const BLOCK_DELTAS: TableDefinition<(u32, i32, i32), &[u8]> =
    TableDefinition::new("block_deltas");

/// Error type for persistent LOD storage operations.
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("failed to create storage directory: {0}")]
    Io(#[from] std::io::Error),
    #[error("redb database error: {0}")]
    Database(#[from] redb::DatabaseError),
    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("blocking task join error: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("corrupted serialized data: {0}")]
    Corrupted(&'static str),
}

/// Stored LOD tile payload containing its monotonic revision and Zstd-compressed `PackedLodQuad` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTile {
    pub revision: u64,
    pub compressed_quads: Vec<u8>,
}

/// Persisted world-space block override belonging to a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredBlockDelta {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub block_state_id: u32,
}

impl StoredBlockDelta {
    const RECORD_BYTES: usize = 16;

    fn encode_slice(deltas: &[Self]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(deltas.len() * Self::RECORD_BYTES);
        for d in deltas {
            buf.extend_from_slice(&d.x.to_le_bytes());
            buf.extend_from_slice(&d.y.to_le_bytes());
            buf.extend_from_slice(&d.z.to_le_bytes());
            buf.extend_from_slice(&d.block_state_id.to_le_bytes());
        }
        buf
    }

    fn decode_slice(bytes: &[u8]) -> Result<Vec<Self>, StorageError> {
        if bytes.len() % Self::RECORD_BYTES != 0 {
            return Err(StorageError::Corrupted(
                "block_deltas blob length is not a multiple of 16 bytes",
            ));
        }
        let mut out = Vec::with_capacity(bytes.len() / Self::RECORD_BYTES);
        for chunk in bytes.chunks_exact(Self::RECORD_BYTES) {
            let x = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let y = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let z = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let block_state_id = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
            out.push(Self {
                x,
                y,
                z,
                block_state_id,
            });
        }
        Ok(out)
    }
}

/// Zstd-compresses a slice of raw 64-bit `PackedLodQuad` values (little-endian).
pub fn compress_quads_u64(quads: &[u64], zstd_level: i32) -> Result<Vec<u8>, StorageError> {
    let mut raw = Vec::with_capacity(quads.len() * 8);
    for &q in quads {
        raw.extend_from_slice(&q.to_le_bytes());
    }
    Ok(zstd::bulk::compress(&raw, zstd_level)?)
}

/// Decompresses Zstd-compressed little-endian `PackedLodQuad` bytes back into `Vec<u64>`.
pub fn decompress_quads_u64(compressed: &[u8]) -> Result<Vec<u64>, StorageError> {
    let raw = zstd::stream::decode_all(compressed)?;
    if raw.len() % 8 != 0 {
        return Err(StorageError::Corrupted(
            "decompressed quad buffer length is not a multiple of 8 bytes",
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

/// Thread-safe, async-friendly embedded storage for LOD tiles and block deltas.
#[derive(Clone)]
pub struct LodStorage {
    db: Arc<Database>,
}

impl LodStorage {
    /// Opens or creates a `redb` database at `path` and ensures both tables exist.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let db = Database::create(path)?;
        {
            let write_txn = db.begin_write()?;
            let _ = write_txn.open_table(LOD_TILES)?;
            let _ = write_txn.open_table(BLOCK_DELTAS)?;
            write_txn.commit()?;
        }
        Ok(Self { db: Arc::new(db) })
    }

    // ---- Synchronous methods (usable directly on Rayon compute threads) ----

    pub fn get_tile_sync(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
    ) -> Result<Option<StoredTile>, StorageError> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(LOD_TILES)?;
        let Some(guard) = table.get((world_ctx_id, lod_level, tile_x, tile_z))? else {
            return Ok(None);
        };
        let (revision, bytes) = guard.value();
        Ok(Some(StoredTile {
            revision,
            compressed_quads: bytes.to_vec(),
        }))
    }

    pub fn put_tile_sync(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
        revision: u64,
        compressed_quads: &[u8],
    ) -> Result<(), StorageError> {
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(LOD_TILES)?;
            table.insert(
                (world_ctx_id, lod_level, tile_x, tile_z),
                (revision, compressed_quads),
            )?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_tile_revision_sync(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
    ) -> Result<Option<u64>, StorageError> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(LOD_TILES)?;
        Ok(table
            .get((world_ctx_id, lod_level, tile_x, tile_z))?
            .map(|g| g.value().0))
    }

    /// Merges new block deltas into the persisted override list for `(world_ctx_id, chunk_x, chunk_z)`.
    /// Duplicate coordinates are compacted with last-write-wins semantics for deterministic LOD rebuilds.
    pub fn append_deltas_sync(
        &self,
        world_ctx_id: u32,
        chunk_x: i32,
        chunk_z: i32,
        new_deltas: &[StoredBlockDelta],
    ) -> Result<(), StorageError> {
        if new_deltas.is_empty() {
            return Ok(());
        }
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(BLOCK_DELTAS)?;
            let mut merged: BTreeMap<(i32, i32, i32), u32> = BTreeMap::new();

            if let Some(existing) = table.get((world_ctx_id, chunk_x, chunk_z))? {
                for d in StoredBlockDelta::decode_slice(existing.value())? {
                    merged.insert((d.x, d.y, d.z), d.block_state_id);
                }
            }

            for d in new_deltas {
                merged.insert((d.x, d.y, d.z), d.block_state_id);
            }

            let compacted: Vec<StoredBlockDelta> = merged
                .into_iter()
                .map(|((x, y, z), block_state_id)| StoredBlockDelta {
                    x,
                    y,
                    z,
                    block_state_id,
                })
                .collect();
            let encoded = StoredBlockDelta::encode_slice(&compacted);
            table.insert((world_ctx_id, chunk_x, chunk_z), encoded.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_chunk_deltas_sync(
        &self,
        world_ctx_id: u32,
        chunk_x: i32,
        chunk_z: i32,
    ) -> Result<Vec<StoredBlockDelta>, StorageError> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(BLOCK_DELTAS)?;
        let Some(guard) = table.get((world_ctx_id, chunk_x, chunk_z))? else {
            return Ok(Vec::new());
        };
        StoredBlockDelta::decode_slice(guard.value())
    }

    // ---- Async wrappers (offloaded to Tokio blocking pool to keep I/O workers non-blocking) ----

    pub async fn get_tile(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
    ) -> Result<Option<StoredTile>, StorageError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            this.get_tile_sync(world_ctx_id, lod_level, tile_x, tile_z)
        })
        .await?
    }

    pub async fn put_tile(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
        revision: u64,
        compressed_quads: Vec<u8>,
    ) -> Result<(), StorageError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            this.put_tile_sync(
                world_ctx_id,
                lod_level,
                tile_x,
                tile_z,
                revision,
                &compressed_quads,
            )
        })
        .await?
    }

    pub async fn get_tile_revision(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
    ) -> Result<Option<u64>, StorageError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            this.get_tile_revision_sync(world_ctx_id, lod_level, tile_x, tile_z)
        })
        .await?
    }

    pub async fn append_deltas(
        &self,
        world_ctx_id: u32,
        chunk_x: i32,
        chunk_z: i32,
        deltas: Vec<StoredBlockDelta>,
    ) -> Result<(), StorageError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            this.append_deltas_sync(world_ctx_id, chunk_x, chunk_z, &deltas)
        })
        .await?
    }

    pub async fn get_chunk_deltas(
        &self,
        world_ctx_id: u32,
        chunk_x: i32,
        chunk_z: i32,
    ) -> Result<Vec<StoredBlockDelta>, StorageError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            this.get_chunk_deltas_sync(world_ctx_id, chunk_x, chunk_z)
        })
        .await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_db_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("farlight_{name}_{nanos}.redb"))
    }

    #[test]
    fn test_tile_put_get_and_revision() {
        let path = temp_db_path("tiles");
        let store = LodStorage::open(&path).unwrap();

        assert_eq!(store.get_tile_revision_sync(1, 0, 2, -3).unwrap(), None);

        let quads = vec![0x0102_0304_0506_0708u64, 0xAABB_CCDD_EEFF_0011u64];
        let compressed = compress_quads_u64(&quads, 3).unwrap();
        store
            .put_tile_sync(1, 0, 2, -3, 42, &compressed)
            .unwrap();

        assert_eq!(store.get_tile_revision_sync(1, 0, 2, -3).unwrap(), Some(42));
        let fetched = store.get_tile_sync(1, 0, 2, -3).unwrap().unwrap();
        assert_eq!(fetched.revision, 42);
        assert_eq!(decompress_quads_u64(&fetched.compressed_quads).unwrap(), quads);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_block_deltas_append_and_compact() {
        let path = temp_db_path("deltas");
        let store = LodStorage::open(&path).unwrap();

        store
            .append_deltas_sync(
                1,
                0,
                0,
                &[
                    StoredBlockDelta { x: 1, y: 64, z: 2, block_state_id: 10 },
                    StoredBlockDelta { x: 3, y: 65, z: 4, block_state_id: 20 },
                ],
            )
            .unwrap();

        // Overwrite (1, 64, 2) with state 99
        store
            .append_deltas_sync(
                1,
                0,
                0,
                &[StoredBlockDelta { x: 1, y: 64, z: 2, block_state_id: 99 }],
            )
            .unwrap();

        let deltas = store.get_chunk_deltas_sync(1, 0, 0).unwrap();
        assert_eq!(deltas.len(), 2);
        assert_eq!(
            deltas[0],
            StoredBlockDelta { x: 1, y: 64, z: 2, block_state_id: 99 }
        );
        assert_eq!(
            deltas[1],
            StoredBlockDelta { x: 3, y: 65, z: 4, block_state_id: 20 }
        );

        let _ = std::fs::remove_file(&path);
    }
}
