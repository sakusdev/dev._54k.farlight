//! Farlight Phase 1 async worker server library.
//!
//! Architecture:
//! - Dedicated Tokio I/O runtime (2–4 threads) handles Plane A (UDS/TCP), Plane B (QUIC),
//!   compression/decompression, HMAC-SHA256 token verification, and cache hits.
//! - Dedicated Rayon compute pool (remaining logical cores) executes prioritized jobs
//!   (`Immediate` > `Prefetch` > `LodBuild` > `DeltaRebuild`).
//! - Production worldgen pipeline compiles `RegisterWorldContext` IR into `NoiseChunkEvaluator`
//!   (`mc-worldgen-ir` + `mc-worldgen-simd` + `mc-biome`) and packs zero-copy `ChunkPayload`s
//!   via `mc-chunk::ChunkPacker`.
//! - Embedded `redb` storage (`mc-storage`) persists Zstd-compressed LOD tiles and chunk block deltas.

pub mod config;
pub mod metrics;
pub mod plane_a;
pub mod plane_b;
pub mod scheduler;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use dashmap::DashMap;
use mc_biome::BiomeSource;
use mc_chunk::packer::PaletteBlockClassifier;
use mc_chunk::ChunkPacker;
use mc_lod::{
    downsample_chunks, greedy_mesh_grid, BlockMaterialInfo, DenseChunkBlocks, LodLevel,
    LodTileKey, PaletteLookup, VoxelCell, VoxelGrid, TILE_SIZE_XZ,
};
use mc_proto::ir::{BLOCK_FLAG_AIR, BLOCK_FLAG_FLUID, BLOCK_FLAG_TRANSPARENT};
use mc_proto::{
    compute_palette_hash, verify_token, AuthTokenClaims, BlockPaletteEntry, ChunkPayload,
    RegisterWorldContext, RotateAuthKey, TokenError, WorldContextAck, WorldContextMode,
};
use mc_storage::{compress_quads_u64, LodStorage, StoredBlockDelta};
use mc_worldgen_ir::{NoiseRouterIr, SurfaceRule};
use mc_worldgen_simd::{NoiseChunkEvaluator, WorldGenConfig};
use parking_lot::RwLock;
use tracing::{info, warn};

use crate::config::WorkerConfig;
use crate::metrics::WorkerMetrics;
use crate::scheduler::ComputeScheduler;

/// Rotated HMAC-SHA256 signing key synchronized from the Minecraft server via `0x30 RotateAuthKey`.
#[derive(Debug, Clone)]
pub struct AuthKeyRecord {
    pub key_id: u32,
    pub secret: [u8; 32],
    pub valid_until_unix_sec: u64,
}

/// Registered dimension context synchronized via `0x02 RegisterWorldContext`.
pub struct WorldContextState {
    pub world_ctx_id: u32,
    pub dimension_id: String,
    pub seed: i64,
    pub min_y: i32,
    pub height: i32,
    pub sea_level: i32,
    pub default_block_state: u32,
    pub default_fluid_state: u32,
    pub mode: WorldContextMode,
    pub palette_hash: [u8; 32],
    pub block_palette: Vec<BlockPaletteEntry>,
    pub palette_lookup: PaletteLookup,
    pub block_classifier: PaletteBlockClassifier,
    /// Production compiled SIMD worldgen pipeline (`None` only when empty IR dev fallback is used).
    pub evaluator: Option<NoiseChunkEvaluator>,
}

impl WorldContextState {
    fn build_palette_lookup(entries: &[BlockPaletteEntry]) -> PaletteLookup {
        if entries.is_empty() {
            return PaletteLookup::default();
        }
        let max_id = entries.iter().map(|e| e.state_id as usize).max().unwrap_or(0);
        let mut infos = vec![BlockMaterialInfo::default(); max_id + 1];
        infos[0] = BlockMaterialInfo::AIR;
        for entry in entries {
            let mut info = BlockMaterialInfo::from_block_name(&entry.name);
            if (entry.flags & BLOCK_FLAG_AIR) != 0 {
                info = BlockMaterialInfo::AIR;
            } else {
                if (entry.flags & BLOCK_FLAG_FLUID) != 0 {
                    info.is_water = entry.name.contains("water");
                    info.is_translucent = true;
                    info.is_opaque = false;
                }
                if (entry.flags & BLOCK_FLAG_TRANSPARENT) != 0 {
                    info.is_translucent = true;
                    info.is_opaque = false;
                }
            }
            if let Some(slot) = infos.get_mut(entry.state_id as usize) {
                *slot = info;
            }
        }
        PaletteLookup::from_infos(infos)
    }

    fn resolve_special_states(entries: &[BlockPaletteEntry]) -> (u32, u32) {
        let mut air_state = 0u32;
        let mut lava_state = 11u32;
        let mut found_exact_lava = false;
        for e in entries {
            if (e.flags & BLOCK_FLAG_AIR) != 0 && e.name == "minecraft:air" {
                air_state = e.state_id;
            } else if e.name == "minecraft:lava[level=0]" || e.name == "minecraft:lava" {
                lava_state = e.state_id;
                found_exact_lava = true;
            } else if !found_exact_lava && e.name.starts_with("minecraft:lava[") {
                lava_state = e.state_id;
            }
        }
        (air_state, lava_state)
    }

    /// Generates a chunk via the production `NoiseChunkEvaluator` (SIMD + Aquifer + SurfaceRules +
    /// BiomeSource) and packs it directly into a zero-copy `mc_proto::ChunkPayload` via `mc-chunk`.
    pub fn generate_and_pack_chunk(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        precomputed_biomes: Option<&[u32]>,
    ) -> ChunkPayload {
        if let Some(eval) = &self.evaluator {
            let need_biomes = self.mode == WorldContextMode::FullOffload;
            let generated = eval.generate_chunk_with_options(
                chunk_x,
                chunk_z,
                precomputed_biomes,
                need_biomes,
            );
            let include_biomes = need_biomes && !generated.biomes.is_empty();
            return ChunkPacker::pack(
                self.world_ctx_id,
                chunk_x,
                chunk_z,
                self.min_y,
                self.height as u32,
                &generated.blocks,
                include_biomes.then_some(generated.biomes.as_slice()),
                &self.block_classifier,
            );
        }

        // Dev/smoke-test fallback when RegisterWorldContext supplied empty density_router_ir.
        let dense = self.generate_fallback_dense(chunk_x, chunk_z);
        ChunkPacker::pack(
            self.world_ctx_id,
            chunk_x,
            chunk_z,
            self.min_y,
            self.height as u32,
            &dense.blocks,
            None,
            &self.block_classifier,
        )
    }

    /// Generates a dense `16 x height x 16` chunk block grid for LOD downsampling and meshing.
    ///
    /// Uses the production `NoiseChunkEvaluator` when compiled IR is present, moving `blocks`
    /// zero-copy into `DenseChunkBlocks` (identical `((rel_y * 16) + local_z) * 16 + local_x` layout).
    pub fn generate_chunk_dense(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        precomputed_biomes: Option<&[u32]>,
    ) -> DenseChunkBlocks {
        if let Some(eval) = &self.evaluator {
            let generated = eval.generate_chunk(chunk_x, chunk_z, precomputed_biomes);
            return DenseChunkBlocks {
                chunk_x,
                chunk_z,
                min_y: self.min_y,
                height: self.height,
                blocks: generated.blocks,
                sky_light: None,
                block_light: None,
            };
        }

        self.generate_fallback_dense(chunk_x, chunk_z)
    }

    fn generate_fallback_dense(&self, chunk_x: i32, chunk_z: i32) -> DenseChunkBlocks {
        let mut chunk = DenseChunkBlocks::new_empty(chunk_x, chunk_z, self.min_y, self.height);
        let stone = if self.default_block_state == 0 {
            1
        } else {
            self.default_block_state
        };
        let fluid = self.default_fluid_state;
        let max_y = self.min_y + self.height;

        let base_wx = chunk_x * 16;
        let base_wz = chunk_z * 16;
        let seed_f = (self.seed & 0xFFFF) as f64 * 0.001;

        for lz in 0..16usize {
            let wz = (base_wz + lz as i32) as f64;
            for lx in 0..16usize {
                let wx = (base_wx + lx as i32) as f64;
                let h1 = ((wx * 0.015 + seed_f).sin() * (wz * 0.015 - seed_f).cos()) * 24.0;
                let h2 = ((wx * 0.05 - wz * 0.04 + seed_f).sin()) * 8.0;
                let surface_y = (self.sea_level as f64 + 6.0 + h1 + h2)
                    .round()
                    .clamp((self.min_y + 1) as f64, (max_y - 2) as f64)
                    as i32;

                for wy in self.min_y..=surface_y {
                    chunk.set_block(lx, wy, lz, stone);
                }
                if fluid != 0 && surface_y < self.sea_level {
                    for wy in (surface_y + 1)..=self.sea_level.min(max_y - 1) {
                        chunk.set_block(lx, wy, lz, fluid);
                    }
                }
            }
        }

        chunk
    }
}

/// Shared state across Plane A, Plane B, ComputeScheduler, and Prometheus metrics.
pub struct WorkerState {
    pub config: WorkerConfig,
    pub storage: LodStorage,
    pub scheduler: Arc<ComputeScheduler>,
    pub metrics: Arc<WorkerMetrics>,
    pub worlds: DashMap<u32, Arc<WorldContextState>>,
    next_world_ctx_id: AtomicU32,
    auth_keys: RwLock<HashMap<u32, AuthKeyRecord>>,
}

impl WorkerState {
    pub fn new(
        config: WorkerConfig,
        storage: LodStorage,
        scheduler: Arc<ComputeScheduler>,
        metrics: Arc<WorkerMetrics>,
    ) -> Self {
        Self {
            config,
            storage,
            scheduler,
            metrics,
            worlds: DashMap::new(),
            next_world_ctx_id: AtomicU32::new(1),
            auth_keys: RwLock::new(HashMap::new()),
        }
    }

    /// Registers a new dimension context, compiling its `DensityFunction` / `SurfaceRules` /
    /// `BiomeSource` IR into a thread-safe `NoiseChunkEvaluator`, and returns `WorldContextAck`.
    pub fn register_world_context(&self, req: RegisterWorldContext) -> WorldContextAck {
        let world_ctx_id = self.next_world_ctx_id.fetch_add(1, Ordering::Relaxed);
        let palette_hash = compute_palette_hash(&req.block_palette);
        let palette_lookup = WorldContextState::build_palette_lookup(&req.block_palette);
        let block_classifier = PaletteBlockClassifier::from_palette(&req.block_palette);
        let (air_state, lava_state) = WorldContextState::resolve_special_states(&req.block_palette);

        let (evaluator, mode, status_msg) = if req.density_router_ir.is_empty() {
            // Empty IR: allow dev/smoke-test fallback mode
            (
                None,
                WorldContextMode::NoiseOnly,
                format!("registered {} (empty IR fallback)", req.dimension_id),
            )
        } else {
            match NoiseRouterIr::decode(&req.density_router_ir) {
                Ok(router_ir) => {
                    let surface_rule = if req.surface_rules_ir.is_empty() {
                        None
                    } else {
                        let mut slice = req.surface_rules_ir.as_slice();
                        match SurfaceRule::decode(&mut slice) {
                            Ok(rule) => Some(rule),
                            Err(e) => {
                                warn!(
                                    dimension = %req.dimension_id,
                                    error = %e,
                                    "failed to decode SurfaceRules IR; downgrading to NoiseOnly"
                                );
                                None
                            }
                        }
                    };

                    let biome_source = if req.biome_source_ir.is_empty() {
                        None
                    } else {
                        match BiomeSource::decode(&req.biome_source_ir) {
                            Ok(bs) => Some(bs),
                            Err(e) => {
                                warn!(
                                    dimension = %req.dimension_id,
                                    error = %e,
                                    "failed to decode BiomeSource IR; downgrading to NoiseOnly"
                                );
                                None
                            }
                        }
                    };

                    let has_full = surface_rule.is_some() && biome_source.is_some();
                    let wg_config = WorldGenConfig {
                        seed: req.seed,
                        min_y: req.min_y,
                        height: req.height,
                        cell_width: req.cell_width.max(1),
                        cell_height: req.cell_height.max(1),
                        default_block_state: if req.default_block_state == 0 {
                            1
                        } else {
                            req.default_block_state
                        },
                        default_fluid_state: req.default_fluid_state,
                        air_state,
                        lava_state,
                        sea_level: req.sea_level,
                        aquifers_enabled: req.aquifers_enabled,
                        use_legacy_random: req.use_legacy_random,
                        ..WorldGenConfig::default()
                    };

                    match NoiseChunkEvaluator::new(wg_config, &router_ir, surface_rule, biome_source)
                    {
                        Ok(eval) => {
                            let mode = if has_full {
                                WorldContextMode::FullOffload
                            } else {
                                WorldContextMode::NoiseOnly
                            };
                            info!(
                                dimension = %req.dimension_id,
                                ?mode,
                                "compiled production SIMD worldgen pipeline"
                            );
                            (
                                Some(eval),
                                mode,
                                format!("registered {} ({:?})", req.dimension_id, mode),
                            )
                        }
                        Err(e) => {
                            warn!(
                                dimension = %req.dimension_id,
                                error = %e,
                                "failed to compile NoiseRouter IR; marking Unsupported"
                            );
                            return WorldContextAck {
                                world_ctx_id: 0,
                                mode: WorldContextMode::Unsupported,
                                palette_hash,
                                message: format!("IR compile error: {e}"),
                            };
                        }
                    }
                }
                Err(e) => {
                    warn!(
                        dimension = %req.dimension_id,
                        error = %e,
                        "failed to decode NoiseRouter IR; marking Unsupported"
                    );
                    return WorldContextAck {
                        world_ctx_id: 0,
                        mode: WorldContextMode::Unsupported,
                        palette_hash,
                        message: format!("IR decode error: {e}"),
                    };
                }
            }
        };

        let ctx = Arc::new(WorldContextState {
            world_ctx_id,
            dimension_id: req.dimension_id.clone(),
            seed: req.seed,
            min_y: req.min_y,
            height: req.height as i32,
            sea_level: req.sea_level,
            default_block_state: req.default_block_state,
            default_fluid_state: req.default_fluid_state,
            mode,
            palette_hash,
            block_palette: req.block_palette,
            palette_lookup,
            block_classifier,
            evaluator,
        });

        // Evict stale world contexts for the same dimension when the MC server reconnects,
        // keeping worker RSS bounded across server restarts.
        let stale_ids: Vec<u32> = self
            .worlds
            .iter()
            .filter(|entry| entry.value().dimension_id == req.dimension_id)
            .map(|entry| *entry.key())
            .collect();
        for old_id in stale_ids {
            self.worlds.remove(&old_id);
        }

        self.worlds.insert(world_ctx_id, ctx);

        WorldContextAck {
            world_ctx_id,
            mode,
            palette_hash,
            message: status_msg,
        }
    }

    /// Stores a rotated HMAC-SHA256 signing key and prunes expired keys.
    pub fn rotate_auth_key(&self, msg: RotateAuthKey) {
        let now = unix_now_sec();
        let mut guard = self.auth_keys.write();
        guard.insert(
            msg.key_id,
            AuthKeyRecord {
                key_id: msg.key_id,
                secret: msg.secret,
                valid_until_unix_sec: msg.valid_until_unix_sec,
            },
        );
        guard.retain(|_, rec| {
            rec.valid_until_unix_sec
                .saturating_add(self.config.auth.clock_skew_secs)
                >= now
        });
    }

    /// Verifies a Plane B client auth token against rotated HMAC keys and the world's palette hash.
    pub fn verify_client_auth(
        &self,
        token: &[u8],
        client_palette_hash: &[u8; 32],
    ) -> Result<(AuthTokenClaims, [u8; 32]), (mc_proto::ClientAuthStatus, [u8; 32], String)> {
        let now = unix_now_sec().saturating_sub(self.config.auth.clock_skew_secs);
        let keys_guard = self.auth_keys.read();

        let claims = match verify_token(
            token,
            |key_id| keys_guard.get(&key_id).map(|k| k.secret.as_slice()),
            now,
        ) {
            Ok(c) => c,
            Err(TokenError::Expired { .. }) => {
                return Err((
                    mc_proto::ClientAuthStatus::Expired,
                    [0u8; 32],
                    "authentication token expired".to_string(),
                ));
            }
            Err(e) => {
                return Err((
                    mc_proto::ClientAuthStatus::InvalidToken,
                    [0u8; 32],
                    e.to_string(),
                ));
            }
        };
        drop(keys_guard);

        let Some(world) = self.worlds.get(&claims.world_ctx_id) else {
            return Err((
                mc_proto::ClientAuthStatus::InvalidToken,
                [0u8; 32],
                format!("unknown world_ctx_id {}", claims.world_ctx_id),
            ));
        };

        if &world.palette_hash != client_palette_hash {
            return Err((
                mc_proto::ClientAuthStatus::PaletteMismatch,
                world.palette_hash,
                "block palette hash mismatch".to_string(),
            ));
        }

        Ok((claims, world.palette_hash))
    }

    /// Synchronously builds (or rebuilds) a LOD tile on a Rayon compute thread, applying any
    /// persisted `BLOCK_DELTAS`, meshing with `mc-lod`, and storing Zstd-compressed quads in `redb`.
    pub fn build_and_store_lod_tile_sync(
        &self,
        world_ctx_id: u32,
        lod_level: u8,
        tile_x: i32,
        tile_z: i32,
    ) -> Result<(u64, Vec<mc_proto::PackedLodQuad>), String> {
        let lod = LodLevel::new(lod_level)
            .ok_or_else(|| format!("invalid lod_level {lod_level}"))?;
        let world = self
            .worlds
            .get(&world_ctx_id)
            .map(|r| Arc::clone(r.value()))
            .ok_or_else(|| format!("unknown world_ctx_id {world_ctx_id}"))?;

        let key = LodTileKey {
            world_ctx_id,
            lod_level,
            tile_x,
            tile_z,
        };
        let (cx_range, cz_range) = key
            .chunk_bounds()
            .ok_or_else(|| "invalid tile bounds".to_string())?;

        // For LOD 0 (2x2 chunks = 4 chunks), generate full-resolution chunks and downsample.
        // For LOD 1..=4 (16..=1024 chunks per tile), directly sample the 32xHx32 strided grid
        // in O(1) work and memory per tile so 64-128+ chunk distances stay fast on 4-core/8GB hosts.
        let grid = if lod_level == 0 {
            let mut dense_chunks = Vec::with_capacity(
                (cx_range.end - cx_range.start) as usize * (cz_range.end - cz_range.start) as usize,
            );
            for cz in cz_range {
                for cx in cx_range.clone() {
                    let mut chunk = world.generate_chunk_dense(cx, cz, None);
                    if let Ok(deltas) = self.storage.get_chunk_deltas_sync(world_ctx_id, cx, cz) {
                        apply_stored_deltas_to_chunk(&mut chunk, &deltas);
                    }
                    dense_chunks.push(chunk);
                }
            }
            let refs: Vec<&DenseChunkBlocks> = dense_chunks.iter().collect();
            downsample_chunks(
                lod,
                tile_x,
                tile_z,
                world.min_y,
                world.height,
                &refs,
                &world.palette_lookup,
            )
        } else {
            let vs = lod.voxel_size() as u32;
            let span = lod.tile_blocks();
            let origin_x = tile_x * span;
            let origin_z = tile_z * span;

            let (height_voxels, sampled_blocks) = if let Some(eval) = &world.evaluator {
                eval.sample_lod_blocks(vs, origin_x, origin_z)
            } else {
                sample_fallback_lod_blocks(&world, vs, origin_x, origin_z)
            };

            let mut grid = VoxelGrid::new(lod, world.min_y, world.height);
            let grid_h = height_voxels.min(grid.height_voxels);
            for vy in 0..grid_h {
                let y_base = vy * TILE_SIZE_XZ * TILE_SIZE_XZ;
                for vz in 0..TILE_SIZE_XZ {
                    let row_base = y_base + vz * TILE_SIZE_XZ;
                    for vx in 0..TILE_SIZE_XZ {
                        let state_id = sampled_blocks[row_base + vx];
                        let info = world.palette_lookup.get(state_id);
                        if !info.is_air {
                            grid.set(
                                vx,
                                vy,
                                vz,
                                VoxelCell {
                                    state: state_id.min(u16::MAX as u32) as u16,
                                    sky_light: 15,
                                    block_light: 0,
                                    flags: info.to_base_flags(),
                                },
                            );
                        }
                    }
                }
            }

            // Overlay any persisted block deltas within this tile's chunk bounds.
            let vs_i = vs as i32;
            for cz in cz_range {
                for cx in cx_range.clone() {
                    if let Ok(deltas) = self.storage.get_chunk_deltas_sync(world_ctx_id, cx, cz) {
                        for d in &deltas {
                            let rel_x = d.x - origin_x;
                            let rel_z = d.z - origin_z;
                            let rel_y = d.y - world.min_y;
                            if rel_x < 0 || rel_x >= span || rel_z < 0 || rel_z >= span || rel_y < 0
                            {
                                continue;
                            }
                            let vx = (rel_x / vs_i) as usize;
                            let vz = (rel_z / vs_i) as usize;
                            let vy = (rel_y / vs_i) as usize;
                            if vx < TILE_SIZE_XZ && vz < TILE_SIZE_XZ && vy < height_voxels {
                                let info = world.palette_lookup.get(d.block_state_id);
                                let cell = if info.is_air {
                                    VoxelCell::AIR
                                } else {
                                    VoxelCell {
                                        state: d.block_state_id.min(u16::MAX as u32) as u16,
                                        sky_light: 15,
                                        block_light: 0,
                                        flags: info.to_base_flags(),
                                    }
                                };
                                grid.set(vx, vy, vz, cell);
                            }
                        }
                    }
                }
            }

            grid
        };
        let quads = greedy_mesh_grid(&grid);

        let prev_rev = self
            .storage
            .get_tile_revision_sync(world_ctx_id, lod_level, tile_x, tile_z)
            .unwrap_or(None)
            .unwrap_or(0);
        let new_rev = prev_rev.saturating_add(1);

        let raw_u64: Vec<u64> = quads.iter().map(|q| q.0).collect();
        let compressed = compress_quads_u64(&raw_u64, self.config.storage.zstd_level)
            .map_err(|e| e.to_string())?;
        self.storage
            .put_tile_sync(world_ctx_id, lod_level, tile_x, tile_z, new_rev, &compressed)
            .map_err(|e| e.to_string())?;

        self.metrics
            .lod_tiles_built_total
            .fetch_add(1, Ordering::Relaxed);

        Ok((new_rev, quads))
    }
}

fn sample_fallback_lod_blocks(
    world: &WorldContextState,
    voxel_size: u32,
    origin_x: i32,
    origin_z: i32,
) -> (usize, Vec<u32>) {
    let vs = voxel_size.max(1) as i32;
    let half_vs = vs / 2;
    let height_voxels = (world.height as usize).div_ceil(vs as usize).min(512);
    let mut blocks = vec![0u32; TILE_SIZE_XZ * height_voxels * TILE_SIZE_XZ];
    let stone = if world.default_block_state == 0 {
        1
    } else {
        world.default_block_state
    };
    let fluid = world.default_fluid_state;
    let max_y = world.min_y + world.height;
    let seed_f = (world.seed & 0xFFFF) as f64 * 0.001;

    for vz in 0..TILE_SIZE_XZ {
        let wz = (origin_z + (vz as i32) * vs + half_vs) as f64;
        for vx in 0..TILE_SIZE_XZ {
            let wx = (origin_x + (vx as i32) * vs + half_vs) as f64;
            let h1 = ((wx * 0.015 + seed_f).sin() * (wz * 0.015 - seed_f).cos()) * 24.0;
            let h2 = ((wx * 0.05 - wz * 0.04 + seed_f).sin()) * 8.0;
            let surface_y = (world.sea_level as f64 + 6.0 + h1 + h2)
                .round()
                .clamp((world.min_y + 1) as f64, (max_y - 2) as f64)
                as i32;

            for vy in 0..height_voxels {
                let wy = world.min_y + (vy as i32) * vs + half_vs;
                let state = if wy <= surface_y {
                    stone
                } else if fluid != 0 && wy <= world.sea_level {
                    fluid
                } else {
                    0
                };
                if state != 0 {
                    blocks[(vy * TILE_SIZE_XZ + vz) * TILE_SIZE_XZ + vx] = state;
                }
            }
        }
    }

    (height_voxels, blocks)
}

fn apply_stored_deltas_to_chunk(chunk: &mut DenseChunkBlocks, deltas: &[StoredBlockDelta]) {
    let origin_x = chunk.chunk_x * 16;
    let origin_z = chunk.chunk_z * 16;
    for d in deltas {
        let lx = d.x - origin_x;
        let lz = d.z - origin_z;
        if (0..16).contains(&lx) && (0..16).contains(&lz) {
            chunk.set_block(lx as usize, d.y, lz as usize, d.block_state_id);
        }
    }
}

pub fn unix_now_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mc_proto::BiomePaletteEntry;

    fn make_test_state(db_name: &str) -> WorkerState {
        let tmp = std::env::temp_dir().join(format!(
            "farlight_worker_test_{}_{}.redb",
            db_name,
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        let storage = LodStorage::open(&tmp).expect("open temp redb");
        let metrics = Arc::new(WorkerMetrics::new());
        let scheduler = Arc::new(ComputeScheduler::new(2, Arc::clone(&metrics)).unwrap());
        WorkerState::new(WorkerConfig::default(), storage, scheduler, metrics)
    }

    fn encode_minimal_router_ir() -> Vec<u8> {
        let router = NoiseRouterIr {
            noises: Vec::new(),
            nodes: vec![
                mc_worldgen_ir::DensityNode::Constant(0.0),
                mc_worldgen_ir::DensityNode::YClampedGradient {
                    from_y: -64,
                    to_y: 320,
                    from_value: 1.0,
                    to_value: -1.0,
                },
            ],
            barrier: 0,
            fluid_level_floodedness: 0,
            fluid_level_spread: 0,
            lava: 0,
            temperature: 0,
            vegetation: 0,
            continents: 0,
            erosion: 0,
            depth: 0,
            ridges: 0,
            initial_density_without_jaggedness: 1,
            final_density: 1,
            vein_toggle: 0,
            vein_ridged: 0,
            vein_gap: 0,
        };
        let mut buf = bytes::BytesMut::new();
        router.encode(&mut buf);
        buf.to_vec()
    }

    fn encode_minimal_surface_rule_ir() -> Vec<u8> {
        let rule = SurfaceRule::Block(2);
        let mut buf = bytes::BytesMut::new();
        rule.encode(&mut buf);
        buf.to_vec()
    }

    fn encode_minimal_biome_source_ir() -> Vec<u8> {
        use mc_biome::{ClimateParameter, ClimateRTree, ParameterPoint};
        let p = ClimateParameter::span(-1.0, 1.0);
        let zero = ClimateParameter::point(0.0);
        let point = ParameterPoint {
            params: [p, p, p, p, p, p, zero],
            biome_id: 1,
        };
        let tree = ClimateRTree::build(vec![point]).expect("build rtree");
        let source = BiomeSource::MultiNoise(tree);
        let mut buf = bytes::BytesMut::new();
        source.encode(&mut buf);
        buf.to_vec()
    }

    fn sample_block_palette() -> Vec<BlockPaletteEntry> {
        vec![
            BlockPaletteEntry {
                state_id: 0,
                name: "minecraft:air".to_string(),
                flags: BLOCK_FLAG_AIR,
            },
            BlockPaletteEntry {
                state_id: 1,
                name: "minecraft:stone".to_string(),
                flags: 0,
            },
            BlockPaletteEntry {
                state_id: 2,
                name: "minecraft:grass_block".to_string(),
                flags: 0,
            },
            BlockPaletteEntry {
                state_id: 9,
                name: "minecraft:water".to_string(),
                flags: BLOCK_FLAG_FLUID,
            },
        ]
    }

    #[test]
    fn test_production_worldgen_simd_and_chunk_packer_pipeline() {
        let state = make_test_state("simd_pack");
        let ack = state.register_world_context(RegisterWorldContext {
            dimension_id: "minecraft:overworld".to_string(),
            seed: 42,
            min_y: -64,
            height: 384,
            cell_width: 4,
            cell_height: 8,
            sea_level: 63,
            aquifers_enabled: true,
            use_legacy_random: false,
            default_block_state: 1,
            default_fluid_state: 9,
            density_router_ir: encode_minimal_router_ir(),
            biome_source_ir: encode_minimal_biome_source_ir(),
            surface_rules_ir: encode_minimal_surface_rule_ir(),
            block_palette: sample_block_palette(),
            biome_palette: vec![BiomePaletteEntry {
                biome_id: 1,
                name: "minecraft:plains".to_string(),
            }],
        });

        assert_eq!(ack.mode, WorldContextMode::FullOffload);
        assert!(ack.world_ctx_id > 0);

        let ctx = state.worlds.get(&ack.world_ctx_id).unwrap();
        assert!(ctx.evaluator.is_some());

        let payload = ctx.generate_and_pack_chunk(0, 0, None);
        assert_eq!(payload.world_ctx_id, ack.world_ctx_id);
        assert!(payload.biome_included);
        assert_eq!(payload.sections.len(), 24);
        assert!(!payload.heightmap_world_surface_wg.is_empty());
        assert!(payload.sections.iter().any(|s| s.is_empty == 0 && s.non_empty_block_count > 0));
    }

    #[test]
    fn test_lod_tile_build_uses_simd_evaluator_and_persists_in_redb() {
        let state = make_test_state("simd_lod");
        let ack = state.register_world_context(RegisterWorldContext {
            dimension_id: "minecraft:overworld".to_string(),
            seed: 12345,
            min_y: -64,
            height: 384,
            cell_width: 4,
            cell_height: 8,
            sea_level: 63,
            aquifers_enabled: true,
            use_legacy_random: false,
            default_block_state: 1,
            default_fluid_state: 9,
            density_router_ir: encode_minimal_router_ir(),
            biome_source_ir: encode_minimal_biome_source_ir(),
            surface_rules_ir: encode_minimal_surface_rule_ir(),
            block_palette: sample_block_palette(),
            biome_palette: vec![BiomePaletteEntry {
                biome_id: 1,
                name: "minecraft:plains".to_string(),
            }],
        });

        let (rev, quads) = state
            .build_and_store_lod_tile_sync(ack.world_ctx_id, 0, 0, 0)
            .expect("build LOD 0 tile");
        assert_eq!(rev, 1);
        assert!(!quads.is_empty());

        let stored = state
            .storage
            .get_tile_sync(ack.world_ctx_id, 0, 0, 0)
            .expect("read tile from redb")
            .expect("tile present");
        assert_eq!(stored.revision, 1);
        assert!(!stored.compressed_quads.is_empty());
    }

    #[test]
    fn test_corrupt_ir_returns_unsupported_mode() {
        let state = make_test_state("corrupt_ir");
        let ack = state.register_world_context(RegisterWorldContext {
            dimension_id: "custom:broken_dim".to_string(),
            seed: 1,
            min_y: -64,
            height: 384,
            cell_width: 4,
            cell_height: 8,
            sea_level: 63,
            aquifers_enabled: true,
            use_legacy_random: false,
            default_block_state: 1,
            default_fluid_state: 9,
            density_router_ir: vec![0xFF, 0xFF, 0xFF],
            biome_source_ir: Vec::new(),
            surface_rules_ir: Vec::new(),
            block_palette: sample_block_palette(),
            biome_palette: Vec::new(),
        });

        assert_eq!(ack.mode, WorldContextMode::Unsupported);
        assert_eq!(ack.world_ctx_id, 0);
    }

    #[test]
    fn test_strided_lod2_and_lod3_tiles_build_fast() {
        let state = make_test_state("strided_lod");
        let ack = state.register_world_context(RegisterWorldContext {
            dimension_id: "minecraft:overworld".to_string(),
            seed: 42,
            min_y: -64,
            height: 384,
            cell_width: 4,
            cell_height: 8,
            sea_level: 63,
            aquifers_enabled: true,
            use_legacy_random: false,
            default_block_state: 1,
            default_fluid_state: 9,
            density_router_ir: encode_minimal_router_ir(),
            biome_source_ir: encode_minimal_biome_source_ir(),
            surface_rules_ir: encode_minimal_surface_rule_ir(),
            block_palette: sample_block_palette(),
            biome_palette: vec![BiomePaletteEntry {
                biome_id: 1,
                name: "minecraft:plains".to_string(),
            }],
        });

        let (rev2, quads2) = state
            .build_and_store_lod_tile_sync(ack.world_ctx_id, 2, 1, -1)
            .expect("build LOD 2 tile (8x8 = 64 chunks)");
        assert_eq!(rev2, 1);
        assert!(!quads2.is_empty());

        let (rev3, quads3) = state
            .build_and_store_lod_tile_sync(ack.world_ctx_id, 3, 0, 1)
            .expect("build LOD 3 tile (16x16 = 256 chunks)");
        assert_eq!(rev3, 1);
        assert!(!quads3.is_empty());
    }

    #[test]
    fn test_resolve_special_states_picks_source_lava_not_cauldron() {
        let palette = vec![
            BlockPaletteEntry { state_id: 0, name: "minecraft:air".to_string(), flags: BLOCK_FLAG_AIR },
            BlockPaletteEntry { state_id: 70, name: "minecraft:lava[level=0]".to_string(), flags: BLOCK_FLAG_FLUID },
            BlockPaletteEntry { state_id: 85, name: "minecraft:lava[level=15]".to_string(), flags: BLOCK_FLAG_FLUID },
            BlockPaletteEntry { state_id: 500, name: "minecraft:lava_cauldron".to_string(), flags: 0 },
        ];
        let (air, lava) = WorldContextState::resolve_special_states(&palette);
        assert_eq!(air, 0);
        assert_eq!(lava, 70, "must select minecraft:lava[level=0] source block, never lava_cauldron");
    }
}
