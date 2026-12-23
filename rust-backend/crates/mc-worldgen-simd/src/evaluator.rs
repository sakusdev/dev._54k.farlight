//! SoA batch SIMD `NoiseChunkEvaluator` generating `16 x height x 16` block states,
//! optional `4 x (height/4) x 4` quart biomes, and applying declarative `SurfaceRules`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use mc_biome::{BiomeSource, TargetPoint};
use mc_rng::{
    clamped_map, floor_div, lerp3, AnyPositionalFactory, AnyRandom, LegacyRandomSource,
    PositionalRandomFactory, RandomSource,
};
use mc_worldgen_ir::{
    compile_router, CaveSurface, CellFastPath, CompiledRouter, IrError, NoiseRouterIr, Op,
    SplineNode, SurfaceCondition, SurfaceRule,
};
use wide::f64x4;

use crate::aquifer::{AquiferSampler, DisabledAquifer, NoiseBasedAquifer};
use crate::perlin::{BlendedNoise, EndIslandDensity, NormalNoise};

/// 16,384-entry lock-free direct-mapped cache (128 KB, L2-resident) shared across all Rayon
/// compute threads for deterministic `(quart_x, quart_z) -> (prelim_y, erosion_deep_dark_candidate)`.
const PRELIM_CACHE_LEN: usize = 16_384;
const PRELIM_CACHE_MASK: usize = PRELIM_CACHE_LEN - 1;

struct LockFreePrelimCache {
    slots: Box<[AtomicU64]>,
}

impl LockFreePrelimCache {
    fn new() -> Self {
        let slots: Vec<AtomicU64> = (0..PRELIM_CACHE_LEN).map(|_| AtomicU64::new(0)).collect();
        Self {
            slots: slots.into_boxed_slice(),
        }
    }

    #[inline]
    fn slot_index(qx: i32, qz: i32) -> usize {
        let h = (qx as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (qz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((h ^ (h >> 29)) as usize) & PRELIM_CACHE_MASK
    }

    #[inline]
    fn get(&self, qx: i32, qz: i32) -> Option<(i32, bool)> {
        if !(-8_388_608..8_388_608).contains(&qx) || !(-8_388_608..8_388_608).contains(&qz) {
            return None;
        }
        let raw = self.slots[Self::slot_index(qx, qz)].load(Ordering::Relaxed);
        if (raw >> 63) == 0 {
            return None;
        }
        let tag_qx = (((raw as i64) << 40) >> 40) as i32;
        let tag_qz = ((((raw >> 24) as i64) << 40) >> 40) as i32;
        if tag_qx != qx || tag_qz != qz {
            return None;
        }
        let prelim_y = (((raw >> 48) & 0x3FFF) as i32) - 8192;
        let erosion_candidate = ((raw >> 62) & 1) != 0;
        Some((prelim_y, erosion_candidate))
    }

    #[inline]
    fn put(&self, qx: i32, qz: i32, prelim_y: i32, erosion_candidate: bool) {
        if !(-8_388_608..8_388_608).contains(&qx)
            || !(-8_388_608..8_388_608).contains(&qz)
            || !(-8192..8192).contains(&prelim_y)
        {
            return;
        }
        let packed = ((qx as u64) & 0xFF_FFFF)
            | (((qz as u64) & 0xFF_FFFF) << 24)
            | ((((prelim_y + 8192) as u64) & 0x3FFF) << 48)
            | ((u64::from(erosion_candidate)) << 62)
            | (1u64 << 63);
        self.slots[Self::slot_index(qx, qz)].store(packed, Ordering::Relaxed);
    }
}

/// Dimension-level generation settings synced from `RegisterWorldContext`.
#[derive(Debug, Clone)]
pub struct WorldGenConfig {
    pub seed: i64,
    pub min_y: i32,
    pub height: u32,
    pub cell_width: u32,
    pub cell_height: u32,
    pub default_block_state: u32,
    pub default_fluid_state: u32,
    pub air_state: u32,
    pub lava_state: u32,
    pub sea_level: i32,
    pub aquifers_enabled: bool,
    pub use_legacy_random: bool,
    pub terracotta_bands: [u32; 64],
}

impl Default for WorldGenConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            min_y: -64,
            height: 384,
            cell_width: 4,
            cell_height: 8,
            default_block_state: 1, // stone
            default_fluid_state: 9, // water
            air_state: 0,
            lava_state: 11,
            sea_level: 63,
            aquifers_enabled: true,
            use_legacy_random: false,
            terracotta_bands: [1; 64],
        }
    }
}

/// Output of generating a single 16x(height)x16 chunk.
#[derive(Debug, Clone)]
pub struct GeneratedChunk {
    pub chunk_x: i32,
    pub chunk_z: i32,
    /// Flat `16 * height * 16` array in Y-Z-X order: `((rel_y << 4) | z) << 4 | x`.
    pub blocks: Vec<u32>,
    /// Flat `4 * (height / 4) * 4` quart biome array in Y-Z-X order: `((qy << 2) | qz) << 2 | qx`.
    pub biomes: Vec<u32>,
}

/// Compiled, thread-safe (`Send + Sync`) chunk terrain generator for a single world context.
pub struct NoiseChunkEvaluator {
    pub config: WorldGenConfig,
    router: CompiledRouter,
    noises: Vec<NormalNoise>,
    blended_noises: Vec<Option<BlendedNoise>>,
    surface_rule: Option<SurfaceRule>,
    biome_source: Option<BiomeSource>,
    positional_random: AnyPositionalFactory,
    aquifer_random: AnyPositionalFactory,
    surface_depth_noise: NormalNoise,
    end_islands: EndIslandDensity,
    prelim_cache: LockFreePrelimCache,
}

impl NoiseChunkEvaluator {
    pub fn new(
        config: WorldGenConfig,
        router_ir: &NoiseRouterIr,
        surface_rule: Option<SurfaceRule>,
        biome_source: Option<BiomeSource>,
    ) -> Result<Self, IrError> {
        let router = compile_router(router_ir)?;
        let positional_random =
            AnyPositionalFactory::from_world_seed(config.seed, config.use_legacy_random);
        // Vanilla RandomState: aquiferRandom = this.random.fromHashOf("minecraft:aquifer").forkPositional()
        let aquifer_random = positional_random
            .from_hash_of("minecraft:aquifer")
            .fork_positional();

        let mut noises = Vec::with_capacity(router_ir.noises.len());
        for (name, params) in &router_ir.noises {
            noises.push(NormalNoise::create(params, &positional_random, name));
        }

        let mut blended_noises = Vec::with_capacity(router.program.instructions.len());
        for inst in &router.program.instructions {
            match inst.op {
                Op::BlendedNoise {
                    xz_scale,
                    y_scale,
                    xz_factor,
                    y_factor,
                    smear_scale_multiplier,
                } => {
                    // Vanilla RandomState: legacy random (Nether/End) seeds BlendedNoise with
                    // `new LegacyRandomSource(worldSeed)`; modern (Overworld) uses
                    // `this.random.fromHashOf("minecraft:terrain")`.
                    let mut rng = if config.use_legacy_random {
                        AnyRandom::Legacy(LegacyRandomSource::new(config.seed))
                    } else {
                        positional_random.from_hash_of("minecraft:terrain")
                    };
                    blended_noises.push(Some(BlendedNoise::new(
                        &mut rng,
                        xz_scale,
                        y_scale,
                        xz_factor,
                        y_factor,
                        smear_scale_multiplier,
                    )));
                }
                _ => blended_noises.push(None),
            }
        }

        let surface_params = mc_worldgen_ir::NoiseParameters {
            first_octave: -6,
            amplitudes: vec![1.0, 1.0, 1.0],
        };
        let surface_depth_noise =
            NormalNoise::create(&surface_params, &positional_random, "minecraft:surface");
        let end_islands = EndIslandDensity::new(config.seed);

        Ok(Self {
            config,
            router,
            noises,
            blended_noises,
            surface_rule,
            biome_source,
            positional_random,
            aquifer_random,
            surface_depth_noise,
            end_islands,
            prelim_cache: LockFreePrelimCache::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_inst_4x(
        &self,
        i: usize,
        xs: [i32; 4],
        ys: [i32; 4],
        zs: [i32; 4],
        vx: f64x4,
        vy: f64x4,
        vz: f64x4,
        regs: &mut [f64x4],
    ) {
        let inst = &self.router.program.instructions[i];
        regs[i] = match &inst.op {
            Op::Constant(c) => f64x4::splat(*c),
            Op::Noise {
                noise_idx,
                xz_scale,
                y_scale,
            } => {
                let n = &self.noises[*noise_idx as usize];
                n.get_value_4x(
                    vx * f64x4::splat(*xz_scale),
                    vy * f64x4::splat(*y_scale),
                    vz * f64x4::splat(*xz_scale),
                )
            }
            Op::ShiftedNoise {
                shift_x,
                shift_y,
                shift_z,
                xz_scale,
                y_scale,
                noise_idx,
            } => {
                let n = &self.noises[*noise_idx as usize];
                let sx = vx * f64x4::splat(*xz_scale) + regs[*shift_x as usize];
                let sy = vy * f64x4::splat(*y_scale) + regs[*shift_y as usize];
                let sz = vz * f64x4::splat(*xz_scale) + regs[*shift_z as usize];
                n.get_value_4x(sx, sy, sz)
            }
            Op::ShiftA { noise_idx } => {
                let n = &self.noises[*noise_idx as usize];
                let q = f64x4::splat(0.25);
                n.get_value_4x(vx * q, f64x4::splat(0.0), vz * q) * f64x4::splat(4.0)
            }
            Op::ShiftB { noise_idx } => {
                let n = &self.noises[*noise_idx as usize];
                let q = f64x4::splat(0.25);
                n.get_value_4x(vz * q, vx * q, f64x4::splat(0.0)) * f64x4::splat(4.0)
            }
            Op::Shift { noise_idx } => {
                let n = &self.noises[*noise_idx as usize];
                let q = f64x4::splat(0.25);
                n.get_value_4x(vx * q, vy * q, vz * q) * f64x4::splat(4.0)
            }
            Op::Add(a, b) => regs[*a as usize] + regs[*b as usize],
            Op::Mul(a, b) => regs[*a as usize] * regs[*b as usize],
            Op::Min(a, b) => regs[*a as usize].min(regs[*b as usize]),
            Op::Max(a, b) => regs[*a as usize].max(regs[*b as usize]),
            Op::Clamp { input, min, max } => regs[*input as usize]
                .max(f64x4::splat(*min))
                .min(f64x4::splat(*max)),
            Op::Abs(a) => regs[*a as usize].abs(),
            Op::Square(a) => {
                let v = regs[*a as usize];
                v * v
            }
            Op::Cube(a) => {
                let v = regs[*a as usize];
                v * v * v
            }
            Op::HalfNegative(a) => {
                let arr = regs[*a as usize].to_array();
                f64x4::new([
                    if arr[0] > 0.0 { arr[0] } else { arr[0] * 0.5 },
                    if arr[1] > 0.0 { arr[1] } else { arr[1] * 0.5 },
                    if arr[2] > 0.0 { arr[2] } else { arr[2] * 0.5 },
                    if arr[3] > 0.0 { arr[3] } else { arr[3] * 0.5 },
                ])
            }
            Op::QuarterNegative(a) => {
                let arr = regs[*a as usize].to_array();
                f64x4::new([
                    if arr[0] > 0.0 { arr[0] } else { arr[0] * 0.25 },
                    if arr[1] > 0.0 { arr[1] } else { arr[1] * 0.25 },
                    if arr[2] > 0.0 { arr[2] } else { arr[2] * 0.25 },
                    if arr[3] > 0.0 { arr[3] } else { arr[3] * 0.25 },
                ])
            }
            Op::Squeeze(a) => {
                let c = regs[*a as usize]
                    .max(f64x4::splat(-1.0))
                    .min(f64x4::splat(1.0));
                c / f64x4::splat(2.0) - (c * c * c) / f64x4::splat(24.0)
            }
            Op::YClampedGradient {
                from_y,
                to_y,
                from_value,
                to_value,
            } => f64x4::new([
                clamped_map(
                    ys[0] as f64,
                    *from_y as f64,
                    *to_y as f64,
                    *from_value,
                    *to_value,
                ),
                clamped_map(
                    ys[1] as f64,
                    *from_y as f64,
                    *to_y as f64,
                    *from_value,
                    *to_value,
                ),
                clamped_map(
                    ys[2] as f64,
                    *from_y as f64,
                    *to_y as f64,
                    *from_value,
                    *to_value,
                ),
                clamped_map(
                    ys[3] as f64,
                    *from_y as f64,
                    *to_y as f64,
                    *from_value,
                    *to_value,
                ),
            ]),
            Op::WeirdScaledSampler {
                input,
                noise_idx,
                rarity_type,
            } => {
                let in_arr = regs[*input as usize].to_array();
                let scales = f64x4::new([
                    rarity_type.map(in_arr[0]),
                    rarity_type.map(in_arr[1]),
                    rarity_type.map(in_arr[2]),
                    rarity_type.map(in_arr[3]),
                ]);
                let n = &self.noises[*noise_idx as usize];
                scales * n.get_value_4x(vx / scales, vy / scales, vz / scales).abs()
            }
            Op::RangeChoice {
                input,
                min_inclusive,
                max_exclusive,
                when_in_range,
                when_out_of_range,
            } => {
                let inp = regs[*input as usize].to_array();
                let a = regs[*when_in_range as usize].to_array();
                let b = regs[*when_out_of_range as usize].to_array();
                let mut out = [0.0; 4];
                for l in 0..4 {
                    out[l] = if inp[l] >= *min_inclusive && inp[l] < *max_exclusive {
                        a[l]
                    } else {
                        b[l]
                    };
                }
                f64x4::new(out)
            }
            Op::Spline(sp) => {
                let mut out = [0.0; 4];
                for (l, slot) in out.iter_mut().enumerate() {
                    *slot = eval_spline_lane(sp, regs, l) as f64;
                }
                f64x4::new(out)
            }
            Op::BlendedNoise { .. } => {
                let bn = self.blended_noises[i].as_ref().unwrap();
                bn.compute_4x(xs, ys, zs)
            }
            Op::EndIslands => f64x4::new([
                self.end_islands.compute(xs[0], zs[0]),
                self.end_islands.compute(xs[1], zs[1]),
                self.end_islands.compute(xs[2], zs[2]),
                self.end_islands.compute(xs[3], zs[3]),
            ]),
            Op::BlendAlpha => f64x4::splat(1.0),
            Op::BlendOffset => f64x4::splat(0.0),
            Op::BlendDensity(a) | Op::Interpolated(a) => regs[*a as usize],
        };
    }

    /// Evaluates a selected subset of bytecode instructions (in topological order) at 4 coordinates.
    #[inline]
    pub fn eval_ops_4x(
        &self,
        ops: &[u32],
        xs: [i32; 4],
        ys: [i32; 4],
        zs: [i32; 4],
        regs: &mut [f64x4],
    ) {
        let vx = f64x4::new([xs[0] as f64, xs[1] as f64, xs[2] as f64, xs[3] as f64]);
        let vy = f64x4::new([ys[0] as f64, ys[1] as f64, ys[2] as f64, ys[3] as f64]);
        let vz = f64x4::new([zs[0] as f64, zs[1] as f64, zs[2] as f64, zs[3] as f64]);
        for &r in ops {
            self.eval_inst_4x(r as usize, xs, ys, zs, vx, vy, vz, regs);
        }
    }

    /// Evaluates the full compiled bytecode program at 4 world coordinates simultaneously via `f64x4`.
    pub fn eval_program_4x(
        &self,
        xs: [i32; 4],
        ys: [i32; 4],
        zs: [i32; 4],
        regs: &mut [f64x4],
    ) {
        let vx = f64x4::new([xs[0] as f64, xs[1] as f64, xs[2] as f64, xs[3] as f64]);
        let vy = f64x4::new([ys[0] as f64, ys[1] as f64, ys[2] as f64, ys[3] as f64]);
        let vz = f64x4::new([zs[0] as f64, zs[1] as f64, zs[2] as f64, zs[3] as f64]);
        for i in 0..self.router.program.instructions.len() {
            self.eval_inst_4x(i, xs, ys, zs, vx, vy, vz, regs);
        }
    }

    /// Evaluates a selected subset of instructions at a single scalar coordinate `(x, y, z)`.
    #[inline]
    fn eval_ops_scalar(&self, ops: &[u32], x: i32, y: i32, z: i32, regs: &mut [f64]) {
        let fx = x as f64;
        let fy = y as f64;
        let fz = z as f64;
        for &r in ops {
            let i = r as usize;
            let inst = &self.router.program.instructions[i];
            regs[i] = match &inst.op {
                Op::Constant(c) => *c,
                Op::Noise {
                    noise_idx,
                    xz_scale,
                    y_scale,
                } => self.noises[*noise_idx as usize].get_value(
                    fx * *xz_scale,
                    fy * *y_scale,
                    fz * *xz_scale,
                ),
                Op::ShiftedNoise {
                    shift_x,
                    shift_y,
                    shift_z,
                    xz_scale,
                    y_scale,
                    noise_idx,
                } => self.noises[*noise_idx as usize].get_value(
                    fx * *xz_scale + regs[*shift_x as usize],
                    fy * *y_scale + regs[*shift_y as usize],
                    fz * *xz_scale + regs[*shift_z as usize],
                ),
                Op::ShiftA { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(fx * 0.25, 0.0, fz * 0.25) * 4.0
                }
                Op::ShiftB { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(fz * 0.25, fx * 0.25, 0.0) * 4.0
                }
                Op::Shift { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(fx * 0.25, fy * 0.25, fz * 0.25)
                        * 4.0
                }
                Op::Add(a, b) => regs[*a as usize] + regs[*b as usize],
                Op::Mul(a, b) => regs[*a as usize] * regs[*b as usize],
                Op::Min(a, b) => regs[*a as usize].min(regs[*b as usize]),
                Op::Max(a, b) => regs[*a as usize].max(regs[*b as usize]),
                Op::Clamp { input, min, max } => regs[*input as usize].clamp(*min, *max),
                Op::Abs(a) => regs[*a as usize].abs(),
                Op::Square(a) => {
                    let v = regs[*a as usize];
                    v * v
                }
                Op::Cube(a) => {
                    let v = regs[*a as usize];
                    v * v * v
                }
                Op::HalfNegative(a) => {
                    let v = regs[*a as usize];
                    if v > 0.0 {
                        v
                    } else {
                        v * 0.5
                    }
                }
                Op::QuarterNegative(a) => {
                    let v = regs[*a as usize];
                    if v > 0.0 {
                        v
                    } else {
                        v * 0.25
                    }
                }
                Op::Squeeze(a) => {
                    let c = regs[*a as usize].clamp(-1.0, 1.0);
                    c / 2.0 - (c * c * c) / 24.0
                }
                Op::YClampedGradient {
                    from_y,
                    to_y,
                    from_value,
                    to_value,
                } => clamped_map(fy, *from_y as f64, *to_y as f64, *from_value, *to_value),
                Op::WeirdScaledSampler {
                    input,
                    noise_idx,
                    rarity_type,
                } => {
                    let scale = rarity_type.map(regs[*input as usize]);
                    scale
                        * self.noises[*noise_idx as usize]
                            .get_value(fx / scale, fy / scale, fz / scale)
                            .abs()
                }
                Op::RangeChoice {
                    input,
                    min_inclusive,
                    max_exclusive,
                    when_in_range,
                    when_out_of_range,
                } => {
                    let v = regs[*input as usize];
                    if v >= *min_inclusive && v < *max_exclusive {
                        regs[*when_in_range as usize]
                    } else {
                        regs[*when_out_of_range as usize]
                    }
                }
                Op::Spline(sp) => eval_spline_scalar(sp, regs) as f64,
                Op::BlendedNoise { .. } => self.blended_noises[i].as_ref().unwrap().compute(x, y, z),
                Op::EndIslands => self.end_islands.compute(x, z),
                Op::BlendAlpha => 1.0,
                Op::BlendOffset => 0.0,
                Op::BlendDensity(a) | Op::Interpolated(a) => regs[*a as usize],
            };
        }
    }

    /// Demand-driven per-block evaluator for post-`Interpolated` operations (e.g. `mul(0.64)`,
    /// `squeeze`, `noodle` `range_choice`/`min`). Trilinearly interpolates every `Op::Interpolated`
    /// boundary from its precomputed cell-corner grid and short-circuits untaken `RangeChoice`
    /// branches (~95% of blocks skip noodle thickness/ridge interpolation).
    #[allow(clippy::too_many_arguments)]
    fn eval_post_interp_scalar(
        &self,
        reg: u32,
        wx: i32,
        wy: i32,
        wz: i32,
        dx: f64,
        dy: f64,
        dz: f64,
        corners: &[usize; 8],
        interp_grids: &[Vec<f64>],
        cache_vals: &mut [f64],
        cache_stamps: &mut [u32],
        stamp: u32,
    ) -> f64 {
        let idx = reg as usize;
        if cache_stamps[idx] == stamp {
            return cache_vals[idx];
        }

        let val = if let Some(slot) = self.router.interp_slot_of_reg[idx] {
            let g = &interp_grids[slot];
            lerp3(
                dx,
                dy,
                dz,
                g[corners[0]],
                g[corners[1]],
                g[corners[2]],
                g[corners[3]],
                g[corners[4]],
                g[corners[5]],
                g[corners[6]],
                g[corners[7]],
            )
        } else {
            let inst = &self.router.program.instructions[idx];
            match &inst.op {
                Op::Constant(c) => *c,
                Op::BlendAlpha => 1.0,
                Op::BlendOffset => 0.0,
                Op::Add(a, b) => {
                    let va = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    let vb = self.eval_post_interp_scalar(
                        *b, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    va + vb
                }
                Op::Mul(a, b) => {
                    let va = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    let vb = self.eval_post_interp_scalar(
                        *b, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    va * vb
                }
                Op::Min(a, b) => {
                    let va = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    let vb = self.eval_post_interp_scalar(
                        *b, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    va.min(vb)
                }
                Op::Max(a, b) => {
                    let va = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    let vb = self.eval_post_interp_scalar(
                        *b, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    va.max(vb)
                }
                Op::Clamp { input, min, max } => {
                    let v = self.eval_post_interp_scalar(
                        *input, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                        cache_stamps, stamp,
                    );
                    v.clamp(*min, *max)
                }
                Op::Abs(a) => self
                    .eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    )
                    .abs(),
                Op::Square(a) => {
                    let v = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    v * v
                }
                Op::Cube(a) => {
                    let v = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    v * v * v
                }
                Op::HalfNegative(a) => {
                    let v = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    if v > 0.0 {
                        v
                    } else {
                        v * 0.5
                    }
                }
                Op::QuarterNegative(a) => {
                    let v = self.eval_post_interp_scalar(
                        *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                        stamp,
                    );
                    if v > 0.0 {
                        v
                    } else {
                        v * 0.25
                    }
                }
                Op::Squeeze(a) => {
                    let c = self
                        .eval_post_interp_scalar(
                            *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                            cache_stamps, stamp,
                        )
                        .clamp(-1.0, 1.0);
                    c / 2.0 - (c * c * c) / 24.0
                }
                Op::RangeChoice {
                    input,
                    min_inclusive,
                    max_exclusive,
                    when_in_range,
                    when_out_of_range,
                } => {
                    let v = self.eval_post_interp_scalar(
                        *input, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                        cache_stamps, stamp,
                    );
                    if v >= *min_inclusive && v < *max_exclusive {
                        self.eval_post_interp_scalar(
                            *when_in_range,
                            wx,
                            wy,
                            wz,
                            dx,
                            dy,
                            dz,
                            corners,
                            interp_grids,
                            cache_vals,
                            cache_stamps,
                            stamp,
                        )
                    } else {
                        self.eval_post_interp_scalar(
                            *when_out_of_range,
                            wx,
                            wy,
                            wz,
                            dx,
                            dy,
                            dz,
                            corners,
                            interp_grids,
                            cache_vals,
                            cache_stamps,
                            stamp,
                        )
                    }
                }
                Op::YClampedGradient {
                    from_y,
                    to_y,
                    from_value,
                    to_value,
                } => clamped_map(
                    wy as f64,
                    *from_y as f64,
                    *to_y as f64,
                    *from_value,
                    *to_value,
                ),
                Op::BlendDensity(a) | Op::Interpolated(a) => self.eval_post_interp_scalar(
                    *a, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                    stamp,
                ),
                Op::Noise {
                    noise_idx,
                    xz_scale,
                    y_scale,
                } => self.noises[*noise_idx as usize].get_value(
                    (wx as f64) * *xz_scale,
                    (wy as f64) * *y_scale,
                    (wz as f64) * *xz_scale,
                ),
                Op::ShiftedNoise {
                    shift_x,
                    shift_y,
                    shift_z,
                    xz_scale,
                    y_scale,
                    noise_idx,
                } => {
                    let sx = (wx as f64) * *xz_scale
                        + self.eval_post_interp_scalar(
                            *shift_x, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                            cache_stamps, stamp,
                        );
                    let sy = (wy as f64) * *y_scale
                        + self.eval_post_interp_scalar(
                            *shift_y, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                            cache_stamps, stamp,
                        );
                    let sz = (wz as f64) * *xz_scale
                        + self.eval_post_interp_scalar(
                            *shift_z, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                            cache_stamps, stamp,
                        );
                    self.noises[*noise_idx as usize].get_value(sx, sy, sz)
                }
                Op::ShiftA { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(
                        (wx as f64) * 0.25,
                        0.0,
                        (wz as f64) * 0.25,
                    ) * 4.0
                }
                Op::ShiftB { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(
                        (wz as f64) * 0.25,
                        (wx as f64) * 0.25,
                        0.0,
                    ) * 4.0
                }
                Op::Shift { noise_idx } => {
                    self.noises[*noise_idx as usize].get_value(
                        (wx as f64) * 0.25,
                        (wy as f64) * 0.25,
                        (wz as f64) * 0.25,
                    ) * 4.0
                }
                Op::WeirdScaledSampler {
                    input,
                    noise_idx,
                    rarity_type,
                } => {
                    let inp = self.eval_post_interp_scalar(
                        *input, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals,
                        cache_stamps, stamp,
                    );
                    let scale = rarity_type.map(inp);
                    scale
                        * self.noises[*noise_idx as usize]
                            .get_value(
                                (wx as f64) / scale,
                                (wy as f64) / scale,
                                (wz as f64) / scale,
                            )
                            .abs()
                }
                Op::Spline(sp) => self.eval_post_interp_spline(
                    sp, wx, wy, wz, dx, dy, dz, corners, interp_grids, cache_vals, cache_stamps,
                    stamp,
                ) as f64,
                Op::BlendedNoise { .. } => {
                    self.blended_noises[idx].as_ref().unwrap().compute(wx, wy, wz)
                }
                Op::EndIslands => self.end_islands.compute(wx, wz),
            }
        };

        cache_vals[idx] = val;
        cache_stamps[idx] = stamp;
        val
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_post_interp_spline(
        &self,
        sp: &SplineNode,
        wx: i32,
        wy: i32,
        wz: i32,
        dx: f64,
        dy: f64,
        dz: f64,
        corners: &[usize; 8],
        interp_grids: &[Vec<f64>],
        cache_vals: &mut [f64],
        cache_stamps: &mut [u32],
        stamp: u32,
    ) -> f32 {
        match sp {
            SplineNode::Constant(v) => *v,
            SplineNode::Multipoint { coordinate, points } => {
                if points.is_empty() {
                    return 0.0;
                }
                let c = self.eval_post_interp_scalar(
                    *coordinate,
                    wx,
                    wy,
                    wz,
                    dx,
                    dy,
                    dz,
                    corners,
                    interp_grids,
                    cache_vals,
                    cache_stamps,
                    stamp,
                ) as f32;
                if c <= points[0].location {
                    let v0 = self.eval_post_interp_spline(
                        &points[0].value,
                        wx,
                        wy,
                        wz,
                        dx,
                        dy,
                        dz,
                        corners,
                        interp_grids,
                        cache_vals,
                        cache_stamps,
                        stamp,
                    );
                    return v0 + points[0].derivative * (c - points[0].location);
                }
                let last = points.len() - 1;
                if c >= points[last].location {
                    let vn = self.eval_post_interp_spline(
                        &points[last].value,
                        wx,
                        wy,
                        wz,
                        dx,
                        dy,
                        dz,
                        corners,
                        interp_grids,
                        cache_vals,
                        cache_stamps,
                        stamp,
                    );
                    return vn + points[last].derivative * (c - points[last].location);
                }
                let mut lo = 0;
                let mut hi = last;
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if points[mid].location <= c {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let p0 = &points[lo];
                let p1 = &points[lo + 1];
                let span = p1.location - p0.location;
                let t = (c - p0.location) / span;
                let v0 = self.eval_post_interp_spline(
                    &p0.value,
                    wx,
                    wy,
                    wz,
                    dx,
                    dy,
                    dz,
                    corners,
                    interp_grids,
                    cache_vals,
                    cache_stamps,
                    stamp,
                );
                let v1 = self.eval_post_interp_spline(
                    &p1.value,
                    wx,
                    wy,
                    wz,
                    dx,
                    dy,
                    dz,
                    corners,
                    interp_grids,
                    cache_vals,
                    cache_stamps,
                    stamp,
                );
                let a = p0.derivative * span - (v1 - v0);
                let b = -p1.derivative * span + (v1 - v0);
                let linear = v0 + t * (v1 - v0);
                linear + t * (1.0 - t) * (a + t * (b - a))
            }
        }
    }

    /// Generates terrain blocks (NOISE + AQUIFER + optional SURFACE) and biomes for `(chunk_x, chunk_z)`.
    ///
    /// If `precomputed_biomes` is `Some`, uses the server-provided 4x4x4 quart biomes.
    pub fn generate_chunk(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        precomputed_biomes: Option<&[u32]>,
    ) -> GeneratedChunk {
        self.generate_chunk_with_options(chunk_x, chunk_z, precomputed_biomes, true)
    }

    /// Generates terrain blocks with explicit `need_biomes` control (`false` in `NoiseOnly` mode
    /// skips biome computation and cloning completely).
    pub fn generate_chunk_with_options(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        precomputed_biomes: Option<&[u32]>,
        need_biomes: bool,
    ) -> GeneratedChunk {
        let cw = self.config.cell_width as usize;
        let ch = self.config.cell_height as usize;
        let height = self.config.height as usize;
        let min_y = self.config.min_y;
        let base_x = chunk_x * 16;
        let base_z = chunk_z * 16;

        let cells_xz = 16 / cw;
        let cells_y = height / ch;
        let grid_xz = cells_xz + 1;
        let grid_y = cells_y + 1;
        let col_count = grid_xz * grid_xz;
        let total_grid_pts = col_count * grid_y;
        let num_insts = self.router.program.instructions.len();
        let grid_idx = |cx: usize, cy: usize, cz: usize| (cy * grid_xz + cz) * grid_xz + cx;

        let mut regs = vec![f64x4::splat(0.0); num_insts];

        // 1. Evaluate all 2D (Y-independent) terrain instructions ONCE per `(cx, cz)` column at `y = 0`
        //    (7 SIMD batches instead of 307 in Overworld).
        let num_2d = self.router.terrain_grid_2d.len();
        let mut col_2d_vals = vec![0.0f64; col_count * num_2d];
        if num_2d > 0 {
            let mut col_xs = Vec::with_capacity(col_count);
            let mut col_zs = Vec::with_capacity(col_count);
            for cz in 0..grid_xz {
                let wz = base_z + (cz * cw) as i32;
                for cx in 0..grid_xz {
                    col_xs.push(base_x + (cx * cw) as i32);
                    col_zs.push(wz);
                }
            }
            let mut c = 0;
            while c < col_count {
                let count = (col_count - c).min(4);
                let mut xs = [0i32; 4];
                let mut zs = [0i32; 4];
                for lane in 0..4 {
                    let src = c + lane.min(count - 1);
                    xs[lane] = col_xs[src];
                    zs[lane] = col_zs[src];
                }
                self.eval_ops_4x(&self.router.terrain_grid_2d, xs, [0; 4], zs, &mut regs);
                for (slot, &r) in self.router.terrain_grid_2d.iter().enumerate() {
                    let arr = regs[r as usize].to_array();
                    for lane in 0..count {
                        col_2d_vals[(c + lane) * num_2d + slot] = arr[lane];
                    }
                }
                c += 4;
            }
        }

        // 2. Evaluate 3D terrain instructions along each `(cx, cz)` column in 4-Y SIMD steps,
        //    populating `initial_density_grid` and every `Op::Interpolated` boundary grid.
        let has_interp = !self.router.interp_nodes.is_empty();
        let grid_count = if has_interp {
            self.router.interp_sources.len()
        } else {
            1
        };
        let mut interp_grids: Vec<Vec<f64>> = (0..grid_count)
            .map(|_| vec![0.0f64; total_grid_pts])
            .collect();
        let mut initial_density_grid = vec![0.0f64; total_grid_pts];

        for cz in 0..grid_xz {
            let wz = base_z + (cz * cw) as i32;
            for cx in 0..grid_xz {
                let wx = base_x + (cx * cw) as i32;
                let col_idx = cz * grid_xz + cx;
                let base_2d = col_idx * num_2d;
                for (slot, &r) in self.router.terrain_grid_2d.iter().enumerate() {
                    regs[r as usize] = f64x4::splat(col_2d_vals[base_2d + slot]);
                }

                let xs = [wx; 4];
                let zs = [wz; 4];
                let mut cy = 0;
                while cy < grid_y {
                    let count = (grid_y - cy).min(4);
                    let mut ys = [0i32; 4];
                    for lane in 0..4 {
                        let y_step = cy + lane.min(count - 1);
                        ys[lane] = min_y + (y_step * ch) as i32;
                    }
                    self.eval_ops_4x(&self.router.terrain_grid_3d, xs, ys, zs, &mut regs);

                    let init_arr =
                        regs[self.router.initial_density_without_jaggedness as usize].to_array();
                    for lane in 0..count {
                        let dst = grid_idx(cx, cy + lane, cz);
                        initial_density_grid[dst] = init_arr[lane];
                    }

                    if has_interp {
                        for (slot, &src_reg) in self.router.interp_sources.iter().enumerate() {
                            let arr = regs[src_reg as usize].to_array();
                            let g = &mut interp_grids[slot];
                            for lane in 0..count {
                                g[grid_idx(cx, cy + lane, cz)] = arr[lane];
                            }
                        }
                    } else {
                        let arr = regs[self.router.final_density as usize].to_array();
                        let g = &mut interp_grids[0];
                        for lane in 0..count {
                            g[grid_idx(cx, cy + lane, cz)] = arr[lane];
                        }
                    }
                    cy += 4;
                }
            }
        }

        // 3. Compute preliminary surface height TOP-DOWN BEFORE aquifer/block filling,
        //    matching vanilla `NoiseChunk.computePreliminarySurfaceLevel` (`> 0.390625`),
        //    and warm the shared lock-free `prelim_cache` so neighbor chunks hit in ~3ns.
        let fallback_prelim = min_y - 16;
        let mut prelim_grid = vec![fallback_prelim; col_count];
        let erosion_2d_slot = if self.router.erosion_is_2d {
            self.router
                .terrain_grid_2d
                .iter()
                .position(|&r| r == self.router.erosion)
        } else {
            None
        };
        for cz in 0..grid_xz {
            let wz = base_z + (cz * cw) as i32;
            for cx in 0..grid_xz {
                let wx = base_x + (cx * cw) as i32;
                let col_idx = cz * grid_xz + cx;
                let mut found = fallback_prelim;
                for cy in (0..grid_y).rev() {
                    if initial_density_grid[grid_idx(cx, cy, cz)] > 0.390625 {
                        found = min_y + (cy * ch) as i32;
                        break;
                    }
                }
                prelim_grid[col_idx] = found;
                if cw == 4 {
                    let erosion_cand = match erosion_2d_slot {
                        Some(slot) => {
                            col_2d_vals[col_idx * num_2d + slot] < (-0.225_f32) as f64
                        }
                        None => true,
                    };
                    self.prelim_cache
                        .put(floor_div(wx, 4), floor_div(wz, 4), found, erosion_cand);
                }
            }
        }
        let mut prelim_surface = [fallback_prelim; 256];
        for lz in 0..16 {
            let cz = (lz / cw).min(grid_xz - 1);
            for lx in 0..16 {
                let cx = (lx / cw).min(grid_xz - 1);
                prelim_surface[(lz << 4) | lx] = prelim_grid[cz * grid_xz + cx];
            }
        }

        // 4. Compute biomes only when actually needed (`FullOffload` or `surface_rule.is_some()`).
        let quart_y_count = height / 4;
        let biomes = if !need_biomes && self.surface_rule.is_none() {
            Vec::new()
        } else if let Some(pre) = precomputed_biomes {
            pre.to_vec()
        } else {
            self.compute_biomes(chunk_x, chunk_z, quart_y_count, &mut regs)
        };

        // 5. Fill 16 x height x 16 block states via vanilla-faithful trilinear interpolation
        //    of `Op::Interpolated` boundaries + whole-cell sky/solid/ocean fast paths + cached aquifer.
        let mut blocks = vec![self.config.air_state; height * 256];
        let disabled_aquifer = DisabledAquifer {
            sea_level: self.config.sea_level,
            default_fluid: self.config.default_fluid_state,
            air_state: self.config.air_state,
        };
        let mut noise_aquifer = self.config.aquifers_enabled.then(|| {
            NoiseBasedAquifer::for_chunk(
                base_x,
                base_z,
                min_y,
                height as i32,
                self.config.sea_level,
                self.config.default_fluid_state,
                self.config.lava_state,
                self.config.air_state,
                self.config.default_block_state,
                &self.aquifer_random,
            )
        });
        let mut aquifer_sampler = ChunkAquiferSampler {
            eval: self,
            base_x,
            base_z,
            min_y,
            cw,
            ch,
            grid_xz,
            grid_y,
            fallback_prelim,
            prelim_grid: &prelim_grid,
            out_of_chunk_prelim: HashMap::new(),
            scalar_regs: vec![0.0f64; num_insts],
            simd_regs: vec![f64x4::splat(0.0); num_insts],
        };

        let mut cache_vals = if has_interp {
            vec![0.0f64; num_insts]
        } else {
            Vec::new()
        };
        let mut cache_stamps = if has_interp {
            vec![0u32; num_insts]
        } else {
            Vec::new()
        };
        let mut stamp: u32 = 0;

        let inv_cw = 1.0 / (cw as f64);
        let inv_ch = 1.0 / (ch as f64);
        let default_block = self.config.default_block_state;
        let default_fluid = self.config.default_fluid_state;
        let sea_level = self.config.sea_level;
        let lava_ceiling = (-54).min(sea_level);
        let aquifers_enabled = self.config.aquifers_enabled;

        for cy in 0..cells_y {
            let cell_min_y = min_y + (cy * ch) as i32;
            let cell_max_y = cell_min_y + (ch as i32) - 1;

            for cz in 0..cells_xz {
                for cx in 0..cells_xz {
                    let corners = [
                        grid_idx(cx, cy, cz),
                        grid_idx(cx + 1, cy, cz),
                        grid_idx(cx, cy + 1, cz),
                        grid_idx(cx + 1, cy + 1, cz),
                        grid_idx(cx, cy, cz + 1),
                        grid_idx(cx + 1, cy, cz + 1),
                        grid_idx(cx, cy + 1, cz + 1),
                        grid_idx(cx + 1, cy + 1, cz + 1),
                    ];

                    // Whole-cell fast paths (all-sky, all-ocean, all-solid, and inline squeeze-only)
                    // proven sound at compile time by `CellFastPath`.
                    let mut inline_squeeze: Option<(usize, f64)> = None;
                    match self.router.cell_fast_path {
                        CellFastPath::SimpleSqueeze {
                            terrain_slot,
                            scale,
                        } => {
                            let g = &interp_grids[terrain_slot];
                            let mut t_min = f64::INFINITY;
                            let mut t_max = f64::NEG_INFINITY;
                            for &c in &corners {
                                let v = g[c];
                                if v < t_min {
                                    t_min = v;
                                }
                                if v > t_max {
                                    t_max = v;
                                }
                            }
                            if t_min > 1e-6 {
                                fill_cell(&mut blocks, cx, cy, cz, cw, ch, default_block);
                                continue;
                            }
                            if t_max <= 0.0 {
                                let cell_prelim = prelim_grid[cz * grid_xz + cx];
                                if cell_min_y >= sea_level
                                    && (!aquifers_enabled
                                        || cell_min_y > cell_prelim.saturating_add(20))
                                {
                                    // `blocks` is already initialized to `air_state`.
                                    continue;
                                }
                                if cell_max_y < sea_level
                                    && (!aquifers_enabled
                                        || (cell_min_y >= lava_ceiling
                                            && cell_min_y > cell_prelim.saturating_add(20)))
                                {
                                    fill_cell(&mut blocks, cx, cy, cz, cw, ch, default_fluid);
                                    continue;
                                }
                            }
                            inline_squeeze = Some((terrain_slot, scale));
                        }
                        CellFastPath::SqueezeWithNoodle {
                            terrain_slot,
                            scale,
                            toggle_slot,
                            min_inclusive,
                            max_exclusive,
                        } => {
                            let g = &interp_grids[terrain_slot];
                            let mut t_min = f64::INFINITY;
                            let mut t_max = f64::NEG_INFINITY;
                            for &c in &corners {
                                let v = g[c];
                                if v < t_min {
                                    t_min = v;
                                }
                                if v > t_max {
                                    t_max = v;
                                }
                            }
                            if t_max <= 0.0 {
                                let cell_prelim = prelim_grid[cz * grid_xz + cx];
                                if cell_min_y >= sea_level
                                    && (!aquifers_enabled
                                        || cell_min_y > cell_prelim.saturating_add(20))
                                {
                                    continue;
                                }
                                if cell_max_y < sea_level
                                    && (!aquifers_enabled
                                        || (cell_min_y >= lava_ceiling
                                            && cell_min_y > cell_prelim.saturating_add(20)))
                                {
                                    fill_cell(&mut blocks, cx, cy, cz, cw, ch, default_fluid);
                                    continue;
                                }
                            }
                            let gt = &interp_grids[toggle_slot];
                            let lo_safe = min_inclusive + 1e-9;
                            let hi_safe = max_exclusive - 1e-9;
                            let noodle_inactive = corners.iter().all(|&c| {
                                let v = gt[c];
                                v >= lo_safe && v < hi_safe
                            });
                            if noodle_inactive {
                                if t_min > 1e-6 {
                                    fill_cell(&mut blocks, cx, cy, cz, cw, ch, default_block);
                                    continue;
                                }
                                inline_squeeze = Some((terrain_slot, scale));
                            }
                        }
                        CellFastPath::None => {}
                    }

                    if let Some((terrain_slot, scale)) = inline_squeeze {
                        let g = &interp_grids[terrain_slot];
                        let c000 = g[corners[0]];
                        let c100 = g[corners[1]];
                        let c010 = g[corners[2]];
                        let c110 = g[corners[3]];
                        let c001 = g[corners[4]];
                        let c101 = g[corners[5]];
                        let c011 = g[corners[6]];
                        let c111 = g[corners[7]];

                        for ly in 0..ch {
                            let dy = (ly as f64) * inv_ch;
                            let rel_y = cy * ch + ly;
                            let wy = min_y + rel_y as i32;
                            for lz in 0..cw {
                                let dz = (lz as f64) * inv_cw;
                                let local_z = cz * cw + lz;
                                let wz = base_z + local_z as i32;
                                for lx in 0..cw {
                                    let dx = (lx as f64) * inv_cw;
                                    let local_x = cx * cw + lx;
                                    let wx = base_x + local_x as i32;
                                    let raw = lerp3(
                                        dx, dy, dz, c000, c100, c010, c110, c001, c101, c011, c111,
                                    );
                                    let s = (raw * scale).clamp(-1.0, 1.0);
                                    let density = s / 2.0 - (s * s * s) / 24.0;
                                    let state = if density > 0.0 {
                                        default_block
                                    } else if let Some(aq) = &mut noise_aquifer {
                                        let col = (local_z << 4) | local_x;
                                        aq.compute_substance(
                                            wx,
                                            wy,
                                            wz,
                                            density,
                                            prelim_surface[col],
                                            &mut aquifer_sampler,
                                        )
                                        .unwrap_or(default_block)
                                    } else {
                                        disabled_aquifer
                                            .compute_substance(wy, density)
                                            .unwrap_or(default_block)
                                    };
                                    blocks[((rel_y << 4) | local_z) << 4 | local_x] = state;
                                }
                            }
                        }
                        continue;
                    }

                    for ly in 0..ch {
                        let dy = (ly as f64) * inv_ch;
                        let rel_y = cy * ch + ly;
                        let wy = min_y + rel_y as i32;

                        for lz in 0..cw {
                            let dz = (lz as f64) * inv_cw;
                            let local_z = cz * cw + lz;
                            let wz = base_z + local_z as i32;

                            for lx in 0..cw {
                                let dx = (lx as f64) * inv_cw;
                                let local_x = cx * cw + lx;
                                let wx = base_x + local_x as i32;

                                let density = if has_interp {
                                    stamp += 1;
                                    self.eval_post_interp_scalar(
                                        self.router.final_density,
                                        wx,
                                        wy,
                                        wz,
                                        dx,
                                        dy,
                                        dz,
                                        &corners,
                                        &interp_grids,
                                        &mut cache_vals,
                                        &mut cache_stamps,
                                        stamp,
                                    )
                                } else {
                                    let g = &interp_grids[0];
                                    lerp3(
                                        dx,
                                        dy,
                                        dz,
                                        g[corners[0]],
                                        g[corners[1]],
                                        g[corners[2]],
                                        g[corners[3]],
                                        g[corners[4]],
                                        g[corners[5]],
                                        g[corners[6]],
                                        g[corners[7]],
                                    )
                                };

                                let state = if density > 0.0 {
                                    default_block
                                } else if let Some(aq) = &mut noise_aquifer {
                                    let col = (local_z << 4) | local_x;
                                    aq.compute_substance(
                                        wx,
                                        wy,
                                        wz,
                                        density,
                                        prelim_surface[col],
                                        &mut aquifer_sampler,
                                    )
                                    .unwrap_or(default_block)
                                } else {
                                    disabled_aquifer
                                        .compute_substance(wy, density)
                                        .unwrap_or(default_block)
                                };

                                blocks[((rel_y << 4) | local_z) << 4 | local_x] = state;
                            }
                        }
                    }
                }
            }
        }

        // 6. Apply declarative SurfaceRules if present (`FullOffload` only; empty in `NoiseOnly`).
        if let Some(rule) = &self.surface_rule {
            self.apply_surface_rules(
                rule,
                base_x,
                base_z,
                &prelim_surface,
                &biomes,
                &mut blocks,
            );
        }

        GeneratedChunk {
            chunk_x,
            chunk_z,
            blocks,
            biomes,
        }
    }

    /// Directly samples a `32 x height_voxels x 32` strided LOD voxel grid in O(1) work per tile
    /// regardless of `voxel_size` (`2`, `4`, `8`, or `16` for LOD 1..=4).
    ///
    /// Layout matches `((vy * 32) + vz) * 32 + vx`. Returns `(height_voxels, blocks)`.
    pub fn sample_lod_blocks(
        &self,
        voxel_size: u32,
        origin_x: i32,
        origin_z: i32,
    ) -> (usize, Vec<u32>) {
        let vs = voxel_size.max(1) as i32;
        let half_vs = vs / 2;
        let height = self.config.height as usize;
        let min_y = self.config.min_y;
        let max_y = min_y + self.config.height as i32 - 1;
        let height_voxels = height.div_ceil(vs as usize).min(512);

        let mut blocks = vec![self.config.air_state; 32 * height_voxels * 32];
        let mut regs = vec![f64x4::splat(0.0); self.router.program.instructions.len()];

        // 1. Evaluate density directly at 32 x height_voxels x 32 strided centers (4-wide SIMD).
        for vy in 0..height_voxels {
            let wy = (min_y + (vy as i32) * vs + half_vs).min(max_y);
            let ys = [wy; 4];
            let y_base = vy * 32 * 32;
            for vz in 0..32usize {
                let wz = origin_z + (vz as i32) * vs + half_vs;
                let zs = [wz; 4];
                let row_base = y_base + vz * 32;
                let mut vx = 0usize;
                while vx < 32 {
                    let xs = [
                        origin_x + (vx as i32) * vs + half_vs,
                        origin_x + ((vx + 1) as i32) * vs + half_vs,
                        origin_x + ((vx + 2) as i32) * vs + half_vs,
                        origin_x + ((vx + 3) as i32) * vs + half_vs,
                    ];
                    self.eval_program_4x(xs, ys, zs, &mut regs);
                    let densities = regs[self.router.final_density as usize].to_array();
                    for lane in 0..4 {
                        let state = if densities[lane] > 0.0 {
                            self.config.default_block_state
                        } else if wy < self.config.sea_level {
                            self.config.default_fluid_state
                        } else {
                            self.config.air_state
                        };
                        blocks[row_base + vx + lane] = state;
                    }
                    vx += 4;
                }
            }
        }

        // 2. Apply surface rules on top exposed solid voxels so distant LODs keep biome coloring.
        if let Some(rule) = &self.surface_rule {
            for vz in 0..32usize {
                let wz = origin_z + (vz as i32) * vs + half_vs;
                for vx in 0..32usize {
                    let wx = origin_x + (vx as i32) * vs + half_vs;
                    let surface_depth =
                        (self.surface_depth_noise.get_value(wx as f64, 0.0, wz as f64) * 2.75
                            + 3.0) as i32;

                    let mut top_solid_vy: Option<usize> = None;
                    for vy in (0..height_voxels).rev() {
                        let b = blocks[(vy * 32 + vz) * 32 + vx];
                        if b == self.config.default_block_state {
                            top_solid_vy = Some(vy);
                            break;
                        }
                    }
                    let Some(top_vy) = top_solid_vy else {
                        continue;
                    };

                    let top_wy = (min_y + (top_vy as i32) * vs + half_vs).min(max_y);
                    let biome_id = if let Some(source) = &self.biome_source {
                        self.eval_ops_4x(
                            &self.router.biome_ops,
                            [wx; 4],
                            [top_wy; 4],
                            [wz; 4],
                            &mut regs,
                        );
                        let target = TargetPoint::from_floats(
                            regs[self.router.temperature as usize].to_array()[0] as f32,
                            regs[self.router.vegetation as usize].to_array()[0] as f32,
                            regs[self.router.continents as usize].to_array()[0] as f32,
                            regs[self.router.erosion as usize].to_array()[0] as f32,
                            regs[self.router.depth as usize].to_array()[0] as f32,
                            regs[self.router.ridges as usize].to_array()[0] as f32,
                        );
                        source.sample(
                            wx.div_euclid(4),
                            top_wy.div_euclid(4),
                            wz.div_euclid(4),
                            &target,
                        )
                    } else {
                        0
                    };

                    let mut stone_depth_above = 0i32;
                    let mut water_height = i32::MIN;
                    for vy in (0..height_voxels).rev() {
                        let idx = (vy * 32 + vz) * 32 + vx;
                        let b = blocks[idx];
                        let wy = (min_y + (vy as i32) * vs + half_vs).min(max_y);
                        if b == self.config.air_state {
                            stone_depth_above = 0;
                            water_height = i32::MIN;
                        } else if b == self.config.default_fluid_state {
                            if water_height == i32::MIN {
                                water_height = wy + vs;
                            }
                            stone_depth_above = 0;
                        } else if b == self.config.default_block_state {
                            stone_depth_above += 1;
                            if stone_depth_above > 4 {
                                continue;
                            }
                            let ctx = SurfaceEvalCtx {
                                x: wx,
                                y: wy,
                                z: wz,
                                min_y,
                                height: self.config.height,
                                biome_id,
                                surface_depth,
                                stone_depth_above,
                                stone_depth_below: 1,
                                water_height,
                                preliminary_surface: top_wy,
                                steep: false,
                            };
                            if let Some(replacement) = self.eval_surface_rule(rule, &ctx) {
                                blocks[idx] = replacement;
                            }
                        }
                    }
                }
            }
        }

        (height_voxels, blocks)
    }

    fn compute_biomes(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        quart_y_count: usize,
        regs: &mut [f64x4],
    ) -> Vec<u32> {
        let total = quart_y_count * 16;
        let Some(source) = &self.biome_source else {
            return vec![0u32; total];
        };

        let mut biomes = vec![0u32; total];
        let base_qx = chunk_x * 4;
        let base_qz = chunk_z * 4;
        let base_qy = self.config.min_y.div_euclid(4);

        for qy in 0..quart_y_count {
            let wy = (base_qy + qy as i32) * 4;
            for qz in 0..4 {
                let wz = (base_qz + qz as i32) * 4;
                let xs = [
                    (base_qx) * 4,
                    (base_qx + 1) * 4,
                    (base_qx + 2) * 4,
                    (base_qx + 3) * 4,
                ];
                let ys = [wy; 4];
                let zs = [wz; 4];

                self.eval_ops_4x(&self.router.biome_ops, xs, ys, zs, regs);

                let temp = regs[self.router.temperature as usize].to_array();
                let humid = regs[self.router.vegetation as usize].to_array();
                let cont = regs[self.router.continents as usize].to_array();
                let eros = regs[self.router.erosion as usize].to_array();
                let depth = regs[self.router.depth as usize].to_array();
                let ridge = regs[self.router.ridges as usize].to_array();

                for qx in 0..4 {
                    let target = TargetPoint::from_floats(
                        temp[qx] as f32,
                        humid[qx] as f32,
                        cont[qx] as f32,
                        eros[qx] as f32,
                        depth[qx] as f32,
                        ridge[qx] as f32,
                    );
                    let id = source.sample(
                        base_qx + qx as i32,
                        base_qy + qy as i32,
                        base_qz + qz as i32,
                        &target,
                    );
                    biomes[((qy << 2) | qz) << 2 | qx] = id;
                }
            }
        }
        biomes
    }

    fn apply_surface_rules(
        &self,
        rule: &SurfaceRule,
        base_x: i32,
        base_z: i32,
        prelim_surface: &[i32; 256],
        biomes: &[u32],
        blocks: &mut [u32],
    ) {
        let height = self.config.height as usize;
        let min_y = self.config.min_y;
        let default_block = self.config.default_block_state;

        for lz in 0..16 {
            for lx in 0..16 {
                let wx = base_x + lx as i32;
                let wz = base_z + lz as i32;
                let col = (lz << 4) | lx;
                let prelim = prelim_surface[col];

                let surface_depth_val =
                    self.surface_depth_noise.get_value(wx as f64, 0.0, wz as f64);
                let surface_depth = (surface_depth_val * 2.75 + 3.0) as i32;
                let steep = is_column_steep(prelim_surface, lx, lz);

                let mut stone_depth_above = 0i32;
                let mut water_height = i32::MIN;

                for rel_y in (0..height).rev() {
                    let idx = ((rel_y << 4) | lz) << 4 | lx;
                    let current = blocks[idx];
                    let wy = min_y + rel_y as i32;

                    if current == self.config.air_state {
                        stone_depth_above = 0;
                        water_height = i32::MIN;
                        continue;
                    }
                    if current == self.config.default_fluid_state {
                        if water_height == i32::MIN {
                            water_height = wy + 1;
                        }
                        stone_depth_above = 0;
                        continue;
                    }

                    stone_depth_above += 1;
                    if current != default_block {
                        continue;
                    }

                    let qy = rel_y >> 2;
                    let biome_id = biomes[((qy << 2) | (lz >> 2)) << 2 | (lx >> 2)];

                    let ctx = SurfaceEvalCtx {
                        x: wx,
                        y: wy,
                        z: wz,
                        min_y,
                        height: self.config.height,
                        biome_id,
                        surface_depth,
                        stone_depth_above,
                        stone_depth_below: 1,
                        water_height,
                        preliminary_surface: prelim,
                        steep,
                    };

                    if let Some(replacement) = self.eval_surface_rule(rule, &ctx) {
                        blocks[idx] = replacement;
                    }
                }
            }
        }
    }

    fn eval_surface_rule(&self, rule: &SurfaceRule, ctx: &SurfaceEvalCtx) -> Option<u32> {
        match rule {
            SurfaceRule::Sequence(rules) => {
                for r in rules {
                    if let Some(state) = self.eval_surface_rule(r, ctx) {
                        return Some(state);
                    }
                }
                None
            }
            SurfaceRule::Condition { if_true, then_run } => {
                if self.eval_surface_condition(if_true, ctx) {
                    self.eval_surface_rule(then_run, ctx)
                } else {
                    None
                }
            }
            SurfaceRule::Block(state) => Some(*state),
            SurfaceRule::Bandlands => {
                let band_idx = (ctx.y.rem_euclid(64)) as usize;
                Some(self.config.terracotta_bands[band_idx])
            }
        }
    }

    fn eval_surface_condition(&self, cond: &SurfaceCondition, ctx: &SurfaceEvalCtx) -> bool {
        match cond {
            SurfaceCondition::IsBiome(list) => list.contains(&ctx.biome_id),
            SurfaceCondition::YStartCheck {
                anchor,
                surface_depth_multiplier,
                add_stone_depth,
            } => {
                let y_ref = anchor.resolve(ctx.min_y, ctx.height);
                let extra = if *add_stone_depth {
                    ctx.stone_depth_above
                } else {
                    0
                };
                ctx.y + extra >= y_ref + ctx.surface_depth * *surface_depth_multiplier
            }
            SurfaceCondition::Steep => ctx.steep,
            SurfaceCondition::NoiseThreshold {
                noise_idx,
                min_threshold,
                max_threshold,
            } => {
                if let Some(noise) = self.noises.get(*noise_idx as usize) {
                    let v = noise.get_value(ctx.x as f64, 0.0, ctx.z as f64);
                    v >= *min_threshold && v <= *max_threshold
                } else {
                    false
                }
            }
            SurfaceCondition::AbovePreliminarySurface => ctx.y >= ctx.preliminary_surface - 8,
            SurfaceCondition::Water {
                offset,
                surface_depth_multiplier,
                add_stone_depth,
            } => {
                if ctx.water_height == i32::MIN {
                    true
                } else {
                    let extra = if *add_stone_depth {
                        ctx.stone_depth_above
                    } else {
                        0
                    };
                    ctx.y + extra
                        >= ctx.water_height + *offset + ctx.surface_depth * *surface_depth_multiplier
                }
            }
            SurfaceCondition::StoneDepth {
                offset,
                add_surface_depth,
                secondary_depth_range,
                surface_type,
            } => {
                let depth = match surface_type {
                    CaveSurface::Floor => ctx.stone_depth_above,
                    CaveSurface::Ceiling => ctx.stone_depth_below,
                };
                let mut threshold = 1 + *offset;
                if *add_surface_depth {
                    threshold += ctx.surface_depth;
                }
                if *secondary_depth_range > 0 {
                    threshold += (*secondary_depth_range) / 2;
                }
                depth <= threshold
            }
            SurfaceCondition::Hole => ctx.surface_depth <= 0,
            SurfaceCondition::Temperature => ctx.y > 90,
            SurfaceCondition::VerticalGradient {
                random_name,
                true_at_and_below,
                false_at_and_above,
            } => {
                let lo = true_at_and_below.resolve(ctx.min_y, ctx.height);
                let hi = false_at_and_above.resolve(ctx.min_y, ctx.height);
                if ctx.y <= lo {
                    true
                } else if ctx.y >= hi {
                    false
                } else {
                    let prob = clamped_map(ctx.y as f64, lo as f64, hi as f64, 1.0, 0.0);
                    let mut rng = self.positional_random.from_hash_of(random_name);
                    let _ = rng.next_long();
                    let mut pos_rng = self.positional_random.at(ctx.x, ctx.y, ctx.z);
                    (pos_rng.next_float() as f64) < prob
                }
            }
            SurfaceCondition::Not(inner) => !self.eval_surface_condition(inner, ctx),
        }
    }
}

/// Chunk-scoped `AquiferSampler` backed by the evaluator's lock-free cross-chunk `PrelimCache`,
/// 4-wide AVX2 SIMD batch surface probing, and zero-noise Deep Dark erosion short-circuiting.
struct ChunkAquiferSampler<'a> {
    eval: &'a NoiseChunkEvaluator,
    base_x: i32,
    base_z: i32,
    min_y: i32,
    cw: usize,
    ch: usize,
    grid_xz: usize,
    grid_y: usize,
    fallback_prelim: i32,
    prelim_grid: &'a [i32],
    out_of_chunk_prelim: HashMap<(i32, i32), i32>,
    scalar_regs: Vec<f64>,
    simd_regs: Vec<f64x4>,
}

impl AquiferSampler for ChunkAquiferSampler<'_> {
    fn prefetch_prelim_surfaces(&mut self, coords: &[(i32, i32)]) {
        let mut misses: [(i32, i32); 16] = [(0, 0); 16];
        let mut miss_len = 0usize;

        for &(bx, bz) in coords {
            let qx = floor_div(bx, 4);
            let qz = floor_div(bz, 4);
            let qx_block = qx * 4;
            let qz_block = qz * 4;

            if self.cw == 4 {
                let rx = qx_block - self.base_x;
                let rz = qz_block - self.base_z;
                if rx >= 0 && rx <= 16 && rz >= 0 && rz <= 16 {
                    continue;
                }
            }
            if self.eval.prelim_cache.get(qx, qz).is_some()
                || self.out_of_chunk_prelim.contains_key(&(qx_block, qz_block))
            {
                continue;
            }
            // Deduplicate within this batch
            if !misses[..miss_len].contains(&(qx, qz)) && miss_len < misses.len() {
                misses[miss_len] = (qx, qz);
                miss_len += 1;
            }
        }

        if miss_len == 0 {
            return;
        }

        let init_reg = self.eval.router.initial_density_without_jaggedness as usize;
        let erosion_reg = self.eval.router.erosion as usize;
        let erosion_is_2d = self.eval.router.erosion_is_2d;

        // Evaluate `prelim_2d_ops` in 4-wide AVX2 SIMD batches!
        let mut idx = 0;
        while idx < miss_len {
            let count = (miss_len - idx).min(4);
            let mut xs = [0i32; 4];
            let mut zs = [0i32; 4];
            for lane in 0..4 {
                let (qx, qz) = misses[idx + lane.min(count - 1)];
                xs[lane] = qx * 4;
                zs[lane] = qz * 4;
            }
            self.eval.eval_ops_4x(
                &self.eval.router.prelim_2d_ops,
                xs,
                [0; 4],
                zs,
                &mut self.simd_regs,
            );
            let erosion_arr = if erosion_is_2d {
                self.simd_regs[erosion_reg].to_array()
            } else {
                [-1.0; 4]
            };

            // Scan Y top-down in 4-lane SIMD for all `count` columns simultaneously!
            let mut found = [self.fallback_prelim; 4];
            let mut remaining = count;
            let mut done = [false; 4];
            for lane in count..4 {
                done[lane] = true;
            }
            for cy in (0..self.grid_y).rev() {
                let wy = self.min_y + (cy * self.ch) as i32;
                self.eval.eval_ops_4x(
                    &self.eval.router.prelim_3d_ops,
                    xs,
                    [wy; 4],
                    zs,
                    &mut self.simd_regs,
                );
                let init_arr = self.simd_regs[init_reg].to_array();
                for lane in 0..count {
                    if !done[lane] && init_arr[lane] > 0.390625 {
                        found[lane] = wy;
                        done[lane] = true;
                        remaining -= 1;
                    }
                }
                if remaining == 0 {
                    break;
                }
            }

            for lane in 0..count {
                let (qx, qz) = misses[idx + lane];
                let erosion_cand = !erosion_is_2d || erosion_arr[lane] < (-0.225_f32) as f64;
                self.eval
                    .prelim_cache
                    .put(qx, qz, found[lane], erosion_cand);
                self.out_of_chunk_prelim
                    .insert((qx * 4, qz * 4), found[lane]);
            }
            idx += 4;
        }
    }

    fn prelim_surface(&mut self, block_x: i32, block_z: i32) -> i32 {
        let qx = floor_div(block_x, 4);
        let qz = floor_div(block_z, 4);
        let qx_block = qx * 4;
        let qz_block = qz * 4;

        // 1. O(1) lookup for columns already evaluated in this chunk's terrain grid.
        if self.cw == 4 {
            let rx = qx_block - self.base_x;
            let rz = qz_block - self.base_z;
            if rx >= 0 && rx <= 16 && rz >= 0 && rz <= 16 {
                let cx = (rx / 4) as usize;
                let cz = (rz / 4) as usize;
                return self.prelim_grid[cz * self.grid_xz + cx];
            }
        }

        // 2. Lock-free shared cross-chunk cache (~3ns hit across adjacent chunks!).
        if let Some((prelim_y, _)) = self.eval.prelim_cache.get(qx, qz) {
            return prelim_y;
        }

        if let Some(&cached) = self.out_of_chunk_prelim.get(&(qx_block, qz_block)) {
            return cached;
        }

        // 3. Single-column fallback compute + store in both caches.
        self.eval.eval_ops_scalar(
            &self.eval.router.prelim_2d_ops,
            qx_block,
            0,
            qz_block,
            &mut self.scalar_regs,
        );
        let init_reg = self.eval.router.initial_density_without_jaggedness as usize;
        let mut found = self.fallback_prelim;
        for cy in (0..self.grid_y).rev() {
            let wy = self.min_y + (cy * self.ch) as i32;
            self.eval.eval_ops_scalar(
                &self.eval.router.prelim_3d_ops,
                qx_block,
                wy,
                qz_block,
                &mut self.scalar_regs,
            );
            if self.scalar_regs[init_reg] > 0.390625 {
                found = wy;
                break;
            }
        }
        let erosion_cand = !self.eval.router.erosion_is_2d
            || self.scalar_regs[self.eval.router.erosion as usize] < (-0.225_f32) as f64;
        self.eval.prelim_cache.put(qx, qz, found, erosion_cand);
        self.out_of_chunk_prelim.insert((qx_block, qz_block), found);
        found
    }

    #[inline]
    fn floodedness(&mut self, block_x: i32, block_y: i32, block_z: i32) -> f64 {
        self.eval.eval_ops_scalar(
            &self.eval.router.floodedness_ops,
            block_x,
            block_y,
            block_z,
            &mut self.scalar_regs,
        );
        self.scalar_regs[self.eval.router.fluid_level_floodedness as usize]
    }

    #[inline]
    fn spread(&mut self, cell_x: i32, cell_y: i32, cell_z: i32) -> f64 {
        self.eval.eval_ops_scalar(
            &self.eval.router.spread_ops,
            cell_x,
            cell_y,
            cell_z,
            &mut self.scalar_regs,
        );
        self.scalar_regs[self.eval.router.fluid_level_spread as usize]
    }

    #[inline]
    fn lava(&mut self, cell_x: i32, cell_y: i32, cell_z: i32) -> f64 {
        self.eval.eval_ops_scalar(
            &self.eval.router.lava_ops,
            cell_x,
            cell_y,
            cell_z,
            &mut self.scalar_regs,
        );
        self.scalar_regs[self.eval.router.lava as usize]
    }

    #[inline]
    fn barrier(&mut self, block_x: i32, block_y: i32, block_z: i32) -> f64 {
        self.eval.eval_ops_scalar(
            &self.eval.router.barrier_ops,
            block_x,
            block_y,
            block_z,
            &mut self.scalar_regs,
        );
        self.scalar_regs[self.eval.router.barrier as usize]
    }

    #[inline]
    fn is_deep_dark(&mut self, block_x: i32, block_y: i32, block_z: i32) -> bool {
        // Fast path: `erosion` is 2D (`FlatCache`) in vanilla Overworld and was already cached
        // alongside `prelim_surface` for `(block_x, block_z)` just before calling `is_deep_dark`.
        // ~75% of Voronoi cells have `erosion >= -0.225` and return `false` in ~3ns with ZERO noises!
        if self.eval.router.erosion_is_2d {
            let qx = floor_div(block_x, 4);
            let qz = floor_div(block_z, 4);
            if let Some((_, erosion_cand)) = self.eval.prelim_cache.get(qx, qz) {
                if !erosion_cand {
                    return false;
                }
            }
        }
        self.eval.eval_ops_scalar(
            &self.eval.router.deep_dark_ops,
            block_x,
            block_y,
            block_z,
            &mut self.scalar_regs,
        );
        let erosion = self.scalar_regs[self.eval.router.erosion as usize];
        let depth = self.scalar_regs[self.eval.router.depth as usize];
        erosion < (-0.225_f32) as f64 && depth > (0.9_f32) as f64
    }
}

#[inline]
fn fill_cell(
    blocks: &mut [u32],
    cx: usize,
    cy: usize,
    cz: usize,
    cw: usize,
    ch: usize,
    state: u32,
) {
    let base_y = cy * ch;
    let base_z = cz * cw;
    let base_x = cx * cw;
    for ly in 0..ch {
        let y_off = (base_y + ly) << 8;
        for lz in 0..cw {
            let start = y_off | ((base_z + lz) << 4) | base_x;
            blocks[start..start + cw].fill(state);
        }
    }
}

struct SurfaceEvalCtx {
    x: i32,
    y: i32,
    z: i32,
    min_y: i32,
    height: u32,
    biome_id: u32,
    surface_depth: i32,
    stone_depth_above: i32,
    stone_depth_below: i32,
    water_height: i32,
    preliminary_surface: i32,
    steep: bool,
}

fn is_column_steep(prelim: &[i32; 256], lx: usize, lz: usize) -> bool {
    let n = prelim[(lz.saturating_sub(1) << 4) | lx];
    let s = prelim[((lz + 1).min(15) << 4) | lx];
    let w = prelim[(lz << 4) | lx.saturating_sub(1)];
    let e = prelim[(lz << 4) | (lx + 1).min(15)];
    (s - n).abs() >= 4 || (e - w).abs() >= 4
}

fn eval_spline_lane(sp: &SplineNode, regs: &[f64x4], lane: usize) -> f32 {
    match sp {
        SplineNode::Constant(v) => *v,
        SplineNode::Multipoint { coordinate, points } => {
            if points.is_empty() {
                return 0.0;
            }
            let c = regs[*coordinate as usize].to_array()[lane] as f32;
            if c <= points[0].location {
                let v0 = eval_spline_lane(&points[0].value, regs, lane);
                return v0 + points[0].derivative * (c - points[0].location);
            }
            let last = points.len() - 1;
            if c >= points[last].location {
                let vn = eval_spline_lane(&points[last].value, regs, lane);
                return vn + points[last].derivative * (c - points[last].location);
            }
            let mut lo = 0;
            let mut hi = last;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if points[mid].location <= c {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let p0 = &points[lo];
            let p1 = &points[lo + 1];
            let dx = p1.location - p0.location;
            let t = (c - p0.location) / dx;
            let v0 = eval_spline_lane(&p0.value, regs, lane);
            let v1 = eval_spline_lane(&p1.value, regs, lane);
            let a = p0.derivative * dx - (v1 - v0);
            let b = -p1.derivative * dx + (v1 - v0);
            let linear = v0 + t * (v1 - v0);
            linear + t * (1.0 - t) * (a + t * (b - a))
        }
    }
}

fn eval_spline_scalar(sp: &SplineNode, regs: &[f64]) -> f32 {
    match sp {
        SplineNode::Constant(v) => *v,
        SplineNode::Multipoint { coordinate, points } => {
            if points.is_empty() {
                return 0.0;
            }
            let c = regs[*coordinate as usize] as f32;
            if c <= points[0].location {
                let v0 = eval_spline_scalar(&points[0].value, regs);
                return v0 + points[0].derivative * (c - points[0].location);
            }
            let last = points.len() - 1;
            if c >= points[last].location {
                let vn = eval_spline_scalar(&points[last].value, regs);
                return vn + points[last].derivative * (c - points[last].location);
            }
            let mut lo = 0;
            let mut hi = last;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if points[mid].location <= c {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let p0 = &points[lo];
            let p1 = &points[lo + 1];
            let dx = p1.location - p0.location;
            let t = (c - p0.location) / dx;
            let v0 = eval_spline_scalar(&p0.value, regs);
            let v1 = eval_spline_scalar(&p1.value, regs);
            let a = p0.derivative * dx - (v1 - v0);
            let b = -p1.derivative * dx + (v1 - v0);
            let linear = v0 + t * (v1 - v0);
            linear + t * (1.0 - t) * (a + t * (b - a))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mc_worldgen_ir::{DensityNode, NoiseParameters};

    #[test]
    fn evaluator_generates_deterministic_chunk() {
        let ir = NoiseRouterIr {
            noises: vec![],
            nodes: vec![
                DensityNode::Constant(0.0), // 0
                DensityNode::YClampedGradient {
                    from_y: -64,
                    to_y: 64,
                    from_value: 1.0,
                    to_value: -1.0,
                }, // 1: solid below y=0, air above y=0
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

        let config = WorldGenConfig {
            min_y: -64,
            height: 128,
            sea_level: 10,
            aquifers_enabled: false,
            ..Default::default()
        };
        let eval =
            NoiseChunkEvaluator::new(config, &ir, None, Some(BiomeSource::Fixed(7))).unwrap();
        let chunk = eval.generate_chunk(0, 0, None);
        assert_eq!(chunk.blocks.len(), 128 * 256);
        assert_eq!(chunk.biomes.len(), (128 / 4) * 16);
        // Bottom y=-64 -> rel_y=0 -> stone (1)
        assert_eq!(chunk.blocks[0], 1);
        // Above y=0 but below sea_level=10 -> rel_y=68 (y=4) -> water (9)
        assert_eq!(chunk.blocks[(68 << 4) << 4], 9);
        // Top y=63 -> rel_y=127 -> air (0)
        assert_eq!(chunk.blocks[(127 << 4) << 4], 0);
        assert!(chunk.biomes.iter().all(|&b| b == 7));
    }

    #[test]
    fn interpolated_squeeze_matches_vanilla_zero_crossing() {
        // Reproduce vanilla's `squeeze(mul(0.64, interpolated(raw)))` where `raw` goes from
        // +5.0 at y=0 to -1.0 at y=8.
        // Vanilla interpolates `raw` FIRST: zero-crossing is at y = 5/6 * 8 = 6.67 (y=0..6 solid, y=7 air).
        // Interpolating AFTER `squeeze` would wrongly place the zero-crossing around y=4.78 (y=5..6 air)!
        let ir = NoiseRouterIr {
            noises: vec![],
            nodes: vec![
                DensityNode::Constant(0.0),  // 0
                DensityNode::Constant(0.64), // 1
                DensityNode::YClampedGradient {
                    from_y: 0,
                    to_y: 8,
                    from_value: 5.0,
                    to_value: -1.0,
                }, // 2
                DensityNode::Interpolated(2), // 3
                DensityNode::Mul(1, 3),       // 4
                DensityNode::Squeeze(4),      // 5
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
            initial_density_without_jaggedness: 2,
            final_density: 5,
            vein_toggle: 0,
            vein_ridged: 0,
            vein_gap: 0,
        };

        let config = WorldGenConfig {
            min_y: 0,
            height: 16,
            sea_level: -64,
            aquifers_enabled: false,
            ..Default::default()
        };
        let eval = NoiseChunkEvaluator::new(config, &ir, None, None).unwrap();
        let chunk = eval.generate_chunk(0, 0, None);
        // y=0..=6: lerp(y/8, 5.0, -1.0) > 0 => stone (1)
        for y in 0..=6usize {
            assert_eq!(
                chunk.blocks[(y << 4) << 4],
                1,
                "expected solid stone at y={y} with pre-squeeze interpolation"
            );
        }
        // y=7: lerp(7/8, 5.0, -1.0) = -0.25 <= 0 => air (0)
        assert_eq!(chunk.blocks[(7 << 4) << 4], 0);
    }

    #[test]
    fn underground_dry_cave_below_sea_level_is_not_flooded() {
        // Surface is at y=80 (above sea_level=63), with a cave carved at y in [16, 32)
        // (both y=16 and y=24 cell corners have density=-1.0) and a deep cave at y in [-64, -48).
        let make_ir = |floodedness: f64| NoiseRouterIr {
            noises: vec![],
            nodes: vec![
                DensityNode::Constant(0.0),         // 0
                DensityNode::Constant(floodedness), // 1
                DensityNode::YClampedGradient {
                    from_y: 72,
                    to_y: 88,
                    from_value: 2.0,
                    to_value: -2.0,
                }, // 2: initial_density (> 0.390625 up to y=72+)
                DensityNode::YClampedGradient {
                    from_y: -64,
                    to_y: 128,
                    from_value: -64.0,
                    to_value: 128.0,
                }, // 3: y coordinate
                DensityNode::Constant(-1.0),        // 4: air inside cave
                DensityNode::RangeChoice {
                    input: 3,
                    min_inclusive: 16.0,
                    max_exclusive: 32.0,
                    when_in_range: 4,
                    when_out_of_range: 2,
                }, // 5: upper cave at y=16..24
                DensityNode::RangeChoice {
                    input: 3,
                    min_inclusive: -64.0,
                    max_exclusive: -48.0,
                    when_in_range: 4,
                    when_out_of_range: 5,
                }, // 6: final_density with deep cave at y=-64..-56 too
            ],
            barrier: 0,
            fluid_level_floodedness: 1,
            fluid_level_spread: 0,
            lava: 0,
            temperature: 0,
            vegetation: 0,
            continents: 0,
            erosion: 0,
            depth: 0,
            ridges: 0,
            initial_density_without_jaggedness: 2,
            final_density: 6,
            vein_toggle: 0,
            vein_ridged: 0,
            vein_gap: 0,
        };

        let config = WorldGenConfig {
            seed: 42,
            min_y: -64,
            height: 192,
            sea_level: 63,
            aquifers_enabled: true,
            ..Default::default()
        };

        // 1. Dry cave (floodedness = -0.5 <= 0.4): y=20 must stay AIR (0), y=-60 must be LAVA (11)
        let eval_dry = NoiseChunkEvaluator::new(config.clone(), &make_ir(-0.5), None, None).unwrap();
        let chunk_dry = eval_dry.generate_chunk(0, 0, None);
        let rel_y_20 = (20 - (-64)) as usize;
        let rel_y_m60 = (-60 - (-64)) as usize;
        assert_eq!(
            chunk_dry.blocks[(rel_y_20 << 4) << 4],
            0,
            "dry underground cave at y=20 must not flood with sea-level water"
        );
        assert_eq!(
            chunk_dry.blocks[(rel_y_m60 << 4) << 4],
            11,
            "deep cave below y=-54 must fill with lava"
        );

        // 2. Flooded cave (floodedness = 0.9 > 0.8): y=20 must flood with WATER (9)
        let eval_wet = NoiseChunkEvaluator::new(config, &make_ir(0.9), None, None).unwrap();
        let chunk_wet = eval_wet.generate_chunk(0, 0, None);
        assert_eq!(
            chunk_wet.blocks[(rel_y_20 << 4) << 4],
            9,
            "flooded underground cave (floodedness=0.9) at y=20 must fill with water"
        );
    }

    #[test]
    fn column_cached_2d_evaluation_matches_full_program_4x() {
        let ir = NoiseRouterIr {
            noises: vec![
                (
                    "minecraft:continentalness".to_string(),
                    NoiseParameters {
                        first_octave: -6,
                        amplitudes: vec![1.0, 1.0, 2.0],
                    },
                ),
                (
                    "minecraft:offset".to_string(),
                    NoiseParameters {
                        first_octave: -3,
                        amplitudes: vec![1.0, 1.0],
                    },
                ),
            ],
            nodes: vec![
                DensityNode::Constant(0.0),           // 0
                DensityNode::ShiftA { noise_idx: 1 }, // 1 (2D)
                DensityNode::ShiftB { noise_idx: 1 }, // 2 (2D)
                DensityNode::ShiftedNoise {
                    shift_x: 1,
                    shift_y: 0,
                    shift_z: 2,
                    xz_scale: 0.25,
                    y_scale: 0.0,
                    noise_idx: 0,
                }, // 3 (2D)
                DensityNode::FlatCache(3),            // 4 (2D)
                DensityNode::YClampedGradient {
                    from_y: -64,
                    to_y: 64,
                    from_value: 1.0,
                    to_value: -1.0,
                }, // 5 (3D)
                DensityNode::Add(4, 5),               // 6 (3D)
                DensityNode::Interpolated(6),         // 7
            ],
            barrier: 0,
            fluid_level_floodedness: 0,
            fluid_level_spread: 0,
            lava: 0,
            temperature: 0,
            vegetation: 0,
            continents: 4,
            erosion: 0,
            depth: 6,
            ridges: 0,
            initial_density_without_jaggedness: 6,
            final_density: 7,
            vein_toggle: 0,
            vein_ridged: 0,
            vein_gap: 0,
        };

        let eval = NoiseChunkEvaluator::new(WorldGenConfig::default(), &ir, None, None).unwrap();
        assert!(!eval.router.terrain_grid_2d.is_empty());
        assert!(!eval.router.terrain_grid_3d.is_empty());

        let n = eval.router.program.instructions.len();
        let mut full_regs = vec![f64x4::splat(0.0); n];
        let mut split_regs = vec![f64x4::splat(0.0); n];

        let xs = [16, 16, 16, 16];
        let ys = [-64, -16, 0, 48];
        let zs = [-32, -32, -32, -32];

        eval.eval_program_4x(xs, ys, zs, &mut full_regs);
        eval.eval_ops_4x(&eval.router.terrain_grid_2d, xs, [0; 4], zs, &mut split_regs);
        eval.eval_ops_4x(&eval.router.terrain_grid_3d, xs, ys, zs, &mut split_regs);

        let a = full_regs[eval.router.initial_density_without_jaggedness as usize].to_array();
        let b = split_regs[eval.router.initial_density_without_jaggedness as usize].to_array();
        for lane in 0..4 {
            assert_eq!(a[lane].to_bits(), b[lane].to_bits());
        }
    }
}
