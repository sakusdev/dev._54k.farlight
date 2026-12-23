//! SoA batch SIMD `NoiseChunkEvaluator` generating `16 x height x 16` block states,
//! optional `4 x (height/4) x 4` quart biomes, and applying declarative `SurfaceRules`.

use mc_biome::{BiomeSource, TargetPoint};
use mc_rng::{
    clamped_map, lerp3, AnyPositionalFactory, PositionalRandomFactory, RandomSource,
};
use mc_worldgen_ir::{
    compile_router, CaveSurface, CompiledRouter, IrError, NoiseRouterIr, Op, SplineNode,
    SurfaceCondition, SurfaceRule,
};
use wide::f64x4;

use crate::aquifer::{Aquifer, DisabledAquifer, NoiseBasedAquifer};
use crate::perlin::{BlendedNoise, EndIslandDensity, NormalNoise};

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
    surface_depth_noise: NormalNoise,
    end_islands: EndIslandDensity,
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
                    let mut rng = positional_random.from_hash_of("minecraft:terrain");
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
            surface_depth_noise,
            end_islands,
        })
    }

    /// Evaluates the compiled bytecode program at 4 world coordinates simultaneously via `f64x4`.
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

        for (i, inst) in self.router.program.instructions.iter().enumerate() {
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
                Op::Clamp { input, min, max } => {
                    regs[*input as usize].max(f64x4::splat(*min)).min(f64x4::splat(*max))
                }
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
                    clamped_map(ys[0] as f64, *from_y as f64, *to_y as f64, *from_value, *to_value),
                    clamped_map(ys[1] as f64, *from_y as f64, *to_y as f64, *from_value, *to_value),
                    clamped_map(ys[2] as f64, *from_y as f64, *to_y as f64, *from_value, *to_value),
                    clamped_map(ys[3] as f64, *from_y as f64, *to_y as f64, *from_value, *to_value),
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
                    f64x4::new([
                        bn.compute(xs[0], ys[0], zs[0]),
                        bn.compute(xs[1], ys[1], zs[1]),
                        bn.compute(xs[2], ys[2], zs[2]),
                        bn.compute(xs[3], ys[3], zs[3]),
                    ])
                }
                Op::EndIslands => f64x4::new([
                    self.end_islands.compute(xs[0], zs[0]),
                    self.end_islands.compute(xs[1], zs[1]),
                    self.end_islands.compute(xs[2], zs[2]),
                    self.end_islands.compute(xs[3], zs[3]),
                ]),
                Op::BlendAlpha => f64x4::splat(1.0),
                Op::BlendOffset => f64x4::splat(0.0),
                Op::BlendDensity(a) => regs[*a as usize],
            };
        }
    }

    /// Generates terrain blocks (NOISE + AQUIFER + SURFACE) and biomes for `(chunk_x, chunk_z)`.
    ///
    /// If `precomputed_biomes` is `Some`, uses the server-provided 4x4x4 quart biomes (`NoiseOnly` mode).
    pub fn generate_chunk(
        &self,
        chunk_x: i32,
        chunk_z: i32,
        precomputed_biomes: Option<&[u32]>,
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
        let total_grid_pts = grid_xz * grid_y * grid_xz;

        // SoA coordinate buffers for 4-lane SIMD batch evaluation
        let mut gx_buf = Vec::with_capacity(total_grid_pts);
        let mut gy_buf = Vec::with_capacity(total_grid_pts);
        let mut gz_buf = Vec::with_capacity(total_grid_pts);
        for cy in 0..grid_y {
            let wy = min_y + (cy * ch) as i32;
            for cz in 0..grid_xz {
                let wz = base_z + (cz * cw) as i32;
                for cx in 0..grid_xz {
                    let wx = base_x + (cx * cw) as i32;
                    gx_buf.push(wx);
                    gy_buf.push(wy);
                    gz_buf.push(wz);
                }
            }
        }

        let mut density_grid = vec![0.0f64; total_grid_pts];
        let mut barrier_grid = vec![0.0f64; total_grid_pts];
        let mut flood_grid = vec![0.0f64; total_grid_pts];
        let mut spread_grid = vec![0.0f64; total_grid_pts];
        let mut lava_grid = vec![0.0f64; total_grid_pts];
        let mut regs = vec![f64x4::splat(0.0); self.router.program.instructions.len()];

        let mut idx = 0;
        while idx < total_grid_pts {
            let mut xs = [0i32; 4];
            let mut ys = [0i32; 4];
            let mut zs = [0i32; 4];
            let count = (total_grid_pts - idx).min(4);
            for lane in 0..4 {
                let src = idx + lane.min(count - 1);
                xs[lane] = gx_buf[src];
                ys[lane] = gy_buf[src];
                zs[lane] = gz_buf[src];
            }

            self.eval_program_4x(xs, ys, zs, &mut regs);

            let d_arr = regs[self.router.final_density as usize].to_array();
            let b_arr = regs[self.router.barrier as usize].to_array();
            let f_arr = regs[self.router.fluid_level_floodedness as usize].to_array();
            let s_arr = regs[self.router.fluid_level_spread as usize].to_array();
            let l_arr = regs[self.router.lava as usize].to_array();

            for lane in 0..count {
                let dst = idx + lane;
                density_grid[dst] = d_arr[lane];
                barrier_grid[dst] = b_arr[lane];
                flood_grid[dst] = f_arr[lane];
                spread_grid[dst] = s_arr[lane];
                lava_grid[dst] = l_arr[lane];
            }
            idx += 4;
        }

        // Compute biomes (4x(height/4)x4 quart grid)
        let quart_y_count = height / 4;
        let biomes = if let Some(pre) = precomputed_biomes {
            pre.to_vec()
        } else {
            self.compute_biomes(chunk_x, chunk_z, quart_y_count, &mut regs)
        };

        // Preliminary surface height per 16x16 column
        let mut prelim_surface = [min_y; 256];
        let grid_idx = |cx: usize, cy: usize, cz: usize| (cy * grid_xz + cz) * grid_xz + cx;

        let mut blocks = vec![self.config.air_state; height * 256];
        let mut disabled_aquifer = DisabledAquifer {
            sea_level: self.config.sea_level,
            default_fluid: self.config.default_fluid_state,
            air_state: self.config.air_state,
        };
        let mut noise_aquifer = NoiseBasedAquifer {
            sea_level: self.config.sea_level,
            min_y,
            default_fluid: self.config.default_fluid_state,
            lava_state: self.config.lava_state,
            air_state: self.config.air_state,
            default_block: self.config.default_block_state,
            positional_random: &self.positional_random,
        };

        // Trilinear interpolation across each noise cell
        let inv_cw = 1.0 / (cw as f64);
        let inv_ch = 1.0 / (ch as f64);

        for cy in 0..cells_y {
            for cz in 0..cells_xz {
                for cx in 0..cells_xz {
                    let i000 = grid_idx(cx, cy, cz);
                    let i100 = grid_idx(cx + 1, cy, cz);
                    let i010 = grid_idx(cx, cy + 1, cz);
                    let i110 = grid_idx(cx + 1, cy + 1, cz);
                    let i001 = grid_idx(cx, cy, cz + 1);
                    let i101 = grid_idx(cx + 1, cy, cz + 1);
                    let i011 = grid_idx(cx, cy + 1, cz + 1);
                    let i111 = grid_idx(cx + 1, cy + 1, cz + 1);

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

                                let density = lerp3(
                                    dx,
                                    dy,
                                    dz,
                                    density_grid[i000],
                                    density_grid[i100],
                                    density_grid[i010],
                                    density_grid[i110],
                                    density_grid[i001],
                                    density_grid[i101],
                                    density_grid[i011],
                                    density_grid[i111],
                                );

                                let state = if density > 0.0 {
                                    let col = (local_z << 4) | local_x;
                                    if wy > prelim_surface[col] {
                                        prelim_surface[col] = wy;
                                    }
                                    self.config.default_block_state
                                } else {
                                    let col = (local_z << 4) | local_x;
                                    let opt = if self.config.aquifers_enabled {
                                        noise_aquifer.compute_substance(
                                            wx,
                                            wy,
                                            wz,
                                            density,
                                            barrier_grid[i000],
                                            flood_grid[i000],
                                            spread_grid[i000],
                                            lava_grid[i000],
                                            prelim_surface[col],
                                        )
                                    } else {
                                        disabled_aquifer.compute_substance(
                                            wx,
                                            wy,
                                            wz,
                                            density,
                                            0.0,
                                            0.0,
                                            0.0,
                                            0.0,
                                            prelim_surface[col],
                                        )
                                    };
                                    opt.unwrap_or(self.config.default_block_state)
                                };

                                blocks[((rel_y << 4) | local_z) << 4 | local_x] = state;
                            }
                        }
                    }
                }
            }
        }

        // Apply declarative SurfaceRules if present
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

                    // Find highest solid voxel in this column for prelim surface estimate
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
                        self.eval_program_4x([wx; 4], [top_wy; 4], [wz; 4], &mut regs);
                        let target = TargetPoint::from_floats(
                            regs[self.router.temperature as usize].to_array()[0] as f32,
                            regs[self.router.vegetation as usize].to_array()[0] as f32,
                            regs[self.router.continents as usize].to_array()[0] as f32,
                            regs[self.router.erosion as usize].to_array()[0] as f32,
                            regs[self.router.depth as usize].to_array()[0] as f32,
                            regs[self.router.ridges as usize].to_array()[0] as f32,
                        );
                        source.sample(wx.div_euclid(4), top_wy.div_euclid(4), wz.div_euclid(4), &target)
                    } else {
                        0
                    };

                    // Evaluate surface rule for top 4 solid voxels of the column (visible LOD crust)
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

                self.eval_program_4x(xs, ys, zs, regs);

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
                    let id = source.sample(base_qx + qx as i32, base_qy + qy as i32, base_qz + qz as i32, &target);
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

                let surface_depth_val = self.surface_depth_noise.get_value(wx as f64, 0.0, wz as f64);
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
                    ctx.y + extra >= ctx.water_height + *offset + ctx.surface_depth * *surface_depth_multiplier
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
                    let mut rng = self
                        .positional_random
                        .from_hash_of(random_name);
                    let _ = rng.next_long();
                    let mut pos_rng = self.positional_random.at(ctx.x, ctx.y, ctx.z);
                    (pos_rng.next_float() as f64) < prob
                }
            }
            SurfaceCondition::Not(inner) => !self.eval_surface_condition(inner, ctx),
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
            // Binary search interval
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
            linear + t * (1.0 - t) * (a * (1.0 - t) + b * t)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mc_worldgen_ir::DensityNode;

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
        let eval = NoiseChunkEvaluator::new(config, &ir, None, Some(BiomeSource::Fixed(7))).unwrap();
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
}
