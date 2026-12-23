//! Vanilla-faithful 1.21.1 `Aquifer` (`DisabledAquifer` and `NoiseBasedAquifer`)
//! with chunk-cached Voronoi cell centers, lazily cached `FluidStatus` per Voronoi cell,
//! exact vanilla 13-offset surface sampling, floodedness thresholds, and barrier pressure.

use mc_rng::{clamped_map, floor_div, lerp, AnyPositionalFactory, PositionalRandomFactory, RandomSource};

/// Matches `DimensionType.WAY_BELOW_MIN_Y` (`-2033`): represents a dry aquifer cell without i32 overflow.
pub const WAY_BELOW_MIN_Y: i32 = -2033;

/// Vanilla 1.21.1 `Aquifer.NoiseBasedAquifer.SURFACE_SAMPLING_OFFSETS_IN_CHUNKS`.
const SURFACE_SAMPLING_OFFSETS_IN_CHUNKS: [(i32, i32); 13] = [
    (0, 0),
    (-2, -1),
    (-1, -1),
    (0, -1),
    (1, -1),
    (-3, 0),
    (-2, 0),
    (-1, 0),
    (1, 0),
    (-2, 1),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// Fluid level and block state returned by an [`Aquifer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FluidStatus {
    pub fluid_level: i32,
    pub fluid_state: u32,
}

impl FluidStatus {
    #[inline]
    pub const fn at(self, y: i32, air_state: u32) -> u32 {
        if y < self.fluid_level {
            self.fluid_state
        } else {
            air_state
        }
    }
}

/// On-demand vanilla-coordinate noise & preliminary-surface sampler for [`NoiseBasedAquifer`].
pub trait AquiferSampler {
    /// Returns vanilla `NoiseChunk.preliminarySurfaceLevel(block_x, block_z)` (snapped to quart grid).
    fn prelim_surface(&mut self, block_x: i32, block_z: i32) -> i32;
    /// Optional SIMD batch pre-warm for up to 13 surface sampling offsets around `(cx, cz)`.
    fn prefetch_prelim_surfaces(&mut self, _coords: &[(i32, i32)]) {}
    /// Evaluates `router.fluid_level_floodedness` at block coordinates `(x, y, z)`.
    fn floodedness(&mut self, block_x: i32, block_y: i32, block_z: i32) -> f64;
    /// Evaluates `router.fluid_level_spread` at aquifer-cell coordinates `(floor_div(x,16), floor_div(y,40), floor_div(z,16))`.
    fn spread(&mut self, cell_x: i32, cell_y: i32, cell_z: i32) -> f64;
    /// Evaluates `router.lava` at lava-cell coordinates `(floor_div(x,64), floor_div(y,40), floor_div(z,64))`.
    fn lava(&mut self, cell_x: i32, cell_y: i32, cell_z: i32) -> f64;
    /// Evaluates `router.barrier` at block coordinates `(x, y, z)`.
    fn barrier(&mut self, block_x: i32, block_y: i32, block_z: i32) -> f64;
    /// Evaluates vanilla `OverworldBiomeBuilder.isDeepDarkRegion(erosion, depth)` at `(x, y, z)`.
    fn is_deep_dark(&mut self, block_x: i32, block_y: i32, block_z: i32) -> bool;
}

/// Fast-path aquifer used when `aquifers_enabled == false`: fills air below `sea_level` with fluid.
#[derive(Debug, Clone, Copy)]
pub struct DisabledAquifer {
    pub sea_level: i32,
    pub default_fluid: u32,
    pub air_state: u32,
}

impl DisabledAquifer {
    #[inline]
    pub fn compute_substance(&self, y: i32, density: f64) -> Option<u32> {
        if density > 0.0 {
            None
        } else if y < self.sea_level {
            Some(self.default_fluid)
        } else {
            Some(self.air_state)
        }
    }
}

/// Vanilla-faithful `Aquifer.NoiseBasedAquifer` operating on 16x12x16 aquifer grid cells.
///
/// Precomputes Voronoi cell centers once per chunk (~560 cells) and lazily caches
/// `FluidStatus` per Voronoi cell so each underground aquifer cell is evaluated at most once.
pub struct NoiseBasedAquifer {
    pub sea_level: i32,
    pub min_y: i32,
    pub default_fluid: u32,
    pub lava_state: u32,
    pub air_state: u32,
    pub default_block: u32,
    min_gx: i32,
    min_gy: i32,
    min_gz: i32,
    size_x: usize,
    size_y: usize,
    size_z: usize,
    centers: Vec<(i32, i32, i32)>,
    statuses: Vec<Option<FluidStatus>>,
}

impl NoiseBasedAquifer {
    const X_SPACING: i32 = 16;
    const Y_SPACING: i32 = 12;
    const Z_SPACING: i32 = 16;

    #[allow(clippy::too_many_arguments)]
    pub fn for_chunk(
        base_x: i32,
        base_z: i32,
        min_y: i32,
        height: i32,
        sea_level: i32,
        default_fluid: u32,
        lava_state: u32,
        air_state: u32,
        default_block: u32,
        aquifer_random: &AnyPositionalFactory,
    ) -> Self {
        let min_gx = floor_div(base_x - 5, Self::X_SPACING) - 1;
        let max_gx = floor_div(base_x + 15 - 5, Self::X_SPACING) + 1;
        let min_gy = floor_div(min_y + 1, Self::Y_SPACING) - 1;
        let max_gy = floor_div(min_y + height + 1, Self::Y_SPACING) + 1;
        let min_gz = floor_div(base_z - 5, Self::Z_SPACING) - 1;
        let max_gz = floor_div(base_z + 15 - 5, Self::Z_SPACING) + 1;

        let size_x = (max_gx - min_gx + 1) as usize;
        let size_y = (max_gy - min_gy + 1) as usize;
        let size_z = (max_gz - min_gz + 1) as usize;
        let total = size_x * size_y * size_z;
        let mut centers = Vec::with_capacity(total);

        for gy in min_gy..=max_gy {
            for gz in min_gz..=max_gz {
                for gx in min_gx..=max_gx {
                    let mut rng = aquifer_random.at(gx, gy, gz);
                    let cx = gx * Self::X_SPACING + rng.next_int_bound(10);
                    let cy = gy * Self::Y_SPACING + rng.next_int_bound(9);
                    let cz = gz * Self::Z_SPACING + rng.next_int_bound(10);
                    centers.push((cx, cy, cz));
                }
            }
        }

        Self {
            sea_level,
            min_y,
            default_fluid,
            lava_state,
            air_state,
            default_block,
            min_gx,
            min_gy,
            min_gz,
            size_x,
            size_y,
            size_z,
            centers,
            statuses: vec![None; total],
        }
    }

    #[inline]
    fn cell_index(&self, gx: i32, gy: i32, gz: i32) -> usize {
        let ix = (gx - self.min_gx).clamp(0, (self.size_x - 1) as i32) as usize;
        let iy = (gy - self.min_gy).clamp(0, (self.size_y - 1) as i32) as usize;
        let iz = (gz - self.min_gz).clamp(0, (self.size_z - 1) as i32) as usize;
        (iy * self.size_z + iz) * self.size_x + ix
    }

    /// Vanilla `NoiseBasedChunkGenerator.createFluidPicker`.
    #[inline]
    fn global_fluid(&self, y: i32) -> FluidStatus {
        if y < (-54).min(self.sea_level) {
            FluidStatus {
                fluid_level: -54,
                fluid_state: self.lava_state,
            }
        } else {
            FluidStatus {
                fluid_level: self.sea_level,
                fluid_state: self.default_fluid,
            }
        }
    }

    #[inline]
    fn get_or_compute_status<S: AquiferSampler>(
        &mut self,
        idx: usize,
        sampler: &mut S,
    ) -> FluidStatus {
        if let Some(status) = self.statuses[idx] {
            return status;
        }
        let (cx, cy, cz) = self.centers[idx];
        let status = self.compute_fluid(cx, cy, cz, sampler);
        self.statuses[idx] = Some(status);
        status
    }

    /// Vanilla `Aquifer.NoiseBasedAquifer.computeFluid(int x, int y, int z)`.
    fn compute_fluid<S: AquiferSampler>(
        &self,
        cx: i32,
        cy: i32,
        cz: i32,
        sampler: &mut S,
    ) -> FluidStatus {
        let global = self.global_fluid(cy);
        let y_above = cy + 12;
        let y_below = cy - 12;

        // Check center (0, 0) first: if clearly above surface or flooded ocean right overhead,
        // return early WITHOUT computing the other 12 chunk offsets!
        let center_prelim = sampler.prelim_surface(cx, cz);
        let center_plus_8 = center_prelim.saturating_add(8);
        if y_below > center_plus_8 {
            return global;
        }
        let mut center_flooded = false;
        let center_g = self.global_fluid(center_plus_8);
        if center_g.at(center_plus_8, self.air_state) != self.air_state {
            center_flooded = true;
            if y_above > center_plus_8 {
                return center_g;
            }
        }

        // Batch-prefetch the remaining 12 offsets in 4-wide AVX2 SIMD.
        let mut rem_coords = [(0i32, 0i32); 12];
        for (slot, &(ox, oz)) in SURFACE_SAMPLING_OFFSETS_IN_CHUNKS[1..].iter().enumerate() {
            rem_coords[slot] = (cx + ox * 16, cz + oz * 16);
        }
        sampler.prefetch_prelim_surfaces(&rem_coords);

        let mut min_surface = center_prelim;
        for &(px, pz) in &rem_coords {
            let prelim = sampler.prelim_surface(px, pz);
            let surface_plus_8 = prelim.saturating_add(8);
            if y_above > surface_plus_8 {
                let g = self.global_fluid(surface_plus_8);
                if g.at(surface_plus_8, self.air_state) != self.air_state {
                    return g;
                }
            }
            min_surface = min_surface.min(prelim);
        }

        let fluid_level =
            self.compute_surface_level(cx, cy, cz, global, min_surface, center_flooded, sampler);
        let fluid_state = self.compute_fluid_type(cx, cy, cz, global, fluid_level, sampler);
        FluidStatus {
            fluid_level,
            fluid_state,
        }
    }

    /// Vanilla `Aquifer.NoiseBasedAquifer.computeSurfaceLevel`.
    #[allow(clippy::too_many_arguments)]
    fn compute_surface_level<S: AquiferSampler>(
        &self,
        cx: i32,
        cy: i32,
        cz: i32,
        global: FluidStatus,
        max_surface_level: i32,
        center_flooded: bool,
        sampler: &mut S,
    ) -> i32 {
        // Vanilla 1.21.1: Deep Dark / Ancient City regions are always dry caves.
        if sampler.is_deep_dark(cx, cy, cz) {
            return WAY_BELOW_MIN_Y;
        }
        let dist_below_surface = max_surface_level.saturating_add(8).saturating_sub(cy);
        let bias = if center_flooded {
            clamped_map(dist_below_surface as f64, 0.0, 64.0, 1.0, 0.0)
        } else {
            0.0
        };
        let floodedness = sampler.floodedness(cx, cy, cz).clamp(-1.0, 1.0);
        // Vanilla thresholds: near ocean floor (bias=1) => flooded > -0.3, dry <= -0.8;
        // deep underground / dry land (bias=0) => flooded > 0.8, dry <= 0.4.
        let t = 1.0 - bias;
        let flooded_threshold = lerp(t, -0.3, 0.8);
        let dry_threshold = lerp(t, -0.8, 0.4);

        if floodedness - flooded_threshold > 0.0 {
            global.fluid_level
        } else if floodedness - dry_threshold > 0.0 {
            self.compute_randomized_fluid_surface_level(cx, cy, cz, max_surface_level, sampler)
        } else {
            WAY_BELOW_MIN_Y
        }
    }

    /// Vanilla `Aquifer.NoiseBasedAquifer.computeRandomizedFluidSurfaceLevel`.
    fn compute_randomized_fluid_surface_level<S: AquiferSampler>(
        &self,
        cx: i32,
        cy: i32,
        cz: i32,
        max_surface_level: i32,
        sampler: &mut S,
    ) -> i32 {
        let sx = floor_div(cx, 16);
        let sy = floor_div(cy, 40);
        let sz = floor_div(cz, 16);
        let center_y = sy * 40 + 20;
        let spread = sampler.spread(sx, sy, sz) * 10.0;
        let quantized = (spread / 3.0).floor() as i32 * 3;
        (center_y + quantized).min(max_surface_level)
    }

    /// Vanilla `Aquifer.NoiseBasedAquifer.computeFluidType`.
    fn compute_fluid_type<S: AquiferSampler>(
        &self,
        cx: i32,
        cy: i32,
        cz: i32,
        global: FluidStatus,
        fluid_level: i32,
        sampler: &mut S,
    ) -> u32 {
        if fluid_level <= -10
            && fluid_level != WAY_BELOW_MIN_Y
            && global.fluid_state != self.lava_state
        {
            let lx = floor_div(cx, 64);
            let ly = floor_div(cy, 40);
            let lz = floor_div(cz, 64);
            if sampler.lava(lx, ly, lz).abs() > 0.3 {
                return self.lava_state;
            }
        }
        global.fluid_state
    }

    /// Vanilla `Aquifer.NoiseBasedAquifer.computeSubstance`.
    #[inline]
    pub fn compute_substance<S: AquiferSampler>(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        density: f64,
        col_prelim_surface: i32,
        sampler: &mut S,
    ) -> Option<u32> {
        if density > 0.0 {
            return None;
        }

        let global = self.global_fluid(y);
        // Deep lava layer below Y=-54: always lava (matches vanilla NoiseBasedAquifer.computeSubstance).
        if global.at(y, self.air_state) == self.lava_state {
            return Some(self.lava_state);
        }

        // Fast path: open sky well above preliminary surface (matches vanilla `y - 12 > prelim + 8`).
        if y > col_prelim_surface.saturating_add(20) {
            return Some(global.at(y, self.air_state));
        }

        // Vanilla 1.21.1: search 2x3x2 = 12 surrounding aquifer cells for the 3 closest Voronoi centers.
        let gx0 = floor_div(x - 5, Self::X_SPACING);
        let gy0 = floor_div(y + 1, Self::Y_SPACING);
        let gz0 = floor_div(z - 5, Self::Z_SPACING);

        let mut d1 = i32::MAX;
        let mut d2 = i32::MAX;
        let mut d3 = i32::MAX;
        let mut idx1 = 0usize;
        let mut idx2 = 0usize;
        let mut idx3 = 0usize;

        for dx in 0..=1 {
            let gx = gx0 + dx;
            for dy in -1..=1 {
                let gy = gy0 + dy;
                for dz in 0..=1 {
                    let gz = gz0 + dz;
                    let c_idx = self.cell_index(gx, gy, gz);
                    let (cx, cy, cz) = self.centers[c_idx];
                    let ddx = cx - x;
                    let ddy = cy - y;
                    let ddz = cz - z;
                    let dist = ddx * ddx + ddy * ddy + ddz * ddz;
                    if d1 >= dist {
                        idx3 = idx2;
                        idx2 = idx1;
                        idx1 = c_idx;
                        d3 = d2;
                        d2 = d1;
                        d1 = dist;
                    } else if d2 >= dist {
                        idx3 = idx2;
                        idx2 = c_idx;
                        d3 = d2;
                        d2 = dist;
                    } else if d3 >= dist {
                        idx3 = c_idx;
                        d3 = dist;
                    }
                }
            }
        }

        let s1 = self.get_or_compute_status(idx1, sampler);
        let state1 = s1.at(y, self.air_state);

        let sim12 = Self::similarity(d1, d2);
        if sim12 <= 0.0 {
            return Some(state1);
        }
        // Vanilla 1.21.1: no barrier between water right above the global Y=-54 lava floor.
        if state1 == self.default_fluid
            && self.global_fluid(y - 1).at(y - 1, self.air_state) == self.lava_state
        {
            return Some(state1);
        }

        let mut cached_barrier: Option<f64> = None;
        let s2 = self.get_or_compute_status(idx2, sampler);
        if s1 != s2 {
            let p12 = self.calculate_pressure(x, y, z, s1, s2, &mut cached_barrier, sampler);
            if density + sim12 * p12 > 0.0 {
                return Some(self.default_block);
            }
        }

        let s3 = self.get_or_compute_status(idx3, sampler);
        let sim13 = Self::similarity(d1, d3);
        if sim13 > 0.0 && s1 != s3 {
            let p13 = self.calculate_pressure(x, y, z, s1, s3, &mut cached_barrier, sampler);
            if density + sim12 * sim13 * p13 > 0.0 {
                return Some(self.default_block);
            }
        }

        let sim23 = Self::similarity(d2, d3);
        if sim23 > 0.0 && s2 != s3 {
            let p23 = self.calculate_pressure(x, y, z, s2, s3, &mut cached_barrier, sampler);
            if density + sim12 * sim23 * p23 > 0.0 {
                return Some(self.default_block);
            }
        }

        Some(state1)
    }

    #[inline]
    fn similarity(d_a: i32, d_b: i32) -> f64 {
        1.0 - ((d_b - d_a).abs() as f64) / 25.0
    }

    /// Exact vanilla 1.21.1 `Aquifer.NoiseBasedAquifer.calculatePressure`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn calculate_pressure<S: AquiferSampler>(
        &self,
        x: i32,
        y: i32,
        z: i32,
        a: FluidStatus,
        b: FluidStatus,
        cached_barrier: &mut Option<f64>,
        sampler: &mut S,
    ) -> f64 {
        let state_a = a.at(y, self.air_state);
        let state_b = b.at(y, self.air_state);
        if (state_a == self.lava_state && state_b == self.default_fluid)
            || (state_a == self.default_fluid && state_b == self.lava_state)
        {
            return 2.0;
        }
        let diff = (a.fluid_level - b.fluid_level).abs() as f64;
        if diff == 0.0 {
            return 0.0;
        }
        let avg = 0.5 * ((a.fluid_level + b.fluid_level) as f64);
        let q = (y as f64) + 0.5 - avg;
        let half_diff = diff * 0.5;
        let u = half_diff - q.abs();
        let w = if q > 0.0 {
            if u > 0.0 {
                u / 1.5
            } else {
                u / 2.5
            }
        } else {
            let v = u + 3.0;
            if v > 0.0 {
                v / 3.0
            } else {
                v / 10.0
            }
        };
        let barrier = if (-2.0..=2.0).contains(&w) {
            *cached_barrier.get_or_insert_with(|| sampler.barrier(x, y, z))
        } else {
            0.0
        };
        2.0 * (barrier + w)
    }
}
