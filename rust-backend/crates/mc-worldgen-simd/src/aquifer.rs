//! Vanilla-faithful `Aquifer` fluid/lava level and barrier evaluation.

use mc_rng::{floor_div, AnyPositionalFactory, PositionalRandomFactory, RandomSource};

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

/// Trait implemented by both [`DisabledAquifer`] and [`NoiseBasedAquifer`].
pub trait Aquifer {
    fn compute_substance(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        density: f64,
        barrier_noise: f64,
        floodedness_noise: f64,
        spread_noise: f64,
        lava_noise: f64,
        preliminary_surface: i32,
    ) -> Option<u32>;
}

/// Fast-path aquifer used when `aquifers_enabled == false`: fills air below `sea_level` with fluid.
#[derive(Debug, Clone, Copy)]
pub struct DisabledAquifer {
    pub sea_level: i32,
    pub default_fluid: u32,
    pub air_state: u32,
}

impl Aquifer for DisabledAquifer {
    #[inline]
    fn compute_substance(
        &mut self,
        _x: i32,
        y: i32,
        _z: i32,
        density: f64,
        _barrier_noise: f64,
        _floodedness_noise: f64,
        _spread_noise: f64,
        _lava_noise: f64,
        _preliminary_surface: i32,
    ) -> Option<u32> {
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
pub struct NoiseBasedAquifer<'a> {
    pub sea_level: i32,
    pub min_y: i32,
    pub default_fluid: u32,
    pub lava_state: u32,
    pub air_state: u32,
    pub default_block: u32,
    pub positional_random: &'a AnyPositionalFactory,
}

impl<'a> NoiseBasedAquifer<'a> {
    const X_SPACING: i32 = 16;
    const Y_SPACING: i32 = 12;
    const Z_SPACING: i32 = 16;

    /// Computes the fluid status for a single aquifer grid cell center.
    fn compute_fluid(
        &self,
        _bx: i32,
        by: i32,
        _bz: i32,
        floodedness: f64,
        spread: f64,
        lava: f64,
        preliminary_surface: i32,
    ) -> FluidStatus {
        let global_fluid = if by < -54 {
            FluidStatus {
                fluid_level: -54,
                fluid_state: self.lava_state,
            }
        } else {
            FluidStatus {
                fluid_level: self.sea_level,
                fluid_state: self.default_fluid,
            }
        };

        // Above or near preliminary surface: follow global sea level
        if by > preliminary_surface + 8 {
            return global_fluid;
        }

        let fluid_level = if floodedness > 0.5 {
            // Flooded cave: water/lava up to local surface
            let spread_level = (spread * 40.0).floor() as i32;
            (by + spread_level).min(preliminary_surface)
        } else if floodedness < -0.5 {
            // Dry cave
            self.min_y - 1
        } else {
            // Partial aquifer level
            let raw = (spread * 24.0).floor() as i32 + self.sea_level - 16;
            raw.clamp(self.min_y, preliminary_surface)
        };

        let fluid_state = if fluid_level <= -54 || (by < -10 && lava.abs() > 0.3) {
            self.lava_state
        } else {
            self.default_fluid
        };

        FluidStatus {
            fluid_level,
            fluid_state,
        }
    }

    #[inline]
    fn cell_center(&self, gx: i32, gy: i32, gz: i32) -> (i32, i32, i32) {
        let mut rng = self.positional_random.at(gx, gy, gz);
        let cx = gx * Self::X_SPACING + rng.next_int_bound(10);
        let cy = gy * Self::Y_SPACING + rng.next_int_bound(9);
        let cz = gz * Self::Z_SPACING + rng.next_int_bound(10);
        (cx, cy, cz)
    }
}

impl<'a> Aquifer for NoiseBasedAquifer<'a> {
    fn compute_substance(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        density: f64,
        barrier_noise: f64,
        floodedness_noise: f64,
        spread_noise: f64,
        lava_noise: f64,
        preliminary_surface: i32,
    ) -> Option<u32> {
        if density > 0.0 {
            return None;
        }

        // Find the 2 closest Voronoi aquifer centers in the 3x3x3 neighborhood
        let gx0 = floor_div(x - 5, Self::X_SPACING);
        let gy0 = floor_div(y + 1, Self::Y_SPACING);
        let gz0 = floor_div(z - 5, Self::Z_SPACING);

        let mut d1 = i32::MAX;
        let mut d2 = i32::MAX;
        let mut p1 = (x, y, z);
        let mut p2 = (x, y, z);

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let (cx, cy, cz) = self.cell_center(gx0 + dx, gy0 + dy, gz0 + dz);
                    let dist = (cx - x) * (cx - x) + (cy - y) * (cy - y) + (cz - z) * (cz - z);
                    if dist < d1 {
                        d2 = d1;
                        p2 = p1;
                        d1 = dist;
                        p1 = (cx, cy, cz);
                    } else if dist < d2 {
                        d2 = dist;
                        p2 = (cx, cy, cz);
                    }
                }
            }
        }

        let s1 = self.compute_fluid(
            p1.0,
            p1.1,
            p1.2,
            floodedness_noise,
            spread_noise,
            lava_noise,
            preliminary_surface,
        );
        let state1 = s1.at(y, self.air_state);

        // Evaluate barrier between closest two distinct fluid statuses
        let similarity = 1.0 - ((d2 - d1).abs() as f64) / 25.0;
        if similarity > 0.0 {
            let s2 = self.compute_fluid(
                p2.0,
                p2.1,
                p2.2,
                floodedness_noise,
                spread_noise,
                lava_noise,
                preliminary_surface,
            );
            if s1 != s2 {
                let pressure = calculate_pressure(y, s1, s2, barrier_noise);
                if density + pressure * similarity > 0.0 {
                    return Some(self.default_block);
                }
            }
        }

        Some(state1)
    }
}

#[inline]
fn calculate_pressure(y: i32, a: FluidStatus, b: FluidStatus, barrier_noise: f64) -> f64 {
    let diff = (a.fluid_level - b.fluid_level).abs() as f64;
    let avg = 0.5 * ((a.fluid_level + b.fluid_level) as f64);
    let dist_from_avg = ((y as f64) + 0.5 - avg).abs();
    let pressure = diff * 0.5 - dist_from_avg;
    let scaled = if pressure > 0.0 {
        pressure / 1.5
    } else {
        pressure / 2.5
    };
    scaled + barrier_noise * 0.5
}
