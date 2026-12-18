//! Vanilla-faithful Minecraft 1.21.1 RNG implementations (`Xoroshiro128++`,
//! `LegacyRandomSource`), `PositionalRandomFactory`, MD5 seed derivation, and
//! strict IEEE 754 interpolation helpers without FMA.

pub mod legacy;
pub mod md5_seed;
pub mod xoroshiro;

pub use legacy::{LegacyPositionalRandomFactory, LegacyRandomSource};
pub use md5_seed::{mix_stafford13, seed_from_hash_of, upgrade_seed_to_128bit, Seed128};
pub use xoroshiro::{Xoroshiro128PlusPlus, XoroshiroPositionalRandomFactory};

/// Common interface matching Minecraft's `net.minecraft.util.RandomSource`.
pub trait RandomSource {
    fn next_int(&mut self) -> i32;
    fn next_int_bound(&mut self, bound: i32) -> i32;
    fn next_long(&mut self) -> i64;
    fn next_bool(&mut self) -> bool;
    fn next_float(&mut self) -> f32;
    fn next_double(&mut self) -> f64;

    fn next_int_between_inclusive(&mut self, min: i32, max: i32) -> i32 {
        self.next_int_bound(max - min + 1) + min
    }

    fn consume_count(&mut self, count: usize) {
        for _ in 0..count {
            self.next_int();
        }
    }
}

/// Positional random factory matching Minecraft's `PositionalRandomFactory`.
pub trait PositionalRandomFactory: Send + Sync {
    type Rng: RandomSource;

    fn at(&self, x: i32, y: i32, z: i32) -> Self::Rng;
    fn from_hash_of(&self, name: &str) -> Self::Rng;
    fn from_seed(&self, seed: i64) -> Self::Rng;
}

/// Polymorphic RNG enum allowing runtime selection between `Xoroshiro128++`
/// (Overworld/Nether 1.18+) and `LegacyRandomSource` (legacy / End / custom worlds).
#[derive(Debug, Clone)]
pub enum AnyRandom {
    Xoroshiro(Xoroshiro128PlusPlus),
    Legacy(LegacyRandomSource),
}

impl AnyRandom {
    /// Forks a positional factory from this RNG (`RandomSource.forkPositional()`).
    pub fn fork_positional(&mut self) -> AnyPositionalFactory {
        match self {
            Self::Xoroshiro(r) => AnyPositionalFactory::Xoroshiro(r.fork_positional()),
            Self::Legacy(r) => AnyPositionalFactory::Legacy(r.fork_positional()),
        }
    }
}

impl RandomSource for AnyRandom {
    #[inline]
    fn next_int(&mut self) -> i32 {
        match self {
            Self::Xoroshiro(r) => r.next_int(),
            Self::Legacy(r) => r.next_int(),
        }
    }

    #[inline]
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        match self {
            Self::Xoroshiro(r) => r.next_int_bound(bound),
            Self::Legacy(r) => r.next_int_bound(bound),
        }
    }

    #[inline]
    fn next_long(&mut self) -> i64 {
        match self {
            Self::Xoroshiro(r) => r.next_long(),
            Self::Legacy(r) => r.next_long(),
        }
    }

    #[inline]
    fn next_bool(&mut self) -> bool {
        match self {
            Self::Xoroshiro(r) => r.next_bool(),
            Self::Legacy(r) => r.next_bool(),
        }
    }

    #[inline]
    fn next_float(&mut self) -> f32 {
        match self {
            Self::Xoroshiro(r) => r.next_float(),
            Self::Legacy(r) => r.next_float(),
        }
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        match self {
            Self::Xoroshiro(r) => r.next_double(),
            Self::Legacy(r) => r.next_double(),
        }
    }
}

/// Polymorphic positional factory backed by either Xoroshiro or Legacy LCG.
#[derive(Debug, Clone)]
pub enum AnyPositionalFactory {
    Xoroshiro(XoroshiroPositionalRandomFactory),
    Legacy(LegacyPositionalRandomFactory),
}

impl AnyPositionalFactory {
    pub fn from_world_seed(seed: i64, use_legacy: bool) -> Self {
        if use_legacy {
            Self::Legacy(LegacyRandomSource::new(seed).fork_positional())
        } else {
            Self::Xoroshiro(Xoroshiro128PlusPlus::from_seed(seed).fork_positional())
        }
    }
}

impl PositionalRandomFactory for AnyPositionalFactory {
    type Rng = AnyRandom;

    fn at(&self, x: i32, y: i32, z: i32) -> Self::Rng {
        match self {
            Self::Xoroshiro(f) => AnyRandom::Xoroshiro(f.at(x, y, z)),
            Self::Legacy(f) => AnyRandom::Legacy(f.at(x, y, z)),
        }
    }

    fn from_hash_of(&self, name: &str) -> Self::Rng {
        match self {
            Self::Xoroshiro(f) => AnyRandom::Xoroshiro(f.from_hash_of(name)),
            Self::Legacy(f) => AnyRandom::Legacy(f.from_hash_of(name)),
        }
    }

    fn from_seed(&self, seed: i64) -> Self::Rng {
        match self {
            Self::Xoroshiro(f) => AnyRandom::Xoroshiro(f.from_seed(seed)),
            Self::Legacy(f) => AnyRandom::Legacy(f.from_seed(seed)),
        }
    }
}

// ---------------------------------------------------------------------------
// Strict IEEE 754 math helpers (no FMA contraction) matching `Mth`
// ---------------------------------------------------------------------------

/// Linear interpolation `start + delta * (end - start)` matching `Mth.lerp(double, double, double)`.
#[inline]
pub fn lerp(delta: f64, start: f64, end: f64) -> f64 {
    start + delta * (end - start)
}

/// Bilinear interpolation matching `Mth.lerp2`.
#[inline]
pub fn lerp2(delta_x: f64, delta_y: f64, x00: f64, x10: f64, x01: f64, x11: f64) -> f64 {
    lerp(delta_y, lerp(delta_x, x00, x10), lerp(delta_x, x01, x11))
}

/// Trilinear interpolation matching `Mth.lerp3`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn lerp3(
    delta_x: f64,
    delta_y: f64,
    delta_z: f64,
    x000: f64,
    x100: f64,
    x010: f64,
    x110: f64,
    x001: f64,
    x101: f64,
    x011: f64,
    x111: f64,
) -> f64 {
    lerp(
        delta_z,
        lerp2(delta_x, delta_y, x000, x100, x010, x110),
        lerp2(delta_x, delta_y, x001, x101, x011, x111),
    )
}

/// Clamped linear interpolation matching `Mth.clampedLerp(start, end, delta)`.
#[inline]
pub fn clamped_lerp(start: f64, end: f64, delta: f64) -> f64 {
    if delta < 0.0 {
        start
    } else if delta > 1.0 {
        end
    } else {
        lerp(delta, start, end)
    }
}

/// Maps `value` from `[from_min, from_max]` into `[to_min, to_max]` with clamping
/// (`Mth.clampedMap`).
#[inline]
pub fn clamped_map(value: f64, from_min: f64, from_max: f64, to_min: f64, to_max: f64) -> f64 {
    clamped_lerp(to_min, to_max, inverse_lerp(value, from_min, from_max))
}

/// Inverse linear interpolation matching `Mth.inverseLerp`.
#[inline]
pub fn inverse_lerp(value: f64, start: f64, end: f64) -> f64 {
    (value - start) / (end - start)
}

/// Quintic Perlin fade curve matching `Mth.smoothstep(double)`:
/// `x * x * x * (x * (x * 6.0 - 15.0) + 10.0)`.
#[inline]
pub fn smoothstep(x: f64) -> f64 {
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// Derivative of [`smoothstep`] matching `Mth.smoothstepDerivative(double)`.
#[inline]
pub fn smoothstep_derivative(x: f64) -> f64 {
    30.0 * x * x * (x - 1.0) * (x - 1.0)
}

/// Vanilla coordinate seed hash `Mth.getSeed(int x, int y, int z)`.
#[inline]
pub fn get_seed(x: i32, y: i32, z: i32) -> i64 {
    let mut l = (x as i64).wrapping_mul(3_129_871)
        ^ (z as i64).wrapping_mul(116_129_781)
        ^ (y as i64);
    l = l
        .wrapping_mul(l)
        .wrapping_mul(42_317_861)
        .wrapping_add(l.wrapping_mul(11));
    l >> 16
}

/// Exact floor division matching `Math.floorDiv(int, int)`.
#[inline]
pub const fn floor_div(a: i32, b: i32) -> i32 {
    a.div_euclid(b)
}

/// Exact floor modulo matching `Math.floorMod(int, int)`.
#[inline]
pub const fn floor_mod(a: i32, b: i32) -> i32 {
    a.rem_euclid(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_and_lerp_boundaries() {
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(0.5), 0.5);
        assert_eq!(smoothstep(1.0), 1.0);
        assert_eq!(lerp(0.25, 10.0, 20.0), 12.5);
        assert_eq!(clamped_lerp(10.0, 20.0, -0.5), 10.0);
        assert_eq!(clamped_lerp(10.0, 20.0, 1.5), 20.0);
        assert_eq!(clamped_map(5.0, 0.0, 10.0, 100.0, 200.0), 150.0);
    }
}
