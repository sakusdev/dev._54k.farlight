//! Vanilla-faithful `Xoroshiro128++` RNG and `XoroshiroPositionalRandomFactory`.

use crate::md5_seed::{
    seed_from_hash_of, upgrade_seed_to_128bit, Seed128, GOLDEN_RATIO_64, SILVER_RATIO_64,
};
use crate::{get_seed, PositionalRandomFactory, RandomSource};

const FLOAT_UNIT: f32 = 5.960_464_5e-8; // 2^-24
const DOUBLE_UNIT: f64 = 1.110_223_024_625_156_5e-16; // 2^-53

/// Minecraft 1.21.1 `Xoroshiro128PlusPlus` PRNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xoroshiro128PlusPlus {
    lo: u64,
    hi: u64,
}

impl Xoroshiro128PlusPlus {
    /// Constructs from raw 128-bit state, applying vanilla's zero-state guard.
    #[inline]
    pub const fn from_state(mut lo: u64, mut hi: u64) -> Self {
        if (lo | hi) == 0 {
            lo = GOLDEN_RATIO_64;
            hi = SILVER_RATIO_64;
        }
        Self { lo, hi }
    }

    #[inline]
    pub const fn from_seed_128(seed: Seed128) -> Self {
        Self::from_state(seed.lo, seed.hi)
    }

    /// Constructs from a 64-bit world seed via `RandomSupport.upgradeSeedTo128bit`.
    #[inline]
    pub const fn from_seed(seed: i64) -> Self {
        Self::from_seed_128(upgrade_seed_to_128bit(seed))
    }

    #[inline]
    pub const fn state(&self) -> (u64, u64) {
        (self.lo, self.hi)
    }

    /// Core `Xoroshiro128++` step returning unsigned 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s0 = self.lo;
        let mut s1 = self.hi;
        let result = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        s1 ^= s0;
        self.lo = s0.rotate_left(49) ^ s1 ^ (s1 << 21);
        self.hi = s1.rotate_left(28);
        result
    }

    #[inline]
    pub fn next_bits(&mut self, bits: u32) -> u64 {
        self.next_u64() >> (64 - bits)
    }

    /// Forks a new independent `Xoroshiro128PlusPlus` (`XoroshiroRandomSource.fork`).
    #[inline]
    pub fn fork(&mut self) -> Self {
        let lo = self.next_u64();
        let hi = self.next_u64();
        Self::from_state(lo, hi)
    }

    /// Creates a `XoroshiroPositionalRandomFactory` (`XoroshiroRandomSource.forkPositional`).
    #[inline]
    pub fn fork_positional(&mut self) -> XoroshiroPositionalRandomFactory {
        let lo = self.next_u64();
        let hi = self.next_u64();
        XoroshiroPositionalRandomFactory {
            seed_lo: lo,
            seed_hi: hi,
        }
    }
}

impl RandomSource for Xoroshiro128PlusPlus {
    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_u64() as i32
    }

    #[inline]
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        let b = bound as u64;
        let mut r = (self.next_int() as u32) as u64;
        let mut m = r.wrapping_mul(b);
        let mut l = m & 0xFFFF_FFFF;
        if l < b {
            let threshold = ((bound as u32).wrapping_neg() % (bound as u32)) as u64;
            while l < threshold {
                r = (self.next_int() as u32) as u64;
                m = r.wrapping_mul(b);
                l = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as i32
    }

    #[inline]
    fn next_long(&mut self) -> i64 {
        self.next_u64() as i64
    }

    #[inline]
    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    #[inline]
    fn next_float(&mut self) -> f32 {
        (self.next_bits(24) as f32) * FLOAT_UNIT
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        (self.next_bits(53) as f64) * DOUBLE_UNIT
    }
}

/// Positional random factory matching `XoroshiroRandomSource.XoroshiroPositionalRandomFactory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XoroshiroPositionalRandomFactory {
    pub seed_lo: u64,
    pub seed_hi: u64,
}

impl PositionalRandomFactory for XoroshiroPositionalRandomFactory {
    type Rng = Xoroshiro128PlusPlus;

    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> Self::Rng {
        let pos_seed = get_seed(x, y, z) as u64;
        Xoroshiro128PlusPlus::from_state(pos_seed ^ self.seed_lo, self.seed_hi)
    }

    #[inline]
    fn from_hash_of(&self, name: &str) -> Self::Rng {
        let hashed = seed_from_hash_of(name);
        Xoroshiro128PlusPlus::from_state(hashed.lo ^ self.seed_lo, hashed.hi ^ self.seed_hi)
    }

    #[inline]
    fn from_seed(&self, seed: i64) -> Self::Rng {
        let s = seed as u64;
        Xoroshiro128PlusPlus::from_state(s ^ self.seed_lo, s ^ self.seed_hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xoroshiro_zero_seed_guard_and_step_vector() {
        let mut rng = Xoroshiro128PlusPlus::from_state(0, 0);
        assert_eq!(rng.state(), (GOLDEN_RATIO_64, SILVER_RATIO_64));

        // Independently verify first transition step
        let s0 = GOLDEN_RATIO_64;
        let s1 = SILVER_RATIO_64;
        let expected_out = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        let actual_out = rng.next_u64();
        assert_eq!(actual_out, expected_out);

        let xor_s1 = s1 ^ s0;
        let expected_lo = s0.rotate_left(49) ^ xor_s1 ^ (xor_s1 << 21);
        let expected_hi = xor_s1.rotate_left(28);
        assert_eq!(rng.state(), (expected_lo, expected_hi));
    }

    #[test]
    fn xoroshiro_deterministic_from_seed_and_bounds() {
        let mut a = Xoroshiro128PlusPlus::from_seed(123456789);
        let mut b = Xoroshiro128PlusPlus::from_seed(123456789);
        for _ in 0..100 {
            assert_eq!(a.next_long(), b.next_long());
            let v = a.next_int_bound(17);
            assert_eq!(v, b.next_int_bound(17));
            assert!((0..17).contains(&v));
            let d = a.next_double();
            assert_eq!(d, b.next_double());
            assert!((0.0..1.0).contains(&d));
        }
    }

    #[test]
    fn xoroshiro_positional_factory_reproducible() {
        let mut root = Xoroshiro128PlusPlus::from_seed(-42);
        let factory = root.fork_positional();
        let mut r1 = factory.from_hash_of("minecraft:continentalness");
        let mut r2 = factory.from_hash_of("minecraft:continentalness");
        assert_eq!(r1.next_long(), r2.next_long());
        assert_ne!(
            factory.at(1, 2, 3).next_long(),
            factory.at(1, 2, 4).next_long()
        );
    }
}
