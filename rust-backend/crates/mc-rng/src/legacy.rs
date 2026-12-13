//! Vanilla-faithful `LegacyRandomSource` (Java 48-bit LCG) and `LegacyPositionalRandomFactory`.

use crate::{get_seed, PositionalRandomFactory, RandomSource};

const MULTIPLIER: u64 = 25_214_903_917;
const INCREMENT: u64 = 11;
const MASK: u64 = (1u64 << 48) - 1;
const FLOAT_UNIT: f32 = 5.960_464_5e-8; // 2^-24
const DOUBLE_UNIT: f64 = 1.110_223_024_625_156_5e-16; // 2^-53

/// Minecraft `LegacyRandomSource` (48-bit LCG identical to `java.util.Random`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyRandomSource {
    seed: u64,
}

impl LegacyRandomSource {
    #[inline]
    pub const fn new(seed: i64) -> Self {
        Self {
            seed: ((seed as u64) ^ MULTIPLIER) & MASK,
        }
    }

    #[inline]
    pub fn set_seed(&mut self, seed: i64) {
        self.seed = ((seed as u64) ^ MULTIPLIER) & MASK;
    }

    #[inline]
    pub fn next_bits(&mut self, bits: u32) -> i32 {
        self.seed = self.seed.wrapping_mul(MULTIPLIER).wrapping_add(INCREMENT) & MASK;
        (self.seed >> (48 - bits)) as i32
    }

    #[inline]
    pub fn fork(&mut self) -> Self {
        Self::new(self.next_long())
    }

    #[inline]
    pub fn fork_positional(&mut self) -> LegacyPositionalRandomFactory {
        LegacyPositionalRandomFactory {
            seed: self.next_long(),
        }
    }
}

impl RandomSource for LegacyRandomSource {
    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_bits(32)
    }

    #[inline]
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        if (bound & (bound - 1)) == 0 {
            return (((bound as i64) * (self.next_bits(31) as i64)) >> 31) as i32;
        }
        loop {
            let bits = self.next_bits(31);
            let val = bits % bound;
            if bits - val + (bound - 1) >= 0 {
                return val;
            }
        }
    }

    #[inline]
    fn next_long(&mut self) -> i64 {
        let hi = self.next_bits(32) as i64;
        let lo = self.next_bits(32) as i64;
        (hi << 32).wrapping_add(lo)
    }

    #[inline]
    fn next_bool(&mut self) -> bool {
        self.next_bits(1) != 0
    }

    #[inline]
    fn next_float(&mut self) -> f32 {
        (self.next_bits(24) as f32) * FLOAT_UNIT
    }

    #[inline]
    fn next_double(&mut self) -> f64 {
        let hi = (self.next_bits(26) as i64) << 27;
        let lo = self.next_bits(27) as i64;
        ((hi + lo) as f64) * DOUBLE_UNIT
    }
}

/// Positional random factory matching `LegacyRandomSource.LegacyPositionalRandomFactory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LegacyPositionalRandomFactory {
    pub seed: i64,
}

impl PositionalRandomFactory for LegacyPositionalRandomFactory {
    type Rng = LegacyRandomSource;

    #[inline]
    fn at(&self, x: i32, y: i32, z: i32) -> Self::Rng {
        let pos_seed = get_seed(x, y, z);
        LegacyRandomSource::new(pos_seed ^ self.seed)
    }

    #[inline]
    fn from_hash_of(&self, name: &str) -> Self::Rng {
        let hash = java_string_hash_code(name) as i64;
        LegacyRandomSource::new(hash ^ self.seed)
    }

    #[inline]
    fn from_seed(&self, seed: i64) -> Self::Rng {
        LegacyRandomSource::new(seed ^ self.seed)
    }
}

/// Exact `java.lang.String.hashCode()` over UTF-16 code units.
fn java_string_hash_code(s: &str) -> i32 {
    let mut h: i32 = 0;
    for unit in s.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(unit as i32);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_matches_java_util_random_seed_0() {
        // Known outputs of `new java.util.Random(0L).nextInt()`
        let mut rng = LegacyRandomSource::new(0);
        assert_eq!(rng.next_int(), -1155484576);
        assert_eq!(rng.next_int(), -723955400);
        assert_eq!(rng.next_int(), 1033096058);
    }
}
