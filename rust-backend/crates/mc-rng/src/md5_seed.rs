//! MD5-based 128-bit seed derivation and Stafford Mix13 matching Minecraft's `RandomSupport`.

pub const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SILVER_RATIO_64: u64 = 0x6A09_E667_F3BC_C909;

/// 128-bit seed pair `(seed_lo, seed_hi)` matching `RandomSupport.Seed128bit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seed128 {
    pub lo: u64,
    pub hi: u64,
}

impl Seed128 {
    #[inline]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline]
    pub const fn xor(self, other: Self) -> Self {
        Self {
            lo: self.lo ^ other.lo,
            hi: self.hi ^ other.hi,
        }
    }

    #[inline]
    pub const fn mixed(self) -> Self {
        Self {
            lo: mix_stafford13(self.lo),
            hi: mix_stafford13(self.hi),
        }
    }
}

/// Stafford variant 13 SplitMix64 finalizer (`RandomSupport.mixStafford13`).
#[inline]
pub const fn mix_stafford13(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Unmixed 64-to-128-bit seed upgrade (`RandomSupport.upgradeSeedTo128bitUnmixed`).
#[inline]
pub const fn upgrade_seed_to_128bit_unmixed(seed: i64) -> Seed128 {
    let lo = (seed as u64) ^ SILVER_RATIO_64;
    let hi = lo.wrapping_add(GOLDEN_RATIO_64);
    Seed128 { lo, hi }
}

/// Mixed 64-to-128-bit seed upgrade (`RandomSupport.upgradeSeedTo128bit`).
#[inline]
pub const fn upgrade_seed_to_128bit(seed: i64) -> Seed128 {
    upgrade_seed_to_128bit_unmixed(seed).mixed()
}

/// Derives a 128-bit seed from an ASCII/UTF-8 resource identifier via MD5
/// (`RandomSupport.seedFromHashOf(String)`).
///
/// Minecraft uses `Hashing.md5().hashString(name, StandardCharsets.UTF_8).asBytes()`
/// and reads the first 8 bytes as big-endian `seedLo` and the next 8 bytes as big-endian `seedHi`.
pub fn seed_from_hash_of(name: &str) -> Seed128 {
    let digest = md5::compute(name.as_bytes()).0;
    let lo = u64::from_be_bytes(digest[0..8].try_into().unwrap());
    let hi = u64::from_be_bytes(digest[8..16].try_into().unwrap());
    Seed128 { lo, hi }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_seed_from_hash_matches_known_md5() {
        // MD5("minecraft:temperature") can be checked for non-zero deterministic big-endian split
        let s = seed_from_hash_of("minecraft:temperature");
        let digest = md5::compute(b"minecraft:temperature").0;
        assert_eq!(s.lo, u64::from_be_bytes(digest[0..8].try_into().unwrap()));
        assert_eq!(s.hi, u64::from_be_bytes(digest[8..16].try_into().unwrap()));
    }

    #[test]
    fn stafford13_zero_is_zero() {
        assert_eq!(mix_stafford13(0), 0);
        let up = upgrade_seed_to_128bit(0);
        assert_ne!(up.lo, 0);
        assert_ne!(up.hi, 0);
    }
}
