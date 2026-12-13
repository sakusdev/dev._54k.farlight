//! Minecraft 1.21.1 `SimpleBitStorage` bit-packer.
//!
//! Matches `net.minecraft.util.SimpleBitStorage`: entries do **not** span across
//! `u64` (`long`) boundaries. Each `u64` stores `values_per_long = 64 / bits` entries
//! tightly from LSB upward, leaving `64 % bits` unused padding bits at the MSB.
//!
//! When `bits == 0` (SingleValue palette / `ZeroBitStorage`), `data` is empty and
//! `get(index)` always returns `0`.

/// Fixed-width non-spanning bit-packed array compatible with Minecraft's `SimpleBitStorage`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimpleBitStorage {
    bits: u8,
    size: usize,
    mask: u64,
    values_per_long: usize,
    data: Vec<u64>,
}

impl SimpleBitStorage {
    /// Allocates a zero-initialized `SimpleBitStorage` with `bits` per entry and `size` entries.
    ///
    /// Supports `bits == 0` (SingleValue), `bits = 4..=8` (Indirect blocks),
    /// `bits = 15` (Direct blocks), `bits = 1..=3` / `6` (biomes), and `bits = 9..=10` (heightmaps).
    pub fn new(bits: u8, size: usize) -> Self {
        assert!(bits <= 32, "SimpleBitStorage bits must be <= 32, got {bits}");
        if bits == 0 {
            return Self {
                bits: 0,
                size,
                mask: 0,
                values_per_long: 0,
                data: Vec::new(),
            };
        }
        let values_per_long = (64 / bits as usize).max(1);
        let long_count = size.div_ceil(values_per_long);
        let mask = (1u64 << bits) - 1;
        Self {
            bits,
            size,
            mask,
            values_per_long,
            data: vec![0u64; long_count],
        }
    }

    /// Wraps an existing raw `Vec<u64>` after validating its length.
    pub fn from_raw(bits: u8, size: usize, data: Vec<u64>) -> Result<Self, String> {
        if bits > 32 {
            return Err(format!("invalid bits_per_entry: {bits}"));
        }
        if bits == 0 {
            if !data.is_empty() {
                return Err(format!(
                    "expected empty storage for 0-bit palette, got {} longs",
                    data.len()
                ));
            }
            return Ok(Self {
                bits: 0,
                size,
                mask: 0,
                values_per_long: 0,
                data,
            });
        }
        let values_per_long = 64 / bits as usize;
        let expected_longs = size.div_ceil(values_per_long);
        if data.len() != expected_longs {
            return Err(format!(
                "SimpleBitStorage length mismatch: expected {expected_longs} longs for bits={bits}, size={size}, got {}",
                data.len()
            ));
        }
        let mask = (1u64 << bits) - 1;
        Ok(Self {
            bits,
            size,
            mask,
            values_per_long,
            data,
        })
    }

    #[inline]
    pub const fn bits(&self) -> u8 {
        self.bits
    }

    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub const fn values_per_long(&self) -> usize {
        self.values_per_long
    }

    #[inline]
    pub fn raw(&self) -> &[u64] {
        &self.data
    }

    #[inline]
    pub fn into_raw(self) -> Vec<u64> {
        self.data
    }

    #[inline]
    pub fn get(&self, index: usize) -> u32 {
        debug_assert!(index < self.size, "index {index} out of bounds {}", self.size);
        if self.bits == 0 {
            return 0;
        }
        let cell = index / self.values_per_long;
        let bit_offset = (index - cell * self.values_per_long) * (self.bits as usize);
        ((self.data[cell] >> bit_offset) & self.mask) as u32
    }

    #[inline]
    pub fn set(&mut self, index: usize, value: u32) {
        debug_assert!(index < self.size, "index {index} out of bounds {}", self.size);
        if self.bits == 0 {
            debug_assert_eq!(value, 0);
            return;
        }
        debug_assert!((value as u64) <= self.mask, "value {value} exceeds {}-bit mask", self.bits);
        let cell = index / self.values_per_long;
        let bit_offset = (index - cell * self.values_per_long) * (self.bits as usize);
        let word = self.data[cell];
        self.data[cell] = (word & !(self.mask << bit_offset)) | (((value as u64) & self.mask) << bit_offset);
    }

    /// Packs a slice of `u32` values into a new `SimpleBitStorage`.
    pub fn pack(bits: u8, values: &[u32]) -> Self {
        let mut storage = Self::new(bits, values.len());
        if bits == 0 {
            return storage;
        }
        for (i, &v) in values.iter().enumerate() {
            storage.set(i, v);
        }
        storage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_bit_storage_non_spanning_layout() {
        // 5-bit entries: 64 / 5 = 12 entries per u64 (bits 60..63 unused!)
        // 4096 entries -> ceil(4096 / 12) = 342 longs
        let mut s = SimpleBitStorage::new(5, 4096);
        assert_eq!(s.values_per_long(), 12);
        assert_eq!(s.raw().len(), 342);

        for i in 0..4096 {
            s.set(i, (i as u32) & 0x1F);
        }
        // Verify top 4 padding bits of first long are zero (no spanning)
        assert_eq!(s.raw()[0] >> 60, 0);
        for i in 0..4096 {
            assert_eq!(s.get(i), (i as u32) & 0x1F);
        }
    }

    #[test]
    fn simple_bit_storage_all_palette_modes() {
        // SingleValue (0-bit)
        let s0 = SimpleBitStorage::new(0, 4096);
        assert!(s0.raw().is_empty());
        assert_eq!(s0.get(1234), 0);

        // Indirect 4..=8 bits and Direct 15 bits
        for bits in [4u8, 5, 6, 7, 8, 9, 10, 15] {
            let max_val = (1u32 << bits) - 1;
            let count: usize = if bits == 9 || bits == 10 { 256 } else { 4096 };
            let values: Vec<u32> = (0..count).map(|i| ((i * 37) as u32) & max_val).collect();
            let packed = SimpleBitStorage::pack(bits, &values);
            let expected_longs = count.div_ceil(64 / bits as usize);
            assert_eq!(packed.raw().len(), expected_longs);
            for (i, &expected) in values.iter().enumerate() {
                assert_eq!(packed.get(i), expected, "mismatch at bits={bits}, idx={i}");
            }
        }
    }
}
