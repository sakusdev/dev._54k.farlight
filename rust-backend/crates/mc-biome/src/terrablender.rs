//! TerraBlender 2D Zoom layer region selector and unified [`BiomeSource`] decoder.

use bytes::{BufMut, BytesMut};

use crate::rtree::{read_i64, read_u32, read_u8, BiomeIrError, ClimateRTree, TargetPoint};

/// Single TerraBlender region paired with its weight and climate RTree.
#[derive(Debug, Clone)]
pub struct RegionEntry {
    pub weight: u32,
    pub rtree: ClimateRTree,
}

/// 2D Zoom layer matching TerraBlender's `ZoomLayer` (`FUZZY` and `NORMAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoomLayer {
    Fuzzy { salt: i64 },
    Normal { salt: i64 },
}

/// TerraBlender multi-region biome source using 2D Zoom layers to select a region RTree.
#[derive(Debug, Clone)]
pub struct TerraBlenderSource {
    pub world_seed: i64,
    pub zoom_layers: Vec<ZoomLayer>,
    pub regions: Vec<RegionEntry>,
    total_weight: u32,
}

impl TerraBlenderSource {
    pub fn new(world_seed: i64, zoom_layers: Vec<ZoomLayer>, regions: Vec<RegionEntry>) -> Self {
        let total_weight = regions.iter().map(|r| r.weight).sum::<u32>().max(1);
        Self {
            world_seed,
            zoom_layers,
            regions,
            total_weight,
        }
    }

    /// Selects the region index at quart coordinates `(quart_x, quart_z)`.
    pub fn select_region_index(&self, quart_x: i32, quart_z: i32) -> usize {
        if self.regions.len() <= 1 {
            return 0;
        }
        self.eval_layer(self.zoom_layers.len(), quart_x, quart_z)
    }

    /// Samples a biome ID at `(quart_x, quart_z)` for the given 6D [`TargetPoint`].
    #[inline]
    pub fn sample_biome(&self, quart_x: i32, quart_z: i32, target: &TargetPoint) -> u32 {
        let region_idx = self.select_region_index(quart_x, quart_z);
        self.regions[region_idx].rtree.search(target)
    }

    fn eval_layer(&self, depth: usize, x: i32, z: i32) -> usize {
        if depth == 0 {
            return self.sample_initial_region(x, z);
        }

        let layer = self.zoom_layers[depth - 1];
        let px = x >> 1;
        let pz = z >> 1;
        let p00 = self.eval_layer(depth - 1, px, pz);

        let rx = x & 1;
        let rz = z & 1;
        if rx == 0 && rz == 0 {
            return p00;
        }

        let salt = match layer {
            ZoomLayer::Fuzzy { salt } | ZoomLayer::Normal { salt } => salt,
        };
        let mut seed = mix_layer_seed(self.world_seed, salt);
        seed = mix_coord_seed(seed, (x & !1) as i64, (z & !1) as i64);

        let p01 = self.eval_layer(depth - 1, px, pz + 1);
        let p10 = self.eval_layer(depth - 1, px + 1, pz);
        let p11 = self.eval_layer(depth - 1, px + 1, pz + 1);

        if rx == 0 {
            return if next_random(&mut seed, 2) == 0 { p00 } else { p01 };
        }
        if rz == 0 {
            return if next_random(&mut seed, 2) == 0 { p00 } else { p10 };
        }

        match layer {
            ZoomLayer::Fuzzy { .. } => match next_random(&mut seed, 4) {
                0 => p00,
                1 => p10,
                2 => p01,
                _ => p11,
            },
            ZoomLayer::Normal { .. } => mode_or_random(&mut seed, p00, p10, p01, p11),
        }
    }

    fn sample_initial_region(&self, x: i32, z: i32) -> usize {
        let mut seed = mix_layer_seed(self.world_seed, 1);
        seed = mix_coord_seed(seed, x as i64, z as i64);
        let mut pick = next_random(&mut seed, self.total_weight as i32) as u32;
        for (idx, region) in self.regions.iter().enumerate() {
            if pick < region.weight {
                return idx;
            }
            pick -= region.weight;
        }
        self.regions.len().saturating_sub(1)
    }
}

/// Vanilla / TerraBlender 64-bit LCG step (`LinearCongruentialGenerator.next`).
#[inline]
const fn lcg_next(seed: i64, salt: i64) -> i64 {
    let s = seed
        .wrapping_mul(seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407));
    s.wrapping_add(salt)
}

#[inline]
const fn mix_layer_seed(world_seed: i64, salt: i64) -> i64 {
    let mut s = lcg_next(salt, salt);
    s = lcg_next(s, salt);
    s = lcg_next(s, salt);
    let mut out = lcg_next(world_seed, s);
    out = lcg_next(out, s);
    lcg_next(out, s)
}

#[inline]
const fn mix_coord_seed(layer_seed: i64, x: i64, z: i64) -> i64 {
    let mut s = lcg_next(layer_seed, x);
    s = lcg_next(s, z);
    s = lcg_next(s, x);
    lcg_next(s, z)
}

#[inline]
fn next_random(seed: &mut i64, bound: i32) -> i32 {
    let val = ((*seed >> 24).rem_euclid(bound as i64)) as i32;
    *seed = lcg_next(*seed, *seed);
    val
}

#[inline]
fn mode_or_random(seed: &mut i64, a: usize, b: usize, c: usize, d: usize) -> usize {
    if b == c && c == d {
        return b;
    }
    if a == b && a == c {
        return a;
    }
    if a == b && a == d {
        return a;
    }
    if a == c && a == d {
        return a;
    }
    if a == b && c != d {
        return a;
    }
    if a == c && b != d {
        return a;
    }
    if a == d && b != c {
        return a;
    }
    if b == c && a != d {
        return b;
    }
    if b == d && a != c {
        return b;
    }
    if c == d && a != b {
        return c;
    }
    match next_random(seed, 4) {
        0 => a,
        1 => b,
        2 => c,
        _ => d,
    }
}

/// Unified biome source synced from the Minecraft server in `RegisterWorldContext`.
#[derive(Debug, Clone)]
pub enum BiomeSource {
    Fixed(u32),
    MultiNoise(ClimateRTree),
    TerraBlender(TerraBlenderSource),
}

const TAG_FIXED: u8 = 0x01;
const TAG_MULTI_NOISE: u8 = 0x02;
const TAG_TERRA_BLENDER: u8 = 0x03;

impl BiomeSource {
    #[inline]
    pub fn sample(&self, quart_x: i32, _quart_y: i32, quart_z: i32, target: &TargetPoint) -> u32 {
        match self {
            Self::Fixed(id) => *id,
            Self::MultiNoise(tree) => tree.search(target),
            Self::TerraBlender(tb) => tb.sample_biome(quart_x, quart_z, target),
        }
    }

    pub fn encode(&self, dst: &mut BytesMut) {
        match self {
            Self::Fixed(id) => {
                dst.put_u8(TAG_FIXED);
                dst.put_u32_le(*id);
            }
            Self::MultiNoise(tree) => {
                dst.put_u8(TAG_MULTI_NOISE);
                tree.encode(dst);
            }
            Self::TerraBlender(tb) => {
                dst.put_u8(TAG_TERRA_BLENDER);
                dst.put_i64_le(tb.world_seed);
                dst.put_u32_le(tb.zoom_layers.len() as u32);
                for layer in &tb.zoom_layers {
                    match *layer {
                        ZoomLayer::Fuzzy { salt } => {
                            dst.put_u8(0);
                            dst.put_i64_le(salt);
                        }
                        ZoomLayer::Normal { salt } => {
                            dst.put_u8(1);
                            dst.put_i64_le(salt);
                        }
                    }
                }
                dst.put_u32_le(tb.regions.len() as u32);
                for reg in &tb.regions {
                    dst.put_u32_le(reg.weight);
                    reg.rtree.encode(dst);
                }
            }
        }
    }

    pub fn decode(mut src: &[u8]) -> Result<Self, BiomeIrError> {
        match read_u8(&mut src)? {
            TAG_FIXED => Ok(Self::Fixed(read_u32(&mut src)?)),
            TAG_MULTI_NOISE => Ok(Self::MultiNoise(ClimateRTree::decode(&mut src)?)),
            TAG_TERRA_BLENDER => {
                let world_seed = read_i64(&mut src)?;
                let layer_count = read_u32(&mut src)? as usize;
                let mut zoom_layers = Vec::with_capacity(layer_count.min(32));
                for _ in 0..layer_count {
                    let kind = read_u8(&mut src)?;
                    let salt = read_i64(&mut src)?;
                    match kind {
                        0 => zoom_layers.push(ZoomLayer::Fuzzy { salt }),
                        1 => zoom_layers.push(ZoomLayer::Normal { salt }),
                        other => return Err(BiomeIrError::UnknownTag(other)),
                    }
                }
                let region_count = read_u32(&mut src)? as usize;
                let mut regions = Vec::with_capacity(region_count.min(256));
                for _ in 0..region_count {
                    let weight = read_u32(&mut src)?;
                    let rtree = ClimateRTree::decode(&mut src)?;
                    regions.push(RegionEntry { weight, rtree });
                }
                Ok(Self::TerraBlender(TerraBlenderSource::new(
                    world_seed,
                    zoom_layers,
                    regions,
                )))
            }
            other => Err(BiomeIrError::UnknownTag(other)),
        }
    }
}
