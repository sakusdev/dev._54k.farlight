//! Vanilla-faithful `PerlinNoise`, `NormalNoise` (DoublePerlinNoise), and `BlendedNoise`
//! preserving exact octave summation order and coordinate wrapping.

use mc_rng::{
    clamped_lerp, AnyPositionalFactory, LegacyRandomSource, PositionalRandomFactory, RandomSource,
};
use mc_worldgen_ir::NoiseParameters;
use wide::f64x4;

use crate::noise::ImprovedNoise;

const WRAP_MODULUS: f64 = 33_554_432.0; // 2^25

/// Vanilla `PerlinNoise.wrap(double)` preventing precision loss at large coordinates.
#[inline]
pub fn wrap(x: f64) -> f64 {
    x - (x / WRAP_MODULUS + 0.5).floor() * WRAP_MODULUS
}

#[inline]
pub fn wrap_4x(x: f64x4) -> f64x4 {
    let arr = x.to_array();
    f64x4::new([wrap(arr[0]), wrap(arr[1]), wrap(arr[2]), wrap(arr[3])])
}

/// Vanilla `net.minecraft.world.level.levelgen.synth.PerlinNoise`.
#[derive(Debug, Clone)]
pub struct PerlinNoise {
    amplitudes: Vec<f64>,
    noise_levels: Vec<Option<ImprovedNoise>>,
    lowest_freq_input_factor: f64,
    lowest_freq_value_factor: f64,
    pub max_value: f64,
}

impl PerlinNoise {
    /// Creates a `PerlinNoise` using modern Xoroshiro-style octave initialization
    /// (`PerlinNoise.create(RandomSource, int firstOctave, DoubleList amplitudes)`).
    pub fn create<R: RandomSource>(
        rng: &mut R,
        first_octave: i32,
        amplitudes: &[f64],
        positional: Option<&AnyPositionalFactory>,
    ) -> Self {
        let len = amplitudes.len();
        let zero_idx = -first_octave;
        let mut noise_levels: Vec<Option<ImprovedNoise>> = vec![None; len];

        if let Some(factory) = positional {
            for (i, &amp) in amplitudes.iter().enumerate() {
                if amp != 0.0 {
                    let octave = first_octave + i as i32;
                    let mut oct_rng = factory.from_hash_of(&format!("octave_{octave}"));
                    noise_levels[i] = Some(ImprovedNoise::new(&mut oct_rng));
                }
            }
        } else {
            let base = ImprovedNoise::new(rng);
            if zero_idx >= 0 && (zero_idx as usize) < len && amplitudes[zero_idx as usize] != 0.0 {
                noise_levels[zero_idx as usize] = Some(base);
            }
            for i in (0..zero_idx).rev() {
                if (i as usize) < len {
                    if amplitudes[i as usize] != 0.0 {
                        noise_levels[i as usize] = Some(ImprovedNoise::new(rng));
                    } else {
                        rng.consume_count(262);
                    }
                }
            }
            for i in (zero_idx + 1).max(0)..(len as i32) {
                if amplitudes[i as usize] != 0.0 {
                    noise_levels[i as usize] = Some(ImprovedNoise::new(rng));
                } else {
                    rng.consume_count(262);
                }
            }
        }

        let lowest_freq_input_factor = 2.0_f64.powi(first_octave);
        let lowest_freq_value_factor =
            2.0_f64.powi((len as i32) - 1) / (2.0_f64.powi(len as i32) - 1.0);
        let max_value = edge_value(amplitudes, lowest_freq_value_factor, 2.0);

        Self {
            amplitudes: amplitudes.to_vec(),
            noise_levels,
            lowest_freq_input_factor,
            lowest_freq_value_factor,
            max_value,
        }
    }

    /// Scalar evaluation preserving exact vanilla octave summation order.
    #[inline]
    pub fn get_value(&self, x: f64, y: f64, z: f64) -> f64 {
        let mut sum = 0.0;
        let mut input_factor = self.lowest_freq_input_factor;
        let mut value_factor = self.lowest_freq_value_factor;

        for (i, level) in self.noise_levels.iter().enumerate() {
            if let Some(noise) = level {
                let sample = noise.noise(
                    wrap(x * input_factor),
                    wrap(y * input_factor),
                    wrap(z * input_factor),
                );
                sum += self.amplitudes[i] * sample * value_factor;
            }
            input_factor *= 2.0;
            value_factor /= 2.0;
        }
        sum
    }

    /// 4-lane SIMD evaluation preserving exact vanilla octave summation order.
    #[inline]
    pub fn get_value_4x(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
        let mut sum = f64x4::splat(0.0);
        let mut input_factor = self.lowest_freq_input_factor;
        let mut value_factor = self.lowest_freq_value_factor;

        for (i, level) in self.noise_levels.iter().enumerate() {
            if let Some(noise) = level {
                let f_in = f64x4::splat(input_factor);
                let sample = noise.noise_4x(wrap_4x(x * f_in), wrap_4x(y * f_in), wrap_4x(z * f_in));
                sum += f64x4::splat(self.amplitudes[i]) * sample * f64x4::splat(value_factor);
            }
            input_factor *= 2.0;
            value_factor /= 2.0;
        }
        sum
    }

    /// Returns octave noise matching vanilla `PerlinNoise.getOctaveNoise(int octave)`:
    /// `noiseLevels[noiseLevels.length - 1 - octave]`.
    #[inline]
    pub fn get_octave(&self, idx: usize) -> Option<&ImprovedNoise> {
        let rev = self.noise_levels.len().checked_sub(1 + idx)?;
        self.noise_levels.get(rev).and_then(|o| o.as_ref())
    }
}

fn edge_value(amplitudes: &[f64], lowest_value_factor: f64, scale: f64) -> f64 {
    let mut sum = 0.0;
    let mut vf = lowest_value_factor;
    for &amp in amplitudes {
        if amp != 0.0 {
            sum += amp * scale * vf;
        }
        vf /= 2.0;
    }
    sum
}

/// Vanilla `net.minecraft.world.level.levelgen.synth.NormalNoise` (DoublePerlinNoise).
#[derive(Debug, Clone)]
pub struct NormalNoise {
    value_factor: f64,
    first: PerlinNoise,
    second: PerlinNoise,
    pub max_value: f64,
}

const INPUT_FACTOR: f64 = 1.018_126_888_217_522_7; // 337.0 / 331.0

impl NormalNoise {
    pub fn create(params: &NoiseParameters, factory: &AnyPositionalFactory, name: &str) -> Self {
        let mut rng = factory.from_hash_of(name);
        let first_factory = rng.fork_positional();
        let first = PerlinNoise::create(
            &mut rng,
            params.first_octave,
            &params.amplitudes,
            Some(&first_factory),
        );
        let second_factory = rng.fork_positional();
        let second = PerlinNoise::create(
            &mut rng,
            params.first_octave,
            &params.amplitudes,
            Some(&second_factory),
        );

        let mut min_nz = i32::MAX;
        let mut max_nz = i32::MIN;
        for (i, &amp) in params.amplitudes.iter().enumerate() {
            if amp != 0.0 {
                min_nz = min_nz.min(i as i32);
                max_nz = max_nz.max(i as i32);
            }
        }
        let span = if max_nz >= min_nz {
            (max_nz - min_nz) as f64
        } else {
            0.0
        };
        let value_factor = (1.0 / 6.0) / expected_deviation(span);
        let max_value = (first.max_value + second.max_value) * value_factor;

        Self {
            value_factor,
            first,
            second,
            max_value,
        }
    }

    #[inline]
    pub fn get_value(&self, x: f64, y: f64, z: f64) -> f64 {
        let x2 = x * INPUT_FACTOR;
        let y2 = y * INPUT_FACTOR;
        let z2 = z * INPUT_FACTOR;
        (self.first.get_value(x, y, z) + self.second.get_value(x2, y2, z2)) * self.value_factor
    }

    #[inline]
    pub fn get_value_4x(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
        let f = f64x4::splat(INPUT_FACTOR);
        let a = self.first.get_value_4x(x, y, z);
        let b = self.second.get_value_4x(x * f, y * f, z * f);
        (a + b) * f64x4::splat(self.value_factor)
    }
}

#[inline]
fn expected_deviation(octave_span: f64) -> f64 {
    0.1 * (1.0 + 1.0 / (octave_span + 1.0))
}

/// Vanilla `BlendedNoise` (old-style terrain octaves used in Nether/End and Overworld).
#[derive(Debug, Clone)]
pub struct BlendedNoise {
    min_limit_noise: PerlinNoise,
    max_limit_noise: PerlinNoise,
    main_noise: PerlinNoise,
    xz_multiplier: f64,
    y_multiplier: f64,
    xz_factor: f64,
    y_factor: f64,
    smear_scale_multiplier: f64,
}

impl BlendedNoise {
    pub fn new<R: RandomSource>(
        rng: &mut R,
        xz_scale: f64,
        y_scale: f64,
        xz_factor: f64,
        y_factor: f64,
        smear_scale_multiplier: f64,
    ) -> Self {
        let amps16 = [1.0; 16];
        let amps8 = [1.0; 8];
        let min_limit_noise = PerlinNoise::create(rng, -15, &amps16, None);
        let max_limit_noise = PerlinNoise::create(rng, -15, &amps16, None);
        let main_noise = PerlinNoise::create(rng, -7, &amps8, None);
        Self {
            min_limit_noise,
            max_limit_noise,
            main_noise,
            xz_multiplier: 684.412 * xz_scale,
            y_multiplier: 684.412 * y_scale,
            xz_factor,
            y_factor,
            smear_scale_multiplier,
        }
    }

    pub fn compute(&self, x: i32, y: i32, z: i32) -> f64 {
        let dx = (x as f64) * self.xz_multiplier;
        let dy = (y as f64) * self.y_multiplier;
        let dz = (z as f64) * self.xz_multiplier;

        let mx = dx / self.xz_factor;
        let my = dy / self.y_factor;
        let mz = dz / self.xz_factor;

        let smear = self.y_multiplier * self.smear_scale_multiplier;
        let main_smear = smear / self.y_factor;

        let mut main_val = 0.0;
        let mut factor = 1.0;
        for i in 0..8 {
            if let Some(oct) = self.main_noise.get_octave(i) {
                main_val += oct.noise_with_y_scale(
                    wrap(mx * factor),
                    wrap(my * factor),
                    wrap(mz * factor),
                    main_smear * factor,
                    my * factor,
                ) / factor;
            }
            factor /= 2.0;
        }
        let blend = (main_val / 10.0 + 1.0) / 2.0;

        let mut min_val = 0.0;
        let mut max_val = 0.0;
        let mut factor = 1.0;
        for i in 0..16 {
            let wx = wrap(dx * factor);
            let wy = wrap(dy * factor);
            let wz = wrap(dz * factor);
            let ys = smear * factor;
            if blend < 1.0 {
                if let Some(oct) = self.min_limit_noise.get_octave(i) {
                    min_val += oct.noise_with_y_scale(wx, wy, wz, ys, dy * factor) / factor;
                }
            }
            if blend > 0.0 {
                if let Some(oct) = self.max_limit_noise.get_octave(i) {
                    max_val += oct.noise_with_y_scale(wx, wy, wz, ys, dy * factor) / factor;
                }
            }
            factor /= 2.0;
        }

        clamped_lerp(min_val / 512.0, max_val / 512.0, blend) / 128.0
    }

    /// 4-lane AVX2 SIMD evaluation matching [`Self::compute`] bit-for-bit.
    pub fn compute_4x(&self, xs: [i32; 4], ys: [i32; 4], zs: [i32; 4]) -> f64x4 {
        let vx = f64x4::new([xs[0] as f64, xs[1] as f64, xs[2] as f64, xs[3] as f64]);
        let vy = f64x4::new([ys[0] as f64, ys[1] as f64, ys[2] as f64, ys[3] as f64]);
        let vz = f64x4::new([zs[0] as f64, zs[1] as f64, zs[2] as f64, zs[3] as f64]);

        let dx = vx * f64x4::splat(self.xz_multiplier);
        let dy = vy * f64x4::splat(self.y_multiplier);
        let dz = vz * f64x4::splat(self.xz_multiplier);

        let mx = dx / f64x4::splat(self.xz_factor);
        let my = dy / f64x4::splat(self.y_factor);
        let mz = dz / f64x4::splat(self.xz_factor);

        let smear = self.y_multiplier * self.smear_scale_multiplier;
        let main_smear = smear / self.y_factor;

        let mut main_val = f64x4::splat(0.0);
        let mut factor = 1.0_f64;
        for i in 0..8 {
            if let Some(oct) = self.main_noise.get_octave(i) {
                let vf = f64x4::splat(factor);
                let my_f = my * vf;
                main_val += oct.noise_with_y_scale_4x(
                    wrap_4x(mx * vf),
                    wrap_4x(my_f),
                    wrap_4x(mz * vf),
                    main_smear * factor,
                    my_f,
                ) / vf;
            }
            factor /= 2.0;
        }
        let blend_v = (main_val / f64x4::splat(10.0) + f64x4::splat(1.0)) / f64x4::splat(2.0);
        let blend_arr = blend_v.to_array();
        let need_min = blend_arr.iter().any(|&b| b < 1.0);
        let need_max = blend_arr.iter().any(|&b| b > 0.0);

        let mut min_val = f64x4::splat(0.0);
        let mut max_val = f64x4::splat(0.0);
        let mut factor = 1.0_f64;
        for i in 0..16 {
            let vf = f64x4::splat(factor);
            let wx = wrap_4x(dx * vf);
            let dy_f = dy * vf;
            let wy = wrap_4x(dy_f);
            let wz = wrap_4x(dz * vf);
            let ys_f = smear * factor;
            if need_min {
                if let Some(oct) = self.min_limit_noise.get_octave(i) {
                    min_val += oct.noise_with_y_scale_4x(wx, wy, wz, ys_f, dy_f) / vf;
                }
            }
            if need_max {
                if let Some(oct) = self.max_limit_noise.get_octave(i) {
                    max_val += oct.noise_with_y_scale_4x(wx, wy, wz, ys_f, dy_f) / vf;
                }
            }
            factor /= 2.0;
        }

        let min_arr = min_val.to_array();
        let max_arr = max_val.to_array();
        f64x4::new([
            clamped_lerp(min_arr[0] / 512.0, max_arr[0] / 512.0, blend_arr[0]) / 128.0,
            clamped_lerp(min_arr[1] / 512.0, max_arr[1] / 512.0, blend_arr[1]) / 128.0,
            clamped_lerp(min_arr[2] / 512.0, max_arr[2] / 512.0, blend_arr[2]) / 128.0,
            clamped_lerp(min_arr[3] / 512.0, max_arr[3] / 512.0, blend_arr[3]) / 128.0,
        ])
    }
}

/// Vanilla 2D `net.minecraft.world.level.levelgen.synth.SimplexNoise` used by `EndIslandDensityFunction`.
#[derive(Debug, Clone)]
pub struct SimplexNoise {
    p: [u8; 256],
}

const SIMPLEX_GRADIENT: [[f64; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];

impl SimplexNoise {
    pub fn new<R: RandomSource>(rng: &mut R) -> Self {
        let _xo = rng.next_double() * 256.0;
        let _yo = rng.next_double() * 256.0;
        let _zo = rng.next_double() * 256.0;
        let mut p = [0u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for i in 0..256 {
            let j = rng.next_int_bound(256 - i as i32) as usize;
            p.swap(i, i + j);
        }
        Self { p }
    }

    #[inline]
    fn p_idx(&self, i: i32) -> i32 {
        self.p[(i & 0xFF) as usize] as i32
    }

    #[inline]
    fn corner_noise_2d(gi: usize, x: f64, y: f64) -> f64 {
        let t = 0.5 - x * x - y * y;
        if t < 0.0 {
            0.0
        } else {
            let t2 = t * t;
            let g = SIMPLEX_GRADIENT[gi];
            t2 * t2 * (g[0] * x + g[1] * y)
        }
    }

    /// 2D simplex noise matching `SimplexNoise.getValue(double x, double y)`.
    #[inline]
    pub fn get_value_2d(&self, x: f64, y: f64) -> f64 {
        let sqrt3 = 3.0_f64.sqrt();
        let f2 = 0.5 * (sqrt3 - 1.0);
        let g2 = (3.0 - sqrt3) / 6.0;

        let s = (x + y) * f2;
        let i = (x + s).floor() as i32;
        let j = (y + s).floor() as i32;
        let t = ((i + j) as f64) * g2;
        let x0 = x - ((i as f64) - t);
        let y0 = y - ((j as f64) - t);

        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
        let x1 = x0 - (i1 as f64) + g2;
        let y1 = y0 - (j1 as f64) + g2;
        let x2 = x0 - 1.0 + 2.0 * g2;
        let y2 = y0 - 1.0 + 2.0 * g2;

        let ii = i & 255;
        let jj = j & 255;
        let gi0 = (self.p_idx(ii + self.p_idx(jj)) % 12) as usize;
        let gi1 = (self.p_idx(ii + i1 + self.p_idx(jj + j1)) % 12) as usize;
        let gi2 = (self.p_idx(ii + 1 + self.p_idx(jj + 1)) % 12) as usize;

        let n0 = Self::corner_noise_2d(gi0, x0, y0);
        let n1 = Self::corner_noise_2d(gi1, x1, y1);
        let n2 = Self::corner_noise_2d(gi2, x2, y2);
        70.0 * (n0 + n1 + n2)
    }
}

/// Vanilla 1.21.1 `DensityFunctions.EndIslandDensityFunction`.
#[derive(Debug, Clone)]
pub struct EndIslandDensity {
    island_noise: SimplexNoise,
}

impl EndIslandDensity {
    pub fn new(world_seed: i64) -> Self {
        let mut rng = LegacyRandomSource::new(world_seed);
        rng.consume_count(17292);
        Self {
            island_noise: SimplexNoise::new(&mut rng),
        }
    }

    #[inline]
    pub fn get_height_value(&self, i: i32, j: i32) -> f32 {
        let k = i / 2;
        let l = j / 2;
        let m = i % 2;
        let n = j % 2;

        let dist = ((i as i64 * i as i64 + j as i64 * j as i64) as f32).sqrt();
        let mut f = (100.0f32 - dist * 8.0f32).clamp(-100.0f32, 80.0f32);

        for o in -12..=12 {
            for p in -12..=12 {
                let q = (k + o) as i64;
                let r = (l + p) as i64;
                if q * q + r * r > 4096
                    && self.island_noise.get_value_2d(q as f64, r as f64) < (-0.9_f32) as f64
                {
                    let g = ((q.abs() as f32) * 3439.0f32 + (r.abs() as f32) * 147.0f32) % 13.0f32
                        + 9.0f32;
                    let h = (m - o * 2) as f32;
                    let s = (n - p * 2) as f32;
                    let t = (100.0f32 - (h * h + s * s).sqrt() * g).clamp(-100.0f32, 80.0f32);
                    if t > f {
                        f = t;
                    }
                }
            }
        }
        f
    }

    #[inline]
    pub fn compute(&self, block_x: i32, block_z: i32) -> f64 {
        ((self.get_height_value(block_x / 8, block_z / 8) as f64) - 8.0) / 128.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_island_density_produces_main_island_void_and_outer_islands() {
        let end = EndIslandDensity::new(12345);
        assert!(end.compute(0, 0) > 0.5);
        assert!((end.compute(400, 0) - (-0.84375)).abs() < 1e-6);
        let mut found_outer_island = false;
        for bx in (1100..2500).step_by(32) {
            for bz in (-800..800).step_by(32) {
                if end.compute(bx, bz) > 0.0 {
                    found_outer_island = true;
                    break;
                }
            }
            if found_outer_island {
                break;
            }
        }
        assert!(found_outer_island, "expected outer End islands beyond 1024 blocks");
    }

    #[test]
    fn perlin_get_octave_matches_vanilla_reversed_index_order() {
        let mut rng = LegacyRandomSource::new(42);
        let amps = [1.0; 16];
        let perlin = PerlinNoise::create(&mut rng, -15, &amps, None);
        // Vanilla getOctaveNoise(0) returns noiseLevels[15] (octave 0),
        // and getOctaveNoise(15) returns noiseLevels[0] (octave -15).
        assert_eq!(
            perlin.get_octave(0).unwrap().xo,
            perlin.noise_levels[15].as_ref().unwrap().xo
        );
        assert_eq!(
            perlin.get_octave(15).unwrap().xo,
            perlin.noise_levels[0].as_ref().unwrap().xo
        );
        assert_ne!(
            perlin.get_octave(0).unwrap().xo,
            perlin.get_octave(15).unwrap().xo
        );
    }

    #[test]
    fn blended_noise_simd_matches_scalar_bit_for_bit() {
        let mut rng = LegacyRandomSource::new(123456);
        let bn = BlendedNoise::new(&mut rng, 0.25, 0.125, 80.0, 160.0, 8.0);
        let xs = [-160, -160, -160, -160];
        let ys = [-32, 0, 48, 96];
        let zs = [240, 240, 240, 240];
        let simd = bn.compute_4x(xs, ys, zs).to_array();
        for i in 0..4 {
            let scalar = bn.compute(xs[i], ys[i], zs[i]);
            assert_eq!(simd[i].to_bits(), scalar.to_bits(), "blended lane {i} mismatch");
        }
    }
}
