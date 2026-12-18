//! Vanilla-faithful `PerlinNoise`, `NormalNoise` (DoublePerlinNoise), and `BlendedNoise`
//! preserving exact octave summation order and coordinate wrapping.

use mc_rng::{clamped_lerp, AnyPositionalFactory, PositionalRandomFactory, RandomSource};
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

    #[inline]
    pub fn get_octave(&self, idx: usize) -> Option<&ImprovedNoise> {
        self.noise_levels.get(idx).and_then(|o| o.as_ref())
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
}
