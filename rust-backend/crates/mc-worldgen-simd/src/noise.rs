//! Vanilla-faithful `ImprovedNoise` with both scalar and 4-lane `wide::f64x4` SIMD evaluation.
//!
//! All floating-point operations preserve strict IEEE 754 evaluation order without FMA.

use mc_rng::{lerp3, smoothstep, RandomSource};
use wide::f64x4;

/// Vanilla `SimplexNoise.GRADIENT` table (16 3D gradient vectors).
const GRADIENT: [[f64; 3]; 16] = [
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

/// Vanilla `net.minecraft.world.level.levelgen.synth.ImprovedNoise`.
#[derive(Debug, Clone)]
pub struct ImprovedNoise {
    pub xo: f64,
    pub yo: f64,
    pub zo: f64,
    p: [u8; 256],
}

impl ImprovedNoise {
    /// Initializes an `ImprovedNoise` octave from `rng` in exact vanilla order.
    pub fn new<R: RandomSource>(rng: &mut R) -> Self {
        let xo = rng.next_double() * 256.0;
        let yo = rng.next_double() * 256.0;
        let zo = rng.next_double() * 256.0;
        let mut p = [0u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for i in 0..256 {
            let j = rng.next_int_bound(256 - i as i32) as usize;
            p.swap(i, i + j);
        }
        Self { xo, yo, zo, p }
    }

    #[inline]
    fn perm(&self, i: i32) -> i32 {
        self.p[(i & 0xFF) as usize] as i32
    }

    #[inline]
    fn grad_dot(hash: i32, x: f64, y: f64, z: f64) -> f64 {
        let g = GRADIENT[(hash & 15) as usize];
        g[0] * x + g[1] * y + g[2] * z
    }

    /// Scalar evaluation matching `ImprovedNoise.noise(x, y, z)`.
    #[inline]
    pub fn noise(&self, x: f64, y: f64, z: f64) -> f64 {
        self.noise_with_y_scale(x, y, z, 0.0, 0.0)
    }

    /// Scalar evaluation matching `ImprovedNoise.noise(x, y, z, yScale, yMax)`.
    #[inline]
    pub fn noise_with_y_scale(&self, x: f64, y: f64, z: f64, y_scale: f64, y_max: f64) -> f64 {
        let dx = x + self.xo;
        let dy = y + self.yo;
        let dz = z + self.zo;

        let ix = dx.floor() as i32;
        let iy = dy.floor() as i32;
        let iz = dz.floor() as i32;

        let fx = dx - (ix as f64);
        let fy = dy - (iy as f64);
        let fz = dz - (iz as f64);

        let smear = if y_scale != 0.0 {
            let clamped = if y_max >= 0.0 && y_max < fy { y_max } else { fy };
            (clamped / y_scale + 1.0e-7_f64).floor() * y_scale
        } else {
            0.0
        };

        self.sample_and_lerp(ix, iy, iz, fx, fy - smear, fz, fy)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn sample_and_lerp(
        &self,
        ix: i32,
        iy: i32,
        iz: i32,
        fx: f64,
        fy_smeared: f64,
        fz: f64,
        fy: f64,
    ) -> f64 {
        let a = self.perm(ix);
        let b = self.perm(ix + 1);
        let aa = self.perm(a + iy);
        let ab = self.perm(a + iy + 1);
        let ba = self.perm(b + iy);
        let bb = self.perm(b + iy + 1);

        let g000 = Self::grad_dot(self.perm(aa + iz), fx, fy_smeared, fz);
        let g100 = Self::grad_dot(self.perm(ba + iz), fx - 1.0, fy_smeared, fz);
        let g010 = Self::grad_dot(self.perm(ab + iz), fx, fy_smeared - 1.0, fz);
        let g110 = Self::grad_dot(self.perm(bb + iz), fx - 1.0, fy_smeared - 1.0, fz);
        let g001 = Self::grad_dot(self.perm(aa + iz + 1), fx, fy_smeared, fz - 1.0);
        let g101 = Self::grad_dot(self.perm(ba + iz + 1), fx - 1.0, fy_smeared, fz - 1.0);
        let g011 = Self::grad_dot(self.perm(ab + iz + 1), fx, fy_smeared - 1.0, fz - 1.0);
        let g111 = Self::grad_dot(self.perm(bb + iz + 1), fx - 1.0, fy_smeared - 1.0, fz - 1.0);

        let u = smoothstep(fx);
        let v = smoothstep(fy);
        let w = smoothstep(fz);

        lerp3(u, v, w, g000, g100, g010, g110, g001, g101, g011, g111)
    }

    /// 4-lane SIMD evaluation using `wide::f64x4` with identical IEEE 754 math to [`Self::noise`].
    #[inline]
    pub fn noise_4x(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
        let dx = x + f64x4::splat(self.xo);
        let dy = y + f64x4::splat(self.yo);
        let dz = z + f64x4::splat(self.zo);

        let dx_arr = dx.to_array();
        let dy_arr = dy.to_array();
        let dz_arr = dz.to_array();

        let ix = [
            dx_arr[0].floor() as i32,
            dx_arr[1].floor() as i32,
            dx_arr[2].floor() as i32,
            dx_arr[3].floor() as i32,
        ];
        let iy = [
            dy_arr[0].floor() as i32,
            dy_arr[1].floor() as i32,
            dy_arr[2].floor() as i32,
            dy_arr[3].floor() as i32,
        ];
        let iz = [
            dz_arr[0].floor() as i32,
            dz_arr[1].floor() as i32,
            dz_arr[2].floor() as i32,
            dz_arr[3].floor() as i32,
        ];

        let fx = dx - f64x4::new([ix[0] as f64, ix[1] as f64, ix[2] as f64, ix[3] as f64]);
        let fy = dy - f64x4::new([iy[0] as f64, iy[1] as f64, iy[2] as f64, iy[3] as f64]);
        let fz = dz - f64x4::new([iz[0] as f64, iz[1] as f64, iz[2] as f64, iz[3] as f64]);

        let fx_a = fx.to_array();
        let fy_a = fy.to_array();
        let fz_a = fz.to_array();

        let mut g000 = [0.0; 4];
        let mut g100 = [0.0; 4];
        let mut g010 = [0.0; 4];
        let mut g110 = [0.0; 4];
        let mut g001 = [0.0; 4];
        let mut g101 = [0.0; 4];
        let mut g011 = [0.0; 4];
        let mut g111 = [0.0; 4];

        for lane in 0..4 {
            let a = self.perm(ix[lane]);
            let b = self.perm(ix[lane] + 1);
            let aa = self.perm(a + iy[lane]);
            let ab = self.perm(a + iy[lane] + 1);
            let ba = self.perm(b + iy[lane]);
            let bb = self.perm(b + iy[lane] + 1);

            let lx = fx_a[lane];
            let ly = fy_a[lane];
            let lz = fz_a[lane];

            g000[lane] = Self::grad_dot(self.perm(aa + iz[lane]), lx, ly, lz);
            g100[lane] = Self::grad_dot(self.perm(ba + iz[lane]), lx - 1.0, ly, lz);
            g010[lane] = Self::grad_dot(self.perm(ab + iz[lane]), lx, ly - 1.0, lz);
            g110[lane] = Self::grad_dot(self.perm(bb + iz[lane]), lx - 1.0, ly - 1.0, lz);
            g001[lane] = Self::grad_dot(self.perm(aa + iz[lane] + 1), lx, ly, lz - 1.0);
            g101[lane] = Self::grad_dot(self.perm(ba + iz[lane] + 1), lx - 1.0, ly, lz - 1.0);
            g011[lane] = Self::grad_dot(self.perm(ab + iz[lane] + 1), lx, ly - 1.0, lz - 1.0);
            g111[lane] = Self::grad_dot(self.perm(bb + iz[lane] + 1), lx - 1.0, ly - 1.0, lz - 1.0);
        }

        let u = smoothstep_4x(fx);
        let v = smoothstep_4x(fy);
        let w = smoothstep_4x(fz);

        lerp3_4x(
            u,
            v,
            w,
            f64x4::new(g000),
            f64x4::new(g100),
            f64x4::new(g010),
            f64x4::new(g110),
            f64x4::new(g001),
            f64x4::new(g101),
            f64x4::new(g011),
            f64x4::new(g111),
        )
    }
}

#[inline]
pub fn smoothstep_4x(x: f64x4) -> f64x4 {
    let six = f64x4::splat(6.0);
    let fifteen = f64x4::splat(15.0);
    let ten = f64x4::splat(10.0);
    x * x * x * (x * (x * six - fifteen) + ten)
}

#[inline]
pub fn lerp_4x(delta: f64x4, start: f64x4, end: f64x4) -> f64x4 {
    start + delta * (end - start)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn lerp3_4x(
    dx: f64x4,
    dy: f64x4,
    dz: f64x4,
    x000: f64x4,
    x100: f64x4,
    x010: f64x4,
    x110: f64x4,
    x001: f64x4,
    x101: f64x4,
    x011: f64x4,
    x111: f64x4,
) -> f64x4 {
    let y00 = lerp_4x(dx, x000, x100);
    let y10 = lerp_4x(dx, x010, x110);
    let y01 = lerp_4x(dx, x001, x101);
    let y11 = lerp_4x(dx, x011, x111);
    let z0 = lerp_4x(dy, y00, y10);
    let z1 = lerp_4x(dy, y01, y11);
    lerp_4x(dz, z0, z1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mc_rng::Xoroshiro128PlusPlus;

    #[test]
    fn improved_noise_simd_matches_scalar_bit_for_bit() {
        let mut rng = Xoroshiro128PlusPlus::from_seed(987654321);
        let noise = ImprovedNoise::new(&mut rng);
        let xs = [1.25, -4.75, 19.125, 0.5];
        let ys = [64.0, 12.5, -33.25, 100.75];
        let zs = [-8.5, 42.125, 3.0, -99.5];

        let simd = noise
            .noise_4x(f64x4::new(xs), f64x4::new(ys), f64x4::new(zs))
            .to_array();
        for i in 0..4 {
            let scalar = noise.noise(xs[i], ys[i], zs[i]);
            assert_eq!(simd[i].to_bits(), scalar.to_bits(), "lane {i} mismatch");
        }
    }
}
