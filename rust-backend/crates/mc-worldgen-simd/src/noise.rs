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

/// Split SoA gradient tables for direct AVX2 `vgatherdpd` loading (exact match to `GRADIENT`).
#[cfg(target_arch = "x86_64")]
const GRAD_X: [f64; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
#[cfg(target_arch = "x86_64")]
const GRAD_Y: [f64; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
#[cfg(target_arch = "x86_64")]
const GRAD_Z: [f64; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

/// Vanilla `net.minecraft.world.level.levelgen.synth.ImprovedNoise`.
#[derive(Debug, Clone)]
pub struct ImprovedNoise {
    pub xo: f64,
    pub yo: f64,
    pub zo: f64,
    p: [u8; 256],
    /// Pre-widened `i32` permutation table for zero-conversion AVX2 `vpgatherdd` lookups.
    #[cfg(target_arch = "x86_64")]
    p32: [i32; 256],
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
        #[cfg(target_arch = "x86_64")]
        let p32 = std::array::from_fn(|i| p[i] as i32);
        Self {
            xo,
            yo,
            zo,
            p,
            #[cfg(target_arch = "x86_64")]
            p32,
        }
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

    /// 4-lane SIMD evaluation using hand-tuned AVX2 intrinsics on x86_64 (`vroundpd`, `vpgatherdd`,
    /// `vgatherdpd`, `vmulpd`, `vaddpd`, `vsubpd`) with bit-for-bit IEEE 754 parity to [`Self::noise`].
    #[inline]
    pub fn noise_4x(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: `target_feature = "avx2"` is guaranteed at compile time on this target.
            unsafe { self.noise_4x_avx2(x, y, z) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.noise_4x_fallback(x, y, z)
        }
    }

    /// 4-lane SIMD evaluation matching [`Self::noise_with_y_scale`] (used by `BlendedNoise`)
    /// with bit-for-bit IEEE 754 parity.
    #[inline]
    pub fn noise_with_y_scale_4x(
        &self,
        x: f64x4,
        y: f64x4,
        z: f64x4,
        y_scale: f64,
        y_max: f64x4,
    ) -> f64x4 {
        if y_scale == 0.0 {
            return self.noise_4x(x, y, z);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: `target_feature = "avx2"` is guaranteed at compile time on this target.
            unsafe { self.noise_with_y_scale_4x_avx2(x, y, z, y_scale, y_max) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let xa = x.to_array();
            let ya = y.to_array();
            let za = z.to_array();
            let ma = y_max.to_array();
            f64x4::new([
                self.noise_with_y_scale(xa[0], ya[0], za[0], y_scale, ma[0]),
                self.noise_with_y_scale(xa[1], ya[1], za[1], y_scale, ma[1]),
                self.noise_with_y_scale(xa[2], ya[2], za[2], y_scale, ma[2]),
                self.noise_with_y_scale(xa[3], ya[3], za[3], y_scale, ma[3]),
            ])
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn noise_with_y_scale_4x_avx2(
        &self,
        x: f64x4,
        y: f64x4,
        z: f64x4,
        y_scale: f64,
        y_max: f64x4,
    ) -> f64x4 {
        use std::arch::x86_64::*;

        let vx = _mm256_loadu_pd(x.as_array_ref().as_ptr());
        let vy = _mm256_loadu_pd(y.as_array_ref().as_ptr());
        let vz = _mm256_loadu_pd(z.as_array_ref().as_ptr());
        let vymax = _mm256_loadu_pd(y_max.as_array_ref().as_ptr());

        let dx = _mm256_add_pd(vx, _mm256_set1_pd(self.xo));
        let dy = _mm256_add_pd(vy, _mm256_set1_pd(self.yo));
        let dz = _mm256_add_pd(vz, _mm256_set1_pd(self.zo));

        let flx = _mm256_floor_pd(dx);
        let fly = _mm256_floor_pd(dy);
        let flz = _mm256_floor_pd(dz);

        let ix = _mm256_cvttpd_epi32(flx);
        let iy = _mm256_cvttpd_epi32(fly);
        let iz = _mm256_cvttpd_epi32(flz);

        let fx = _mm256_sub_pd(dx, flx);
        let fy = _mm256_sub_pd(dy, fly);
        let fz = _mm256_sub_pd(dz, flz);

        // Compute exact vanilla smear: clamped = (y_max >= 0.0 && y_max < fy) ? y_max : fy
        let zero = _mm256_setzero_pd();
        let vy_scale = _mm256_set1_pd(y_scale);
        let eps = _mm256_set1_pd(1.0e-7_f64);
        let mask_ge0 = _mm256_cmp_pd::<_CMP_GE_OQ>(vymax, zero);
        let mask_lt_fy = _mm256_cmp_pd::<_CMP_LT_OQ>(vymax, fy);
        let clamped = _mm256_blendv_pd(fy, vymax, _mm256_and_pd(mask_ge0, mask_lt_fy));
        let smear = _mm256_mul_pd(
            _mm256_floor_pd(_mm256_add_pd(_mm256_div_pd(clamped, vy_scale), eps)),
            vy_scale,
        );
        let fy_s = _mm256_sub_pd(fy, smear);

        let one_i = _mm_set1_epi32(1);
        let mask_ff = _mm_set1_epi32(0xFF);
        let mask_0f = _mm_set1_epi32(0x0F);
        let p_ptr = self.p32.as_ptr();

        #[inline(always)]
        unsafe fn perm4(p_ptr: *const i32, idx: __m128i, mask_ff: __m128i) -> __m128i {
            _mm_i32gather_epi32::<4>(p_ptr, _mm_and_si128(idx, mask_ff))
        }

        let a = perm4(p_ptr, ix, mask_ff);
        let b = perm4(p_ptr, _mm_add_epi32(ix, one_i), mask_ff);

        let aa = perm4(p_ptr, _mm_add_epi32(a, iy), mask_ff);
        let ab = perm4(p_ptr, _mm_add_epi32(_mm_add_epi32(a, iy), one_i), mask_ff);
        let ba = perm4(p_ptr, _mm_add_epi32(b, iy), mask_ff);
        let bb = perm4(p_ptr, _mm_add_epi32(_mm_add_epi32(b, iy), one_i), mask_ff);

        let iz1 = _mm_add_epi32(iz, one_i);
        let h000 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(aa, iz), mask_ff), mask_0f);
        let h100 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ba, iz), mask_ff), mask_0f);
        let h010 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ab, iz), mask_ff), mask_0f);
        let h110 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(bb, iz), mask_ff), mask_0f);
        let h001 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(aa, iz1), mask_ff), mask_0f);
        let h101 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ba, iz1), mask_ff), mask_0f);
        let h011 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ab, iz1), mask_ff), mask_0f);
        let h111 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(bb, iz1), mask_ff), mask_0f);

        let gx_ptr = GRAD_X.as_ptr();
        let gy_ptr = GRAD_Y.as_ptr();
        let gz_ptr = GRAD_Z.as_ptr();

        #[inline(always)]
        unsafe fn grad_dot4(
            h: __m128i,
            x: __m256d,
            y: __m256d,
            z: __m256d,
            gx_ptr: *const f64,
            gy_ptr: *const f64,
            gz_ptr: *const f64,
        ) -> __m256d {
            let gx = _mm256_i32gather_pd::<8>(gx_ptr, h);
            let gy = _mm256_i32gather_pd::<8>(gy_ptr, h);
            let gz = _mm256_i32gather_pd::<8>(gz_ptr, h);
            let p0 = _mm256_mul_pd(gx, x);
            let p1 = _mm256_mul_pd(gy, y);
            let p2 = _mm256_mul_pd(gz, z);
            _mm256_add_pd(_mm256_add_pd(p0, p1), p2)
        }

        let one_d = _mm256_set1_pd(1.0);
        let fx1 = _mm256_sub_pd(fx, one_d);
        let fy1 = _mm256_sub_pd(fy_s, one_d);
        let fz1 = _mm256_sub_pd(fz, one_d);

        let g000 = grad_dot4(h000, fx, fy_s, fz, gx_ptr, gy_ptr, gz_ptr);
        let g100 = grad_dot4(h100, fx1, fy_s, fz, gx_ptr, gy_ptr, gz_ptr);
        let g010 = grad_dot4(h010, fx, fy1, fz, gx_ptr, gy_ptr, gz_ptr);
        let g110 = grad_dot4(h110, fx1, fy1, fz, gx_ptr, gy_ptr, gz_ptr);
        let g001 = grad_dot4(h001, fx, fy_s, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g101 = grad_dot4(h101, fx1, fy_s, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g011 = grad_dot4(h011, fx, fy1, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g111 = grad_dot4(h111, fx1, fy1, fz1, gx_ptr, gy_ptr, gz_ptr);

        #[inline(always)]
        unsafe fn smooth4(t: __m256d) -> __m256d {
            let six = _mm256_set1_pd(6.0);
            let fifteen = _mm256_set1_pd(15.0);
            let ten = _mm256_set1_pd(10.0);
            let t2 = _mm256_mul_pd(t, t);
            let t3 = _mm256_mul_pd(t2, t);
            let inner = _mm256_add_pd(
                _mm256_mul_pd(t, _mm256_sub_pd(_mm256_mul_pd(t, six), fifteen)),
                ten,
            );
            _mm256_mul_pd(t3, inner)
        }

        #[inline(always)]
        unsafe fn lerp4(d: __m256d, s: __m256d, e: __m256d) -> __m256d {
            _mm256_add_pd(s, _mm256_mul_pd(d, _mm256_sub_pd(e, s)))
        }

        let u = smooth4(fx);
        let v = smooth4(fy);
        let w = smooth4(fz);

        let x00 = lerp4(u, g000, g100);
        let x10 = lerp4(u, g010, g110);
        let x01 = lerp4(u, g001, g101);
        let x11 = lerp4(u, g011, g111);
        let y0 = lerp4(v, x00, x10);
        let y1 = lerp4(v, x01, x11);
        let res = lerp4(w, y0, y1);

        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), res);
        f64x4::new(out)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn noise_4x_avx2(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
        use std::arch::x86_64::*;

        let vx = _mm256_loadu_pd(x.as_array_ref().as_ptr());
        let vy = _mm256_loadu_pd(y.as_array_ref().as_ptr());
        let vz = _mm256_loadu_pd(z.as_array_ref().as_ptr());

        let dx = _mm256_add_pd(vx, _mm256_set1_pd(self.xo));
        let dy = _mm256_add_pd(vy, _mm256_set1_pd(self.yo));
        let dz = _mm256_add_pd(vz, _mm256_set1_pd(self.zo));

        // Hardware vroundpd floor + vcvttpd2dq int32 conversion (zero scalar unpacking)
        let flx = _mm256_floor_pd(dx);
        let fly = _mm256_floor_pd(dy);
        let flz = _mm256_floor_pd(dz);

        let ix = _mm256_cvttpd_epi32(flx);
        let iy = _mm256_cvttpd_epi32(fly);
        let iz = _mm256_cvttpd_epi32(flz);

        let fx = _mm256_sub_pd(dx, flx);
        let fy = _mm256_sub_pd(dy, fly);
        let fz = _mm256_sub_pd(dz, flz);

        let one_i = _mm_set1_epi32(1);
        let mask_ff = _mm_set1_epi32(0xFF);
        let mask_0f = _mm_set1_epi32(0x0F);
        let p_ptr = self.p32.as_ptr();

        #[inline(always)]
        unsafe fn perm4(p_ptr: *const i32, idx: __m128i, mask_ff: __m128i) -> __m128i {
            _mm_i32gather_epi32::<4>(p_ptr, _mm_and_si128(idx, mask_ff))
        }

        let a = perm4(p_ptr, ix, mask_ff);
        let b = perm4(p_ptr, _mm_add_epi32(ix, one_i), mask_ff);

        let aa = perm4(p_ptr, _mm_add_epi32(a, iy), mask_ff);
        let ab = perm4(p_ptr, _mm_add_epi32(_mm_add_epi32(a, iy), one_i), mask_ff);
        let ba = perm4(p_ptr, _mm_add_epi32(b, iy), mask_ff);
        let bb = perm4(p_ptr, _mm_add_epi32(_mm_add_epi32(b, iy), one_i), mask_ff);

        let iz1 = _mm_add_epi32(iz, one_i);
        let h000 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(aa, iz), mask_ff), mask_0f);
        let h100 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ba, iz), mask_ff), mask_0f);
        let h010 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ab, iz), mask_ff), mask_0f);
        let h110 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(bb, iz), mask_ff), mask_0f);
        let h001 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(aa, iz1), mask_ff), mask_0f);
        let h101 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ba, iz1), mask_ff), mask_0f);
        let h011 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(ab, iz1), mask_ff), mask_0f);
        let h111 = _mm_and_si128(perm4(p_ptr, _mm_add_epi32(bb, iz1), mask_ff), mask_0f);

        let gx_ptr = GRAD_X.as_ptr();
        let gy_ptr = GRAD_Y.as_ptr();
        let gz_ptr = GRAD_Z.as_ptr();

        #[inline(always)]
        unsafe fn grad_dot4(
            h: __m128i,
            x: __m256d,
            y: __m256d,
            z: __m256d,
            gx_ptr: *const f64,
            gy_ptr: *const f64,
            gz_ptr: *const f64,
        ) -> __m256d {
            let gx = _mm256_i32gather_pd::<8>(gx_ptr, h);
            let gy = _mm256_i32gather_pd::<8>(gy_ptr, h);
            let gz = _mm256_i32gather_pd::<8>(gz_ptr, h);
            // Strict IEEE 754 order: (gx * x + gy * y) + gz * z (no FMA)
            let p0 = _mm256_mul_pd(gx, x);
            let p1 = _mm256_mul_pd(gy, y);
            let p2 = _mm256_mul_pd(gz, z);
            _mm256_add_pd(_mm256_add_pd(p0, p1), p2)
        }

        let one_d = _mm256_set1_pd(1.0);
        let fx1 = _mm256_sub_pd(fx, one_d);
        let fy1 = _mm256_sub_pd(fy, one_d);
        let fz1 = _mm256_sub_pd(fz, one_d);

        let g000 = grad_dot4(h000, fx, fy, fz, gx_ptr, gy_ptr, gz_ptr);
        let g100 = grad_dot4(h100, fx1, fy, fz, gx_ptr, gy_ptr, gz_ptr);
        let g010 = grad_dot4(h010, fx, fy1, fz, gx_ptr, gy_ptr, gz_ptr);
        let g110 = grad_dot4(h110, fx1, fy1, fz, gx_ptr, gy_ptr, gz_ptr);
        let g001 = grad_dot4(h001, fx, fy, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g101 = grad_dot4(h101, fx1, fy, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g011 = grad_dot4(h011, fx, fy1, fz1, gx_ptr, gy_ptr, gz_ptr);
        let g111 = grad_dot4(h111, fx1, fy1, fz1, gx_ptr, gy_ptr, gz_ptr);

        #[inline(always)]
        unsafe fn smooth4(t: __m256d) -> __m256d {
            let six = _mm256_set1_pd(6.0);
            let fifteen = _mm256_set1_pd(15.0);
            let ten = _mm256_set1_pd(10.0);
            let t2 = _mm256_mul_pd(t, t);
            let t3 = _mm256_mul_pd(t2, t);
            let inner = _mm256_add_pd(_mm256_mul_pd(t, _mm256_sub_pd(_mm256_mul_pd(t, six), fifteen)), ten);
            _mm256_mul_pd(t3, inner)
        }

        #[inline(always)]
        unsafe fn lerp4(d: __m256d, s: __m256d, e: __m256d) -> __m256d {
            _mm256_add_pd(s, _mm256_mul_pd(d, _mm256_sub_pd(e, s)))
        }

        let u = smooth4(fx);
        let v = smooth4(fy);
        let w = smooth4(fz);

        let x00 = lerp4(u, g000, g100);
        let x10 = lerp4(u, g010, g110);
        let x01 = lerp4(u, g001, g101);
        let x11 = lerp4(u, g011, g111);
        let y0 = lerp4(v, x00, x10);
        let y1 = lerp4(v, x01, x11);
        let res = lerp4(w, y0, y1);

        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), res);
        f64x4::new(out)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[inline]
    fn noise_4x_fallback(&self, x: f64x4, y: f64x4, z: f64x4) -> f64x4 {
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

    #[test]
    fn improved_noise_with_y_scale_simd_matches_scalar_bit_for_bit() {
        let mut rng = Xoroshiro128PlusPlus::from_seed(135792468);
        let noise = ImprovedNoise::new(&mut rng);
        let xs = [1.25, -4.75, 19.125, 0.5];
        let ys = [64.0, 12.5, -33.25, 100.75];
        let zs = [-8.5, 42.125, 3.0, -99.5];
        let y_scale = 0.125;
        let y_max = [-0.5, 0.25, 0.99, 5.0];

        let simd = noise
            .noise_with_y_scale_4x(
                f64x4::new(xs),
                f64x4::new(ys),
                f64x4::new(zs),
                y_scale,
                f64x4::new(y_max),
            )
            .to_array();
        for i in 0..4 {
            let scalar = noise.noise_with_y_scale(xs[i], ys[i], zs[i], y_scale, y_max[i]);
            assert_eq!(simd[i].to_bits(), scalar.to_bits(), "y_scale lane {i} mismatch");
        }
    }
}
