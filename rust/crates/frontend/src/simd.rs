//! Frontend SIMD helper: `y += a * x`.
//!
//! Runtime CPU dispatch selects AVX2/FMA, NEON, or a scalar fallback.

use std::sync::OnceLock;

type AxpyFn = fn(f32, &[f32], &mut [f32]);

static AXPY: OnceLock<AxpyFn> = OnceLock::new();

pub fn axpy_fn() -> AxpyFn {
    *AXPY.get_or_init(detect)
}

fn detect() -> AxpyFn {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return x86::axpy_avx2_safe;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return aarch64::axpy_neon_safe;
        }
    }
    scalar
}

fn scalar(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    for i in 0..n {
        y[i] += a * x[i];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_avx2(a: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let av = _mm256_set1_ps(a);
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i))));
            _mm256_storeu_ps(yp.add(i + 8), _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i + 8)), _mm256_loadu_ps(yp.add(i + 8))));
            i += 16;
        }
        while i + 8 <= n {
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(yp.add(i))));
            i += 8;
        }
        while i < n {
            *yp.add(i) += a * *xp.add(i);
            i += 1;
        }
    }

    pub fn axpy_avx2_safe(a: f32, x: &[f32], y: &mut [f32]) {
        unsafe { axpy_avx2(a, x, y) }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    unsafe fn axpy_neon(a: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let av = vdupq_n_f32(a);
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), av, vld1q_f32(xp.add(i))));
            vst1q_f32(yp.add(i + 4), vfmaq_f32(vld1q_f32(yp.add(i + 4)), av, vld1q_f32(xp.add(i + 4))));
            vst1q_f32(yp.add(i + 8), vfmaq_f32(vld1q_f32(yp.add(i + 8)), av, vld1q_f32(xp.add(i + 8))));
            vst1q_f32(yp.add(i + 12), vfmaq_f32(vld1q_f32(yp.add(i + 12)), av, vld1q_f32(xp.add(i + 12))));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(yp.add(i), vfmaq_f32(vld1q_f32(yp.add(i)), av, vld1q_f32(xp.add(i))));
            i += 4;
        }
        while i < n {
            *yp.add(i) += a * *xp.add(i);
            i += 1;
        }
    }

    pub fn axpy_neon_safe(a: f32, x: &[f32], y: &mut [f32]) {
        unsafe { axpy_neon(a, x, y) }
    }
}
