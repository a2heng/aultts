//! 最小 DSP：radix-2 FFT + Bluestein（任意长度）+ iSTFT（与 torch.istft 同口径）。
//!
//! 为什么用 Bluestein：NFFT=480 = 2^5·3·5 不是 2 的幂；Bluestein 用 1024 点 radix-2
//! 就能精确算 480 点 DFT，代码短、无混合基的边界坑。

use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

#[inline]
fn bitrev(mut x: usize, bits: usize) -> usize {
    let mut r = 0usize;
    for _ in 0..bits {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
}

struct FftTables {
    /// 需要交换的下标对（只存 j > i 的）
    swaps: Vec<(u32, u32)>,
    /// 旋转因子 exp(-2πi k / n)，k = 0..n/2
    twr: Vec<f32>,
    twi: Vec<f32>,
}

thread_local! {
    static FFT_TABLES: RefCell<HashMap<usize, FftTables>> = RefCell::new(HashMap::new());
}

fn build_tables(n: usize) -> FftTables {
    let bits = n.trailing_zeros() as usize;
    let mut swaps = Vec::with_capacity(n / 2);
    for i in 0..n {
        let j = bitrev(i, bits);
        if j > i { swaps.push((i as u32, j as u32)); }
    }
    let mut twr = vec![0f32; n / 2];
    let mut twi = vec![0f32; n / 2];
    for k in 0..n / 2 {
        let ang = -2.0 * PI * k as f32 / n as f32;
        twr[k] = ang.cos();
        twi[k] = ang.sin();
    }
    FftTables { swaps, twr, twi }
}

/// 原地 FFT（长度必须是 2 的幂）。inverse=true 时做 IFFT（含 1/N）。
pub fn fft_pow2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    // RustFFT: forward uses e^{-i}, inverse uses e^{+i}, both unnormalized.
    // 本模块历史口径 forward 为 e^{+i}、inverse 为 e^{-i}/N，用反向计划保持逐位同号。
    let plan = RUSTFFT_PLANS.with(|cell| {
        let mut map = cell.borrow_mut();
        let pair = map.entry(n).or_insert_with(|| {
            let mut planner = FftPlanner::<f32>::new();
            (planner.plan_fft_inverse(n), planner.plan_fft_forward(n))
        });
        if inverse { Arc::clone(&pair.1) } else { Arc::clone(&pair.0) }
    });
    FFT_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < n { buf.resize(n, Complex32::new(0.0, 0.0)); }
        for i in 0..n {
            buf[i] = Complex32::new(re[i], im[i]);
        }
        let need = plan.get_inplace_scratch_len();
        FFT_SCRATCH.with(|sc| {
            let mut scratch = sc.borrow_mut();
            if scratch.len() < need { scratch.resize(need, Complex32::new(0.0, 0.0)); }
            plan.process_with_scratch(&mut buf[..n], &mut scratch[..need]);
        });
        if inverse {
            let inv = 1.0 / n as f32;
            for i in 0..n {
                re[i] = buf[i].re * inv;
                im[i] = buf[i].im * inv;
            }
        } else {
            for i in 0..n {
                re[i] = buf[i].re;
                im[i] = buf[i].im;
            }
        }
    });
}

thread_local! {
    static RUSTFFT_PLANS: RefCell<HashMap<usize, (Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>)>> =
        RefCell::new(HashMap::new());
    static FFT_BUF: RefCell<Vec<Complex32>> = RefCell::new(Vec::new());
    static FFT_SCRATCH: RefCell<Vec<Complex32>> = RefCell::new(Vec::new());
}

fn fft_with_tables(re: &mut [f32], im: &mut [f32], inverse: bool, tb: &FftTables) {
    let n = re.len();
    for &(i, j) in &tb.swaps {
        re.swap(i as usize, j as usize);
        im.swap(i as usize, j as usize);
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        let mut i = 0usize;
        while i < n {
            for k in 0..half {
                let wr = tb.twr[k * step];
                let wi = tb.twi[k * step] * sign;
                let a = i + k;
                let b = a + half;
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

/// Bluestein 任意长度 FFT 的预计算（N ≤ M，M 为 2 的幂）。
pub struct Bluestein {
    pub n: usize,
    pub m: usize,
    chirp_re: Vec<f32>,
    chirp_im: Vec<f32>,
    b_re: Vec<f32>,
    b_im: Vec<f32>,
}

impl Bluestein {
    pub fn new(n: usize) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let mut chirp_re = vec![0f32; n];
        let mut chirp_im = vec![0f32; n];
        for k in 0..n {
            let kk = (k as i64 * k as i64) % (2 * n as i64);
            let ang = -PI * kk as f32 / n as f32;
            chirp_re[k] = ang.cos();
            chirp_im[k] = ang.sin();
        }
        // b[m] = conj(chirp[m]) 的循环延拓
        let mut b_re = vec![0f32; m];
        let mut b_im = vec![0f32; m];
        b_re[0] = chirp_re[0];
        b_im[0] = -chirp_im[0];
        for k in 1..n {
            b_re[k] = chirp_re[k];
            b_im[k] = -chirp_im[k];
            b_re[m - k] = chirp_re[k];
            b_im[m - k] = -chirp_im[k];
        }
        fft_pow2(&mut b_re, &mut b_im, false);
        Bluestein { n, m, chirp_re, chirp_im, b_re, b_im }
    }

    /// 正变换：X[k] = Σ x[n] e^{-2πi nk/N}
    pub fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let (n, m) = (self.n, self.m);
        let mut ar = vec![0f32; m];
        let mut ai = vec![0f32; m];
        for k in 0..n {
            let (xr, xi) = (re[k], im[k]);
            let (cr, ci) = (self.chirp_re[k], self.chirp_im[k]);
            ar[k] = xr * cr - xi * ci;
            ai[k] = xr * ci + xi * cr;
        }
        fft_pow2(&mut ar, &mut ai, false);
        for k in 0..m {
            let (br, bi) = (self.b_re[k], self.b_im[k]);
            let r = ar[k] * br - ai[k] * bi;
            let i2 = ar[k] * bi + ai[k] * br;
            ar[k] = r; ai[k] = i2;
        }
        fft_pow2(&mut ar, &mut ai, true);
        for k in 0..n {
            let (cr, ci) = (self.chirp_re[k], self.chirp_im[k]);
            let r = ar[k] * cr - ai[k] * ci;
            let i2 = ar[k] * ci + ai[k] * cr;
            re[k] = r; im[k] = i2;
        }
    }

    /// 逆变换：conj(forward(conj(x))) / N
    pub fn inverse(&self, re: &mut [f32], im: &mut [f32]) {
        for v in im.iter_mut() { *v = -*v; }
        self.forward(re, im);
        let inv = 1.0 / self.n as f32;
        for k in 0..self.n {
            re[k] = re[k] * inv;
            im[k] = -im[k] * inv;
        }
    }
}

/// iSTFT：复数谱 [BINS, T] → 波形（Hann, hop, center=True，与 torch.istft 同口径）。
pub fn istft(spec_re: &[f32], spec_im: &[f32], bins: usize, t: usize,
             n_fft: usize, hop: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let frames = t + 1;                 // 末尾补一帧零，避免窗和趋零放大尾音
    let out_len = frames * hop + n_fft;
    let mut win = vec![0f32; n_fft];
    for i in 0..n_fft {
        win[i] = 0.5 - 0.5 * (2.0 * PI * i as f32 / n_fft as f32).cos();   // periodic Hann
    }
    let frame_ifft_pow2 = |spec_re: &[f32], spec_im: &[f32], bins: usize, t: usize,
                           n_fft: usize, f: usize| -> Vec<f32> {
        let mut re = vec![0f32; n_fft];
        let mut im = vec![0f32; n_fft];
        if f < t {
            for k in 0..bins {
                re[k] = spec_re[k * t + f];
                im[k] = spec_im[k * t + f];
            }
            for k in 1..bins {
                if k < n_fft / 2 {
                    re[n_fft - k] = spec_re[k * t + f];
                    im[n_fft - k] = -spec_im[k * t + f];
                }
            }
        }
        fft_pow2(&mut re, &mut im, false);
        let inv = 1.0 / n_fft as f32;
        for v in re.iter_mut() { *v *= inv; }
        re
    };
    // 各帧的 IFFT 互不依赖 → 帧级并行；OLA 再串行叠加（帧间重叠，不能并行写）。
    let mut parts: Vec<Vec<f32>> = Vec::with_capacity(frames);
    let par_frames = frames >= 8 && rayon::current_num_threads() > 1;
    if n_fft.is_power_of_two() {
        if par_frames {
            parts = (0..frames).into_par_iter()
                .map(|f| frame_ifft_pow2(spec_re, spec_im, bins, t, n_fft, f))
                .collect();
        } else {
            for f in 0..frames {
                parts.push(frame_ifft_pow2(spec_re, spec_im, bins, t, n_fft, f));
            }
        }
    } else if par_frames {
        parts = (0..frames).into_par_iter().map_init(|| Bluestein::new(n_fft), |bs, f| {
            frame_ifft(bs, spec_re, spec_im, bins, t, n_fft, f)
        }).collect();
    } else {
        let mut bs = Bluestein::new(n_fft);
        for f in 0..frames {
            parts.push(frame_ifft(&mut bs, spec_re, spec_im, bins, t, n_fft, f));
        }
    }
    let mut y = vec![0f32; out_len];
    let mut wsum = vec![0f32; out_len];
    for (f, re) in parts.iter().enumerate() {
        let off = f * hop;
        for i in 0..n_fft {
            y[off + i] += re[i] * win[i];
            wsum[off + i] += win[i] * win[i];
        }
    }
    // center=True：torch 的帧以 t*hop 为中心，OLA 结果相对真实时间轴偏了 N/2，
    // 必须丢掉前 n_fft/2 个采样（实测不丢会整体延时 240 采样）。
    let off0 = n_fft / 2;
    let n_out = t * hop;
    let mut wav = vec![0f32; n_out];
    for i in 0..n_out {
        let d = wsum[off0 + i];
        wav[i] = if d > 1e-8 { y[off0 + i] / d } else { 0.0 };
    }
    wav
}

/// STFT：单通道 wav → 复数谱 [BINS, FRAMES]（Hann periodic, center=True，与 torch.stft 同口径）。
/// `bins` 可以小于 `n_fft/2+1`（只返回低带 bin）；默认帧数 `1 + wav.len()/hop`。
pub fn stft(wav: &[f32], n_fft: usize, hop: usize, bins: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(n_fft.is_power_of_two(), "stft n_fft must be pow2");
    assert!(bins <= n_fft / 2 + 1, "bins exceeds spectrum");
    let frames = 1 + wav.len() / hop;
    let mut win = vec![0f32; n_fft];
    for i in 0..n_fft {
        win[i] = 0.5 - 0.5 * (2.0 * PI * i as f32 / n_fft as f32).cos();
    }
    let pad = n_fft / 2;
    let l = wav.len();
    // torch.stft(center=True) 默认 pad_mode="reflect"：两端各反射 n_fft/2。
    let mut padded = vec![0f32; l + 2 * pad];
    padded[pad..pad + l].copy_from_slice(wav);
    if l > pad + 1 {
        for k in 0..pad {
            padded[k] = wav[pad - k];
            padded[pad + l + k] = wav[l - 2 - k];
        }
    } else if l > 1 {
        for k in 0..pad {
            let li = (pad - k) % (l - 1);
            let ri = (l - 2 + (l - 1) - (k % (l - 1))) % (l - 1);
            padded[k] = wav[li];
            padded[pad + l + k] = wav[ri];
        }
    }
    let mut spec_re = vec![0f32; bins * frames];
    let mut spec_im = vec![0f32; bins * frames];
    let par_frames = frames >= 8 && rayon::current_num_threads() > 1;
    if par_frames {
        use rayon::prelude::*;
        let pr = spec_re.as_mut_ptr() as usize;
        let pi = spec_im.as_mut_ptr() as usize;
        (0..frames).into_par_iter().for_each(|f| {
            let start = f * hop;
            let mut re = vec![0f32; n_fft];
            let mut im = vec![0f32; n_fft];
            for i in 0..n_fft {
                re[i] = padded[start + i] * win[i];
            }
            fft_pow2(&mut re, &mut im, false);
            // fft_pow2(false) 的 twiddle 取 e^{+i2πkn/N}；torch.stft 用 e^{-}，
            // 对实输入取共轭（仅翻转虚部）即得标准前向谱。
            for k in 0..bins {
                unsafe {
                    *(pr as *mut f32).add(k * frames + f) = re[k];
                    *(pi as *mut f32).add(k * frames + f) = -im[k];
                }
            }
        });
    } else {
        let mut re = vec![0f32; n_fft];
        let mut im = vec![0f32; n_fft];
        for f in 0..frames {
            let start = f * hop;
            re.fill(0.0);
            im.fill(0.0);
            for i in 0..n_fft {
                re[i] = padded[start + i] * win[i];
            }
            fft_pow2(&mut re, &mut im, false);
            // fft_pow2(false) 的 twiddle 取 e^{+i2πkn/N}；torch.stft 用 e^{-}，
            // 对实输入取共轭（仅翻转虚部）即得标准前向谱。
            for k in 0..bins {
                spec_re[k * frames + f] = re[k];
                spec_im[k * frames + f] = -im[k];
            }
        }
    }
    (spec_re, spec_im)
}

/// 单帧：填 Hermitian 谱 → IFFT → 返回时域帧。
fn frame_ifft(bs: &mut Bluestein, spec_re: &[f32], spec_im: &[f32],
              bins: usize, t: usize, n_fft: usize, f: usize) -> Vec<f32> {
    let mut re = vec![0f32; n_fft];
    let mut im = vec![0f32; n_fft];
    if f < t {
        for k in 0..bins {
            re[k] = spec_re[k * t + f];
            im[k] = spec_im[k * t + f];
        }
        for k in 1..bins {
            if k < n_fft / 2 {
                re[n_fft - k] = spec_re[k * t + f];
                im[n_fft - k] = -spec_im[k * t + f];
            }
        }
    }
    bs.inverse(&mut re, &mut im);
    re
}


// ───────────────────── Speed / pitch post-processing ─────────────────────
// WSOLA time-scale modification plus resampling pitch shift, then WSOLA
// to restore the requested duration.

pub const SR: usize = 24_000;

fn resample_linear(x: &[f32], new_len: usize) -> Vec<f32> {
    if new_len == 0 {
        return Vec::new();
    }
    if new_len == x.len() {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(new_len);
    let last = x.len().saturating_sub(1) as f64;
    for i in 0..new_len {
        let t = if new_len > 1 { i as f64 * last / (new_len - 1) as f64 } else { 0.0 };
        let i0 = t.floor() as usize;
        let i1 = (i0 + 1).min(x.len().saturating_sub(1));
        let f = (t - i0 as f64) as f32;
        out.push(x[i0] * (1.0 - f) + x[i1] * f);
    }
    out
}

fn hann(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (n - 1) as f32).cos()))
        .collect()
}

/// WSOLA 变速：`rate > 1` = 更快 / 更短，音高不变。
pub fn time_stretch(x: &[f32], rate: f32) -> Vec<f32> {
    if (rate - 1.0).abs() < 1e-6 || x.len() < 2000 {
        return x.to_vec();
    }
    let rate = rate.clamp(0.5, 2.0);
    let frame = (0.030 * SR as f32) as usize; // 720
    let hop = (0.010 * SR as f32) as usize; // 240
    let search = (0.010 * SR as f32) as usize; // 240
    let coarse = 8usize;
    let out_hop = ((hop as f32 / rate).round() as usize).max(1);
    let overlap = (frame - out_hop).max(1);
    let win = hann(frame);
    let pad = frame;
    let mut xp = vec![0.0f32; x.len() + pad + pad + frame];
    xp[pad..pad + x.len()].copy_from_slice(x);
    // 前缀平方和：候选段能量 O(1)，不必对每个候选重算一遍（原来每帧重复几十次）
    let mut psq = vec![0f64; xp.len() + 1];
    for i in 0..xp.len() {
        psq[i + 1] = psq[i] + xp[i] as f64 * xp[i] as f64;
    }
    let seg_norm = |a: usize, n: usize| -> f32 {
        ((psq[a + n] - psq[a]).max(0.0) as f32).sqrt()
    };
    #[inline]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut s = 0f32;
        for i in 0..a.len() {
            s += a[i] * b[i];
        }
        s
    }
    let n_out = ((x.len() as f32 / rate).ceil() as usize) + frame;
    let mut out = vec![0.0f32; n_out + 2 * frame];
    let mut norm = vec![0.0f32; out.len()];
    let mut k = 0usize;
    let mut pos = 0usize;
    while pos < n_out {
        let nominal = (frame + k * hop).min(xp.len().saturating_sub(1));
        let mut best = nominal;
        if k > 0 {
            let cmp = overlap.min(frame).min(out.len().saturating_sub(pos));
            if cmp > 0 {
                let tail = &out[pos..pos + cmp];
                let tail_norm = {
                    let mut s = 0f32;
                    for i in 0..cmp { s += tail[i] * tail[i]; }
                    s.sqrt()
                };
                let lo = nominal.saturating_sub(search).max(frame);
                let hi = (nominal + search).min(xp.len().saturating_sub(cmp + 1));
                let mut best_score = -1e30f32;
                if lo <= hi {
                    // 粗搜：步长 coarse，能量用前缀和，内积隔点取样
                    let mut cand = lo;
                    while cand <= hi {
                        let seg = &xp[cand..cand + cmp];
                        let sn = seg_norm(cand, cmp);
                        let mut d = 0f32;
                        let mut j = 0usize;
                        while j < cmp {
                            d += seg[j] * tail[j];
                            j += 2;
                        }
                        let score = d / (sn * tail_norm + 1e-9);
                        if score > best_score { best = cand; best_score = score; }
                        cand += coarse;
                    }
                    // 细搜：粗搜最优点 ±coarse，全采样
                    let lo2 = best.saturating_sub(coarse).max(lo);
                    let hi2 = (best + coarse).min(hi);
                    for cand in lo2..=hi2 {
                        let seg = &xp[cand..cand + cmp];
                        let score = dot(seg, tail) / (seg_norm(cand, cmp) * tail_norm + 1e-9);
                        if score > best_score { best = cand; best_score = score; }
                    }
                }
            }
        }
        let best = best.min(xp.len().saturating_sub(1));
        let seg_end = (best + frame).min(xp.len());
        let seg = &xp[best..seg_end];
        let n = seg.len();
        {
            let o = &mut out[pos..pos + n];
            for i in 0..n { o[i] += seg[i] * win[i]; }
            let nm = &mut norm[pos..pos + n];
            for i in 0..n { nm[i] += win[i]; }
        }
        pos += out_hop;
        k += 1;
    }
    for i in 0..out.len() {
        out[i] /= norm[i].max(1e-6);
    }
    let target = ((x.len() as f32 / rate).round() as usize).min(out.len());
    out.truncate(target);
    out
}

/// 变调（半音），时长不变。
pub fn pitch_shift(x: &[f32], semitones: f32) -> Vec<f32> {
    if semitones.abs() < 1e-6 || x.len() < 2000 {
        return x.to_vec();
    }
    let factor = 2.0f32.powf(semitones / 12.0);
    let shorter = resample_linear(x, ((x.len() as f32 / factor).round() as usize).max(1));
    time_stretch(&shorter, 1.0 / factor)
}

/// 先变调再变速（最终语速 = speed，音高 = pitch 半音）。
/// 非零音高与变速合并为一次 WSOLA：先按音高因子重采样，再以 speed/factor
/// 单次拉伸回目标时长；只有合并 rate 超出 WSOLA 稳定区 [0.5, 2.0] 时才拆两步。
pub fn apply_speed_pitch(x: &[f32], speed: f32, pitch: f32) -> Vec<f32> {
    if x.is_empty() { return Vec::new(); }
    let speed = if speed.is_finite() { speed.clamp(0.2, 5.0) } else { 1.0 };
    let pitch = if pitch.is_finite() { pitch.clamp(-24.0, 24.0) } else { 0.0 };
    if pitch.abs() < 1e-6 {
        return if (speed - 1.0).abs() > 1e-6 { time_stretch(x, speed) } else { x.to_vec() };
    }
    let factor = 2.0f32.powf(pitch / 12.0);
    let approach = ((x.len() as f32 / factor).round() as usize).max(1);
    let mut y = resample_linear(x, approach);
    let mut rate = speed / factor;
    if (rate - 1.0).abs() < 1e-6 { return y; }
    if rate < 0.5 {
        y = time_stretch(&y, 0.5);
        rate /= 0.5;
    } else if rate > 2.0 {
        y = time_stretch(&y, 2.0);
        rate /= 2.0;
    }
    if (rate - 1.0).abs() > 1e-6 {
        y = time_stretch(&y, rate);
    }
    y
}

/// 频域 **depthwise 全局长卷积**：x [c][t]、kernel [c][k] → y [c][t]。
/// 用 `fft_pow2`（L = next_pow2(t+k-1)），与 PyTorch `torch.fft` 同口径（差一个 1/L 归一化已处理）。
pub fn fftconv_depthwise(x: &[f32], t: usize, c: usize, kernel: &[f32], k: usize) -> Vec<f32> {
    let l = (t + k - 1).next_power_of_two();
    let mut out = vec![0f32; c * t];
    let mut re = vec![0f32; l];
    let mut im = vec![0f32; l];
    let mut kr = vec![0f32; l];
    let mut ki = vec![0f32; l];
    for ch in 0..c {
        for v in re.iter_mut() { *v = 0.0; }
        for v in im.iter_mut() { *v = 0.0; }
        for v in kr.iter_mut() { *v = 0.0; }
        for v in ki.iter_mut() { *v = 0.0; }
        re[..t].copy_from_slice(&x[ch * t..(ch + 1) * t]);
        kr[..k].copy_from_slice(&kernel[ch * k..(ch + 1) * k]);
        fft_pow2(&mut re, &mut im, false);
        fft_pow2(&mut kr, &mut ki, false);
        for i in 0..l {
            let (rr, ii) = (re[i] * kr[i] - im[i] * ki[i], re[i] * ki[i] + im[i] * kr[i]);
            re[i] = rr;
            im[i] = ii;
        }
        // fft_pow2 的 inverse 已含 1/L 归一化，这里不要再除
        fft_pow2(&mut re, &mut im, true);
        for i in 0..t {
            out[ch * t + i] = re[i];
        }
    }
    out
}

/// Zero-phase smooth high-frequency tilt:
/// Gaussian gain centered at `fc` with octave-width `sigma`, attenuated by `depth_db`.
/// Zero-pad to a power of two, multiply by a real even gain in FFT domain, inverse FFT.
pub fn hf_tilt(wav: &[f32], depth_db: f32, fc: f32, sigma: f32) -> Vec<f32> {
    if depth_db <= 0.0 || wav.len() < 480 {
        return wav.to_vec();
    }
    let l = wav.len().next_power_of_two();
    let mut re = vec![0f32; l];
    let mut im = vec![0f32; l];
    re[..wav.len()].copy_from_slice(wav);
    fft_pow2(&mut re, &mut im, false);
    // 只对 0..=l/2 算增益，负频率镜像（实信号保持 Hermitian → 输出仍是实数）
    for k in 0..=l / 2 {
        let f = (k as f32 * SR as f32 / l as f32).max(1.0);
        let g = 10f32.powf(-(depth_db / 20.0) * (-0.5 * ((f / fc).log2() / sigma).powi(2)).exp());
        re[k] *= g;
        im[k] *= g;
        if k > 0 && k < l / 2 {
            re[l - k] *= g;
            im[l - k] *= g;
        }
    }
    fft_pow2(&mut re, &mut im, true);
    re[..wav.len()].to_vec()
}

/// 人声修饰用的二阶 IIR 滤波器（转置直接 II 型，`a0` 已归一化）。
/// 线性时不变（LTI）、无包络跟随/自动增益，因此不会产生压缩器式忽大忽小；
/// 只做静态频响塑形，不改变时长，不引入块边界。
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl Biquad {
    fn highpass(fc: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / SR as f64;
        let c = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 + c) * 0.5) / a0) as f32,
            b1: (-(1.0 + c) / a0) as f32,
            b2: (((1.0 + c) * 0.5) / a0) as f32,
            a1: (-2.0 * c / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
        }
    }

    fn peaking(fc: f64, q: f64, gain_db: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / SR as f64;
        let c = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a = 10f64.powf(gain_db / 40.0);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: ((1.0 + alpha * a) / a0) as f32,
            b1: (-2.0 * c / a0) as f32,
            b2: ((1.0 - alpha * a) / a0) as f32,
            a1: (-2.0 * c / a0) as f32,
            a2: ((1.0 - alpha / a) / a0) as f32,
        }
    }

    #[inline]
    fn process_in_place(&self, x: &mut [f32]) {
        let (mut z1, mut z2) = (0.0f32, 0.0f32);
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        for v in x.iter_mut() {
            let xv = *v;
            let y = b0 * xv + z1;
            z1 = b1 * xv - a1 * y + z2;
            z2 = b2 * xv - a2 * y;
            *v = y;
        }
    }
}

/// 每个音色独立的人声滤镜参数（开发者按音色调；不是用户可调设置，不设 UI 开关）。
/// 每个音色 = 二阶高通 + 若干并联/串联峰形 EQ（`(fc_hz, q, gain_db)`），未配置音色不做滤波。
#[derive(Clone, Copy)]
pub struct VoicePolishProfile {
    pub hp_hz: f64,
    pub hp_q: f64,
    pub peaking: &'static [(f64, f64, f64)],
}

/// NV1 voice polish profile: 60 Hz high-pass, gentle low-mid cut, presence lift,
/// and a small high-frequency shelf.
pub const NV1_VOICE_POLISH: VoicePolishProfile = VoicePolishProfile {
    hp_hz: 60.0,
    hp_q: 0.7071067811865476,
    peaking: &[
        (165.0, 1.4, -2.3),
        (550.0, 1.0, 1.2),
        (2800.0, 1.2, 1.0),
        (7000.0, 1.4, -0.4),
    ],
};

/// NAN1（男声，F0 ~97Hz）：60 Hz 高通去次低频隆隆声（仍保留 97Hz 基频）；
/// 250 Hz -1.5 dB 收 150–400Hz 浑浊/箱体低中频；750 Hz -0.8 dB 收 500–1k 闷罐感；
/// 2.8 kHz +1.8 dB 提朗读清晰度/辅音；8 kHz +0.5 dB 补高频空气感、避免发闷。
/// 用户听感反馈旧方案（170 -1 / 2.2k +0.3 / 6.5k -0.4）仍浑浊；新方案提升
/// 2–4k 能量占比 1.4→2.4%、6–12k 0.8→1.1%，200–500Hz 浑浊占比 43.4→40.4%。
pub const NAN1_VOICE_POLISH: VoicePolishProfile = VoicePolishProfile {
    hp_hz: 60.0,
    hp_q: 0.7071067811865476,
    peaking: &[
        (250.0, 1.2, -1.5),
        (750.0, 1.2, -0.8),
        (2800.0, 1.1, 1.8),
        (8000.0, 1.2, 0.5),
    ],
};

/// 按音色取滤镜参数；只在这里由开发者维护，不暴露给用户设置。
pub fn voice_profile(voice: &str) -> Option<VoicePolishProfile> {
    match voice {
        "NV1" => Some(NV1_VOICE_POLISH),
        "NAN1" => Some(NAN1_VOICE_POLISH),
        _ => None,
    }
}

/// 轻量人声美化滤镜链（`TTS_VOICE_POLISH=0` 仅开发者做 A/B 调试用）。
/// 全程 LTI 静态滤波，无动态增益/包络跟随，所以不会出现音量忽大忽小或泵动；
/// 在峰值安全衰减之前处理（后续正增益溢出由 `apply_gain_soft_clip` 软削波）。
pub fn voice_polish(wav: &mut [f32], voice: &str) {
    if wav.is_empty() { return; }
    if std::env::var("TTS_VOICE_POLISH")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
    {
        return;
    }
    let Some(p) = voice_profile(voice) else { return; };
    Biquad::highpass(p.hp_hz, p.hp_q).process_in_place(wav);
    for &(fc, q, gain_db) in p.peaking {
        if gain_db.abs() > 1e-6 {
            Biquad::peaking(fc, q, gain_db).process_in_place(wav);
        }
    }
}

/// 音量增益 + 硬件友好软削波阈值：阈值以下线性直通，以上用双曲正切样条平滑压到 ±1。
pub const SOFT_CLIP_T: f32 = 0.8;
const SOFT_CLIP_KNEE: f32 = 1.0 - SOFT_CLIP_T;
const SOFT_CLIP_MAX_Z: f32 = 4.9;

#[inline(always)]
fn soft_clip_pade(z: f32) -> f32 {
    // tanh Padé [7/6]（与 v6.rs GELU/常数 FiLM 同款），无 libm、误差 <3e-4。
    let z = z.min(SOFT_CLIP_MAX_Z);
    let z2 = z * z;
    let num = z * (135135.0 + z2 * (17325.0 + z2 * (378.0 + z2)));
    let den = 135135.0 + z2 * (62370.0 + z2 * (3150.0 + 28.0 * z2));
    num / den
}

#[inline(always)]
fn gain_soft_clip_scalar(x: f32, gain: f32) -> f32 {
    if !x.is_finite() { return x; }
    let v = x * gain;
    let a = v.abs();
    if a <= SOFT_CLIP_T { return v; }
    let z = (a - SOFT_CLIP_T) / SOFT_CLIP_KNEE;
    let y = SOFT_CLIP_T + SOFT_CLIP_KNEE * soft_clip_pade(z);
    if v < 0.0 { -y } else { y }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gain_soft_clip_neon(wav: &mut [f32], gain: f32) {
    use std::arch::aarch64::*;
    let n = wav.len();
    let p = wav.as_mut_ptr();
    let gv = vdupq_n_f32(gain);
    let tv = vdupq_n_f32(SOFT_CLIP_T);
    let kv = vdupq_n_f32(SOFT_CLIP_KNEE);
    let invk = vdupq_n_f32(1.0 / SOFT_CLIP_KNEE);
    let zmax = vdupq_n_f32(SOFT_CLIP_MAX_Z);
    let zero = vdupq_n_f32(0.0);
    let c135 = vdupq_n_f32(135135.0);
    let c17325 = vdupq_n_f32(17325.0);
    let c378 = vdupq_n_f32(378.0);
    let c1 = vdupq_n_f32(1.0);
    let c62370 = vdupq_n_f32(62370.0);
    let c3150 = vdupq_n_f32(3150.0);
    let c28 = vdupq_n_f32(28.0);
    let signmask = vdupq_n_u32(0x8000_0000);
    let mut i = 0usize;
    while i + 4 <= n {
        let x = vld1q_f32(p.add(i));
        let v = vmulq_f32(x, gv);
        let ax = vabsq_f32(v);
        let over = vcgtq_f32(ax, tv);
        let z0 = vmulq_f32(vmaxq_f32(vsubq_f32(ax, tv), zero), invk);
        let z = vminq_f32(z0, zmax);
        let z2 = vmulq_f32(z, z);
        // num = z * (135135 + z2*(17325 + z2*(378 + z2)))
        let mut inner = vfmaq_f32(c378, c1, z2);
        inner = vfmaq_f32(c17325, z2, inner);
        let num = vmulq_f32(z, vfmaq_f32(c135, z2, inner));
        // den = 135135 + z2*(62370 + z2*(3150 + 28*z2))
        let mut din = vfmaq_f32(c3150, c28, z2);
        din = vfmaq_f32(c62370, z2, din);
        let den = vfmaq_f32(c135, z2, din);
        let th = vdivq_f32(num, den);
        let sat = vfmaq_f32(tv, kv, th);
        let yabs = vbslq_f32(over, sat, ax);
        let sign = vandq_u32(vreinterpretq_u32_f32(v), signmask);
        let y = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(yabs), sign));
        vst1q_f32(p.add(i), y);
        i += 4;
    }
    for j in i..n {
        *p.add(j) = gain_soft_clip_scalar(*p.add(j), gain);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gain_soft_clip_avx2(wav: &mut [f32], gain: f32) {
    use std::arch::x86_64::*;
    let n = wav.len();
    let p = wav.as_mut_ptr();
    let gv = _mm256_set1_ps(gain);
    let tv = _mm256_set1_ps(SOFT_CLIP_T);
    let kv = _mm256_set1_ps(SOFT_CLIP_KNEE);
    let invk = _mm256_set1_ps(1.0 / SOFT_CLIP_KNEE);
    let zmax = _mm256_set1_ps(SOFT_CLIP_MAX_Z);
    let zero = _mm256_setzero_ps();
    let c135 = _mm256_set1_ps(135135.0);
    let c17325 = _mm256_set1_ps(17325.0);
    let c378 = _mm256_set1_ps(378.0);
    let c62370 = _mm256_set1_ps(62370.0);
    let c3150 = _mm256_set1_ps(3150.0);
    let c28 = _mm256_set1_ps(28.0);
    let signmask = _mm256_set1_ps(-0.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(p.add(i));
        let v = _mm256_mul_ps(x, gv);
        let ax = _mm256_andnot_ps(signmask, v);
        let over = _mm256_cmp_ps(ax, tv, _CMP_GT_OQ);
        let z0 = _mm256_mul_ps(_mm256_max_ps(_mm256_sub_ps(ax, tv), zero), invk);
        let z = _mm256_min_ps(z0, zmax);
        let z2 = _mm256_mul_ps(z, z);
        // Horner: c378 + z2, then 17325 + z2*inner, etc.
        let inner = _mm256_add_ps(c378, z2);
        let num = _mm256_mul_ps(z, _mm256_fmadd_ps(z2, _mm256_fmadd_ps(z2, inner, c17325), c135));
        let din = _mm256_fmadd_ps(c28, z2, c3150);
        let den = _mm256_fmadd_ps(z2, _mm256_fmadd_ps(z2, din, c62370), c135);
        let th = _mm256_div_ps(num, den);
        let sat = _mm256_fmadd_ps(kv, th, tv);
        let yabs = _mm256_blendv_ps(ax, sat, over);
        let sign = _mm256_and_ps(v, signmask);
        let y = _mm256_or_ps(yabs, sign);
        _mm256_storeu_ps(p.add(i), y);
        i += 8;
    }
    for j in i..n {
        *p.add(j) = gain_soft_clip_scalar(*p.add(j), gain);
    }
}

/// 按 dB 增益处理后直接硬削波到 ±1（全局统一：APK/Rust 简单硬 clip，无软削波）。
pub fn apply_gain_soft_clip(wav: &mut [f32], gain_db: f32) {
    if wav.is_empty() || !gain_db.is_finite() || gain_db == 0.0 { return; }
    let g = 10f32.powf(gain_db / 20.0);
    for v in wav.iter_mut() {
        let y = *v * g;
        *v = if y.is_finite() { y.clamp(-1.0, 1.0) } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(n: usize, hz: f32) -> Vec<f32> {
        (0..n).map(|i| (2.0 * PI * hz * i as f32 / SR as f32).sin()).collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn hf_tilt_follows_curve() {
        // 长一点的信号，避开边界影响
        let n = SR * 2;
        let x = sine(n, 2500.0);
        let y = hf_tilt(&x, 3.0, 2500.0, 0.8);
        let db = 20.0 * (rms(&y[SR / 2..SR * 3 / 2]) / rms(&x[SR / 2..SR * 3 / 2])).log10();
        assert!((db + 3.0).abs() < 0.3, "2.5 kHz 应约 -3 dB，实测 {db:.2}");
        let x0 = sine(n, 100.0);
        let y0 = hf_tilt(&x0, 3.0, 2500.0, 0.8);
        let db0 = 20.0 * (rms(&y0[SR / 2..SR * 3 / 2]) / rms(&x0[SR / 2..SR * 3 / 2])).log10();
        assert!(db0.abs() < 0.1, "100 Hz 应几乎不变，实测 {db0:.2} dB");
    }

    #[test]
    fn speed_changes_length_keeps_signal() {
        let x = sine(SR, 220.0);
        let y = time_stretch(&x, 1.5);
        let want = (x.len() as f32 / 1.5).round() as usize;
        assert!((y.len() as i64 - want as i64).abs() <= 2, "len {} vs {}", y.len(), want);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pitch_keeps_length() {
        let x = sine(SR, 220.0);
        let y = pitch_shift(&x, 12.0);
        assert!((y.len() as i64 - x.len() as i64).abs() <= 4, "len {} vs {}", y.len(), x.len());
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn combined_speed_pitch_length_and_finite() {
        let x = sine(SR, 220.0);
        let y = apply_speed_pitch(&x, 1.5, 2.0);
        let want = (x.len() as f32 / 1.5).round() as usize;
        assert!((y.len() as i64 - want as i64).abs() <= 4, "len {} vs {}", y.len(), want);
        assert!(y.iter().all(|v| v.is_finite()));
        let z = apply_speed_pitch(&x, 0.5, -6.0);
        let wantz = (x.len() as f32 / 0.5).round() as usize;
        assert!((z.len() as i64 - wantz as i64).abs() <= 4, "len {} vs {}", z.len(), wantz);
        assert!(z.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stft_istft_2048_1024_roundtrip() {
        // 2048/1024 低带网格：214 bins (<2496Hz)，Hann periodic + center=True。
        let n = SR; // 1s -> frames = 1 + 24000/1024 = 24 (same as torch.stft)
        let mut x = vec![0f32; n];
        for i in 0..n {
            let t = 2.0 * PI * i as f32 / SR as f32;
            x[i] = 0.6 * (500.0 * t).sin() + 0.3 * (1200.0 * t).sin();
        }
        let (re, im) = stft(&x, 2048, 1024, 214);
        let frames = re.len() / 214;
        assert_eq!(frames, 1 + n / 1024);
        assert_eq!(im.len(), re.len());
        let mut y = istft(&re, &im, 214, frames, 2048, 1024);
        assert!(y.len() >= n, "short istft {}", y.len());
        y.truncate(n);
        // 比较主体内部（跳过首尾边界；末尾零帧也会额外占窗口分母）。
        let m = n - 2048;
        let mut max_err = 0f32;
        let mut max_x = 0f32;
        for i in 2048..m {
            max_err = max_err.max((y[i] - x[i]).abs());
            max_x = max_x.max(x[i].abs());
        }
        assert!(max_x > 0.3);
        assert!(max_err < 2e-3, "2048/1024 roundtrip max_err={max_err}");
    }

    fn profile_at(prof: VoicePolishProfile, hz: f32) -> f32 {
        // 直接用长正弦测稳态响应（跳过起振/截断边缘）。
        let n = SR * 2;
        let mut x = sine(n, hz);
        let xr = rms(&x[SR / 2..SR * 3 / 2]);
        Biquad::highpass(prof.hp_hz, prof.hp_q).process_in_place(&mut x);
        for &(fc, q, g) in prof.peaking {
            Biquad::peaking(fc, q, g).process_in_place(&mut x);
        }
        let yr = rms(&x[SR / 2..SR * 3 / 2]);
        20.0 * (yr / xr).log10()
    }

    #[test]
    fn voice_profiles_per_speaker_stable_and_tuned() {
        std::env::remove_var("TTS_VOICE_POLISH");
        // NV1: 165 Hz 低中频收敛，2.8 kHz 清晰度提升，稳态电平无泵动。
        let db165 = profile_at(NV1_VOICE_POLISH, 165.0);
        assert!((db165 + 2.3).abs() < 0.35, "NV1 165Hz 应约 -2.3dB，实测 {db165:.2}");
        let db2800 = profile_at(NV1_VOICE_POLISH, 2800.0);
        assert!((db2800 - 1.0).abs() < 0.3, "NV1 2.8kHz 应约 +1.0dB，实测 {db2800:.2}");
        // NAN1: 保留 97Hz 基频；250Hz 收浑浊、750Hz 收闷罐、2.8k 提清晰、8k 补空气。
        let db97 = profile_at(NAN1_VOICE_POLISH, 97.0);
        assert!(db97 > -1.2, "NAN1 基频被过度衰减: {db97:.2} dB");
        let db250 = profile_at(NAN1_VOICE_POLISH, 250.0);
        assert!((db250 + 1.5).abs() < 0.35, "NAN1 250Hz 应约 -1.5dB，实测 {db250:.2}");
        let db750 = profile_at(NAN1_VOICE_POLISH, 750.0);
        assert!((db750 + 0.8).abs() < 0.35, "NAN1 750Hz 应约 -0.8dB，实测 {db750:.2}");
        assert!(profile_at(NAN1_VOICE_POLISH, 2800.0) > 1.2);
        assert!(profile_at(NAN1_VOICE_POLISH, 8000.0) > 0.2);

        let mut x = sine(SR * 2, 2500.0);
        voice_polish(&mut x, "NV1");
        assert!(x.iter().all(|v| v.is_finite()));
        let win = 1200usize;
        let mut levels = Vec::new();
        for ch in x.chunks(win).skip(2) {
            if ch.len() < win { break; }
            levels.push(rms(ch));
        }
        let mean = levels.iter().sum::<f32>() / levels.len() as f32;
        let dev = (levels.iter().map(|v| (*v / mean - 1.0).powi(2)).sum::<f32>()
            / levels.len() as f32).sqrt();
        assert!(dev < 0.02, "稳态音电平抖动过大: {dev}");
        for voice in ["NV1", "NAN1"] {
            let mut dc = vec![1.0f32; SR];
            voice_polish(&mut dc, voice);
            assert!(dc[SR - 1].abs() < 1e-3, "{voice} DC 未去除: {}", dc[SR - 1]);
        }
        let mut other = sine(SR, 2500.0);
        let before = other.clone();
        voice_polish(&mut other, "UNKNOWN");
        assert_eq!(other, before);
    }

    #[test]
    fn gain_hard_clip_bounds() {
        let src: Vec<f32> = (0..1024)
            .map(|i| {
                let t = i as f32 / 1024.0;
                (2.0 * PI * (t * 3.0 + 0.1 * (i % 7) as f32)).sin() * (0.05 + 1.5 * t * t)
            })
            .collect();
        for &db in &[0.0f32, -6.0, 6.0, 16.0] {
            let mut a = src.clone();
            apply_gain_soft_clip(&mut a, db);
            let g = 10f32.powf(db / 20.0);
            if db == 0.0 {
                assert_eq!(a, src, "0 dB 应原样直通");
                continue;
            }
            for (i, (&x, &y)) in src.iter().zip(a.iter()).enumerate() {
                assert!(y.is_finite(), "非有限输出 i={i} db={db}");
                let want = (x * g).clamp(-1.0, 1.0);
                assert!((y - want).abs() < 1e-6, "i={i} db={db} y={y} want={want}");
                assert!(y.abs() <= 1.0, "硬削波越界 y={y}");
            }
        }
        let mut hot = vec![2.0f32, -2.0, 0.79, 0.81, 0.0];
        apply_gain_soft_clip(&mut hot, 16.0);
        assert_eq!(hot[0], 1.0);
        assert_eq!(hot[1], -1.0);
        assert_eq!(hot[4], 0.0);
    }

    #[test]
    fn identity_is_exact() {
        let x = sine(4000, 220.0);
        assert_eq!(apply_speed_pitch(&x, 1.0, 0.0), x);
    }
}
