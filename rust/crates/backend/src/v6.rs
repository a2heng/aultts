//! Rust FP32/SIMD inference for the single V6 backend.
//!
//! Weights use named-tensor binary `V6W2` FP32
//! or `V6Q8` SmoothQuant/W8A8). NFFT/HOP/N_BINS are read from the weight header.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::OnceLock;

use frontend::MappedBytes;

// Thread-local reusable f32 buffer pool for inference intermediates,
// 同线程连续合成直接复用容量（Drop 归还）；总量封顶避免常驻过多显存式内存。
struct ScratchPool {
    bufs: Vec<Vec<f32>>,
    bytes: usize,
}
thread_local! {
    static SCRATCH_F32: RefCell<ScratchPool> =
        RefCell::new(ScratchPool { bufs: Vec::new(), bytes: 0 });
}
const SCRATCH_MAX_BYTES: usize = 32 * 1024 * 1024;
const SCRATCH_MAX_BUFS: usize = 64;

/// 复用的 f32 动态数组（Deref 到 [f32]）；Drop 时归还线程本地池。
pub struct ScratchVec(Vec<f32>);

impl ScratchVec {
    #[inline]
    pub fn zeroed(n: usize) -> Self {
        let mut v = SCRATCH_F32.with(|cell| {
            let mut p = cell.borrow_mut();
            if let Some(mut v) = p.bufs.pop() {
                p.bytes = p.bytes.saturating_sub(v.capacity() * 4);
                v.clear();
                v
            } else {
                Vec::new()
            }
        });
        v.resize(n, 0.0f32);
        Self(v)
    }
    /// 复用缓冲但不清零；调用方必须在读取前写满全部 n 个元素。
    #[inline]
    pub fn uninit(n: usize) -> Self {
        let mut v = SCRATCH_F32.with(|cell| {
            let mut p = cell.borrow_mut();
            if let Some(mut v) = p.bufs.pop() {
                p.bytes = p.bytes.saturating_sub(v.capacity() * 4);
                v.clear();
                v
            } else {
                Vec::new()
            }
        });
        if v.capacity() < n { v.reserve(n); }
        unsafe { v.set_len(n); }
        Self(v)
    }
    #[inline]
    pub fn from_vec(v: Vec<f32>) -> Self { Self(v) }
    #[inline]
    pub fn take(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.0)
    }
    #[inline]
    pub fn as_vec(&self) -> &Vec<f32> { &self.0 }
}

impl Deref for ScratchVec {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] { &self.0 }
}
impl DerefMut for ScratchVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] { &mut self.0 }
}
impl Clone for ScratchVec {
    fn clone(&self) -> Self {
        let mut v = Self::zeroed(self.0.len());
        v.0.copy_from_slice(&self.0);
        v
    }
}
impl Drop for ScratchVec {
    #[inline]
    fn drop(&mut self) {
        let cap = self.0.capacity();
        if cap == 0 || cap * 4 > SCRATCH_MAX_BYTES {
            return;
        }
        SCRATCH_F32.with(|cell| {
            let mut p = cell.borrow_mut();
            if p.bufs.len() < SCRATCH_MAX_BUFS
                && p.bytes + cap * 4 <= SCRATCH_MAX_BYTES
            {
                let mut v = std::mem::take(&mut self.0);
                v.clear();
                p.bytes += v.capacity() * 4;
                p.bufs.push(v);
            }
        });
    }
}

pub const N_CLS: usize = 309;
pub const SR: usize = 24000;
// Inference-time per-speaker F0 median range (Hz; NV1, NAN1)
const F0_CAL_LO_HZ: [f32; 2] = [236.5, 91.9];
const F0_CAL_HI_HZ: [f32; 2] = [289.3, 106.1];
pub const LOUD_ACTIVE: f32 = -3.0;

#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    /// V6W3 对齐格式直接借用权重映射缓冲（零拷贝）；旧 V6W2 回退 Owned。
    pub data: Cow<'static, [f32]>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Clone)]
pub struct IdsV3 {
    pub names: Vec<String>,
    pub name2id: HashMap<String, u16>,
    pub tone: Vec<u8>,
    pub final_: Vec<u8>,
    pub n_final: usize,
    /// 分离式音+调：token -> 无声调音素 base id（与 Python phone_tone_tables 同序）
    pub phone_base: Vec<u16>,
    pub n_phone_base: usize,
}

impl IdsV3 {
    pub fn from_tsv(path: &Path) -> Self {
        let raw = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read ids {}: {e}", path.display()));
        Self::from_tsv_str(&raw)
    }

    pub fn from_tsv_str(raw: &str) -> Self {
        let mut names = HashMap::new();
        let mut max_id = 0usize;
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let mut it = line.splitn(2, '\t');
            let id: usize = it.next().unwrap().parse().expect("ids id");
            let name = it.next().expect("ids name").to_string();
            names.insert(id, name);
            max_id = max_id.max(id);
        }
        let n = max_id + 1;
        assert_eq!(n, N_CLS, "IDS v3 must have 309 rows");
        let mut names_vec = vec![String::new(); n];
        let mut name2id = HashMap::new();
        for (id, name) in names {
            name2id.insert(name.clone(), id as u16);
            names_vec[id] = name;
        }
        // Mirror Python tone_final_tables(): insertion order = token id order.
        let mut finals: HashMap<String, usize> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        let mut tone = vec![0u8; n];
        let mut final_ = vec![0u8; n];
        for i in 0..n {
            let nm = &names_vec[i];
            if nm.starts_with("zh_") {
                if let Some(last) = nm.as_bytes().last() {
                    if last.is_ascii_digit() {
                        let base = nm[3..nm.len() - 1].to_string();
                        let idx = if let Some(&k) = finals.get(&base) {
                            k
                        } else {
                            let k = order.len() + 1;
                            order.push(base.clone());
                            finals.insert(base, k);
                            k
                        };
                        tone[i] = (*last - b'0') as u8;
                        final_[i] = idx as u8;
                    }
                }
            }
        }
        let n_final = order.len() + 1;
        // Mirror Python phone_tone_tables(): strip trailing tone digit from zh_*
        // finals, keep every other token name as its own base phone, assign ids
        // in first-occurrence order scanning token id 0..N_CLS.
        let mut phone_map: HashMap<String, usize> = HashMap::new();
        let mut phone_base = vec![0u16; n];
        let mut n_phone = 0usize;
        for i in 0..n {
            let nm = &names_vec[i];
            let base = if nm.starts_with("zh_") && tone[i] > 0 {
                &nm[..nm.len() - 1]
            } else {
                nm.as_str()
            };
            let bi = if let Some(&k) = phone_map.get(base) {
                k
            } else {
                let k = n_phone;
                phone_map.insert(base.to_string(), k);
                n_phone += 1;
                k
            };
            phone_base[i] = bi as u16;
        }
        Self { names: names_vec, name2id, tone, final_, n_final,
               phone_base, n_phone_base: n_phone }
    }

    pub fn is_punct_id(id: u16) -> bool {
        (1..=10).contains(&id)
    }

    pub fn is_final_name(&self, name: &str) -> bool {
        if name.starts_with("zh_") {
            name.as_bytes().last().is_some_and(|b| b.is_ascii_digit())
        } else if let Some(rest) = name.strip_prefix("en_") {
            EN_VOWELS.contains(&rest)
        } else {
            false
        }
    }
}

pub const EN_VOWELS: [&str; 21] = [
    "aɪ", "aʊ", "eɪ", "i", "o", "oʊ", "u", "æ", "ɐ", "ɑ", "ɔ", "ɔɪ",
    "ə", "ɚ", "ɛ", "ɜ", "ɪ", "ɪə", "ʊ", "ʌ", "ᵻ",
];

fn prof_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TTS_PROFILE").is_ok())
}
static P_DW_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P_LN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P_PW1_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P_PW2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P_FILM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static P_GELU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// Low-band 2048/1024 refinement grid (mirrors Python aultts/backend.py LF_*).
const LF_NFFT: usize = 2048;
const LF_HOP: usize = 1024;
const LF_N_BINS: usize = 214; // floor(2500 * 2048 / 24000) + 1
const LF_XOVER_LO_HZ: f32 = 1700.0;
const LF_XOVER_HI_HZ: f32 = 2400.0;
const LF_RES_MAX: f32 = 2.5;

#[inline]
fn logmag_to_synth_mag(x: f32) -> f32 {
    let floor = (-8.0f32).exp();
    let mag = (x.clamp(-8.0, 5.0).exp() - floor).max(0.0);
    mag * sigmoid((x + 5.5) / 0.5)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gl_phase_mul_neon(re: &mut [f32], im: &mut [f32], mag: &[f32],
                            ur: &[f32], ui: &[f32]) {
    use std::arch::aarch64::*;
    let n = re.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let m = vld1q_f32(mag.as_ptr().add(i));
        let cr = vld1q_f32(ur.as_ptr().add(i));
        let ci = vld1q_f32(ui.as_ptr().add(i));
        vst1q_f32(re.as_mut_ptr().add(i), vmulq_f32(m, cr));
        vst1q_f32(im.as_mut_ptr().add(i), vmulq_f32(m, ci));
        i += 4;
    }
    while i < n {
        re[i] = mag[i] * ur[i];
        im[i] = mag[i] * ui[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gl_phase_norm_neon(ur: &mut [f32], ui: &mut [f32],
                             sr: &[f32], si: &[f32]) {
    use std::arch::aarch64::*;
    let n = ur.len();
    let vthr = vdupq_n_f32(1e-24);
    let vone = vdupq_n_f32(1.0);
    let vzero = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let xr = vld1q_f32(sr.as_ptr().add(i));
        let xi = vld1q_f32(si.as_ptr().add(i));
        let d2 = vaddq_f32(vmulq_f32(xr, xr), vmulq_f32(xi, xi));
        let mask = vcgtq_f32(d2, vthr);
        let s = vsqrtq_f32(d2);
        let inv = vdivq_f32(vone, s);
        let nr = vbslq_f32(mask, vmulq_f32(xr, inv), vone);
        let ni = vbslq_f32(mask, vmulq_f32(xi, inv), vzero);
        vst1q_f32(ur.as_mut_ptr().add(i), nr);
        vst1q_f32(ui.as_mut_ptr().add(i), ni);
        i += 4;
    }
    while i < n {
        let d2 = sr[i] * sr[i] + si[i] * si[i];
        if d2 > 1e-24 {
            let inv = 1.0 / d2.sqrt();
            ur[i] = sr[i] * inv;
            ui[i] = si[i] * inv;
        } else {
            ur[i] = 1.0;
            ui[i] = 0.0;
        }
        i += 1;
    }
}

/// Iterative STFT phase-consistency projection (fast Griffin-Lim momentum),
/// mirrors Python `aultts/backend.py::fast_phase_project` (K=1, beta=0.9,
/// std polish iterations=128).
fn fast_phase_project(mag: &[f32], phase: &[f32], bins: usize, t: usize,
                      n_fft: usize, hop: usize, iters: usize, beta: f32,
                      std_iters: usize) -> Vec<f32> {
    // Returns the final consistent waveform (last iSTFT output), boundary-safe:
    // reflect-pad 2 edge frames on both sides, run GL, then crop back to t frames.
    // Same as Python fast_phase_project_wave / _project_with_pad.
    let mut last_wav = Vec::new();
    let total = iters + std_iters;
    if total == 0 {
        let mut re = vec![0.0f32; bins * t];
        let mut im = vec![0.0f32; bins * t];
        for f in 0..bins {
            let base = f * t;
            for ti in 0..t {
                let i = base + ti;
                re[i] = mag[i] * phase[i].cos();
                im[i] = mag[i] * phase[i].sin();
            }
        }
        return crate::dsp::istft(&re, &im, bins, t, n_fft, hop);
    }
    let pad = if t > 2 { 2usize } else { 0usize };
    let te = t + 2 * pad;
    let mut magp = vec![0.0f32; bins * te];
    let mut phpp = vec![0.0f32; bins * te];
    for f in 0..bins {
        let base = f * t;
        let pbase = f * te;
        for ti in 0..t {
            magp[pbase + pad + ti] = mag[base + ti];
            phpp[pbase + pad + ti] = phase[base + ti];
        }
        for j in 0..pad {
            // Python reflect pad: left=[frame pad-1..0], right=[frame t-1..t-pad]
            magp[pbase + pad - 1 - j] = mag[base + j];
            phpp[pbase + pad - 1 - j] = phase[base + j];
            let src = t - 1 - j;
            magp[pbase + pad + t + j] = mag[base + src];
            phpp[pbase + pad + t + j] = phase[base + src];
        }
    }
    let prof = std::env::var("TTS_PROFILE").is_ok();
    if iters <= 1 {
        // Angle-free GL fast path (iters=1, momentum inactive): keep the STFT
        // frame unit-phasor directly and normalize S/|S| with rsqrt instead of
        // atan2 + cos/sin every iteration (~2x faster, numerically equivalent).
        let total = iters + std_iters;
        let n = bins * te;
        let mut ur = vec![0.0f32; n];
        let mut ui = vec![0.0f32; n];
        for i in 0..n {
            ur[i] = phpp[i].cos();
            ui[i] = phpp[i].sin();
        }
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        let mut t_i = 0.0f64;
        let mut t_s = 0.0f64;
        let use_neon = cfg!(target_arch = "aarch64") && simd_enabled();
        for _ in 0..total {
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { gl_phase_mul_neon(&mut re, &mut im, &magp, &ur, &ui) };
            } else {
                for i in 0..n {
                    re[i] = magp[i] * ur[i];
                    im[i] = magp[i] * ui[i];
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = use_neon;
                for i in 0..n {
                    re[i] = magp[i] * ur[i];
                    im[i] = magp[i] * ui[i];
                }
            }
            let q0 = crate::time::Instant::now();
            let wav = crate::dsp::istft(&re, &im, bins, te, n_fft, hop);
            let q1 = crate::time::Instant::now();
            let (sr, si) = crate::dsp::stft(&wav, n_fft, hop, bins);
            if prof { t_i += (q1 - q0).as_secs_f64(); t_s += q1.elapsed().as_secs_f64(); }
            let frames = 1 + wav.len() / hop;
            let norm_row = |u_r: &mut [f32], u_i: &mut [f32], s_r: &[f32], s_i: &[f32]| {
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe { gl_phase_norm_neon(u_r, u_i, s_r, s_i) };
                    return;
                }
                let _ = use_neon;
                for ti in 0..u_r.len() {
                    let sv_r = s_r[ti];
                    let sv_i = s_i[ti];
                    let d2 = sv_r * sv_r + sv_i * sv_i;
                    if d2 > 1e-24 {
                        let inv = 1.0 / d2.sqrt();
                        u_r[ti] = sv_r * inv;
                        u_i[ti] = sv_i * inv;
                    } else {
                        u_r[ti] = 1.0;
                        u_i[ti] = 0.0;
                    }
                }
            };
            if crate::threads::threads() > 1 && bins >= 2 {
                use rayon::prelude::*;
                ur.par_chunks_mut(te).zip(ui.par_chunks_mut(te)).enumerate()
                    .for_each(|(f, (u_r, u_i))| {
                        let sbase = f * frames;
                        let se = (sbase + te).min(sr.len());
                        norm_row(u_r, u_i, &sr[sbase..se], &si[sbase..se]);
                    });
            } else {
                for f in 0..bins {
                    let base = f * te;
                    let sbase = f * frames;
                    let se = (sbase + te).min(sr.len());
                    norm_row(&mut ur[base..base + te], &mut ui[base..base + te],
                             &sr[sbase..se], &si[sbase..se]);
                }
            }
            last_wav = wav;
        }
        if prof {
            eprintln!("[prof] gl iters={total} threads={} istft={:.1}ms stft={:.1}ms",
                      rayon::current_num_threads(), t_i * 1000.0, t_s * 1000.0);
        }
        if pad > 0 && last_wav.len() >= (pad + t) * hop {
            return last_wav[pad * hop..(pad + t) * hop].to_vec();
        }
        return last_wav;
    }
    let mut p = phpp.clone();
    let mut p_prev = phpp;
    let mut re = vec![0.0f32; bins * te];
    let mut im = vec![0.0f32; bins * te];
    let prof = std::env::var("TTS_PROFILE").is_ok();
    let mut t_i = 0.0f64;
    let mut t_s = 0.0f64;
    for it in 0..total {
        let use_momentum = it < iters && beta != 0.0;
        for f in 0..bins {
            let base = f * te;
            for ti in 0..te {
                let i = base + ti;
                let pu = if use_momentum {
                    p[i] + beta * (p[i] - p_prev[i])
                } else { p[i] };
                re[i] = magp[i] * pu.cos();
                im[i] = magp[i] * pu.sin();
            }
        }
        let q0 = crate::time::Instant::now();
        let wav = crate::dsp::istft(&re, &im, bins, te, n_fft, hop);
        let q1 = crate::time::Instant::now();
        let (sr, si) = crate::dsp::stft(&wav, n_fft, hop, bins);
        if prof { t_i += (q1 - q0).as_secs_f64(); t_s += q1.elapsed().as_secs_f64(); }
        let frames = 1 + wav.len() / hop;
        let mut p_new = vec![0.0f32; bins * te];
        for f in 0..bins {
            let base = f * te;
            let sbase = f * frames;
            for ti in 0..te {
                p_new[base + ti] = si[sbase + ti].atan2(sr[sbase + ti] + 1e-8);
            }
        }
        p_prev = p;
        p = p_new;
        last_wav = wav;
    }
    if prof {
        eprintln!("[prof] gl iters={total} threads={} istft={:.1}ms stft={:.1}ms",
                  rayon::current_num_threads(), t_i * 1000.0, t_s * 1000.0);
    }
    if pad > 0 && last_wav.len() >= (pad + t) * hop {
        last_wav[pad * hop..(pad + t) * hop].to_vec()
    } else {
        last_wav
    }
}

/// Smooth raised-cosine crossover [LF_N_BINS]: 1 below 1.7k, 0 above 2.4k.
fn lf_crossfade_weight() -> [f32; LF_N_BINS] {
    let mut w = [0.0f32; LF_N_BINS];
    let df = SR as f32 / LF_NFFT as f32;
    for k in 0..LF_N_BINS {
        let f = k as f32 * df;
        let t = ((f - LF_XOVER_LO_HZ) / (LF_XOVER_HI_HZ - LF_XOVER_LO_HZ)).clamp(0.0, 1.0);
        w[k] = if t <= 0.0 {
            1.0
        } else if t >= 1.0 {
            0.0
        } else {
            0.5 * (1.0 + (std::f32::consts::PI * t).cos())
        };
    }
    w
}

/// Apply low-band delta on top of the main waveform (mirrors Python ISTFT.forward
/// after main w_iSTFT): analyze main wav on 2048/1024, add learned logmag
/// residual, resynthesize low band (bins 0..213) and add `w_new - w_base`.
/// Zero residual is exact identity.
pub(crate) fn lf_apply_delta(wav: &mut [f32], lf_res: &[f32]) {
    if lf_res.is_empty() || lf_res.iter().all(|&v| v == 0.0) || wav.is_empty() {
        return;
    }
    let l = wav.len();
    let (s_re, s_im) = crate::dsp::stft(wav, LF_NFFT, LF_HOP, LF_N_BINS);
    let j = s_re.len() / LF_N_BINS;
    assert_eq!(s_im.len(), s_re.len());
    let jr = lf_res.len() / LF_N_BINS;
    let floor = (-8.0f32).exp();
    let mut base_re = vec![0.0f32; LF_N_BINS * j];
    let mut base_im = vec![0.0f32; LF_N_BINS * j];
    let mut new_re = vec![0.0f32; LF_N_BINS * j];
    let mut new_im = vec![0.0f32; LF_N_BINS * j];
    for k in 0..LF_N_BINS {
        for jj in 0..j {
            let idx = k * j + jj;
            let re = s_re[idx];
            let im = s_im[idx];
            let base_lm = ((re * re + im * im).sqrt() + floor).ln();
            let ph = im.atan2(re);
            let cp = ph.cos();
            let sp = ph.sin();
            let mb = logmag_to_synth_mag(base_lm);
            base_re[idx] = mb * cp;
            base_im[idx] = mb * sp;
            let lr = if jj < jr { lf_res[k * jr + jj] } else { 0.0 };
            let mn = logmag_to_synth_mag(base_lm + lr);
            new_re[idx] = mn * cp;
            new_im[idx] = mn * sp;
        }
    }
    let mut w_base = crate::dsp::istft(&base_re, &base_im, LF_N_BINS, j, LF_NFFT, LF_HOP);
    let mut w_new = crate::dsp::istft(&new_re, &new_im, LF_N_BINS, j, LF_NFFT, LF_HOP);
    w_base.truncate(l);
    w_new.truncate(l);
    for i in 0..l {
        wav[i] += w_new[i] - w_base[i];
    }
}

#[inline]
fn gelu_fast_scalar(x: f32) -> f32 {
    // tanh-form GELU with [7/6] Padé tanh; max abs error vs torch F.gelu ≈ 4.7e-4,
    // actual-model lm_rel ≈ 2e-4, ~10x faster than scalar libm exp.
    const C: f32 = 0.7978845608028654;
    const K: f32 = 0.044715;
    let t = (C * (x + K * x * x * x)).clamp(-4.9, 4.9);
    let t2 = t * t;
    let num = t * (135135.0 + t2 * (17325.0 + t2 * (378.0 + t2)));
    let den = 135135.0 + t2 * (62370.0 + t2 * (3150.0 + 28.0 * t2));
    0.5 * x * (1.0 + num / den)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_slice_neon(x: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let p = x.as_mut_ptr();
    let vc = vdupq_n_f32(0.7978845608028654);
    let vk = vdupq_n_f32(0.044715);
    let vone = vdupq_n_f32(1.0);
    let vhalf = vdupq_n_f32(0.5);
    let vlo = vdupq_n_f32(-4.9);
    let vhi = vdupq_n_f32(4.9);
    let v378 = vdupq_n_f32(378.0);
    let v17325 = vdupq_n_f32(17325.0);
    let v135135 = vdupq_n_f32(135135.0);
    let v28 = vdupq_n_f32(28.0);
    let v3150 = vdupq_n_f32(3150.0);
    let v62370 = vdupq_n_f32(62370.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let xv = vld1q_f32(p.add(i));
        let x2 = vmulq_f32(xv, xv);
        let x3 = vmulq_f32(x2, xv);
        let inner = vmulq_f32(vc, vfmaq_f32(xv, vk, x3));
        let t = vminq_f32(vmaxq_f32(inner, vlo), vhi);
        let t2 = vmulq_f32(t, t);
        let hn = vaddq_f32(v378, t2);
        let hn = vfmaq_f32(v17325, t2, hn);
        let num = vmulq_f32(t, vfmaq_f32(v135135, t2, hn));
        let hd = vfmaq_f32(v3150, t2, v28);
        let hd = vfmaq_f32(v62370, t2, hd);
        let den = vfmaq_f32(v135135, t2, hd);
        let th = vdivq_f32(num, den);
        let out = vmulq_f32(vmulq_f32(vhalf, xv), vaddq_f32(vone, th));
        vst1q_f32(p.add(i), out);
        i += 4;
    }
    while i < n {
        *p.add(i) = gelu_fast_scalar(*p.add(i));
        i += 1;
    }
}

#[inline]
fn tanh_pade_scalar(x: f32) -> f32 {
    // Fast Padé tanh ([7/6], same rational as GELU): max abs error ~3e-4,
    // avoids libm tanh in per-frame FiLM (13 × 256 × T calls/sentence).
    let t = x.clamp(-4.9, 4.9);
    let t2 = t * t;
    let num = t * (135135.0 + t2 * (17325.0 + t2 * (378.0 + t2)));
    let den = 135135.0 + t2 * (62370.0 + t2 * (3150.0 + 28.0 * t2));
    num / den
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn film_row_neon(
    row: &mut [f32], p0: &[f32], p1: &[f32], p2: &[f32],
    w0: f32, w1: f32, w2: f32, b0: f32,
    s0: f32, s1: f32, s2: f32, bs: f32,
    post_g: f32, post_b: f32,
) {
    use std::arch::aarch64::*;
    let n = row.len();
    let rp = row.as_mut_ptr();
    let p0p = p0.as_ptr();
    let p1p = p1.as_ptr();
    let p2p = p2.as_ptr();
    let vw0 = vdupq_n_f32(w0);
    let vw1 = vdupq_n_f32(w1);
    let vw2 = vdupq_n_f32(w2);
    let vb0 = vdupq_n_f32(b0);
    let vs0 = vdupq_n_f32(s0);
    let vs1 = vdupq_n_f32(s1);
    let vs2 = vdupq_n_f32(s2);
    let vbs = vdupq_n_f32(bs);
    let vpg = vdupq_n_f32(post_g);
    let vpb = vdupq_n_f32(post_b);
    let vlo = vdupq_n_f32(-4.9);
    let vhi = vdupq_n_f32(4.9);
    let vone = vdupq_n_f32(1.0);
    let v378 = vdupq_n_f32(378.0);
    let v17325 = vdupq_n_f32(17325.0);
    let v135135 = vdupq_n_f32(135135.0);
    let v28 = vdupq_n_f32(28.0);
    let v3150 = vdupq_n_f32(3150.0);
    let v62370 = vdupq_n_f32(62370.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let v0 = vld1q_f32(p0p.add(i));
        let v1 = vld1q_f32(p1p.add(i));
        let v2 = vld1q_f32(p2p.add(i));
        let a = vaddq_f32(
            vaddq_f32(vmulq_f32(vw0, v0), vmulq_f32(vw1, v1)),
            vaddq_f32(vmulq_f32(vw2, v2), vb0),
        );
        let t = vminq_f32(vmaxq_f32(a, vlo), vhi);
        let t2 = vmulq_f32(t, t);
        let hn = vaddq_f32(v378, t2);
        let hn = vfmaq_f32(v17325, t2, hn);
        let num = vmulq_f32(t, vfmaq_f32(v135135, t2, hn));
        let hd = vfmaq_f32(v3150, t2, v28);
        let hd = vfmaq_f32(v62370, t2, hd);
        let den = vfmaq_f32(v135135, t2, hd);
        let sc = vdivq_f32(num, den);
        let sh = vaddq_f32(
            vaddq_f32(vmulq_f32(vs0, v0), vmulq_f32(vs1, v1)),
            vaddq_f32(vmulq_f32(vs2, v2), vbs),
        );
        let cur = vld1q_f32(rp.add(i));
        let out = vaddq_f32(
            vmulq_f32(vaddq_f32(vmulq_f32(cur, vaddq_f32(vone, sc)), sh), vpg),
            vpb,
        );
        vst1q_f32(rp.add(i), out);
        i += 4;
    }
    while i < n {
        let v0 = *p0p.add(i);
        let v1 = *p1p.add(i);
        let v2 = *p2p.add(i);
        let sc = tanh_pade_scalar(w0 * v0 + w1 * v1 + w2 * v2 + b0);
        let sh = s0 * v0 + s1 * v1 + s2 * v2 + bs;
        *rp.add(i) = (*rp.add(i) * (1.0 + sc) + sh) * post_g + post_b;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn film_row_avx2(
    row: &mut [f32], p0: &[f32], p1: &[f32], p2: &[f32],
    w0: f32, w1: f32, w2: f32, b0: f32,
    s0: f32, s1: f32, s2: f32, bs: f32,
    post_g: f32, post_b: f32,
) {
    use std::arch::x86_64::*;
    let n = row.len();
    let rp = row.as_mut_ptr();
    let p0p = p0.as_ptr();
    let p1p = p1.as_ptr();
    let p2p = p2.as_ptr();
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let vw2 = _mm256_set1_ps(w2);
    let vb0 = _mm256_set1_ps(b0);
    let vs0 = _mm256_set1_ps(s0);
    let vs1 = _mm256_set1_ps(s1);
    let vs2 = _mm256_set1_ps(s2);
    let vbs = _mm256_set1_ps(bs);
    let vpg = _mm256_set1_ps(post_g);
    let vpb = _mm256_set1_ps(post_b);
    let vlo = _mm256_set1_ps(-4.9);
    let vhi = _mm256_set1_ps(4.9);
    let vone = _mm256_set1_ps(1.0);
    let v378 = _mm256_set1_ps(378.0);
    let v17325 = _mm256_set1_ps(17325.0);
    let v135135 = _mm256_set1_ps(135135.0);
    let v28 = _mm256_set1_ps(28.0);
    let v3150 = _mm256_set1_ps(3150.0);
    let v62370 = _mm256_set1_ps(62370.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(p0p.add(i));
        let v1 = _mm256_loadu_ps(p1p.add(i));
        let v2 = _mm256_loadu_ps(p2p.add(i));
        let a = _mm256_fmadd_ps(vw2, v2,
            _mm256_fmadd_ps(vw1, v1,
                _mm256_fmadd_ps(vw0, v0, vb0)));
        let t = _mm256_min_ps(_mm256_max_ps(a, vlo), vhi);
        let t2 = _mm256_mul_ps(t, t);
        let hn = _mm256_fmadd_ps(t2, _mm256_add_ps(v378, t2), v17325);
        let num = _mm256_mul_ps(t, _mm256_fmadd_ps(t2, hn, v135135));
        let hd = _mm256_fmadd_ps(t2, v28, v3150);
        let hd = _mm256_fmadd_ps(t2, hd, v62370);
        let den = _mm256_fmadd_ps(t2, hd, v135135);
        let sc = _mm256_div_ps(num, den);
        let sh = _mm256_add_ps(
            _mm256_fmadd_ps(vs2, v2,
                _mm256_fmadd_ps(vs1, v1, _mm256_mul_ps(vs0, v0))),
            vbs,
        );
        let cur = _mm256_loadu_ps(rp.add(i));
        let out = _mm256_fmadd_ps(
            _mm256_fmadd_ps(cur, _mm256_add_ps(vone, sc), sh), vpg, vpb);
        _mm256_storeu_ps(rp.add(i), out);
        i += 8;
    }
    while i < n {
        let v0 = *p0p.add(i);
        let v1 = *p1p.add(i);
        let v2 = *p2p.add(i);
        let sc = tanh_pade_scalar(w0 * v0 + w1 * v1 + w2 * v2 + b0);
        let sh = s0 * v0 + s1 * v1 + s2 * v2 + bs;
        *rp.add(i) = (*rp.add(i) * (1.0 + sc) + sh) * post_g + post_b;
        i += 1;
    }
}

#[inline]
fn film_row(
    row: &mut [f32], p0: &[f32], p1: &[f32], p2: &[f32],
    w0: f32, w1: f32, w2: f32, b0: f32,
    s0: f32, s1: f32, s2: f32, bs: f32,
    post_g: f32, post_b: f32,
) {
    #[cfg(target_arch = "aarch64")]
    if simd_enabled() {
        unsafe { film_row_neon(row, p0, p1, p2, w0, w1, w2, b0, s0, s1, s2, bs,
                               post_g, post_b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_enabled()
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        unsafe { film_row_avx2(row, p0, p1, p2, w0, w1, w2, b0, s0, s1, s2, bs,
                               post_g, post_b) };
        return;
    }
    for i in 0..row.len() {
        let v0 = p0[i];
        let v1 = p1[i];
        let v2 = p2[i];
        let sc = tanh_pade_scalar(w0 * v0 + w1 * v1 + w2 * v2 + b0);
        let sh = s0 * v0 + s1 * v1 + s2 * v2 + bs;
        row[i] = (row[i] * (1.0 + sc) + sh) * post_g + post_b;
    }
}

/// 常数 speaker FiLM: row[c,T] = row[c,T]*(1+tanh(g_c)) + b_c（无额外 pass）。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn film_const_rows_neon(x: &mut [f32], t: usize, w: &[f32], base: usize) {
    use std::arch::aarch64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    for c in 0..256 {
        let g = 1.0 + tanh_pade_scalar(w[base + c]);
        let b = w[base + 256 + c];
        let vg = vdupq_n_f32(g);
        let vb = vdupq_n_f32(b);
        let rp = xp.add(c * t);
        let mut i = 0usize;
        while i + 4 <= t && c * t + i + 4 <= n {
            let vv = vld1q_f32(rp.add(i));
            vst1q_f32(rp.add(i), vfmaq_f32(vb, vv, vg));
            i += 4;
        }
        while i < t && c * t + i < n {
            *rp.add(i) = *rp.add(i) * g + b;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn film_const_rows_avx2(x: &mut [f32], t: usize, w: &[f32], base: usize) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_mut_ptr();
    for c in 0..256 {
        let g = 1.0 + tanh_pade_scalar(w[base + c]);
        let b = w[base + 256 + c];
        let vg = _mm256_set1_ps(g);
        let vb = _mm256_set1_ps(b);
        let rp = xp.add(c * t);
        let mut i = 0usize;
        while i + 8 <= t && c * t + i + 8 <= n {
            let vv = _mm256_loadu_ps(rp.add(i));
            _mm256_storeu_ps(rp.add(i), _mm256_fmadd_ps(vv, vg, vb));
            i += 8;
        }
        while i < t && c * t + i < n {
            *rp.add(i) = *rp.add(i) * g + b;
            i += 1;
        }
    }
}

fn film_const_rows(x: &mut [f32], t: usize, w: &[f32], nspk: usize, sid: usize) {
    if t == 0 || nspk == 0 || w.len() < nspk * 512 || x.len() < 256 * t {
        return;
    }
    let sid = sid.min(nspk - 1);
    let base = sid * 512;
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { film_const_rows_neon(x, t, w, base) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { film_const_rows_avx2(x, t, w, base) };
            return;
        }
    }
    for c in 0..256 {
        let g = 1.0 + tanh_pade_scalar(w[base + c]);
        let b = w[base + 256 + c];
        let row = &mut x[c * t..(c + 1) * t];
        for v in row.iter_mut() {
            *v = *v * g + b;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_slice_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_mut_ptr();
    let vc = _mm256_set1_ps(0.7978845608028654);
    let vk = _mm256_set1_ps(0.044715);
    let vone = _mm256_set1_ps(1.0);
    let vhalf = _mm256_set1_ps(0.5);
    let vlo = _mm256_set1_ps(-4.9);
    let vhi = _mm256_set1_ps(4.9);
    let v378 = _mm256_set1_ps(378.0);
    let v17325 = _mm256_set1_ps(17325.0);
    let v135135 = _mm256_set1_ps(135135.0);
    let v28 = _mm256_set1_ps(28.0);
    let v3150 = _mm256_set1_ps(3150.0);
    let v62370 = _mm256_set1_ps(62370.0);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(p.add(i));
            let x2 = _mm256_mul_ps(xv, xv);
            let x3 = _mm256_mul_ps(x2, xv);
            let inner = _mm256_mul_ps(vc, _mm256_fmadd_ps(vk, x3, xv));
            let t = _mm256_min_ps(_mm256_max_ps(inner, vlo), vhi);
            let t2 = _mm256_mul_ps(t, t);
            let hn = _mm256_add_ps(v378, t2);
            let hn = _mm256_fmadd_ps(t2, hn, v17325);
            let num = _mm256_mul_ps(t, _mm256_fmadd_ps(t2, hn, v135135));
            let hd = _mm256_fmadd_ps(t2, v28, v3150);
            let hd = _mm256_fmadd_ps(t2, hd, v62370);
            let den = _mm256_fmadd_ps(t2, hd, v135135);
            let th = _mm256_div_ps(num, den);
            let out = _mm256_mul_ps(_mm256_mul_ps(vhalf, xv), _mm256_add_ps(vone, th));
            _mm256_storeu_ps(p.add(i), out);
            i += 8;
        }
    }
    while i < n {
        *p.add(i) = gelu_fast_scalar(*p.add(i));
        i += 1;
    }
}

pub(crate) fn gelu_slice(x: &mut [f32]) {
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { gelu_slice_neon(x) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe { gelu_slice_avx2(x) };
                return;
            }
        }
    }
    for v in x.iter_mut() {
        *v = gelu_fast_scalar(*v);
    }
}

pub struct ErbTables {
    bins: Vec<Vec<(usize, f32)>>,
    interp: Vec<Vec<(usize, f32)>>,
}

/// Precomputed Glasberg-Moore ERB (48 bands) sparse analysis/interpolation
/// tables for the V6 NFFT1024/513-bin grid (SoundSpace VoiceLineSpace).
fn erb_tables_v6() -> &'static ErbTables {
    static TABLES: OnceLock<ErbTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let n_bins = 513usize;
        let n_fft = 1024usize;
        let nb = 48usize;
        let df = SR as f32 / n_fft as f32;
        let erb_num = |f: f32| 21.4f32 * (1.0 + 0.00437 * f).log10();
        let erb_from = |e: f32| (10f32.powf(e / 21.4) - 1.0) / 0.00437;
        let lo = erb_num(50.0);
        let hi = erb_num(12000.0);
        let mut edges = vec![0.0f32; nb + 2];
        for (i, v) in edges.iter_mut().enumerate() {
            *v = erb_from(lo + (hi - lo) * i as f32 / (nb + 1) as f32);
        }
        let mut dense = vec![0.0f32; nb * n_bins];
        for b in 0..nb {
            let (left, center, right) = (edges[b], edges[b + 1], edges[b + 2]);
            let mut sum = 0.0f32;
            for fi in 0..n_bins {
                let freq = fi as f32 * df;
                let up = (freq - left) / (center - left).max(1e-6);
                let dn = (right - freq) / (right - center).max(1e-6);
                let w = up.min(dn).max(0.0);
                dense[b * n_bins + fi] = w;
                sum += w;
            }
            if sum > 0.0 {
                for fi in 0..n_bins {
                    dense[b * n_bins + fi] /= sum;
                }
            }
        }
        let mut bins = vec![Vec::new(); n_bins];
        for b in 0..nb {
            for fi in 0..n_bins {
                let w = dense[b * n_bins + fi];
                if w > 1e-8 {
                    bins[fi].push((b, w));
                }
            }
        }
        // linear interpolation matrix in ERB-rate between interior band centers
        let mut centers = vec![0.0f32; nb];
        for (i, c) in centers.iter_mut().enumerate() {
            *c = erb_from(lo + (hi - lo) * (i as f32 + 1.0) / (nb + 1) as f32);
        }
        let mut interp = vec![Vec::new(); n_bins];
        for fi in 0..n_bins {
            let fr = erb_num(fi as f32 * df);
            let mut idx = nb - 1;
            for j in 1..nb {
                if centers[j] >= fr {
                    idx = j;
                    break;
                }
            }
            let idx = idx.clamp(1, nb - 1);
            let c_lo = centers[idx - 1];
            let c_hi = centers[idx];
            let t = ((fr - c_lo) / (c_hi - c_lo).max(1e-6)).clamp(0.0, 1.0);
            interp[fi].push((idx - 1, 1.0 - t));
            interp[fi].push((idx, t));
        }
        ErbTables { bins, interp }
    })
}

pub struct QWeight {
    pub shape: Vec<usize>,
    pub qm: crate::model::QMat,
}

/// 命名张量表解析：
/// - V6W3/V6Q9（aligned=true）：数值区 4-byte 对齐，Tensor/QMat 直接借用 b 的映射内存（零拷贝；
///   调用方 V6Model 持有 MappedBytes 保证生命周期，导出器保证 4-byte 对齐与 little-endian）；
/// - 旧 V6W2/V6Q8：回退逐 tensor 复制为 Owned。
pub(crate) fn parse_tensor_map(
    b: &[u8], o: &mut usize, is_q8: bool, aligned: bool,
) -> (HashMap<String, Tensor>, HashMap<String, QWeight>) {
    let rd_u32_at = |o: &mut usize| -> u32 {
        let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    let n = rd_u32_at(o) as usize;
    let mut fp = HashMap::with_capacity(n);
    let mut q8 = HashMap::new();
    for _ in 0..n {
        let nl = rd_u32_at(o) as usize;
        let name = String::from_utf8(b[*o..*o + nl].to_vec()).unwrap();
        *o += nl;
        let nd = rd_u32_at(o) as usize;
        let mut shape = Vec::with_capacity(nd);
        for _ in 0..nd {
            shape.push(rd_u32_at(o) as usize);
        }
        let kind = if is_q8 {
            let k = b[*o];
            *o += 1;
            k
        } else {
            0u8
        };
        let numel: usize = shape.iter().product();
        if aligned {
            *o = (*o + 3) & !3;
        }
        if kind == 0 {
            if aligned {
                let ptr = unsafe { b.as_ptr().add(*o) };
                assert_eq!(ptr as usize % 4, 0, "unaligned f32 payload {name}");
                let data: &'static [f32] = unsafe {
                    std::slice::from_raw_parts(ptr as *const f32, numel)
                };
                fp.insert(name, Tensor { shape, data: Cow::Borrowed(data) });
                *o += numel * 4;
            } else {
                let mut data = Vec::with_capacity(numel);
                for i in 0..numel {
                    let p = *o + i * 4;
                    data.push(f32::from_le_bytes(b[p..p + 4].try_into().unwrap()));
                }
                *o += numel * 4;
                fp.insert(name, Tensor { shape, data: Cow::Owned(data) });
            }
        } else if kind == 1 {
            let rows = *shape.first().expect("q8 shape");
            if aligned {
                let sp = unsafe { b.as_ptr().add(*o) };
                assert_eq!(sp as usize % 4, 0, "unaligned q8 scales {name}");
                let s: &'static [f32] = unsafe {
                    std::slice::from_raw_parts(sp as *const f32, rows)
                };
                *o += rows * 4;
                let qp = unsafe { b.as_ptr().add(*o) };
                let q: &'static [i8] = unsafe {
                    std::slice::from_raw_parts(qp as *const i8, numel)
                };
                *o += numel;
                q8.insert(name, QWeight {
                    shape,
                    qm: crate::model::QMat { q: Cow::Borrowed(q), s: Cow::Borrowed(s) },
                });
            } else {
                let mut s = Vec::with_capacity(rows);
                for i in 0..rows {
                    let p = *o + i * 4;
                    s.push(f32::from_le_bytes(b[p..p + 4].try_into().unwrap()));
                }
                *o += rows * 4;
                let mut q = Vec::with_capacity(numel);
                for i in 0..numel {
                    q.push(b[*o + i] as i8);
                }
                *o += numel;
                q8.insert(name, QWeight {
                    shape,
                    qm: crate::model::QMat { q: Cow::Owned(q), s: Cow::Owned(s) },
                });
            }
        } else {
            panic!("unknown tensor kind {kind} for {name}");
        }
    }
    (fp, q8)
}

fn read_weights_bytes(b: &[u8], label: &str)
    -> (HashMap<String, Tensor>, HashMap<String, QWeight>, usize, usize, usize) {
    let magic = &b[..4];
    let rd_u32_at = |o: &mut usize| -> u32 {
        let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
        *o += 4;
        v
    };
    let (is_q8, aligned) = match magic {
        b"V6Q9" => (true, true),
        b"V6W3" => (false, true),
        b"V6Q8" => (true, false),
        b"V6W2" => (false, false),
        _ => panic!("bad V6 weights magic: {label}"),
    };
    let (n_fft, hop, mut o, q8_group) = if is_q8 {
        let mut p = 4usize;
        let nf = rd_u32_at(&mut p) as usize;
        let hp = rd_u32_at(&mut p) as usize;
        let grp = rd_u32_at(&mut p) as usize;
        (nf, hp, p, grp)
    } else {
        let mut p = 4usize;
        let nf = rd_u32_at(&mut p) as usize;
        let hp = rd_u32_at(&mut p) as usize;
        (nf, hp, p, 0usize)
    };
    let (fp, q8) = parse_tensor_map(b, &mut o, is_q8, aligned);
    assert_eq!(o, b.len(), "V6 weights trailing bytes: {label}");
    (fp, q8, n_fft, hop, q8_group)
}

// ───────────────────────────── SIMD helpers ─────────────────────────────
// y += a*x 与点积。ARM64 NEON / x86_64 AVX2+FMA 运行时选择；TTS_SCALAR=1 可回退标量对比。

fn simd_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("TTS_SCALAR")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false))
}

#[inline]
pub(crate) fn axpy(dst: &mut [f32], src: &[f32], a: f32) {
    let n = dst.len().min(src.len());
    if n == 0 || a == 0.0 {
        return;
    }
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { simd_arm::axpy_neon(dst, src, a, n) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe { simd_x86::axpy_avx2(dst, src, a, n) };
                return;
            }
        }
    }
    for i in 0..n {
        dst[i] += a * src[i];
    }
}

/// 融合三抽头时间卷积行更新：
/// dst[i] += w0*src[i-1] + w1*src[i] + w2*src[i+1]（边界 0 / n-1 单侧处理）。
#[inline]
pub(crate) fn axpy3(dst: &mut [f32], src: &[f32], w0: f32, w1: f32, w2: f32) {
    let n = dst.len().min(src.len());
    if n == 0 { return; }
    if n == 1 {
        dst[0] += w1 * src[0];
        return;
    }
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { simd_arm::axpy3_neon(dst, src, w0, w1, w2, n) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe { simd_x86::axpy3_avx2(dst, src, w0, w1, w2, n) };
                return;
            }
        }
    }
    dst[0] += w1 * src[0] + w2 * src[1];
    for i in 1..n - 1 {
        dst[i] += w0 * src[i - 1] + w1 * src[i] + w2 * src[i + 1];
    }
    dst[n - 1] += w0 * src[n - 2] + w1 * src[n - 1];
}

/// 融合多个 3-tap 源行的深度卷积累加（FreqContextNet depthwise kt=3）：
/// dst[i] += Σ_t w[t][0]*src_t[i-1] + w[t][1]*src_t[i] + w[t][2]*src_t[i+1]。
/// 一次向量块内保留 dst 累加器，9 个频率抽头只做一次读改写（替代 9 次 axpy3）。
pub(crate) fn dw3_multi(
    dst: &mut [f32], srcs: &[*const f32], ws: &[[f32; 3]], ntaps: usize,
) {
    let n = dst.len();
    if n == 0 || ntaps == 0 { return; }
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { simd_arm::dw3_multi_neon(dst, srcs, ws, ntaps) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe { simd_x86::dw3_multi_avx2(dst, srcs, ws, ntaps) };
                return;
            }
        }
    }
    unsafe {
        let dp = dst.as_mut_ptr();
        if n == 1 {
            let mut s = *dp;
            for t in 0..ntaps {
                s += ws[t][1] * *srcs[t];
            }
            *dp = s;
            return;
        }
        let mut s0 = *dp;
        let mut s1 = *dp.add(n - 1);
        for t in 0..ntaps {
            let sp = srcs[t];
            let w = ws[t];
            s0 += w[1] * *sp + w[2] * *sp.add(1);
            s1 += w[0] * *sp.add(n - 2) + w[1] * *sp.add(n - 1);
        }
        *dp = s0;
        *dp.add(n - 1) = s1;
        for i in 1..n - 1 {
            let mut s = *dp.add(i);
            for t in 0..ntaps {
                let sp = srcs[t];
                let w = ws[t];
                s += w[0] * *sp.add(i - 1) + w[1] * *sp.add(i) + w[2] * *sp.add(i + 1);
            }
            *dp.add(i) = s;
        }
    }
}

/// 2D 卷积头 4 个 hidden 行共享输入源的向量化累加：
/// raw[r*stride + j] 已填 bias[r]，对 j∈[jlo,jhi) 加上 Σ_t ws[t][r]*srcs[t][j-base]。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv4_accum(
    raw: &mut [f32], stride: usize, bias: [f32; 4],
    srcs: &[*const f32], ws: &[[f32; 4]], ntaps: usize,
    jlo: usize, jhi: usize, base: usize,
) {
    if jlo >= jhi || ntaps == 0 { return; }
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                simd_arm::conv4_accum_neon(
                    raw.as_mut_ptr(), stride, bias, srcs.as_ptr(), ws.as_ptr(),
                    ntaps, jlo, jhi, base,
                )
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe {
                    simd_x86::conv4_accum_avx2(
                        raw.as_mut_ptr(), stride, bias, srcs.as_ptr(), ws.as_ptr(),
                        ntaps, jlo, jhi, base,
                    )
                };
                return;
            }
        }
    }
    unsafe {
        for j in jlo..jhi {
            let off = j - base;
            for t in 0..ntaps {
                let x = *srcs[t].add(off);
                let w = ws[t];
                *raw.get_unchecked_mut(j) += w[0] * x;
                *raw.get_unchecked_mut(stride + j) += w[1] * x;
                *raw.get_unchecked_mut(2 * stride + j) += w[2] * x;
                *raw.get_unchecked_mut(3 * stride + j) += w[3] * x;
            }
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if simd_enabled() {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { simd_arm::dot_neon(a, b, n) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return unsafe { simd_x86::dot_avx2(a, b, n) };
            }
        }
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod simd_arm {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy_neon(dst: &mut [f32], src: &[f32], a: f32, n: usize) {
        let av = vdupq_n_f32(a);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            unsafe {
                vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), av, vld1q_f32(sp.add(i))));
                vst1q_f32(dp.add(i + 4), vfmaq_f32(vld1q_f32(dp.add(i + 4)), av, vld1q_f32(sp.add(i + 4))));
                vst1q_f32(dp.add(i + 8), vfmaq_f32(vld1q_f32(dp.add(i + 8)), av, vld1q_f32(sp.add(i + 8))));
                vst1q_f32(dp.add(i + 12), vfmaq_f32(vld1q_f32(dp.add(i + 12)), av, vld1q_f32(sp.add(i + 12))));
            }
            i += 16;
        }
        while i + 4 <= n {
            unsafe {
                vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), av, vld1q_f32(sp.add(i))));
            }
            i += 4;
        }
        while i < n {
            unsafe { *dp.add(i) += a * *sp.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn axpy3_neon(
        dst: &mut [f32], src: &[f32], w0: f32, w1: f32, w2: f32, n: usize,
    ) {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let v0 = vdupq_n_f32(w0);
        let v1 = vdupq_n_f32(w1);
        let v2 = vdupq_n_f32(w2);
        unsafe {
            *dp += w1 * *sp + w2 * *sp.add(1);
            let mut i = 1usize;
            while i + 8 <= n - 1 {
                for off in [0usize, 4] {
                    let j = i + off;
                    let a = vld1q_f32(dp.add(j));
                    let a = vfmaq_f32(a, v0, vld1q_f32(sp.add(j - 1)));
                    let a = vfmaq_f32(a, v1, vld1q_f32(sp.add(j)));
                    let a = vfmaq_f32(a, v2, vld1q_f32(sp.add(j + 1)));
                    vst1q_f32(dp.add(j), a);
                }
                i += 8;
            }
            while i + 4 <= n - 1 {
                let a = vld1q_f32(dp.add(i));
                let a = vfmaq_f32(a, v0, vld1q_f32(sp.add(i - 1)));
                let a = vfmaq_f32(a, v1, vld1q_f32(sp.add(i)));
                let a = vfmaq_f32(a, v2, vld1q_f32(sp.add(i + 1)));
                vst1q_f32(dp.add(i), a);
                i += 4;
            }
            while i < n - 1 {
                *dp.add(i) += w0 * *sp.add(i - 1) + w1 * *sp.add(i) + w2 * *sp.add(i + 1);
                i += 1;
            }
            *dp.add(n - 1) += w0 * *sp.add(n - 2) + w1 * *sp.add(n - 1);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dw3_multi_neon(
        dst: &mut [f32], srcs: &[*const f32], ws: &[[f32; 3]], ntaps: usize,
    ) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        if n == 0 || ntaps == 0 { return; }
        if n == 1 {
            unsafe {
                let mut s = *dp;
                for t in 0..ntaps { s += ws[t][1] * *srcs[t]; }
                *dp = s;
            }
            return;
        }
        unsafe {
            let mut s0 = *dp;
            let mut s1 = *dp.add(n - 1);
            for t in 0..ntaps {
                let sp = srcs[t];
                let w = ws[t];
                s0 += w[1] * *sp + w[2] * *sp.add(1);
                s1 += w[0] * *sp.add(n - 2) + w[1] * *sp.add(n - 1);
            }
            *dp = s0;
            *dp.add(n - 1) = s1;
            let mut i = 1usize;
            while i + 16 <= n - 1 {
                let mut a0 = vld1q_f32(dp.add(i));
                let mut a1 = vld1q_f32(dp.add(i + 4));
                let mut a2 = vld1q_f32(dp.add(i + 8));
                let mut a3 = vld1q_f32(dp.add(i + 12));
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    let w0 = vdupq_n_f32(w[0]);
                    let w1 = vdupq_n_f32(w[1]);
                    let w2 = vdupq_n_f32(w[2]);
                    a0 = vfmaq_f32(a0, w0, vld1q_f32(sp.add(i - 1)));
                    a0 = vfmaq_f32(a0, w1, vld1q_f32(sp.add(i)));
                    a0 = vfmaq_f32(a0, w2, vld1q_f32(sp.add(i + 1)));
                    a1 = vfmaq_f32(a1, w0, vld1q_f32(sp.add(i + 3)));
                    a1 = vfmaq_f32(a1, w1, vld1q_f32(sp.add(i + 4)));
                    a1 = vfmaq_f32(a1, w2, vld1q_f32(sp.add(i + 5)));
                    a2 = vfmaq_f32(a2, w0, vld1q_f32(sp.add(i + 7)));
                    a2 = vfmaq_f32(a2, w1, vld1q_f32(sp.add(i + 8)));
                    a2 = vfmaq_f32(a2, w2, vld1q_f32(sp.add(i + 9)));
                    a3 = vfmaq_f32(a3, w0, vld1q_f32(sp.add(i + 11)));
                    a3 = vfmaq_f32(a3, w1, vld1q_f32(sp.add(i + 12)));
                    a3 = vfmaq_f32(a3, w2, vld1q_f32(sp.add(i + 13)));
                }
                vst1q_f32(dp.add(i), a0);
                vst1q_f32(dp.add(i + 4), a1);
                vst1q_f32(dp.add(i + 8), a2);
                vst1q_f32(dp.add(i + 12), a3);
                i += 16;
            }
            while i + 4 <= n - 1 {
                let mut a = vld1q_f32(dp.add(i));
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    a = vfmaq_f32(a, vdupq_n_f32(w[0]), vld1q_f32(sp.add(i - 1)));
                    a = vfmaq_f32(a, vdupq_n_f32(w[1]), vld1q_f32(sp.add(i)));
                    a = vfmaq_f32(a, vdupq_n_f32(w[2]), vld1q_f32(sp.add(i + 1)));
                }
                vst1q_f32(dp.add(i), a);
                i += 4;
            }
            while i < n - 1 {
                let mut s = *dp.add(i);
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    s += w[0] * *sp.add(i - 1) + w[1] * *sp.add(i) + w[2] * *sp.add(i + 1);
                }
                *dp.add(i) = s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv4_accum_neon(
        raw: *mut f32, stride: usize, bias: [f32; 4],
        srcs: *const *const f32, ws: *const [f32; 4], ntaps: usize,
        jlo: usize, jhi: usize, base: usize,
    ) {
        let mut j = jlo;
        unsafe {
            while j + 8 <= jhi {
                let mut a00 = vdupq_n_f32(bias[0]);
                let mut a01 = vdupq_n_f32(bias[0]);
                let mut a10 = vdupq_n_f32(bias[1]);
                let mut a11 = vdupq_n_f32(bias[1]);
                let mut a20 = vdupq_n_f32(bias[2]);
                let mut a21 = vdupq_n_f32(bias[2]);
                let mut a30 = vdupq_n_f32(bias[3]);
                let mut a31 = vdupq_n_f32(bias[3]);
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let v0 = vld1q_f32(sp.add(off));
                    let v1 = vld1q_f32(sp.add(off + 4));
                    let w = *ws.add(t);
                    let w0 = vdupq_n_f32(w[0]);
                    let w1 = vdupq_n_f32(w[1]);
                    let w2 = vdupq_n_f32(w[2]);
                    let w3 = vdupq_n_f32(w[3]);
                    a00 = vfmaq_f32(a00, v0, w0);
                    a01 = vfmaq_f32(a01, v1, w0);
                    a10 = vfmaq_f32(a10, v0, w1);
                    a11 = vfmaq_f32(a11, v1, w1);
                    a20 = vfmaq_f32(a20, v0, w2);
                    a21 = vfmaq_f32(a21, v1, w2);
                    a30 = vfmaq_f32(a30, v0, w3);
                    a31 = vfmaq_f32(a31, v1, w3);
                }
                vst1q_f32(raw.add(j), a00);
                vst1q_f32(raw.add(j + 4), a01);
                vst1q_f32(raw.add(stride + j), a10);
                vst1q_f32(raw.add(stride + j + 4), a11);
                vst1q_f32(raw.add(2 * stride + j), a20);
                vst1q_f32(raw.add(2 * stride + j + 4), a21);
                vst1q_f32(raw.add(3 * stride + j), a30);
                vst1q_f32(raw.add(3 * stride + j + 4), a31);
                j += 8;
            }
            while j + 4 <= jhi {
                let mut a0 = vdupq_n_f32(bias[0]);
                let mut a1 = vdupq_n_f32(bias[1]);
                let mut a2 = vdupq_n_f32(bias[2]);
                let mut a3 = vdupq_n_f32(bias[3]);
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let v = vld1q_f32(sp.add(off));
                    let w = *ws.add(t);
                    a0 = vfmaq_f32(a0, v, vdupq_n_f32(w[0]));
                    a1 = vfmaq_f32(a1, v, vdupq_n_f32(w[1]));
                    a2 = vfmaq_f32(a2, v, vdupq_n_f32(w[2]));
                    a3 = vfmaq_f32(a3, v, vdupq_n_f32(w[3]));
                }
                vst1q_f32(raw.add(j), a0);
                vst1q_f32(raw.add(stride + j), a1);
                vst1q_f32(raw.add(2 * stride + j), a2);
                vst1q_f32(raw.add(3 * stride + j), a3);
                j += 4;
            }
            while j < jhi {
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let x = *sp.add(off);
                    let w = *ws.add(t);
                    *raw.add(j) += w[0] * x;
                    *raw.add(stride + j) += w[1] * x;
                    *raw.add(2 * stride + j) += w[2] * x;
                    *raw.add(3 * stride + j) += w[3] * x;
                }
                j += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_neon(a: &[f32], b: &[f32], n: usize) -> f32 {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            unsafe {
                s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            }
            i += 16;
        }
        while i + 4 <= n {
            unsafe {
                s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            }
            i += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            unsafe { s += *ap.add(i) * *bp.add(i) };
            i += 1;
        }
        s
    }

    /// Tiled 1×1 conv / GEMM micro-kernel: up to 4 outputs × 16 time samples.
    /// x: [cin, T], w: [cout, cin], y[cache]: [rows, T] (channel-major).
    #[target_feature(enable = "neon")]
    pub unsafe fn gemm1x1_block(
        x: &[f32], cin: usize, t: usize,
        w: &[f32], b: &[f32], co0: usize, rows: usize, y: &mut [f32],
    ) {
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let yp = y.as_mut_ptr();
        let mut ti = 0usize;
        // 8 outputs × 8 time: 16 accumulators + 2 x vectors + 8 w scalars (fits 32 q regs);
        // halves x traffic per FMA vs 4×16 (important for pointwise-heavy vocoder).
        if rows == 8 {
            while ti + 8 <= t {
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                let mut a40 = vdupq_n_f32(0.0);
                let mut a41 = vdupq_n_f32(0.0);
                let mut a50 = vdupq_n_f32(0.0);
                let mut a51 = vdupq_n_f32(0.0);
                let mut a60 = vdupq_n_f32(0.0);
                let mut a61 = vdupq_n_f32(0.0);
                let mut a70 = vdupq_n_f32(0.0);
                let mut a71 = vdupq_n_f32(0.0);
                for ci in 0..cin {
                    let xr = xp.add(ci * t + ti);
                    let x0 = vld1q_f32(xr);
                    let x1 = vld1q_f32(xr.add(4));
                    let w0 = vdupq_n_f32(*wp.add(co0 * cin + ci));
                    let w1 = vdupq_n_f32(*wp.add((co0 + 1) * cin + ci));
                    let w2 = vdupq_n_f32(*wp.add((co0 + 2) * cin + ci));
                    let w3 = vdupq_n_f32(*wp.add((co0 + 3) * cin + ci));
                    let w4 = vdupq_n_f32(*wp.add((co0 + 4) * cin + ci));
                    let w5 = vdupq_n_f32(*wp.add((co0 + 5) * cin + ci));
                    let w6 = vdupq_n_f32(*wp.add((co0 + 6) * cin + ci));
                    let w7 = vdupq_n_f32(*wp.add((co0 + 7) * cin + ci));
                    a00 = vfmaq_f32(a00, x0, w0);
                    a01 = vfmaq_f32(a01, x1, w0);
                    a10 = vfmaq_f32(a10, x0, w1);
                    a11 = vfmaq_f32(a11, x1, w1);
                    a20 = vfmaq_f32(a20, x0, w2);
                    a21 = vfmaq_f32(a21, x1, w2);
                    a30 = vfmaq_f32(a30, x0, w3);
                    a31 = vfmaq_f32(a31, x1, w3);
                    a40 = vfmaq_f32(a40, x0, w4);
                    a41 = vfmaq_f32(a41, x1, w4);
                    a50 = vfmaq_f32(a50, x0, w5);
                    a51 = vfmaq_f32(a51, x1, w5);
                    a60 = vfmaq_f32(a60, x0, w6);
                    a61 = vfmaq_f32(a61, x1, w6);
                    a70 = vfmaq_f32(a70, x0, w7);
                    a71 = vfmaq_f32(a71, x1, w7);
                }
                let b0 = vdupq_n_f32(b[co0]);
                let b1 = vdupq_n_f32(b[co0 + 1]);
                let b2 = vdupq_n_f32(b[co0 + 2]);
                let b3 = vdupq_n_f32(b[co0 + 3]);
                let b4 = vdupq_n_f32(b[co0 + 4]);
                let b5 = vdupq_n_f32(b[co0 + 5]);
                let b6 = vdupq_n_f32(b[co0 + 6]);
                let b7 = vdupq_n_f32(b[co0 + 7]);
                let o0 = yp.add(ti);
                let o1 = yp.add(t + ti);
                let o2 = yp.add(2 * t + ti);
                let o3 = yp.add(3 * t + ti);
                let o4 = yp.add(4 * t + ti);
                let o5 = yp.add(5 * t + ti);
                let o6 = yp.add(6 * t + ti);
                let o7 = yp.add(7 * t + ti);
                vst1q_f32(o0, vaddq_f32(a00, b0));
                vst1q_f32(o0.add(4), vaddq_f32(a01, b0));
                vst1q_f32(o1, vaddq_f32(a10, b1));
                vst1q_f32(o1.add(4), vaddq_f32(a11, b1));
                vst1q_f32(o2, vaddq_f32(a20, b2));
                vst1q_f32(o2.add(4), vaddq_f32(a21, b2));
                vst1q_f32(o3, vaddq_f32(a30, b3));
                vst1q_f32(o3.add(4), vaddq_f32(a31, b3));
                vst1q_f32(o4, vaddq_f32(a40, b4));
                vst1q_f32(o4.add(4), vaddq_f32(a41, b4));
                vst1q_f32(o5, vaddq_f32(a50, b5));
                vst1q_f32(o5.add(4), vaddq_f32(a51, b5));
                vst1q_f32(o6, vaddq_f32(a60, b6));
                vst1q_f32(o6.add(4), vaddq_f32(a61, b6));
                vst1q_f32(o7, vaddq_f32(a70, b7));
                vst1q_f32(o7.add(4), vaddq_f32(a71, b7));
                ti += 8;
            }
        }
        if rows == 4 {
            while ti + 16 <= t {
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a02 = vdupq_n_f32(0.0);
                let mut a03 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a12 = vdupq_n_f32(0.0);
                let mut a13 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a22 = vdupq_n_f32(0.0);
                let mut a23 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                let mut a32 = vdupq_n_f32(0.0);
                let mut a33 = vdupq_n_f32(0.0);
                for ci in 0..cin {
                    let xr = xp.add(ci * t + ti);
                    let x0 = vld1q_f32(xr);
                    let x1 = vld1q_f32(xr.add(4));
                    let x2 = vld1q_f32(xr.add(8));
                    let x3 = vld1q_f32(xr.add(12));
                    let w0 = vdupq_n_f32(*wp.add(co0 * cin + ci));
                    let w1 = vdupq_n_f32(*wp.add((co0 + 1) * cin + ci));
                    let w2 = vdupq_n_f32(*wp.add((co0 + 2) * cin + ci));
                    let w3 = vdupq_n_f32(*wp.add((co0 + 3) * cin + ci));
                    a00 = vfmaq_f32(a00, x0, w0);
                    a01 = vfmaq_f32(a01, x1, w0);
                    a02 = vfmaq_f32(a02, x2, w0);
                    a03 = vfmaq_f32(a03, x3, w0);
                    a10 = vfmaq_f32(a10, x0, w1);
                    a11 = vfmaq_f32(a11, x1, w1);
                    a12 = vfmaq_f32(a12, x2, w1);
                    a13 = vfmaq_f32(a13, x3, w1);
                    a20 = vfmaq_f32(a20, x0, w2);
                    a21 = vfmaq_f32(a21, x1, w2);
                    a22 = vfmaq_f32(a22, x2, w2);
                    a23 = vfmaq_f32(a23, x3, w2);
                    a30 = vfmaq_f32(a30, x0, w3);
                    a31 = vfmaq_f32(a31, x1, w3);
                    a32 = vfmaq_f32(a32, x2, w3);
                    a33 = vfmaq_f32(a33, x3, w3);
                }
                let b0 = vdupq_n_f32(b[co0]);
                let b1 = vdupq_n_f32(b[co0 + 1]);
                let b2 = vdupq_n_f32(b[co0 + 2]);
                let b3 = vdupq_n_f32(b[co0 + 3]);
                let o0 = yp.add(ti);
                let o1 = yp.add(t + ti);
                let o2 = yp.add(2 * t + ti);
                let o3 = yp.add(3 * t + ti);
                vst1q_f32(o0, vaddq_f32(a00, b0));
                vst1q_f32(o0.add(4), vaddq_f32(a01, b0));
                vst1q_f32(o0.add(8), vaddq_f32(a02, b0));
                vst1q_f32(o0.add(12), vaddq_f32(a03, b0));
                vst1q_f32(o1, vaddq_f32(a10, b1));
                vst1q_f32(o1.add(4), vaddq_f32(a11, b1));
                vst1q_f32(o1.add(8), vaddq_f32(a12, b1));
                vst1q_f32(o1.add(12), vaddq_f32(a13, b1));
                vst1q_f32(o2, vaddq_f32(a20, b2));
                vst1q_f32(o2.add(4), vaddq_f32(a21, b2));
                vst1q_f32(o2.add(8), vaddq_f32(a22, b2));
                vst1q_f32(o2.add(12), vaddq_f32(a23, b2));
                vst1q_f32(o3, vaddq_f32(a30, b3));
                vst1q_f32(o3.add(4), vaddq_f32(a31, b3));
                vst1q_f32(o3.add(8), vaddq_f32(a32, b3));
                vst1q_f32(o3.add(12), vaddq_f32(a33, b3));
                ti += 16;
            }
        }
        // 4-time vector tail (also handles rows<4 and T tails); scalar tail below.
        while ti + 4 <= t {
            for j in 0..rows {
                let mut a0 = vdupq_n_f32(0.0);
                let wr = wp.add((co0 + j) * cin);
                for ci in 0..cin {
                    let xr = xp.add(ci * t + ti);
                    let wv = vdupq_n_f32(*wr.add(ci));
                    a0 = vfmaq_f32(a0, vld1q_f32(xr), wv);
                }
                let bv = vdupq_n_f32(b[co0 + j]);
                vst1q_f32(yp.add(j * t + ti), vaddq_f32(a0, bv));
            }
            ti += 4;
        }
        for tt in ti..t {
            for j in 0..rows {
                let mut s = b[co0 + j];
                let wr = wp.add((co0 + j) * cin);
                for ci in 0..cin {
                    s += *wr.add(ci) * *xp.add(ci * t + tt);
                }
                *yp.add(j * t + tt) = s;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], a: f32, n: usize) {
        let av = _mm256_set1_ps(a);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(av, _mm256_loadu_ps(sp.add(i + 8)), _mm256_loadu_ps(dp.add(i + 8))));
                i += 16;
            }
            while i + 8 <= n {
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i))));
                i += 8;
            }
            while i < n {
                *dp.add(i) += a * *sp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy3_avx2(
        dst: &mut [f32], src: &[f32], w0: f32, w1: f32, w2: f32, n: usize,
    ) {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let v0 = _mm256_set1_ps(w0);
        let v1 = _mm256_set1_ps(w1);
        let v2 = _mm256_set1_ps(w2);
        unsafe {
            *dp += w1 * *sp + w2 * *sp.add(1);
            let mut i = 1usize;
            while i + 16 <= n - 1 {
                for off in [0usize, 8] {
                    let j = i + off;
                    let mut a = _mm256_loadu_ps(dp.add(j));
                    a = _mm256_fmadd_ps(v0, _mm256_loadu_ps(sp.add(j - 1)), a);
                    a = _mm256_fmadd_ps(v1, _mm256_loadu_ps(sp.add(j)), a);
                    a = _mm256_fmadd_ps(v2, _mm256_loadu_ps(sp.add(j + 1)), a);
                    _mm256_storeu_ps(dp.add(j), a);
                }
                i += 16;
            }
            while i + 8 <= n - 1 {
                let mut a = _mm256_loadu_ps(dp.add(i));
                a = _mm256_fmadd_ps(v0, _mm256_loadu_ps(sp.add(i - 1)), a);
                a = _mm256_fmadd_ps(v1, _mm256_loadu_ps(sp.add(i)), a);
                a = _mm256_fmadd_ps(v2, _mm256_loadu_ps(sp.add(i + 1)), a);
                _mm256_storeu_ps(dp.add(i), a);
                i += 8;
            }
            while i < n - 1 {
                *dp.add(i) += w0 * *sp.add(i - 1) + w1 * *sp.add(i) + w2 * *sp.add(i + 1);
                i += 1;
            }
            *dp.add(n - 1) += w0 * *sp.add(n - 2) + w1 * *sp.add(n - 1);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dw3_multi_avx2(
        dst: &mut [f32], srcs: &[*const f32], ws: &[[f32; 3]], ntaps: usize,
    ) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        if n == 0 || ntaps == 0 { return; }
        if n == 1 {
            unsafe {
                let mut s = *dp;
                for t in 0..ntaps { s += ws[t][1] * *srcs[t]; }
                *dp = s;
            }
            return;
        }
        unsafe {
            let mut s0 = *dp;
            let mut s1 = *dp.add(n - 1);
            for t in 0..ntaps {
                let sp = srcs[t];
                let w = ws[t];
                s0 += w[1] * *sp + w[2] * *sp.add(1);
                s1 += w[0] * *sp.add(n - 2) + w[1] * *sp.add(n - 1);
            }
            *dp = s0;
            *dp.add(n - 1) = s1;
            let mut i = 1usize;
            while i + 16 <= n - 1 {
                let mut a0 = _mm256_loadu_ps(dp.add(i));
                let mut a1 = _mm256_loadu_ps(dp.add(i + 8));
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    let w0 = _mm256_set1_ps(w[0]);
                    let w1 = _mm256_set1_ps(w[1]);
                    let w2 = _mm256_set1_ps(w[2]);
                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(sp.add(i - 1)), a0);
                    a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(sp.add(i)), a0);
                    a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(sp.add(i + 1)), a0);
                    a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(sp.add(i + 7)), a1);
                    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(sp.add(i + 8)), a1);
                    a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(sp.add(i + 9)), a1);
                }
                _mm256_storeu_ps(dp.add(i), a0);
                _mm256_storeu_ps(dp.add(i + 8), a1);
                i += 16;
            }
            while i + 8 <= n - 1 {
                let mut a = _mm256_loadu_ps(dp.add(i));
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    a = _mm256_fmadd_ps(_mm256_set1_ps(w[0]), _mm256_loadu_ps(sp.add(i - 1)), a);
                    a = _mm256_fmadd_ps(_mm256_set1_ps(w[1]), _mm256_loadu_ps(sp.add(i)), a);
                    a = _mm256_fmadd_ps(_mm256_set1_ps(w[2]), _mm256_loadu_ps(sp.add(i + 1)), a);
                }
                _mm256_storeu_ps(dp.add(i), a);
                i += 8;
            }
            while i < n - 1 {
                let mut s = *dp.add(i);
                for t in 0..ntaps {
                    let sp = srcs[t];
                    let w = ws[t];
                    s += w[0] * *sp.add(i - 1) + w[1] * *sp.add(i) + w[2] * *sp.add(i + 1);
                }
                *dp.add(i) = s;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv4_accum_avx2(
        raw: *mut f32, stride: usize, bias: [f32; 4],
        srcs: *const *const f32, ws: *const [f32; 4], ntaps: usize,
        jlo: usize, jhi: usize, base: usize,
    ) {
        let mut j = jlo;
        unsafe {
            while j + 16 <= jhi {
                let mut a00 = _mm256_set1_ps(bias[0]);
                let mut a01 = _mm256_set1_ps(bias[0]);
                let mut a10 = _mm256_set1_ps(bias[1]);
                let mut a11 = _mm256_set1_ps(bias[1]);
                let mut a20 = _mm256_set1_ps(bias[2]);
                let mut a21 = _mm256_set1_ps(bias[2]);
                let mut a30 = _mm256_set1_ps(bias[3]);
                let mut a31 = _mm256_set1_ps(bias[3]);
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let v0 = _mm256_loadu_ps(sp.add(off));
                    let v1 = _mm256_loadu_ps(sp.add(off + 8));
                    let w = *ws.add(t);
                    let w0 = _mm256_set1_ps(w[0]);
                    let w1 = _mm256_set1_ps(w[1]);
                    let w2 = _mm256_set1_ps(w[2]);
                    let w3 = _mm256_set1_ps(w[3]);
                    a00 = _mm256_fmadd_ps(v0, w0, a00);
                    a01 = _mm256_fmadd_ps(v1, w0, a01);
                    a10 = _mm256_fmadd_ps(v0, w1, a10);
                    a11 = _mm256_fmadd_ps(v1, w1, a11);
                    a20 = _mm256_fmadd_ps(v0, w2, a20);
                    a21 = _mm256_fmadd_ps(v1, w2, a21);
                    a30 = _mm256_fmadd_ps(v0, w3, a30);
                    a31 = _mm256_fmadd_ps(v1, w3, a31);
                }
                _mm256_storeu_ps(raw.add(j), a00);
                _mm256_storeu_ps(raw.add(j + 8), a01);
                _mm256_storeu_ps(raw.add(stride + j), a10);
                _mm256_storeu_ps(raw.add(stride + j + 8), a11);
                _mm256_storeu_ps(raw.add(2 * stride + j), a20);
                _mm256_storeu_ps(raw.add(2 * stride + j + 8), a21);
                _mm256_storeu_ps(raw.add(3 * stride + j), a30);
                _mm256_storeu_ps(raw.add(3 * stride + j + 8), a31);
                j += 16;
            }
            while j + 8 <= jhi {
                let mut a0 = _mm256_set1_ps(bias[0]);
                let mut a1 = _mm256_set1_ps(bias[1]);
                let mut a2 = _mm256_set1_ps(bias[2]);
                let mut a3 = _mm256_set1_ps(bias[3]);
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let v = _mm256_loadu_ps(sp.add(off));
                    let w = *ws.add(t);
                    a0 = _mm256_fmadd_ps(v, _mm256_set1_ps(w[0]), a0);
                    a1 = _mm256_fmadd_ps(v, _mm256_set1_ps(w[1]), a1);
                    a2 = _mm256_fmadd_ps(v, _mm256_set1_ps(w[2]), a2);
                    a3 = _mm256_fmadd_ps(v, _mm256_set1_ps(w[3]), a3);
                }
                _mm256_storeu_ps(raw.add(j), a0);
                _mm256_storeu_ps(raw.add(stride + j), a1);
                _mm256_storeu_ps(raw.add(2 * stride + j), a2);
                _mm256_storeu_ps(raw.add(3 * stride + j), a3);
                j += 8;
            }
            while j < jhi {
                let off = j - base;
                for t in 0..ntaps {
                    let sp = *srcs.add(t);
                    let x = *sp.add(off);
                    let w = *ws.add(t);
                    *raw.add(j) += w[0] * x;
                    *raw.add(stride + j) += w[1] * x;
                    *raw.add(2 * stride + j) += w[2] * x;
                    *raw.add(3 * stride + j) += w[3] * x;
                }
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
                i += 16;
            }
            while i + 8 <= n {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
                i += 8;
            }
            let acc = _mm256_add_ps(acc0, acc1);
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            while i < n {
                s += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            s
        }
    }

    /// Tiled 1×1 conv / GEMM micro-kernel: up to 4 outputs × 16 time samples.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm1x1_block(
        x: &[f32], cin: usize, t: usize,
        w: &[f32], b: &[f32], co0: usize, rows: usize, y: &mut [f32],
    ) {
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let yp = y.as_mut_ptr();
        let mut ti = 0usize;
        if rows == 4 {
            while ti + 16 <= t {
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                for ci in 0..cin {
                    let xr = xp.add(ci * t + ti);
                    let x0 = _mm256_loadu_ps(xr);
                    let x1 = _mm256_loadu_ps(xr.add(8));
                    let w0 = _mm256_set1_ps(*wp.add(co0 * cin + ci));
                    let w1 = _mm256_set1_ps(*wp.add((co0 + 1) * cin + ci));
                    let w2 = _mm256_set1_ps(*wp.add((co0 + 2) * cin + ci));
                    let w3 = _mm256_set1_ps(*wp.add((co0 + 3) * cin + ci));
                    a00 = _mm256_fmadd_ps(x0, w0, a00);
                    a01 = _mm256_fmadd_ps(x1, w0, a01);
                    a10 = _mm256_fmadd_ps(x0, w1, a10);
                    a11 = _mm256_fmadd_ps(x1, w1, a11);
                    a20 = _mm256_fmadd_ps(x0, w2, a20);
                    a21 = _mm256_fmadd_ps(x1, w2, a21);
                    a30 = _mm256_fmadd_ps(x0, w3, a30);
                    a31 = _mm256_fmadd_ps(x1, w3, a31);
                }
                let b0 = _mm256_set1_ps(b[co0]);
                let b1 = _mm256_set1_ps(b[co0 + 1]);
                let b2 = _mm256_set1_ps(b[co0 + 2]);
                let b3 = _mm256_set1_ps(b[co0 + 3]);
                let o0 = yp.add(ti);
                let o1 = yp.add(t + ti);
                let o2 = yp.add(2 * t + ti);
                let o3 = yp.add(3 * t + ti);
                _mm256_storeu_ps(o0, _mm256_add_ps(a00, b0));
                _mm256_storeu_ps(o0.add(8), _mm256_add_ps(a01, b0));
                _mm256_storeu_ps(o1, _mm256_add_ps(a10, b1));
                _mm256_storeu_ps(o1.add(8), _mm256_add_ps(a11, b1));
                _mm256_storeu_ps(o2, _mm256_add_ps(a20, b2));
                _mm256_storeu_ps(o2.add(8), _mm256_add_ps(a21, b2));
                _mm256_storeu_ps(o3, _mm256_add_ps(a30, b3));
                _mm256_storeu_ps(o3.add(8), _mm256_add_ps(a31, b3));
                ti += 16;
            }
        }
        while ti + 8 <= t {
            for j in 0..rows {
                let mut a0 = _mm256_setzero_ps();
                let wr = wp.add((co0 + j) * cin);
                for ci in 0..cin {
                    let xv = _mm256_loadu_ps(xp.add(ci * t + ti));
                    let wv = _mm256_set1_ps(*wr.add(ci));
                    a0 = _mm256_fmadd_ps(xv, wv, a0);
                }
                let bv = _mm256_set1_ps(b[co0 + j]);
                _mm256_storeu_ps(yp.add(j * t + ti), _mm256_add_ps(a0, bv));
            }
            ti += 8;
        }
        for tt in ti..t {
            for j in 0..rows {
                let mut s = b[co0 + j];
                let wr = wp.add((co0 + j) * cin);
                for ci in 0..cin {
                    s += *wr.add(ci) * *xp.add(ci * t + tt);
                }
                *yp.add(j * t + tt) = s;
            }
        }
    }
}

/// FreqContextNet 残差块融合：h1[hid, T] -> pw1(GELU) -> pw2 -> 加到 x[hid, T]。
/// 按时间/频点块（CHUNK）分块并并行，中间 mid 缓冲留在 L2；避免 h2/h3 整张
/// [mid,T]/[hid,T] 分配与反复写回（T=F*T≈50万时原本每块多 72MB 内存流量）。
fn pw1_gelu_pw2_residual(
    h1: &[f32], x: &mut [f32], hid: usize, mid: usize, t: usize,
    w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32],
) {
    #[cfg(target_arch = "aarch64")]
    const CO_TILE: usize = 8;
    #[cfg(not(target_arch = "aarch64"))]
    const CO_TILE: usize = 4;
    const CHUNK: usize = 8192;
    let nch = t.div_ceil(CHUNK);
    let xp = x.as_mut_ptr();
    let addr = xp as usize;
    let do_chunk = |ci: usize, dst: *mut f32| {
        let t0 = ci * CHUNK;
        let len = (t - t0).min(CHUNK);
        let mut hb = vec![0.0f32; hid * len];
        for c in 0..hid {
            hb[c * len..(c + 1) * len]
                .copy_from_slice(&h1[c * t + t0..c * t + t0 + len]);
        }
        let mut mb = vec![0.0f32; mid * len];
        let mut co0 = 0usize;
        while co0 < mid {
            let rows = (mid - co0).min(CO_TILE);
            gemm1x1_rows(&hb, hid, len, w1, b1, co0, rows,
                         &mut mb[co0 * len..(co0 + rows) * len]);
            co0 += rows;
        }
        gelu_slice(&mut mb);
        let mut ob = vec![0.0f32; hid * len];
        let mut co2 = 0usize;
        while co2 < hid {
            let rows = (hid - co2).min(CO_TILE);
            gemm1x1_rows(&mb, mid, len, w2, b2, co2, rows,
                         &mut ob[co2 * len..(co2 + rows) * len]);
            co2 += rows;
        }
        for c in 0..hid {
            unsafe {
                let dp = dst.add(c * t + t0);
                for j in 0..len {
                    *dp.add(j) += ob[c * len + j];
                }
            }
        }
    };
    if crate::threads::threads() > 1 && nch > 1 {
        use rayon::prelude::*;
        (0..nch).into_par_iter().for_each(|ci| do_chunk(ci, addr as *mut f32));
    } else {
        for ci in 0..nch {
            do_chunk(ci, xp);
        }
    }
}

/// MelSpectralPostNet conv_in (1→hid 2D conv kf×kt, kt=3) + GELU + 1×1 out→1:
/// `out[fi,t] += bout[0] + Σ_h wout[h] * GELU(conv2d(inp)_h[fi,t])`。
/// 按频率并行、每个 hidden 行用 axpy3 做时间卷积。
fn conv2d_conv_add(
    inp: &[f32], f: usize, t: usize, cin: usize, hid: usize, kf: usize, kt: usize,
    win: &[f32], bin: &[f32], wout: &[f32], bout: &[f32], out: &mut [f32],
) {
    if f == 0 || t == 0 || hid == 0 || cin == 0 {
        return;
    }
    let pad_f = kf / 2;
    let pad_t = kt / 2;
    let ft = f * t;
    let ck = cin * kf * kt;
    let do_f = |fi: usize, orow: &mut [f32]| {
        for j in 0..t {
            orow[j] += bout[0];
        }
        let mut hidden = vec![0.0f32; hid * t];
        for h in 0..hid {
            let hrow = &mut hidden[h * t..(h + 1) * t];
            hrow.fill(bin[h]);
            for c in 0..cin {
                let inp_off = c * ft;
                let w_c = h * ck + c * kf * kt;
                for df in 0..kf {
                    let sf = fi as isize + df as isize - pad_f as isize;
                    if sf < 0 || sf >= f as isize {
                        continue;
                    }
                    let sf = sf as usize;
                    let xrow = &inp[inp_off + sf * t..inp_off + (sf + 1) * t];
                    let wbb = w_c + df * kt;
                    if kt == 3 {
                        axpy3(hrow, xrow, win[wbb], win[wbb + 1], win[wbb + 2]);
                    } else {
                        for dt in 0..kt {
                            let wv = win[wbb + dt];
                            if wv == 0.0 {
                                continue;
                            }
                            let off = dt as isize - pad_t as isize;
                            if off == 0 {
                                axpy(hrow, xrow, wv);
                            } else if off > 0 {
                                let o = off as usize;
                                if o < t {
                                    axpy(&mut hrow[..t - o], &xrow[o..], wv);
                                }
                            } else {
                                let o = (-off) as usize;
                                if o < t {
                                    axpy(&mut hrow[o..], &xrow[..t - o], wv);
                                }
                            }
                        }
                    }
                }
            }
        }
        gelu_slice(&mut hidden);
        for h in 0..hid {
            let wv = wout[h];
            if wv != 0.0 {
                axpy(orow, &hidden[h * t..(h + 1) * t], wv);
            }
        }
    };
    if crate::threads::threads() > 1 && f >= 2 {
        use rayon::prelude::*;
        out.par_chunks_mut(t).enumerate().for_each(|(fi, orow)| do_f(fi, orow));
    } else {
        for (fi, orow) in out.chunks_mut(t).enumerate() {
            do_f(fi, orow);
        }
    }
}

/// 2D 卷积头（SpectralPostNet / PhaseRefineNet 共用）融合输出：
/// inp[cin,F,T] → hidden=GELU(conv2d(kf×kt)+bias) → 1×1 out→(dlm,dph) 加到 lm/ph。
/// 旧实现先把 hidden [hid,F*T]（16–24MB）整张写内存，再按 h 维 axpy 累加，输入被
/// 重复读 hid 次、hidden 反复读/写；这里按频率并行、时间块 W=64 计算，输入每 4 个
/// hidden 共用一次，hidden 留在 L1 小缓冲，直接输出 dlm/dph，显著降低内存带宽压力。
fn conv2d_post_fused(
    inp: &[f32], f: usize, t: usize, cin: usize, hid: usize, kf: usize, kt: usize,
    win: &[f32], bin: &[f32], wout: &[f32], bout: &[f32],
    lm: &mut [f32], ph: &mut [f32],
) {
    if f == 0 || t == 0 || hid == 0 { return; }
    const W: usize = 256;
    const MAX_TAPS: usize = 192;
    let ft = f * t;
    let pad_f = kf / 2;
    let pad_t = kt / 2;
    let pad_after = kt.saturating_sub(1 + pad_t);
    let ck = cin * kf * kt;
    let do_f = |fi: usize, lmr: &mut [f32], phr: &mut [f32]| {
        let mut raw = vec![0.0f32; 4 * W];
        let mut t0 = 0usize;
        while t0 < t {
            let len = (t - t0).min(W);
            for j in 0..len {
                lmr[t0 + j] += bout[0];
                phr[t0 + j] += bout[1];
            }
            // 所有 kt 抽头都在 [0,t) 内的连续时间区间（只有整句首尾 pad_t 帧例外）。
            let lo = (pad_t as isize - t0 as isize).max(0).min(len as isize) as usize;
            let hi_end = (t as isize - pad_after as isize - t0 as isize).max(0) as usize;
            let hi = hi_end.min(len);
            let (ilo, ihi) = if lo < hi { (lo, hi) } else { (0, 0) };
            let mut srcs = [std::ptr::null::<f32>(); MAX_TAPS];
            let mut widx = [0usize; MAX_TAPS];
            let mut ntaps = 0usize;
            let mut tap_overflow = false;
            if ilo < ihi {
                let base_t = t0 + ilo;
                'build: for c in 0..cin {
                    let cb = c * ft;
                    for df in 0..kf {
                        let sf = fi as isize + df as isize - pad_f as isize;
                        if sf < 0 || sf >= f as isize { continue; }
                        let sbase = cb + sf as usize * t;
                        for dt in 0..kt {
                            if ntaps >= MAX_TAPS {
                                tap_overflow = true;
                                break 'build;
                            }
                            let ts = (base_t as isize + dt as isize - pad_t as isize) as usize;
                            srcs[ntaps] = unsafe { inp.as_ptr().add(sbase + ts) };
                            widx[ntaps] = (c * kf + df) * kt + dt;
                            ntaps += 1;
                        }
                    }
                }
            }
            let mut hg = 0usize;
            while hg < hid {
                let rows = (hid - hg).min(4);
                for r in 0..rows {
                    raw[r * len..(r + 1) * len].fill(bin[hg + r]);
                }
                if rows == 4 && !tap_overflow && ilo < ihi {
                    let mut ws = [[0.0f32; 4]; MAX_TAPS];
                    for ti in 0..ntaps {
                        let base = hg * ck + widx[ti];
                        ws[ti] = [
                            win[base], win[base + ck], win[base + 2 * ck], win[base + 3 * ck],
                        ];
                    }
                    let bias = [bin[hg], bin[hg + 1], bin[hg + 2], bin[hg + 3]];
                    conv4_accum(
                        &mut raw, len, bias, &srcs[..ntaps], &ws[..ntaps], ntaps,
                        ilo, ihi, ilo,
                    );
                    for j in (0..ilo).chain(ihi..len) {
                        let t_abs = t0 + j;
                        for c in 0..cin {
                            let cb = c * ft;
                            for df in 0..kf {
                                let sf = fi as isize + df as isize - pad_f as isize;
                                if sf < 0 || sf >= f as isize { continue; }
                                let sbase = cb + sf as usize * t;
                                for dt in 0..kt {
                                    let ts = t_abs as isize + dt as isize - pad_t as isize;
                                    if ts < 0 || ts >= t as isize { continue; }
                                    let xv = inp[sbase + ts as usize];
                                    let idx = (c * kf + df) * kt + dt;
                                    for r in 0..4 {
                                        raw[r * len + j] += win[(hg + r) * ck + idx] * xv;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for j in 0..len {
                        let t_abs = t0 + j;
                        for c in 0..cin {
                            let cb = c * ft;
                            for df in 0..kf {
                                let sf = fi as isize + df as isize - pad_f as isize;
                                if sf < 0 || sf >= f as isize { continue; }
                                let sbase = cb + sf as usize * t;
                                for dt in 0..kt {
                                    let ts = t_abs as isize + dt as isize - pad_t as isize;
                                    if ts < 0 || ts >= t as isize { continue; }
                                    let xv = inp[sbase + ts as usize];
                                    let idx = (c * kf + df) * kt + dt;
                                    for r in 0..rows {
                                        raw[r * len + j] += win[(hg + r) * ck + idx] * xv;
                                    }
                                }
                            }
                        }
                    }
                }
                gelu_slice(&mut raw[..rows * len]);
                for r in 0..rows {
                    let h = hg + r;
                    let wdl = wout[h];
                    let wdp = wout[hid + h];
                    let rr = &raw[r * len..(r + 1) * len];
                    for j in 0..len {
                        let hv = rr[j];
                        lmr[t0 + j] += wdl * hv;
                        phr[t0 + j] += wdp * hv;
                    }
                }
                hg += rows;
            }
            t0 += W;
        }
    };
    if crate::threads::threads() > 1 && f >= 2 {
        use rayon::prelude::*;
        lm.par_chunks_mut(t).zip(ph.par_chunks_mut(t)).enumerate()
            .for_each(|(fi, (lmr, phr))| do_f(fi, lmr, phr));
    } else {
        for (fi, (lmr, phr)) in lm.chunks_mut(t).zip(ph.chunks_mut(t)).enumerate() {
            do_f(fi, lmr, phr);
        }
    }
}

/// Depthwise 2D conv over [C,F,T] layout (channel-major, time contiguous) with
/// frequency dilation and zero padding;输出直接带 GELU（全部调用点都紧跟 GELU，
/// 融合后省一遍大张量读写）；按行并行，每个 tap 沿时间用 NEON/AVX2 axpy。
fn depthwise_conv2d_freq_time(
    x: &[f32], c: usize, f: usize, t: usize,
    w: &[f32], b: &[f32], kf: usize, kt: usize, dil_f: usize,
) -> ScratchVec {
    let mut y = ScratchVec::uninit(c * f * t);
    if t == 0 || c == 0 || f == 0 {
        return y;
    }
    let pad_f = (kf / 2) * dil_f;
    let pad_t = kt / 2;
    let work = c * f * t;
    let par = crate::threads::threads() > 1 && work >= 32_768 && c * f >= 64;
    let do_row = |row: usize, yr: &mut [f32]| {
        let h = row / f;
        let of = row - h * f;
        yr.fill(b[h]);
        let xh = &x[h * f * t..(h + 1) * f * t];
        let wb = h * kf * kt;
        if kt == 3 && kf <= 16 {
            let mut ptrs = [std::ptr::null::<f32>(); 16];
            let mut ws3 = [[0.0f32; 3]; 16];
            let mut nt = 0usize;
            for df in 0..kf {
                let sf = of as isize + df as isize * dil_f as isize - pad_f as isize;
                if sf < 0 || sf >= f as isize { continue; }
                ptrs[nt] = unsafe { xh.as_ptr().add(sf as usize * t) };
                let wi = wb + df * kt;
                ws3[nt] = [w[wi], w[wi + 1], w[wi + 2]];
                nt += 1;
            }
            if nt > 0 {
                dw3_multi(yr, &ptrs[..nt], &ws3[..nt], nt);
                gelu_slice(yr);
                return;
            }
        }
        for df in 0..kf {
            let sf = of as isize + df as isize * dil_f as isize - pad_f as isize;
            if sf < 0 || sf >= f as isize {
                continue;
            }
            let srow = &xh[sf as usize * t..(sf as usize + 1) * t];
            if kt == 3 {
                let w0 = w[wb + df * kt];
                let w1 = w[wb + df * kt + 1];
                let w2 = w[wb + df * kt + 2];
                axpy3(yr, srow, w0, w1, w2);
                continue;
            }
            for dt in 0..kt {
                let wv = w[wb + df * kt + dt];
                if wv == 0.0 {
                    continue;
                }
                let toff = dt as isize - pad_t as isize;
                if toff == 0 {
                    axpy(yr, srow, wv);
                } else if toff > 0 {
                    let o = toff as usize;
                    if o < t {
                        axpy(&mut yr[..t - o], &srow[o..], wv);
                    }
                } else {
                    let o = (-toff) as usize;
                    if o < t {
                        axpy(&mut yr[o..], &srow[..t - o], wv);
                    }
                }
            }
        }
        gelu_slice(yr);
    };
    if par {
        use rayon::prelude::*;
        y.par_chunks_mut(t).enumerate().for_each(|(r, yr)| do_row(r, yr));
    } else {
        for (r, yr) in y.chunks_mut(t).enumerate() {
            do_row(r, yr);
        }
    }
    y
}

// ───────────────────────────── small ops ─────────────────────────────

/// row-major x [T, inp] -> y [T, out]
fn linear_frames(x: &[f32], t: usize, w: &[f32], b: &[f32], out: usize, inp: usize) -> ScratchVec {
    let mut y = ScratchVec::zeroed(t * out);
    for ti in 0..t {
        let xr = &x[ti * inp..(ti + 1) * inp];
        let yr = &mut y[ti * out..(ti + 1) * out];
        for o in 0..out {
            let wr = &w[o * inp..(o + 1) * inp];
            yr[o] = b[o] + dot(wr, xr);
        }
    }
    y
}

#[inline]
fn gemm1x1_rows(
    x: &[f32], cin: usize, t: usize, w: &[f32], b: &[f32],
    co0: usize, rows: usize, y: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { simd_arm::gemm1x1_block(x, cin, t, w, b, co0, rows, y) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { simd_x86::gemm1x1_block(x, cin, t, w, b, co0, rows, y) };
            return;
        }
    }
    for j in 0..rows {
        let wr = &w[(co0 + j) * cin..(co0 + j + 1) * cin];
        let yr = &mut y[j * t..(j + 1) * t];
        for ti in 0..t {
            let mut s = b[co0 + j];
            for ci in 0..cin {
                s += wr[ci] * x[ci * t + ti];
            }
            yr[ti] = s;
        }
    }
}

/// 1×1 pointwise conv (groups=1): tiled SIMD kernel.
/// aarch64 NEON has an 8-output × 8-time micro-kernel; x86 AVX2 uses 4 × 16.
pub(crate) fn conv1x1_tiled(
    x: &[f32], cin: usize, t: usize, w: &[f32], b: &[f32], cout: usize,
) -> ScratchVec {
    // 所有输出行/帧都会被 gemm1x1_rows 写满，省掉 Vec 清零整遍。
    let mut y = ScratchVec::uninit(cout * t);
    #[cfg(target_arch = "aarch64")]
    const CO_TILE: usize = 8;
    #[cfg(not(target_arch = "aarch64"))]
    const CO_TILE: usize = 4;
    // 大 T（如 FreqContextNet 的 F*T≈50万）按时间/频率块 cache 分块：
    // 原实现按输出行并行，每个输出块都把整份 x 重读一遍（24MB 级），变成内存带宽瓶颈；
    // 这里每块只读一次 x、写一次 y，块内 x/y 留在 L2，输出与逐行版本同序逐位一致。
    if t >= 8192 && cin > 0 && cout > 0 {
        const CHUNK: usize = 4096;
        let nch = t.div_ceil(CHUNK);
        let do_chunk = |ci: usize, yp: *mut f32| {
            let t0 = ci * CHUNK;
            let len = (t - t0).min(CHUNK);
            let mut xb = ScratchVec::uninit(cin * len);
            for c in 0..cin {
                xb[c * len..(c + 1) * len].copy_from_slice(&x[c * t + t0..c * t + t0 + len]);
            }
            let mut yb = ScratchVec::uninit(cout * len);
            let mut co0 = 0usize;
            while co0 < cout {
                let rows = (cout - co0).min(CO_TILE);
                gemm1x1_rows(&xb, cin, len, w, b, co0, rows,
                             &mut yb[co0 * len..(co0 + rows) * len]);
                co0 += rows;
            }
            for co in 0..cout {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        yb.as_ptr().add(co * len),
                        yp.add(co * t + t0),
                        len,
                    );
                }
            }
        };
        let yp = y.as_mut_ptr();
        if crate::threads::threads() > 1 && nch > 1 {
            use rayon::prelude::*;
            let addr = yp as usize;
            (0..nch).into_par_iter().for_each(|ci| {
                do_chunk(ci, addr as *mut f32);
            });
        } else {
            for ci in 0..nch {
                do_chunk(ci, yp);
            }
        }
        return y;
    }
    let par = crate::threads::threads() > 1
        && cout.saturating_mul(cin).saturating_mul(t) >= 200_000;
    if par {
        use rayon::prelude::*;
        y.par_chunks_mut(t * CO_TILE).enumerate().for_each(|(bi, yb)| {
            let co0 = bi * CO_TILE;
            if co0 < cout {
                let rows = (cout - co0).min(CO_TILE);
                gemm1x1_rows(x, cin, t, w, b, co0, rows, yb);
            }
        });
    } else {
        for (bi, yb) in y.chunks_mut(t * CO_TILE).enumerate() {
            let co0 = bi * CO_TILE;
            if co0 < cout {
                let rows = (cout - co0).min(CO_TILE);
                gemm1x1_rows(x, cin, t, w, b, co0, rows, yb);
            }
        }
    }
    y
}

/// PyTorch Conv1d on channel-major x [cin, T] -> y [cout, T].
pub(crate) fn conv1d(
    x: &[f32], cin: usize, t: usize,
    w: &[f32], b: &[f32], cout: usize,
    k: usize, pad: usize, dilation: usize, groups: usize,
) -> ScratchVec {
    if groups == 1 && k == 1 && pad == 0 && dilation == 1 && simd_enabled() {
        return conv1x1_tiled(x, cin, t, w, b, cout);
    }
    let mut y = ScratchVec::zeroed(cout * t);
    if groups == cin && groups == cout {
        let dw_row = |c: usize, yr: &mut [f32]| {
            let wc = &w[c * k..(c + 1) * k];
            let xr = &x[c * t..(c + 1) * t];
            yr.fill(b[c]);
            for kk in 0..k {
                let off = kk as isize * (dilation as isize) - pad as isize;
                let (lo, hi, x0) = if off >= 0 {
                    let o = off as usize;
                    (0usize, t.saturating_sub(o), o)
                } else {
                    let o = (-off) as usize;
                    (o.min(t), t, 0usize)
                };
                if lo < hi {
                    axpy(&mut yr[lo..hi], &xr[x0..x0 + (hi - lo)], wc[kk]);
                }
            }
        };
        let dw_macs = cin.saturating_mul(k).saturating_mul(t);
        let par = crate::threads::threads() > 1 && dw_macs >= 500_000;
        if par {
            use rayon::prelude::*;
            y.par_chunks_mut(t).enumerate().for_each(|(c, yr)| dw_row(c, yr));
        } else {
            for c in 0..cin {
                dw_row(c, &mut y[c * t..(c + 1) * t]);
            }
        }
    } else if groups == 1 {
        let cin_g = cin;
        let macs = cout.saturating_mul(cin_g).saturating_mul(t).saturating_mul(k);
        let par = crate::threads::threads() > 1 && macs >= 1_000_000;
        let row = |co: usize, yr: &mut [f32]| {
            yr.fill(b[co]);
            if k == 1 && pad == 0 && dilation == 1 {
                // 1×1 pointwise 热路径：按输出通道对整段时间做 axpy，NEON/AVX2 友好。
                let wr = &w[co * cin_g..(co + 1) * cin_g];
                for ci in 0..cin_g {
                    let wv = wr[ci];
                    if wv != 0.0 {
                        axpy(yr, &x[ci * t..(ci + 1) * t], wv);
                    }
                }
            } else {
                let wr_base = co * cin_g * k;
                for ci in 0..cin_g {
                    let xr = &x[ci * t..(ci + 1) * t];
                    let wr = &w[wr_base + ci * k..wr_base + (ci + 1) * k];
                    for kk in 0..k {
                        let wv = wr[kk];
                        if wv == 0.0 {
                            continue;
                        }
                        let off = (kk as isize) * (dilation as isize) - pad as isize;
                        let (lo, hi, x0) = if off >= 0 {
                            let o = off as usize;
                            (0usize, t.saturating_sub(o), o)
                        } else {
                            let o = (-off) as usize;
                            (o.min(t), t, 0usize)
                        };
                        if lo < hi {
                            axpy(&mut yr[lo..hi], &xr[x0..x0 + (hi - lo)], wv);
                        }
                    }
                }
            }
        };
        if par {
            use rayon::prelude::*;
            y.par_chunks_mut(t)
                .enumerate()
                .for_each(|(co, yr)| row(co, yr));
        } else {
            for co in 0..cout {
                row(co, &mut y[co * t..(co + 1) * t]);
            }
        }
    } else {
        panic!("grouped conv other than depthwise not supported");
    }
    y
}

fn layer_norm_time(x: &[f32], c: usize, t: usize, w: &[f32], b: &[f32]) -> ScratchVec {
    layer_norm_time_eps(x, c, t, w, b, 1e-5)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ln_acc_sum_neon(acc: &mut [f32], row: &[f32]) {
    use std::arch::aarch64::*;
    let n = acc.len();
    let mut j = 0usize;
    while j + 4 <= n {
        let a = vld1q_f32(acc.as_ptr().add(j));
        let r = vld1q_f32(row.as_ptr().add(j));
        vst1q_f32(acc.as_mut_ptr().add(j), vaddq_f32(a, r));
        j += 4;
    }
    while j < n { acc[j] += row[j]; j += 1; }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ln_acc_var_neon(var: &mut [f32], row: &[f32], mean: &[f32]) {
    use std::arch::aarch64::*;
    let n = var.len();
    let mut j = 0usize;
    while j + 4 <= n {
        let v = vld1q_f32(var.as_ptr().add(j));
        let d = vsubq_f32(vld1q_f32(row.as_ptr().add(j)), vld1q_f32(mean.as_ptr().add(j)));
        vst1q_f32(var.as_mut_ptr().add(j), vaddq_f32(v, vmulq_f32(d, d)));
        j += 4;
    }
    while j < n {
        let d = row[j] - mean[j];
        var[j] += d * d;
        j += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ln_norm_row_neon(
    dst: &mut [f32], src: &[f32], mean: &[f32], invstd: &[f32], wc: f32, bc: f32,
) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let vw = vdupq_n_f32(wc);
    let vb = vdupq_n_f32(bc);
    let mut j = 0usize;
    while j + 4 <= n {
        let x = vld1q_f32(src.as_ptr().add(j));
        let m = vld1q_f32(mean.as_ptr().add(j));
        let is = vld1q_f32(invstd.as_ptr().add(j));
        let y = vaddq_f32(vb, vmulq_f32(vmulq_f32(vsubq_f32(x, m), is), vw));
        vst1q_f32(dst.as_mut_ptr().add(j), y);
        j += 4;
    }
    while j < n {
        dst[j] = (src[j] - mean[j]) * invstd[j] * wc + bc;
        j += 1;
    }
}

pub(crate) fn layer_norm_time_eps(
    x: &[f32], c: usize, t: usize, w: &[f32], b: &[f32], eps: f32,
) -> ScratchVec {
    let inv_c = 1.0 / c as f32;
    let mut mean = vec![0.0f32; t];
    let mut invstd = vec![0.0f32; t];
    let par_red = crate::threads::threads() > 1 && c * t >= 16384;
    let simd = simd_enabled();
    if par_red {
        use rayon::prelude::*;
        let nt = rayon::current_num_threads().max(1);
        let chunk = t.div_ceil(nt * 2).max(64);
        mean.par_chunks_mut(chunk)
            .zip(invstd.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(bi, (ms, is))| {
                let t0 = bi * chunk;
                let len = ms.len();
                let mut var = vec![0.0f32; len];
                for ci in 0..c {
                    let row = &x[ci * t + t0..ci * t + t0 + len];
                    #[cfg(target_arch = "aarch64")]
                    if simd {
                        unsafe { ln_acc_sum_neon(ms, row) };
                    } else {
                        for j in 0..len { ms[j] += row[j]; }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    { let _ = simd; for j in 0..len { ms[j] += row[j]; } }
                }
                for j in 0..len { ms[j] *= inv_c; }
                for ci in 0..c {
                    let row = &x[ci * t + t0..ci * t + t0 + len];
                    #[cfg(target_arch = "aarch64")]
                    if simd {
                        unsafe { ln_acc_var_neon(&mut var, row, ms) };
                    } else {
                        for j in 0..len {
                            let d = row[j] - ms[j];
                            var[j] += d * d;
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = simd;
                        for j in 0..len {
                            let d = row[j] - ms[j];
                            var[j] += d * d;
                        }
                    }
                }
                for j in 0..len {
                    is[j] = 1.0 / (var[j] * inv_c + eps).sqrt();
                }
            });
    } else {
        for ci in 0..c {
            let row = &x[ci * t..(ci + 1) * t];
            #[cfg(target_arch = "aarch64")]
            if simd {
                unsafe { ln_acc_sum_neon(&mut mean, row) };
            } else {
                for ti in 0..t { mean[ti] += row[ti]; }
            }
            #[cfg(not(target_arch = "aarch64"))]
            { let _ = simd; for ti in 0..t { mean[ti] += row[ti]; } }
        }
        for v in mean.iter_mut() { *v *= inv_c; }
        let mut var = vec![0.0f32; t];
        for ci in 0..c {
            let row = &x[ci * t..(ci + 1) * t];
            #[cfg(target_arch = "aarch64")]
            if simd {
                unsafe { ln_acc_var_neon(&mut var, row, &mean) };
            } else {
                for ti in 0..t {
                    let d = row[ti] - mean[ti];
                    var[ti] += d * d;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = simd;
                for ti in 0..t {
                    let d = row[ti] - mean[ti];
                    var[ti] += d * d;
                }
            }
        }
        for ti in 0..t {
            invstd[ti] = 1.0 / (var[ti] * inv_c + eps).sqrt();
        }
    }
    let mut y = ScratchVec::zeroed(c * t);
    let par = crate::threads::threads() > 1 && c * t >= 8192;
    let norm_row = |ci: usize, yr: &mut [f32]| {
        let xr = &x[ci * t..(ci + 1) * t];
        let wc = w[ci];
        let bc = b[ci];
        #[cfg(target_arch = "aarch64")]
        if simd {
            unsafe { ln_norm_row_neon(yr, xr, &mean, &invstd, wc, bc) };
        } else {
            for ti in 0..t { yr[ti] = (xr[ti] - mean[ti]) * invstd[ti] * wc + bc; }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = simd;
            for ti in 0..t { yr[ti] = (xr[ti] - mean[ti]) * invstd[ti] * wc + bc; }
        }
    };
    if par {
        use rayon::prelude::*;
        y.par_chunks_mut(t).enumerate().for_each(|(ci, yr)| norm_row(ci, yr));
    } else {
        for ci in 0..c {
            let yr = &mut y[ci * t..(ci + 1) * t];
            norm_row(ci, yr);
        }
    }
    y
}

/// PyTorch-compatible single-direction GRU (removed; FastConv only).

/// Dev microbenchmark: compare tiled FP32 vs W8A8 group=0 on the same 1×1 conv.
pub fn bench_conv_pair(cin: usize, cout: usize, t: usize, iters: usize, group: usize) -> (f64, f64, f64) {
    let x: Vec<f32> = (0..cin * t).map(|i| ((i * 37 % 101) as f32 / 50.5 - 1.0) * 0.5).collect();
    let w: Vec<f32> = (0..cout * cin).map(|i| ((i * 53 % 97) as f32 / 97.0 - 0.5) * 0.1).collect();
    let b: Vec<f32> = (0..cout).map(|i| (i as f32) * 1e-3).collect();
    let qm = crate::model::quantize(&w, cout, cin);
    let t0 = crate::time::Instant::now();
    for _ in 0..iters {
        let y = conv1x1_tiled(&x, cin, t, &w, &b, cout);
        std::hint::black_box(&y);
    }
    let fp = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let tp = crate::time::Instant::now();
    for _ in 0..iters {
        let q = if group == 0 {
            crate::model::q8_prepare(&x, t, cin)
        } else {
            let (a, b) = crate::model::q8_prepare_grouped(&x, t, cin, group);
            (a, b, Vec::new())
        };
        std::hint::black_box(&q);
    }
    let prep = tp.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t1 = crate::time::Instant::now();
    for _ in 0..iters {
        let y = crate::model::matmul_q8_auto_group(&x, t, cin, cout, &qm, &b, group);
        std::hint::black_box(&y);
    }
    let q8 = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    (fp, q8, prep)
}

// ───────────────────────────── model ─────────────────────────────

/// 低带残差平滑频带上界（与 Python smooth_lowband_delta 一致：freq < 700Hz）。
fn low_smooth_bins(n_bins: usize) -> usize {
    let n_fft = ((n_bins.saturating_sub(1)) * 2) as f32;
    ((700.0 * n_fft / SR as f32).floor() as usize + 1).min(n_bins)
}

/// 与 Python `smooth_lowband_delta` 同步：<700Hz 的残差沿时间 5 帧 [0.2]*5
/// replicate 边沿平滑，抑制帧级残差抖动造成的 hop-rate 隆隆/粗糙；高频不改。
fn smooth_lowband_delta_temporal(
    orig_lm: &[f32], orig_ph: &[f32], lm: &mut [f32], ph: &mut [f32],
    low_bins: usize, t: usize,
) {
    if t < 2 || low_bins == 0 {
        return;
    }
    let mut out_lm = vec![0.0f32; low_bins * t];
    let mut out_ph = vec![0.0f32; low_bins * t];
    let inv5 = 0.2f32;
    for f in 0..low_bins {
        let base = f * t;
        let (lm_s, ph_s) = (&lm[base..base + t], &ph[base..base + t]);
        let (olm, oph) = (&orig_lm[base..base + t], &orig_ph[base..base + t]);
        for ti in 0..t {
            let mut sl = 0.0f32;
            let mut sp = 0.0f32;
            for d in -2isize..=2 {
                let j = (ti as isize + d).clamp(0, (t - 1) as isize) as usize;
                sl += lm_s[j] - olm[j];
                sp += ph_s[j] - oph[j];
            }
            out_lm[base + ti] = olm[ti] + sl * inv5;
            out_ph[base + ti] = oph[ti] + sp * inv5;
        }
    }
    lm[..low_bins * t].copy_from_slice(&out_lm);
    ph[..low_bins * t].copy_from_slice(&out_ph);
}

/// Mel-domain triangular filter triangular matrix [n_mels, n_bins], stored sparse
/// (Python `mel_projection_matrix(fmin=0, fmax=12000, mel_sr=1)` has ~2k nonzero
/// entries for 256×1025) for the harmonic-comb mel projection.
struct MelProjection {
    rows: Vec<Vec<(usize, f32)>>,
}

impl MelProjection {
    fn build(n_bins: usize, n_fft: usize, n_mels: usize) -> Self {
        let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel2hz = |v: f64| 700.0 * (10f64.powf(v / 2595.0) - 1.0);
        let lo = hz2mel(0.0);
        let hi = hz2mel(12000.0);
        let mut hz = Vec::with_capacity(n_mels + 2);
        for i in 0..n_mels + 2 {
            let v = lo + (hi - lo) * i as f64 / (n_mels + 1) as f64;
            hz.push(mel2hz(v));
        }
        let freqs: Vec<f32> = (0..n_bins)
            .map(|i| i as f32 * (SR as f32 / n_fft as f32))
            .collect();
        let mut rows = Vec::with_capacity(n_mels);
        for b in 0..n_mels {
            let left = hz[b] as f32;
            let center = hz[b + 1] as f32;
            let right = hz[b + 2] as f32;
            let up_den = (center - left).max(1e-6);
            let dn_den = (right - center).max(1e-6);
            let mut wrow = vec![0.0f32; n_bins];
            let mut s = 0.0f32;
            for fi in 0..n_bins {
                let up = (freqs[fi] - left) / up_den;
                let dn = (right - freqs[fi]) / dn_den;
                let w = up.min(dn).max(0.0);
                wrow[fi] = w;
                s += w;
            }
            let mut row = Vec::new();
            if s > 0.0 {
                for (fi, &w) in wrow.iter().enumerate() {
                    let wv = w / s;
                    if wv > 0.0 {
                        row.push((fi, wv));
                    }
                }
            }
            rows.push(row);
        }
        Self { rows }
    }
}

pub struct V6Model {
    /// 权重映射/对齐缓冲的所有者；t/q8 的 Cow::Borrowed 切片指向这块内存。
    _backing: MappedBytes,
    t: HashMap<String, Tensor>,
    q8: HashMap<String, QWeight>,
    pub ids: IdsV3,
    n_fft: usize,
    hop: usize,
    n_bins: usize,
    q8_group: usize,
    /// true=原生分离式音+调 embedding（base_emb + tone_emb）；false=合并 token_enc.emb
    sep_tone: bool,
    /// 按说话人专家数（MoE 稀疏：单请求只选一路 frame/prosody/decoder 权重）。
    n_experts: usize,
    /// 当前合成请求的 speaker_id（Engine 层 Mutex 串行化；驱动专家前缀映射）。
    expert_sid: std::sync::atomic::AtomicUsize,
    /// 纯 mel 瓶颈模型（`decoder_heads.N.mel_head.*`）的 mel 投影矩阵；旧 direct 模型为 None。
    mel_proj: Option<MelProjection>,
    /// SoundSpace 默认推理谐波间谷底门（0=关闭；旧权重无 `__sound_space__` 张量保持 legacy）。
    ss_gate_db: f32,
    ss_lo: f32,
    ss_hi: f32,
    loud_calib_scale: f32,
    loud_calib_bias: f32,
}

impl V6Model {
    /// Main entry: backend weights -> raw log-magnitude / phase。
    pub fn load(weights: &Path, ids_path: &Path) -> Self {
        let raw = std::fs::read(weights)
            .unwrap_or_else(|e| panic!("read weights {}: {e}", weights.display()));
        let ids = IdsV3::from_tsv(ids_path);
        Self::from_mapped(MappedBytes::from_vec(raw),
                          &weights.display().to_string(), ids)
    }

    pub fn from_bytes(weights: &[u8], label: &str, ids: IdsV3) -> Self {
        Self::from_mapped(MappedBytes::from_vec(weights.to_vec()), label, ids)
    }

    /// 零拷贝入口：权重缓冲由 MappedBytes 持有（APK Stored asset mmap 或单份对齐 Vec）。
    pub fn from_mapped(backing: MappedBytes, label: &str, ids: IdsV3) -> Self {
        let weights = backing.as_slice();
        let (t, q8, n_fft, hop, q8_group) = read_weights_bytes(weights, label);
        let n_bins = n_fft / 2 + 1;
        let out_dim = 2 * n_bins;
        let n_experts = t.keys().chain(q8.keys())
            .filter_map(|k| k.strip_prefix("dur_heads.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<usize>().ok()))
            .max().map(|x| x + 1).unwrap_or(1).max(1);
        let (ss_gate_db, ss_lo, ss_hi) = t.get("__sound_space__")
            .map(|x| {
                let d = x.data.as_ref();
                if d.len() >= 3 { (d[0], d[1], d[2]) } else { (d[0], 3000.0, 12000.0) }
            })
            .unwrap_or((0.0, 3000.0, 12000.0));
        let (loud_calib_scale, loud_calib_bias) = t.get("__loud_calib__")
            .map(|x| {
                let d = x.data.as_ref();
                if d.len() >= 2 { (d[0], d[1]) } else { (1.0, 0.0) }
            })
            .unwrap_or((1.0, 0.0));
        let m = Self { _backing: backing, t, q8, ids, n_fft, hop, n_bins, q8_group,
                        sep_tone: false,
                        n_experts, expert_sid: std::sync::atomic::AtomicUsize::new(0),
                        mel_proj: None, ss_gate_db, ss_lo, ss_hi,
                        loud_calib_scale, loud_calib_bias };
        let is_mel = m.has_tensor("decoder.mel_head.hid1.weight");
        let need_common = [
            "token_enc.ctx_conv_blocks.0.dw.weight",
            "dur_heads.0.weight", "dur_mlps.0.0.weight",
            "frame_in.weight", "prosody.head3.weight", "prosody.f0_basis_ft",
        ];
        for n in need_common {
            assert!(m.has_tensor(n), "missing tensor {n}");
        }
        if is_mel {
            for n in [
                "decoder.mel_head.hid1.weight", "decoder.mel_head.hid2.weight",
                "decoder.mel_head.mid2.weight",
                "decoder.mel_head.mel_out1.weight", "decoder.mel_head.mel_out2.weight",
                "decoder.mel_head.mel_out3.weight",
                "decoder.mel_head.lm_linear.weight", "decoder.mel_head.dec_in.weight",
                "decoder.mel_head.dec_block.weight", "decoder.mel_head.lm_res.weight",
                "decoder.mel_head.phase_out1.weight", "decoder.mel_head.phase_out2.weight",
                "decoder.mel_head.phase_out3.weight",
            ] {
                assert!(m.has_tensor(n), "missing tensor {n}");
            }
        } else {
            for n in [
                "decoder.out.weight", "decoder.out2.weight",
                "decoder.out_hid2.weight", "decoder.out_mid2.weight", "decoder.out3.weight",
            ] {
                assert!(m.has_tensor(n), "missing tensor {n}");
            }
        }
        let has_emb = m.t.contains_key("token_enc.emb.weight")
            || m.q8.contains_key("token_enc.emb.weight");
        let has_sep = m.t.contains_key("token_enc.base_emb.weight")
            && m.t.contains_key("token_enc.tone_emb.weight");
        assert!(has_emb || has_sep,
                "missing token embedding: need token_enc.emb.weight or base_emb+tone_emb");
        let sep_tone = !has_emb && has_sep;
        if sep_tone {
            let nb = m.shape("token_enc.base_emb.weight")[0];
            let nt = m.shape("token_enc.tone_emb.weight")[0];
            assert_eq!(nb, m.ids.n_phone_base,
                       "N_PHONE_BASE mismatch: weights {nb} vs ids {}", m.ids.n_phone_base);
            assert_eq!(nt, 6, "tone_emb rows {nt} != 6");
        }
        let mut m = m;
        m.sep_tone = sep_tone;
        let nf = m.t("prosody.f0_basis_ft").shape[0];
        assert_eq!(nf, m.ids.n_final, "N_FINAL mismatch: weights {nf} vs ids {}", m.ids.n_final);
        if is_mel {
            let n_mels = m.shape("decoder.mel_head.mel_out1.weight")[0];
            assert!(n_mels > 0, "mel_head n_mels=0");
            assert_eq!(m.shape("decoder.mel_head.lm_linear.weight")[0], n_bins,
                       "mel lm_linear rows != n_bins");
            assert_eq!(m.shape("decoder.mel_head.lm_linear.weight")[1], n_mels,
                       "mel lm_linear cols != n_mels");
            assert_eq!(m.shape("decoder.mel_head.phase_out1.weight")[0], n_bins,
                       "mel phase_out rows != n_bins");
            m.mel_proj = Some(MelProjection::build(n_bins, n_fft, n_mels));
        } else {
            let out_rows = m.shape("decoder.out.weight")[0];
            assert_eq!(out_rows, out_dim, "decoder.out rows {out_rows} vs out_dim {out_dim}");
        }
        let _ = out_dim;
        m
    }

    /// 把共享/旧式模块名映射到当前 speaker 对应的独立专家张量名。
    /// 仅映射一套 per-speaker 模块；token_enc / spk_* 行表保持原名。
    #[inline]
    fn nm(&self, name: &str) -> String {
        let sid = self.expert_sid.load(std::sync::atomic::Ordering::Relaxed)
            .min(self.n_experts.saturating_sub(1));
        for (old, new) in [
            ("prosody.", "prosody_heads."),
            ("decoder.", "decoder_heads."),
            ("frame_in.", "frame_ins."),
            ("frame_bnd.", "frame_bnds."),
            ("frame_trunk.", "frame_trunks."),
        ] {
            if let Some(rest) = name.strip_prefix(old) {
                return format!("{new}{sid}.{rest}");
            }
        }
        name.to_string()
    }

    fn t(&self, name: &str) -> &Tensor {
        let key = self.nm(name);
        self.t.get(&key).unwrap_or_else(|| panic!("missing tensor {key}"))
    }
    fn a(&self, name: &str) -> &[f32] {
        self.t(name).data.as_ref()
    }
    fn shape(&self, name: &str) -> Vec<usize> {
        let key = self.nm(name);
        if let Some(t) = self.t.get(&key) {
            return t.shape.clone();
        }
        if let Some(q) = self.q8.get(&key) {
            return q.shape.clone();
        }
        panic!("missing tensor {key}")
    }
    fn has_tensor(&self, name: &str) -> bool {
        let key = self.nm(name);
        self.t.contains_key(&key) || self.q8.contains_key(&key)
    }
    fn conv(&self, wname: &str, x: &[f32], cin: usize, t: usize, cout: usize,
            k: usize, pad: usize, dilation: usize, groups: usize) -> ScratchVec {
        let wname = self.nm(wname);
        let bname = wname.replace(".weight", ".bias");
        let bias = self.a(&bname);
        if k == 1 && pad == 0 && dilation == 1 && groups == 1 {
            if let Some(qw) = self.q8.get(&wname) {
                return ScratchVec::from_vec(crate::model::matmul_q8_auto_group(
                    x, t, cin, cout, &qw.qm, bias, self.q8_group));
            }
        }
        conv1d(x, cin, t, self.a(&wname), bias, cout, k, pad, dilation, groups)
    }

    /// 无 bias 的 Conv1d（MelPhaseResidualNet out_mel/out_phase bias=False）。
    fn conv_nobias(&self, wname: &str, x: &[f32], cin: usize, t: usize, cout: usize,
                   k: usize, pad: usize, dilation: usize, groups: usize) -> ScratchVec {
        let wname = self.nm(wname);
        let zb = vec![0.0f32; cout];
        if k == 1 && pad == 0 && dilation == 1 && groups == 1 {
            if let Some(qw) = self.q8.get(&wname) {
                return ScratchVec::from_vec(crate::model::matmul_q8_auto_group(
                    x, t, cin, cout, &qw.qm, &zb, self.q8_group));
            }
        }
        conv1d(x, cin, t, self.a(&wname), &zb, cout, k, pad, dilation, groups)
    }

    fn block(&self, x: &mut [f32], c: usize, t: usize, prefix: &str, dil: usize) {
        let p = |s: &str| format!("{prefix}.{s}");
        let mid = self.shape(&p("pw1.weight"))[0];
        let prof = prof_on();
        let t0 = crate::time::Instant::now();
        let dw = self.conv(&p("dw.weight"), x, c, t, c, 5, 2 * dil, dil, c);
        if prof { P_DW_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
        let t1 = crate::time::Instant::now();
        let h = layer_norm_time(&dw, c, t, self.a(&p("ln.weight")), self.a(&p("ln.bias")));
        if prof { P_LN_NS.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
        let t2 = crate::time::Instant::now();
        let mut pw1 = self.conv(&p("pw1.weight"), &h, c, t, mid, 1, 0, 1, 1);
        let tg = crate::time::Instant::now();
        gelu_slice(&mut pw1);
        if prof {
            P_GELU_NS.fetch_add(tg.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            P_PW1_NS.fetch_add(t2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let t3 = crate::time::Instant::now();
        let pw2 = self.conv(&p("pw2.weight"), &pw1, mid, t, c, 1, 0, 1, 1);
        if prof { P_PW2_NS.fetch_add(t3.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
        let gamma = self.a(&p("gamma"));
        for ci in 0..c {
            let g = gamma[ci];
            let (xr, pr) = (&mut x[ci * t..(ci + 1) * t], &pw2[ci * t..(ci + 1) * t]);
            axpy(xr, pr, g);
        }
    }

    /// M2 gated feature-map linear attention block (mirror Python model).
    /// Single-utterance inference: no padding mask (all frames valid).
    fn gated_linear_attn_block(&self, x: &mut [f32], c: usize, t: usize,
                               prefix: &str, dil: usize) {
        let p = |s: &str| format!("{prefix}.{s}");
        let qk_dim = self.shape(&p("q.weight"))[0];
        let heads = 4usize;
        assert!(qk_dim % heads == 0 && c % heads == 0,
                "linear attention dims qk={qk_dim} c={c} not divisible by {heads}");
        let dh = qk_dim / heads;
        let dv = c / heads;
        let ffn_mid = self.shape(&p("pw1.weight"))[0];
        let kernel = self.shape(&p("dw.weight"))[2];
        let pad = dil * (kernel - 1) / 2;
        let dw = self.conv(&p("dw.weight"), x, c, t, c, kernel, pad, dil, c);
        let h = layer_norm_time(&dw, c, t, self.a(&p("ln1.weight")), self.a(&p("ln1.bias")));
        let qraw = self.conv(&p("q.weight"), &h, c, t, qk_dim, 1, 0, 1, 1);
        let kraw = self.conv(&p("k.weight"), &h, c, t, qk_dim, 1, 0, 1, 1);
        let vraw = self.conv(&p("v.weight"), &h, c, t, c, 1, 0, 1, 1);
        let graw = self.conv(&p("gate.weight"), &h, c, t, c, 1, 0, 1, 1);
        // phi(x) = elu(x)+1 = x+1 (x>0) / exp(x) (x<=0)
        let mut qf = vec![0.0f32; qk_dim * t];
        let mut kf = vec![0.0f32; qk_dim * t];
        for i in 0..qk_dim * t {
            let v = qraw[i];
            qf[i] = if v > 0.0 { v + 1.0 } else { v.exp() };
            let w = kraw[i];
            kf[i] = if w > 0.0 { w + 1.0 } else { w.exp() };
        }
        let mut gate = vec![0.0f32; c * t];
        for i in 0..c * t { gate[i] = sigmoid(graw[i]); }
        let mut att = vec![0.0f32; c * t];
        let mut ksum = vec![0.0f32; dh];
        let mut kv = vec![0.0f32; dh * dv];
        let mut den = vec![0.0f32; t];
        let mut num = vec![0.0f32; t];
        for hd in 0..heads {
            let q_base = hd * dh * t;
            let k_base = hd * dh * t;
            let v_base = hd * dv * t;
            for d in 0..dh {
                let kr = &kf[k_base + d * t..k_base + (d + 1) * t];
                let mut s = 0.0f32;
                for &v in kr { s += v; }
                ksum[d] = s;
            }
            for d in 0..dh {
                let kr = &kf[k_base + d * t..k_base + (d + 1) * t];
                for cv in 0..dv {
                    let vr = &vraw[v_base + cv * t..v_base + (cv + 1) * t];
                    kv[d * dv + cv] = dot(kr, vr);
                }
            }
            den.fill(0.0);
            for d in 0..dh {
                let qr = &qf[q_base + d * t..q_base + (d + 1) * t];
                axpy(&mut den, qr, ksum[d]);
            }
            for ti in 0..t {
                if den[ti] < 1e-4 { den[ti] = 1e-4; }
            }
            for cv in 0..dv {
                num.fill(0.0);
                for d in 0..dh {
                    let qr = &qf[q_base + d * t..q_base + (d + 1) * t];
                    axpy(&mut num, qr, kv[d * dv + cv]);
                }
                let orow = (hd * dv + cv) * t;
                for ti in 0..t {
                    att[orow + ti] = num[ti] / den[ti];
                }
            }
        }
        let mut o = self.conv(&p("out.weight"), &att, c, t, c, 1, 0, 1, 1);
        let gamma_a = self.a(&p("gamma_attn"));
        for ci in 0..c {
            let g = gamma_a[ci];
            let row = ci * t;
            for ti in 0..t { o[row + ti] *= gate[row + ti]; }
            if g != 0.0 {
                for ti in 0..t { x[row + ti] += g * o[row + ti]; }
            }
        }
        // FFN residual
        let h2 = layer_norm_time(x, c, t, self.a(&p("ln2.weight")), self.a(&p("ln2.bias")));
        let mut pw1 = self.conv(&p("pw1.weight"), &h2, c, t, ffn_mid, 1, 0, 1, 1);
        gelu_slice(&mut pw1);
        let pw2 = self.conv(&p("pw2.weight"), &pw1, ffn_mid, t, c, 1, 0, 1, 1);
        let gamma_f = self.a(&p("gamma_ffn"));
        for ci in 0..c {
            let g = gamma_f[ci];
            if g != 0.0 {
                let row = ci * t;
                for ti in 0..t { x[row + ti] += g * pw2[row + ti]; }
            }
        }
    }

    /// 最新 checkpoint 架构：FastConv 上下文（无 BiGRU）+ 4 token blocks。
    fn fast_conv_block(&self, x: &mut [f32], c: usize, t: usize, prefix: &str,
                       dil: usize, kernel: usize) {
        let p = |s: &str| format!("{prefix}.{s}");
        let pad = dil * (kernel - 1) / 2;
        let dw = self.conv(&p("dw.weight"), x, c, t, c, kernel, pad, dil, c);
        let h = layer_norm_time(&dw, c, t, self.a(&p("ln.weight")), self.a(&p("ln.bias")));
        let mid = self.shape(&p("pw1.weight"))[0];
        let mut pw1 = self.conv(&p("pw1.weight"), &h, c, t, mid, 1, 0, 1, 1);
        gelu_slice(&mut pw1);
        // masked GRN（单句无 padding，mask 全 1）：通道 RMS / 通道均值 + gamma/beta
        let ch = mid;
        let tt = t.max(1) as f32;
        let mut gx = vec![0.0f32; ch];
        for ci in 0..ch {
            let mut s = 0.0f32;
            let row = &pw1[ci * t..(ci + 1) * t];
            for &v in row { s += v * v; }
            gx[ci] = (s / tt + 1e-6).sqrt();
        }
        let mean_gx = gx.iter().sum::<f32>() / ch as f32;
        let gg = self.a(&p("grn.gamma"));
        let gb = self.a(&p("grn.beta"));
        for ci in 0..ch {
            let nx = gx[ci] / (mean_gx + 1e-6);
            let g = gg[ci];
            let b = gb[ci];
            let row = &mut pw1[ci * t..(ci + 1) * t];
            for v in row.iter_mut() {
                *v = *v + g * (*v * nx) + b;
            }
        }
        let pw2 = self.conv(&p("pw2.weight"), &pw1, ch, t, c, 1, 0, 1, 1);
        let ggm = self.a(&p("gamma"));
        for ci in 0..c {
            let g = ggm[ci];
            for ti in 0..t {
                x[ci * t + ti] += g * pw2[ci * t + ti];
            }
        }
    }

    /// TokenEncoder -> htok channel-major [192, N], dur_log [N]（当前最新模型）。
    pub fn encode_tokens(
        &self, tokens: &[u16], word_start: &[bool], syl_start: &[bool], tail_punct: &[u8],
        speaker_id: usize,
    ) -> (ScratchVec, Vec<f32>) {
        let n = tokens.len();
        let dim = 192usize;
        let mut x = vec![0.0f32; n * dim];
        let emb = if self.sep_tone { None } else { Some(self.a("token_enc.emb.weight")) };
        let base_emb = if self.sep_tone { Some(self.a("token_enc.base_emb.weight")) } else { None };
        let tone_emb = if self.sep_tone { Some(self.a("token_enc.tone_emb.weight")) } else { None };
        let tail_emb = self.a("token_enc.tail_emb.weight");
        let struct_w = self.a("token_enc.struct.weight");
        let struct_b = self.a("token_enc.struct.bias");
        for i in 0..n {
            let tid = tokens[i] as usize;
            let tr = (tail_punct[i] as usize).min(10);
            let ws = if word_start[i] { 1.0 } else { 0.0 };
            let ss = if syl_start[i] { 1.0 } else { 0.0 };
            let xr = &mut x[i * dim..(i + 1) * dim];
            if self.sep_tone {
                let bi = self.ids.phone_base[tid] as usize;
                let ti = self.ids.tone[tid] as usize;
                let be = &base_emb.unwrap()[bi * dim..(bi + 1) * dim];
                let te = &tone_emb.unwrap()[ti * dim..(ti + 1) * dim];
                for c in 0..dim {
                    xr[c] = be[c] + te[c]
                        + tail_emb[tr * dim + c]
                        + struct_w[c * 2] * ws
                        + struct_w[c * 2 + 1] * ss
                        + struct_b[c];
                }
            } else {
                let e = emb.unwrap();
                for c in 0..dim {
                    xr[c] = e[tid * dim + c]
                        + tail_emb[tr * dim + c]
                        + struct_w[c * 2] * ws
                        + struct_w[c * 2 + 1] * ss
                        + struct_b[c];
                }
            }
        }
        let is_p = |id: u16| (1..=10).contains(&id);
        let is_phone = |id: u16| (11..=308).contains(&id);
        let mut last_pos = 0usize;
        for i in 0..n {
            if is_phone(tokens[i]) { last_pos = i + 1; }
        }
        let tail_w = self.a("token_enc.tail_proj.weight");
        let tail_b = self.a("token_enc.tail_proj.bias");
        for i in 0..n {
            let next_p = i + 1 < n && is_p(tokens[i + 1]);
            let flag = is_phone(tokens[i]) && (next_p || (last_pos > 0 && i + 1 == last_pos));
            let fv = if flag { 1.0f32 } else { 0.0 };
            let xr = &mut x[i * dim..(i + 1) * dim];
            for c in 0..dim {
                xr[c] += tail_w[c] * fv + tail_b[c];
            }
        }
        // word structural features
        let phone: Vec<bool> = tokens.iter().map(|&t| is_phone(t)).collect();
        let new_word: Vec<bool> = (0..n).map(|i| {
            let prev_phone = i > 0 && phone[i - 1];
            phone[i] && (word_start[i] || !prev_phone)
        }).collect();
        let mut start_idx = vec![0usize; n];
        let mut cur_start = 0usize;
        for i in 0..n {
            if new_word[i] { cur_start = i; }
            start_idx[i] = cur_start;
        }
        let mut word_end = vec![false; n];
        for i in 0..n {
            if phone[i] {
                let next_phone = i + 1 < n && phone[i + 1];
                let next_new = i + 1 < n && new_word[i + 1];
                word_end[i] = !next_phone || next_new;
            }
        }
        let mut end_idx = vec![n; n];
        let mut cur_end = n;
        for i in (0..n).rev() {
            if word_end[i] { cur_end = i; }
            end_idx[i] = cur_end;
        }
        let wf_w = self.a("token_enc.word_feat.weight");
        let wf_b = self.a("token_enc.word_feat.bias");
        for i in 0..n {
            let wpos = i.saturating_sub(start_idx[i]) as f32;
            let wlen = (end_idx[i] + 1).saturating_sub(start_idx[i]).max(1) as f32;
            let pos_frac = if wlen > 1.0 { wpos / (wlen - 1.0) } else { 0.0 };
            let is_ws = if i == start_idx[i] && phone[i] { 1.0 } else { 0.0 };
            let is_we = if word_end[i] { 1.0 } else { 0.0 };
            let f = [pos_frac, wlen.ln_1p() / 3.0, is_ws, is_we];
            let xr = &mut x[i * dim..(i + 1) * dim];
            for c in 0..dim {
                let mut s = wf_b[c];
                for j in 0..4 { s += wf_w[c * 4 + j] * f[j]; }
                xr[c] += s;
            }
        }
        // channel-major [192, N]
        let mut xc = vec![0.0f32; dim * n];
        for i in 0..n {
            for c in 0..dim {
                xc[c * n + i] = x[i * dim + c];
            }
        }
        let mut h = self.conv(
            "token_enc.inp.weight", &xc, dim, n, dim, 3, 1, 1, 1,
        );
        for (bi, dil) in [1usize, 2, 4, 1].iter().enumerate() {
            self.block(&mut h, dim, n, &format!("token_enc.blocks.{bi}"), *dil);
        }
        let ctx_dils = [4usize, 8];
        let ctx_kernel = self.t("token_enc.ctx_conv_blocks.0.dw.weight").shape[2];
        for (bi, dil) in ctx_dils.iter().enumerate() {
            let key = format!("token_enc.ctx_conv_blocks.{bi}.gamma");
            if self.t.contains_key(&key) {
                self.fast_conv_block(
                    &mut h, dim, n, &format!("token_enc.ctx_conv_blocks.{bi}"),
                    *dil, ctx_kernel,
                );
            }
        }
        // sentence context
        let mut ctx = vec![0.0f32; dim];
        for c in 0..dim {
            let mut s = 0.0f32;
            for t in 0..n { s += h[c * n + t]; }
            ctx[c] = s / n.max(1) as f32;
        }
        for c in 0..dim {
            for t in 0..n { h[c * n + t] += ctx[c]; }
        }
        // 音色专属时长头：dur_heads[speaker] 线性 + dur_mlps[speaker] 残差（输入为未加 spk_tok 的共享 token 特征）。
        let sid = self.expert_sid.load(std::sync::atomic::Ordering::Relaxed)
            .min(self.n_experts.saturating_sub(1));
        let dw_key = format!("dur_heads.{sid}.weight");
        let db_key = format!("dur_heads.{sid}.bias");
        let dw = self.a(&dw_key);
        let db = self.a(&db_key)[0];
        let mw1_key = format!("dur_mlps.{sid}.0.weight");
        let mb1_key = format!("dur_mlps.{sid}.0.bias");
        let mw2_key = format!("dur_mlps.{sid}.2.weight");
        let mb2_key = format!("dur_mlps.{sid}.2.bias");
        let mw1 = self.a(&mw1_key);
        let mb1 = self.a(&mb1_key);
        let mw2 = self.a(&mw2_key);
        let mb2 = self.a(&mb2_key)[0];
        let mhid = mb1.len();
        let mut dur_log = vec![0.0f32; n];
        let mut mh = vec![0.0f32; mhid];
        for ti in 0..n {
            let mut s = db;
            for c in 0..dim { s += dw[c] * h[c * n + ti]; }
            for o in 0..mhid {
                let mut v = mb1[o];
                let base = o * dim;
                for c in 0..dim { v += mw1[base + c] * h[c * n + ti]; }
                mh[o] = v;
            }
            gelu_slice(&mut mh);
            let mut res = mb2;
            for o in 0..mhid { res += mw2[o] * mh[o]; }
            dur_log[ti] = s + res;
        }
        // speaker token embedding (spk_tok) adds to frame features after duration head
        if self.has_tensor("spk_tok.weight") {
            let nspk = self.shape("spk_tok.weight")[0];
            if nspk > 0 {
                let sid2 = speaker_id.min(nspk - 1);
                let w = self.a("spk_tok.weight");
                for c in 0..dim {
                    let v = w[sid2 * dim + c];
                    for t in 0..n { h[c * n + t] += v; }
                }
            }
        }
        (h, dur_log)
    }

    /// Phone-boundary / coarticulation residual added to frame features.
    fn boundary_context_net(
        &self, tokens: &[u16], durs: &[usize], starts: &[usize], ends: &[usize],
        is_p: &[bool], x: &mut [f32], t: usize,
    ) {
        let n = tokens.len();
        if n == 0 || t == 0 || durs.len() < n || !self.has_tensor("frame_bnd.inp.weight") {
            return;
        }
        let emb = self.shape("frame_bnd.emb_prev.weight")[1];
        let feat = 12usize;
        let hid = self.shape("frame_bnd.inp.weight")[0];
        let ch = self.shape("frame_bnd.out.weight")[0];
        // 每个 token 到前/后标点停顿边界的帧距离基准（句首/句尾视作边界）。
        let mut prev_base = vec![0usize; n];
        let mut last_end = 0usize;
        for i in 0..n {
            if is_p[i] {
                last_end = ends[i];
            } else {
                prev_base[i] = last_end;
            }
        }
        let mut next_base = vec![t; n];
        let mut next_start = t;
        for i in (0..n).rev() {
            if is_p[i] {
                next_start = starts[i];
            } else {
                next_base[i] = next_start;
            }
        }
        let cin = 2 * emb + feat;
        let mut inp = vec![0.0f32; cin * t];
        let w_prev = self.a("frame_bnd.emb_prev.weight");
        let w_next = self.a("frame_bnd.emb_next.weight");
        let rows_emb = w_prev.len() / emb.max(1);
        for i in 0..n {
            let di = durs[i];
            if di == 0 {
                continue;
            }
            let a0 = starts[i];
            let b0 = ends[i].min(t);
            let tid_p = if i > 0 { tokens[i - 1] as usize } else { 0 };
            let tid_n = if i + 1 < n { tokens[i + 1] as usize } else { 0 };
            let tid_p = tid_p.min(rows_emb.saturating_sub(1));
            let tid_n = tid_n.min(rows_emb.saturating_sub(1));
            let isp = is_p[i];
            for ti in a0..b0 {
                let off = (ti - a0) as f32;
                let to_b = (di - 1 - (ti - a0)) as f32;
                let (dprev, dnext) = if isp {
                    (0.0f32, 0.0f32)
                } else {
                    ((ti as f32 - prev_base[i] as f32).max(0.0),
                     (next_base[i] as f32 - ti as f32).max(0.0))
                };
                let right_rel = if di > 1 { to_b / (di - 1) as f32 } else { 0.0 };
                for d in 0..emb {
                    inp[d * t + ti] = w_prev[tid_p * emb + d];
                    inp[(emb + d) * t + ti] = w_next[tid_n * emb + d];
                }
                let base = 2 * emb;
                inp[(base) * t + ti] = (-off / 1.5).exp();
                inp[(base + 1) * t + ti] = (-off / 4.0).exp();
                inp[(base + 2) * t + ti] = (-to_b / 1.5).exp();
                inp[(base + 3) * t + ti] = (-to_b / 4.0).exp();
                inp[(base + 4) * t + ti] = off.min(8.0) / 8.0;
                inp[(base + 5) * t + ti] = to_b.min(8.0) / 8.0;
                inp[(base + 6) * t + ti] = (-dprev / 1.5).exp();
                inp[(base + 7) * t + ti] = (-dprev / 5.0).exp();
                inp[(base + 8) * t + ti] = (-dnext / 1.5).exp();
                inp[(base + 9) * t + ti] = (-dnext / 5.0).exp();
                inp[(base + 10) * t + ti] = if isp { 1.0 } else { 0.0 };
                inp[(base + 11) * t + ti] = right_rel;
            }
        }
        let mut h = self.conv("frame_bnd.inp.weight", &inp, cin, t, hid, 1, 0, 1, 1);
        gelu_slice(&mut h);
        let out = self.conv("frame_bnd.out.weight", &h, hid, t, ch, 1, 0, 1, 1);
        for i in 0..(ch * t).min(x.len()) {
            x[i] += out[i];
        }
    }

    /// SoundSpace default decoder: PhaseSpace comb split (harmonic/noise complex
    /// components) + VoiceLineSpace ERB tract/noise envelope calibration, then
    /// boundary-safe phase-space consistency projection to waveform.
    fn sound_space_synthesize(
        &self, magv: &[f32], ph: &[f32], f0_cond: &[f32], v_prob: &[f32], t: usize,
    ) -> Vec<f32> {
        let n_bins = self.n_bins;
        let nb = 48usize;
        let tbl = erb_tables_v6();
        let mut out_mag = vec![0.0f32; n_bins * t];
        let mut out_ph = vec![0.0f32; n_bins * t];
        let mut h_re = vec![0.0f32; n_bins];
        let mut h_im = vec![0.0f32; n_bins];
        let mut r_re = vec![0.0f32; n_bins];
        let mut r_im = vec![0.0f32; n_bins];
        let mut p_h = vec![0.0f32; nb];
        let mut p_r = vec![0.0f32; nb];
        for ti in 0..t {
            let f0 = (400.0 * f0_cond[ti].exp()).clamp(60.0, 480.0);
            let vv = v_prob[ti].clamp(0.0, 1.0);
            p_h.iter_mut().for_each(|x| *x = 0.0);
            p_r.iter_mut().for_each(|x| *x = 0.0);
            for fi in 0..n_bins {
                let idx = fi * t + ti;
                let mag = magv[idx];
                let ang = ph[idx];
                let re = mag * ang.cos();
                let im = mag * ang.sin();
                let freq = fi as f32 * SR as f32 / self.n_fft as f32;
                let r = freq / f0;
                let k = r.round();
                let dk = (r - k).abs();
                let mh = (-0.5 * (dk / 0.14) * (dk / 0.14)).exp() * vv;
                let hr = re * mh;
                let hi_ = im * mh;
                let rr = re * (1.0 - mh);
                let ri = im * (1.0 - mh);
                h_re[fi] = hr;
                h_im[fi] = hi_;
                r_re[fi] = rr;
                r_im[fi] = ri;
                let hp = hr * hr + hi_ * hi_;
                let rp = rr * rr + ri * ri;
                for &(b, w) in &tbl.bins[fi] {
                    p_h[b] += w * hp;
                    p_r[b] += w * rp;
                }
            }
            // VoiceLineSpace analysis: tract/noise ERB envelopes + aperiodicity.
            let eps = 1e-12f32;
            let mut tract_db = vec![0.0f32; nb];
            let mut noise_db = vec![0.0f32; nb];
            let mut aperiodicity = vec![0.0f32; nb];
            for b in 0..nb {
                tract_db[b] = 10.0 * (p_h[b] + eps).log10();
                noise_db[b] = 10.0 * (p_r[b] + eps).log10();
                aperiodicity[b] = p_r[b] / (p_h[b] + p_r[b] + eps);
            }
            let mut ratio_h = vec![1.0f32; nb];
            let mut ratio_r = vec![1.0f32; nb];
            for b in 0..nb {
                let ph_t = 10f32.powf(tract_db[b] / 10.0);
                let pr_t = 10f32.powf(noise_db[b] / 10.0);
                // band-ap periodicity is part of the reconstructed control state
                let _ap = aperiodicity[b];
                let rh = (ph_t / (p_h[b] + eps)).clamp(0.25, 4.0);
                let rr_ = (pr_t / (p_r[b] + eps)).clamp(0.25, 4.0);
                ratio_h[b] = if (rh - 1.0).abs() < 1e-5 { 1.0 } else { rh };
                ratio_r[b] = if (rr_ - 1.0).abs() < 1e-5 { 1.0 } else { rr_ };
            }
            for fi in 0..n_bins {
                let mut gh = 0.0f32;
                let mut gr = 0.0f32;
                for &(b, w) in &tbl.interp[fi] {
                    gh += w * ratio_h[b];
                    gr += w * ratio_r[b];
                }
                let gh = gh.clamp(0.25, 4.0).sqrt();
                let gr = gr.clamp(0.25, 4.0).sqrt();
                let re = h_re[fi] * gh + r_re[fi] * gr;
                let im = h_im[fi] * gh + r_im[fi] * gr;
                let idx = fi * t + ti;
                out_mag[idx] = (re * re + im * im).sqrt();
                out_ph[idx] = im.atan2(re);
            }
        }
        fast_phase_project(&out_mag, &out_ph, n_bins, t,
                           self.n_fft, self.hop, 1, 0.9, 12)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_htok(
        &self, tokens: &[u16], word_start: &[bool], syl_start: &[bool],
        tail_punct: &[u8], durs: &[usize], pitch_semi: f32, volume_db: f32,
        htok: &[f32],
    ) -> (Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>, Option<Vec<f32>>, Vec<f32>, Vec<f32>) {
        self.forward_with_htok_spk(tokens, word_start, syl_start, tail_punct, durs,
                                   pitch_semi, volume_db, htok, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_htok_spk(
        &self, tokens: &[u16], word_start: &[bool], syl_start: &[bool],
        tail_punct: &[u8], durs: &[usize], pitch_semi: f32, volume_db: f32,
        htok: &[f32], speaker_id: usize,
    ) -> (Vec<f32>, Vec<f32>, usize, Option<Vec<f32>>, Option<Vec<f32>>, Vec<f32>, Vec<f32>) {
        let n = tokens.len();
        let prof = std::env::var("TTS_PROFILE").is_ok();
        let mut tm = crate::time::Instant::now();
        let t: usize = durs.iter().sum();
        assert!(t > 0, "zero frames");
        // ── frame expansion ──
        let is_p: Vec<bool> = tokens.iter().map(|&x| (1..=10).contains(&x)).collect();
        let phone_idx: Vec<usize> = (0..n)
            .filter(|&i| (11..=308).contains(&tokens[i]))
            .collect();
        let last_p = phone_idx.last().copied().map(|x| x as isize).unwrap_or(-1);
        let mut dist_next = vec![0.0f32; n];
        {
            let mut next = n;
            for i in (0..n).rev() {
                if is_p[i] {
                    next = i;
                }
                dist_next[i] = if next < n { (next - i) as f32 } else { n as f32 };
                dist_next[i] /= n.max(1) as f32;
            }
        }
        let mut tok_tail = vec![false; n];
        for i in 0..n {
            let next_p = i + 1 < n && is_p[i + 1];
            tok_tail[i] = (11..=257).contains(&tokens[i])
                && (next_p || i as isize == last_p);
        }
        // word grouping
        let mut w_group = vec![-1i32; n];
        {
            let mut cur_w = -1i32;
            let mut prev_punct = false;
            for i in 0..n {
                if is_p[i] {
                    prev_punct = true;
                    continue;
                }
                if word_start[i] || cur_w < 0 || prev_punct {
                    cur_w += 1;
                }
                w_group[i] = cur_w;
                prev_punct = false;
            }
        }
        // tsyl
        let mut tsyl = vec![-1i32; n];
        {
            let mut cur_s = -1i32;
            for i in 0..n {
                if is_p[i] {
                    tsyl[i] = -1;
                } else {
                    if syl_start[i] || cur_s < 0 {
                        cur_s += 1;
                    }
                    tsyl[i] = cur_s;
                }
            }
        }
        let starts: Vec<usize> = {
            let mut v = vec![0usize; n];
            let mut acc = 0usize;
            for i in 0..n {
                v[i] = acc;
                acc += durs[i];
            }
            v
        };
        let ends: Vec<usize> = (0..n).map(|i| starts[i] + durs[i]).collect();
        let mut tok_idx = Vec::with_capacity(t);
        for i in 0..n {
            for _ in 0..durs[i] {
                tok_idx.push(i);
            }
        }
        let mut rel = vec![0.0f32; t];
        let mut logd = vec![0.0f32; t];
        let mut relu = vec![0.0f32; t];
        let mut dnp = vec![0.0f32; t];
        let mut fids = vec![0u16; t];
        let mut tail_frames = vec![0.0f32; t];
        let mut word_frames = vec![-1i32; t];
        let mut syl_frame = vec![-1i32; t];
        let mut tone_frame = vec![0u8; t];
        let mut final_frame = vec![0u8; t];
        let mut own_tone = vec![0u8; t];
        let mut syl_rel = vec![0.0f32; t];
        let mut prev_tone = vec![0u8; t];
        let mut next_tone = vec![0u8; t];
        let mut word_rel = vec![0.0f32; t];
        let mut word_ctx = vec![0.0f32; 3 * t];
        let _ = &mut syl_frame;
        let _ = &mut own_tone;
        // per-token frame features
        for i in 0..n {
            let di = durs[i];
            let a = starts[i];
            let b = ends[i];
            for ti in a..b {
                let off = (ti - a) as f32;
                rel[ti] = if di > 1 { off / (di as f32 - 1.0) } else { 0.0 };
                logd[ti] = (di as f32).ln_1p() / 5.0;
                relu[ti] = ti as f32 / (t.max(2) - 1) as f32;
                dnp[ti] = dist_next[i];
                fids[ti] = tokens[i];
                tail_frames[ti] = if tok_tail[i] { 1.0 } else { 0.0 };
                word_frames[ti] = w_group[i];
                syl_frame[ti] = tsyl[i];
                own_tone[ti] = self.ids.tone[tokens[i] as usize];
            }
        }
        let nsyl = tsyl.iter().copied().max().unwrap_or(-1) + 1;
        let nsyl = nsyl.max(0) as usize;
        if nsyl > 0 {
            let mut s_tone = vec![0u8; nsyl];
            let mut s_final = vec![0u8; nsyl];
            for i in 0..n {
                if tsyl[i] >= 0 {
                    let tt = self.ids.tone[tokens[i] as usize];
                    if tt > 0 {
                        let sid = tsyl[i] as usize;
                        s_tone[sid] = tt;
                        s_final[sid] = self.ids.final_[tokens[i] as usize];
                    }
                }
            }
            for ti in 0..t {
                let sid = tsyl[tok_idx[ti]];
                if sid >= 0 {
                    let sid = sid as usize;
                    tone_frame[ti] = s_tone[sid];
                    final_frame[ti] = s_final[sid];
                    let ts_clip = sid;
                    prev_tone[ti] = if ts_clip > 0 { s_tone[ts_clip - 1] } else { 0 };
                    next_tone[ti] = if ts_clip + 1 < nsyl { s_tone[ts_clip + 1] } else { 0 };
                }
            }
            for s_id in 0..nsyl {
                let mut first = None;
                let mut last = None;
                for i in 0..n {
                    if tsyl[i] == s_id as i32 {
                        if first.is_none() {
                            first = Some(i);
                        }
                        last = Some(i);
                    }
                }
                if let (Some(fi), Some(li)) = (first, last) {
                    let a0 = starts[fi];
                    let b0 = ends[li];
                    if b0 > a0 + 1 {
                        for ti in a0..b0 {
                            syl_rel[ti] = (ti - a0) as f32 / (b0 - a0 - 1) as f32;
                        }
                    }
                }
            }
        } else {
            for ti in 0..t {
                tone_frame[ti] = 0;
                final_frame[ti] = 0;
            }
        }
        // word relative positions / context
        let max_w = w_group.iter().copied().max().unwrap_or(-1);
        for wid in 0..=max_w {
            let mut first = None;
            let mut last = None;
            for i in 0..n {
                if w_group[i] == wid {
                    if first.is_none() {
                        first = Some(i);
                    }
                    last = Some(i);
                }
            }
            if let (Some(fi), Some(li)) = (first, last) {
                let a0 = starts[fi];
                let b0 = ends[li];
                let wlen_f = (b0 - a0).max(1) as f32;
                if b0 > a0 + 1 {
                    for ti in a0..b0 {
                        word_rel[ti] = (ti - a0) as f32 / (b0 - a0 - 1) as f32;
                    }
                }
                if b0 > a0 {
                    word_ctx[3 * a0] = 1.0;
                    word_ctx[3 * (b0 - 1) + 1] = 1.0;
                    let lv = wlen_f.ln_1p() / 5.0;
                    for ti in a0..b0 {
                        word_ctx[3 * ti + 2] = lv;
                    }
                }
            }
        }
        // frame_in
        let mut fin_in = vec![0.0f32; 196 * t];
        for c in 0..192 {
            for ti in 0..t {
                fin_in[c * t + ti] = htok[c * n + tok_idx[ti]];
            }
        }
        fin_in[192 * t..193 * t].copy_from_slice(&rel);
        fin_in[193 * t..194 * t].copy_from_slice(&logd);
        fin_in[194 * t..195 * t].copy_from_slice(&relu);
        fin_in[195 * t..196 * t].copy_from_slice(&dnp);
        let mut x = self.conv(
            "frame_in.weight", &fin_in, 196, t, 256, 3, 1, 1, 1,
        );
        if self.has_tensor("spk_frame_film.0.weight") {
            let nspk = self.shape("spk_frame_film.0.weight")[0];
            film_const_rows(&mut x, t, self.a("spk_frame_film.0.weight"), nspk, speaker_id);
        }
        if self.has_tensor("frame_bnd.inp.weight") {
            self.boundary_context_net(tokens, durs, &starts, &ends, &is_p, &mut x, t);
        }
        let frame_dils: &[usize] = if self.has_tensor("frame_trunk.4.pw1.weight") {
            &[1, 2, 4, 8, 16, 32]
        } else {
            &[1, 2, 4, 8]
        };
        let fla_dils = [1usize, 4];
        let mut fla_idx = 0usize;
        for (bi, dil) in frame_dils.iter().enumerate() {
            self.block(&mut x, 256, t, &format!("frame_trunk.{bi}"), *dil);
            let sk = format!("spk_frame_film.{}.weight", bi + 1);
            if self.has_tensor(&sk) {
                let nspk = self.shape(&sk)[0];
                film_const_rows(&mut x, t, self.a(&sk), nspk, speaker_id);
            }
            if bi == 3 && self.has_tensor(&format!("frame_la.{fla_idx}.dw.weight")) {
                self.gated_linear_attn_block(&mut x, 256, t, &format!("frame_la.{fla_idx}"),
                                             fla_dils[fla_idx.min(1)]);
                fla_idx += 1;
            }
        }
        while self.has_tensor(&format!("frame_la.{fla_idx}.dw.weight")) {
            self.gated_linear_attn_block(&mut x, 256, t, &format!("frame_la.{fla_idx}"),
                                         fla_dils[fla_idx.min(1)]);
            fla_idx += 1;
        }
        if prof { eprintln!("[prof] frame_trunk {:.2}ms", tm.elapsed().as_secs_f64() * 1000.0); tm = crate::time::Instant::now(); }
        // ── ProsodyHead ──
        let head3 = self.conv(
            "prosody.head3.weight", &x, 256, t, 3, 1, 0, 1, 1,
        );
        let (spk_pb0, spk_pb1, spk_pb2) = if self.has_tensor("spk_pros.weight") {
            let nspk = self.shape("spk_pros.weight")[0];
            if nspk > 0 {
                let sid = speaker_id.min(nspk - 1);
                let w = self.a("spk_pros.weight");
                (w[sid * 3], w[sid * 3 + 1], w[sid * 3 + 2])
            } else { (0.0, 0.0, 0.0) }
        } else { (0.0, 0.0, 0.0) };
        let mut loud = vec![0.0f32; t];
        let mut f_base = vec![0.0f32; t];
        let mut v_logit = vec![0.0f32; t];
        let mut v_prob = vec![0.0f32; t];
        for ti in 0..t {
            loud[ti] = head3[ti] + spk_pb0;
            f_base[ti] = head3[t + ti] + spk_pb1;
            v_logit[ti] = head3[2 * t + ti] + spk_pb2;
            v_prob[ti] = sigmoid(v_logit[ti]);
        }
        let hidden = 128usize;
        let mut h_in = x.clone();
        // syl_proj
        {
            let w = self.a("prosody.syl_proj.weight");
            let b = self.a("prosody.syl_proj.bias");
            for ti in 0..t {
                let v = syl_rel[ti];
                for c in 0..256 {
                    h_in[c * t + ti] += w[c] * v + b[c];
                }
            }
        }
        // previous/next tone embeddings
        {
            let ep = self.a("prosody.eprev_tone.weight");
            let en = self.a("prosody.enext_tone.weight");
            for ti in 0..t {
                let p = (prev_tone[ti] as usize).min(5);
                let nxt = (next_tone[ti] as usize).min(5);
                for c in 0..256 {
                    h_in[c * t + ti] += ep[p * 256 + c] + en[nxt * 256 + c];
                }
            }
        }
        // word_proj, word_ctx_proj
        {
            let w = self.a("prosody.word_proj.weight");
            let b = self.a("prosody.word_proj.bias");
            for ti in 0..t {
                let v = word_rel[ti];
                for c in 0..256 {
                    h_in[c * t + ti] += w[c] * v + b[c];
                }
            }
            let w = self.a("prosody.word_ctx_proj.weight");
            let b = self.a("prosody.word_ctx_proj.bias");
            for ti in 0..t {
                let f0 = word_ctx[3 * ti];
                let f1 = word_ctx[3 * ti + 1];
                let f2 = word_ctx[3 * ti + 2];
                for c in 0..256 {
                    h_in[c * t + ti] += w[c * 3] * f0 + w[c * 3 + 1] * f1 + w[c * 3 + 2] * f2 + b[c];
                }
            }
        }
        // z = [h_in + efinal(fin), etone(tone), rel_pos, v_prob]
        let mut z = vec![0.0f32; 290 * t];
        let efinal = self.a("prosody.efinal.weight");
        let etone = self.a("prosody.etone.weight");
        for ti in 0..t {
            let fin = final_frame[ti] as usize;
            let tone = (tone_frame[ti] as usize).min(5);
            for c in 0..256 {
                z[c * t + ti] = h_in[c * t + ti] + efinal[fin * 256 + c];
            }
            for c in 0..32 {
                z[(256 + c) * t + ti] = etone[tone * 32 + c];
            }
            z[288 * t + ti] = rel[ti];
            z[289 * t + ti] = v_prob[ti];
        }
        let mut z = self.conv(
            "prosody.inp.weight", &z, 290, t, hidden, 3, 1, 1, 1,
        );
        for (bi, dil) in [1usize, 4].iter().enumerate() {
            self.block(&mut z, hidden, t, &format!("prosody.blocks.{bi}"), *dil);
        }
        // zc = z + gproj(mean(z))
        let gw = self.a("prosody.gproj.weight");
        let gb = self.a("prosody.gproj.bias");
        let mut zmean = vec![0.0f32; hidden];
        for c in 0..hidden {
            let mut s = 0.0f32;
            for ti in 0..t {
                s += z[c * t + ti];
            }
            zmean[c] = s / t as f32;
        }
        let g = linear_frames(&zmean, 1, gw, gb, hidden, hidden);
        for c in 0..hidden {
            for ti in 0..t {
                z[c * t + ti] += g[c];
            }
        }
        let zc = z;
        let f_res = self.conv(
            "prosody.out.weight", &zc, hidden, t, 1, 1, 0, 1, 1,
        );
        let mut zr = zc.clone();
        for (bi, dil) in [1usize, 2, 4].iter().enumerate() {
            self.block(&mut zr, hidden, t, &format!("prosody.f0_blocks.{bi}"), *dil);
        }
        let f_res2 = self.conv(
            "prosody.f0_out.weight", &zr, hidden, t, 1, 1, 0, 1, 1,
        );
        // Loud/voicing residual refinement.
        if self.has_tensor("prosody.loud_out.weight") {
            let lv = self.conv("prosody.loud_out.weight", &zr, hidden, t, 2, 1, 0, 1, 1);
            for ti in 0..t {
                loud[ti] += lv[ti];
                v_logit[ti] += lv[t + ti];
                v_prob[ti] = sigmoid(v_logit[ti]);
            }
        }
        let f_final_bias = self.a("prosody.f0_final_bias");
        let basis_w = self.a("prosody.f0_basis");
        let basis_ft = self.a("prosody.f0_basis_ft");
        let basis_syl = self.a("prosody.f0_basis_syl");
        let basis_ft_syl = self.a("prosody.f0_basis_ft_syl");
        let basis = |tone: &[u8], fin: &[u8], srel: &[f32], bw: &[f32], bft: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; t];
            for ti in 0..t {
                let k = 5usize;
                let w = srel[ti].clamp(0.0, 1.0) * (k as f32 - 1.0);
                let i0 = (w.floor() as isize).clamp(0, (k - 2) as isize) as usize;
                let fr = w - i0 as f32;
                let tone_idx = (tone[ti] as usize).min(5);
                let fin_idx = fin[ti] as usize;
                let base_off = tone_idx * k;
                let ft_off = (fin_idx * 6 + tone_idx) * k;
                let get = |j: usize| -> f32 {
                    let mut v = bw[base_off + j];
                    if fin_idx > 0 {
                        v += bft[ft_off + j];
                    }
                    v
                };
                let lo = get(i0);
                let hi = get(i0 + 1);
                out[ti] = lo * (1.0 - fr) + hi * fr;
            }
            out
        };
        let b_tok = basis(&tone_frame, &final_frame, &syl_rel, basis_w, basis_ft);
        let b_syl = basis(&tone_frame, &final_frame, &syl_rel, basis_syl, basis_ft_syl);
        let mut logf0 = vec![0.0f32; t];
        for ti in 0..t {
            let fb = if final_frame[ti] > 0 {
                f_final_bias[final_frame[ti] as usize]
            } else {
                0.0
            };
            logf0[ti] = f_base[ti] + b_tok[ti] + b_syl[ti] + fb + f_res[ti] + f_res2[ti];
        }
        if pitch_semi != 0.0 {
            let add = pitch_semi * std::f32::consts::LN_2 / 12.0;
            for v in logf0.iter_mut() {
                *v += add;
            }
        }
        if volume_db != 0.0 {
            let add = volume_db / 20.0;
            for v in loud.iter_mut() {
                *v += add;
            }
        }
        // ── PR condition + voice smoothing ──
        let mut keep_pros = vec![0.0f32; t];
        let mut active_p = vec![0.0f32; t];
        let mut punct = vec![false; t];
        for ti in 0..t {
            punct[ti] = (1..=10).contains(&fids[ti]);
            keep_pros[ti] = if punct[ti] { 0.0 } else { 1.0 };
            active_p[ti] = sigmoid((loud[ti] - LOUD_ACTIVE) * 8.0);
        }
        let mut v_raw = vec![0.0f32; t];
        for ti in 0..t {
            v_raw[ti] = v_prob[ti] * active_p[ti] * keep_pros[ti];
        }
        let smooth3 = |z: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; t];
            for ti in 0..t {
                let zp = if ti > 0 { z[ti - 1] } else { 0.0 };
                let zn = if ti + 1 < t { z[ti + 1] } else { 0.0 };
                let num = 0.25 * zp + 0.5 * z[ti] + 0.25 * zn;
                let mp = if ti > 0 { 1.0f32 } else { 0.0 };
                let mn = if ti + 1 < t { 1.0f32 } else { 0.0 };
                let den = (0.25 * mp + 0.5 + 0.25 * mn).max(1e-6);
                out[ti] = num / den;
            }
            out
        };
        let v_sm_raw = smooth3(&v_raw);
        let mut v_prob_g = vec![0.0f32; t];
        let mut v_mask = vec![0.0f32; t];
        for ti in 0..t {
            v_prob_g[ti] = v_sm_raw[ti] * keep_pros[ti];
            v_mask[ti] = if keep_pros[ti] > 0.5 && v_prob_g[ti] > 0.5 { 1.0 } else { 0.0 };
        }
        // Keep voiced-frame F0 median within the per-speaker range (mirrors Python synth.py).
        // Speaker selection chooses the NV1 or NAN1 range even for single-expert models.
        {
            let ci = speaker_id.min(1);
            let ps = pitch_semi * std::f32::consts::LN_2 / 12.0;
            let lo = (F0_CAL_LO_HZ[ci] / 400.0).ln() + ps;
            let hi = (F0_CAL_HI_HZ[ci] / 400.0).ln() + ps;
            let mut vals: Vec<f32> = (0..t).filter(|&ti| v_mask[ti] > 0.5)
                .map(|ti| logf0[ti]).collect();
            if vals.len() >= 2 {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let n = vals.len();
                let med = if n % 2 == 1 { vals[n / 2] } else { 0.5 * (vals[n / 2 - 1] + vals[n / 2]) };
                let tgt = med.clamp(lo, hi);
                if tgt != med {
                    let delta = tgt - med;
                    for v in logf0.iter_mut() { *v += delta; }
                }
            }
        }
        let mut f0_cond = vec![0.0f32; t];
        for ti in 0..t {
            f0_cond[ti] = logf0[ti] * v_mask[ti];
        }
        if prof { eprintln!("[prof] prosody {:.2}ms", tm.elapsed().as_secs_f64() * 1000.0); tm = crate::time::Instant::now(); }
        P_FILM_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        // Inference-time loudness conditioning scale/bias (PR condition only;
        // the envelope gate keeps the unscaled loudness).
        let mut loud_cond = loud.clone();
        if (self.loud_calib_scale - 1.0).abs() > 1e-9 || self.loud_calib_bias.abs() > 1e-9 {
            for v in loud_cond.iter_mut() {
                *v = *v * self.loud_calib_scale + self.loud_calib_bias;
            }
        }
        let pr_cond = [loud_cond, f0_cond, v_prob_g.clone()];
        // ── AcousticDecoder ──
        // Optional latent prior consumes frame_trunk output; inference uses prior mean.
        let z_dim = if self.has_tensor("vae.prior_mu.weight") {
            self.shape("vae.prior_mu.weight")[0]
        } else { 0 };
        let zmu: Option<ScratchVec> = if z_dim > 0 && self.has_tensor("vae.prior_feat.weight") {
            let vhid = self.shape("vae.prior_feat.weight")[0];
            let mut pf = self.conv("vae.prior_feat.weight", &x, 256, t, vhid, 3, 1, 1, 1);
            gelu_slice(&mut pf);
            Some(self.conv("vae.prior_mu.weight", &pf, vhid, t, z_dim, 1, 0, 1, 1))
        } else {
            None
        };
        let mut dx = x; // frame_trunk output [256,T]
        {
            let w = self.a("decoder.pr_proj.weight"); // [256,3]
            let b = self.a("decoder.pr_proj.bias");
            for ti in 0..t {
                for c in 0..256 {
                    dx[c * t + ti] += w[c * 3] * pr_cond[0][ti]
                        + w[c * 3 + 1] * pr_cond[1][ti]
                        + w[c * 3 + 2] * pr_cond[2][ti]
                        + b[c];
                }
            }
        }
        let film = |x: &mut [f32], name: &str| {
            let w = self.a(&format!("decoder.pr_film.{name}.weight")); // [512,3]
            let b = self.a(&format!("decoder.pr_film.{name}.bias"));
            let spk_key = format!("decoder.spk_film.{name}.weight");
            let spk_opt = if self.has_tensor(&spk_key) {
                let nspk = self.shape(&spk_key)[0];
                if nspk > 0 { Some((self.a(&spk_key), nspk)) } else { None }
            } else { None };
            let p0 = &pr_cond[0];
            let p1 = &pr_cond[1];
            let p2 = &pr_cond[2];
            let apply_row = |c: usize, row: &mut [f32]| {
                let w0 = w[c * 3];
                let w1 = w[c * 3 + 1];
                let w2 = w[c * 3 + 2];
                let b0 = b[c];
                let idx = c + 256;
                let s0 = w[idx * 3];
                let s1 = w[idx * 3 + 1];
                let s2 = w[idx * 3 + 2];
                let bs = b[idx];
                let (pg, pb) = if let Some((sw, nspk)) = spk_opt {
                    let sid = speaker_id.min(nspk - 1);
                    let base = sid * 512;
                    (1.0 + tanh_pade_scalar(sw[base + c]), sw[base + 256 + c])
                } else { (1.0, 0.0) };
                film_row(row, p0, p1, p2, w0, w1, w2, b0, s0, s1, s2, bs, pg, pb);
            };
            if crate::threads::threads() > 1 && x.len() >= 8192 {
                use rayon::prelude::*;
                x.par_chunks_mut(t).enumerate().for_each(|(c, row)| apply_row(c, row));
            } else {
                for c in 0..(x.len() / t.max(1)) {
                    let row = &mut x[c * t..(c + 1) * t];
                    apply_row(c, row);
                }
            }
        };
        let tfilm = crate::time::Instant::now();
        film(&mut dx, "0");
        if prof { P_FILM_NS.fetch_add(tfilm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
        if let Some(zm) = zmu.as_ref() {
            let zf = self.conv("vae.z_film.weight", zm, z_dim, t, 2 * 256, 1, 0, 1, 1);
            for ti in 0..t {
                for c in 0..256 {
                    let idx = c * t + ti;
                    let sc = tanh_pade_scalar(zf[idx]);
                    let sh = zf[(256 + c) * t + ti];
                    dx[idx] = dx[idx] * (1.0 + sc) + sh;
                }
            }
        }
        let dec_dils: &[usize] = if self.has_tensor("decoder.blocks.12.pw1.weight") {
            &[1, 4, 1, 2, 1, 4, 1, 2, 4, 8, 1, 2, 16, 1, 2, 4]
        } else {
            &[1, 4, 1, 2, 1, 4, 1, 2, 4, 8, 1, 2]
        };
        let la_at = [1usize, 5, 9, 13];
        let la_dils = [1usize, 4, 1, 4];
        let mut la_idx = 0usize;
        for (bi, dil) in dec_dils.iter().enumerate() {
            self.block(&mut dx, 256, t, &format!("decoder.blocks.{bi}"), *dil);
            let tf = crate::time::Instant::now();
            film(&mut dx, &(bi + 1).to_string());
            if prof { P_FILM_NS.fetch_add(tf.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            if let Some(zm) = zmu.as_ref() {
                if bi == 8 && self.has_tensor("vae.z_mid.weight") {
                    let zmid = self.conv("vae.z_mid.weight", zm, z_dim, t, 256, 1, 0, 1, 1);
                    for i in 0..256 * t { dx[i] += zmid[i]; }
                }
            }
            if la_idx < la_at.len() && bi == la_at[la_idx]
                && self.has_tensor(&format!("decoder.la_blocks.{la_idx}.dw.weight"))
            {
                self.gated_linear_attn_block(&mut dx, 256, t,
                                             &format!("decoder.la_blocks.{la_idx}"),
                                             la_dils[la_idx]);
                la_idx += 1;
            }
        }
        if prof {
            let ms = |v: u64| v as f64 / 1e6;
            eprintln!("[prof]   dw={:.2} ln={:.2} pw1+gelu={:.2} (gelu={:.2}) pw2={:.2} film={:.2} q8prep={:.2}",
                      ms(P_DW_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(P_LN_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(P_PW1_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(P_GELU_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(P_PW2_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(P_FILM_NS.load(std::sync::atomic::Ordering::Relaxed)),
                      ms(crate::model::Q8_PREP_NS.load(std::sync::atomic::Ordering::Relaxed)));
        }
        if prof { eprintln!("[prof] decoder_blocks {:.2}ms", tm.elapsed().as_secs_f64() * 1000.0); tm = crate::time::Instant::now(); }
        let mut tp = crate::time::Instant::now();
        // 学习式静音/起音包络 gate 头（与 Python EnvelopeGateHead 同口径）：
        // logit = (loud - center) / exp(log_width) + 小残差 MLP(hidden, loud)。
        let gate = if self.has_tensor("decoder.gate_head.inp.weight") {
            let hid = self.shape("decoder.gate_head.inp.weight")[0];
            let loud_gate = &loud;
            let mut gin = vec![0.0f32; 257 * t];
            for c in 0..256 {
                gin[c * t..(c + 1) * t].copy_from_slice(&dx[c * t..(c + 1) * t]);
            }
            gin[256 * t..257 * t].copy_from_slice(&loud_gate[..t]);
            let mut gh = self.conv(
                "decoder.gate_head.inp.weight", &gin, 257, t, hid, 1, 0, 1, 1,
            );
            gelu_slice(&mut gh);
            let gl = self.conv(
                "decoder.gate_head.out.weight", &gh, hid, t, 1, 1, 0, 1, 1,
            );
            let center = self.a("decoder.gate_head.center")[0];
            let inv_w = (-self.a("decoder.gate_head.log_width")[0]).exp();
            let mut g = vec![0.0f32; t];
            for ti in 0..t {
                let base = (loud_gate[ti] - center) * inv_w;
                g[ti] = sigmoid(base + gl[ti]);
            }
            Some(g)
        } else {
            None
        };
        if prof { eprintln!("[prof]  gate {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
        // Low-band residual head input in Python is post-block decoder hidden h
        // (`x` in AcousticDecoder.forward_parts after pr_proj/FiLM/blocks/LA),
        // sampled every 2nd main frame.
        let lf_res = if self.has_tensor("decoder.lf_out.weight") {
            let j = t / 2 + 1;
            let mut xl = vec![0.0f32; 256 * j];
            for c in 0..256 {
                let row = &dx[c * t..(c + 1) * t];
                let out = &mut xl[c * j..(c + 1) * j];
                for jj in 0..j {
                    let src = 2 * jj;
                    if src < t {
                        out[jj] = row[src];
                    }
                }
            }
            let raw = self.conv(
                "decoder.lf_out.weight", &xl, 256, j, LF_N_BINS, 1, 0, 1, 1,
            );
            let wcv = lf_crossfade_weight();
            let mut lr = vec![0.0f32; LF_N_BINS * j];
            for f in 0..LF_N_BINS {
                let scale = wcv[f] * LF_RES_MAX;
                let row = &raw[f * j..(f + 1) * j];
                let out = &mut lr[f * j..(f + 1) * j];
                for jj in 0..j {
                    out[jj] = scale * row[jj].tanh();
                }
            }
            Some(lr)
        } else {
            None
        };
        if prof { eprintln!("[prof]  lf {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
        let is_mel = self.has_tensor("decoder.mel_head.hid1.weight");
        let (mut lm, mut ph): (Vec<f32>, Vec<f32>) = if is_mel {
            let (lm0, ph0) = self.mel_head_forward(&dx, &logf0, &v_prob_g, t);
            if prof {
                eprintln!("[prof]  mel_head {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0);
                tp = crate::time::Instant::now();
            }
            (lm0, ph0)
        } else {
            let od = 2 * self.n_bins;
            let base = self.conv(
                "decoder.out.weight", &dx, 256, t, od, 1, 0, 1, 1,
            );
            let mut hid = self.conv(
                "decoder.out_hid.weight", &dx, 256, t, 256, 1, 0, 1, 1,
            );
            gelu_slice(&mut hid);
            let extra = self.conv(
                "decoder.out2.weight", &hid, 256, t, od, 1, 0, 1, 1,
            );
            let mut hid2 = self.conv(
                "decoder.out_hid2.weight", &dx, 256, t, 512, 1, 0, 1, 1,
            );
            gelu_slice(&mut hid2);
            let mut mid2 = self.conv(
                "decoder.out_mid2.weight", &hid2, 512, t, 512, 1, 0, 1, 1,
            );
            gelu_slice(&mut mid2);
            let extra3 = self.conv(
                "decoder.out3.weight", &mid2, 512, t, od, 1, 0, 1, 1,
            );
            let mut out = vec![0.0f32; od * t];
            for i in 0..od * t {
                out[i] = base[i] + extra[i] + extra3[i];
            }
            if self.has_tensor("decoder.out4.weight") {
                let h3mid = self.shape("decoder.out_mid3.weight")[0];
                let mut hid3 = self.conv(
                    "decoder.out_hid3.weight", &dx, 256, t, h3mid, 1, 0, 1, 1,
                );
                gelu_slice(&mut hid3);
                let mut mid3 = self.conv(
                    "decoder.out_mid3.weight", &hid3, h3mid, t, h3mid, 1, 0, 1, 1,
                );
                gelu_slice(&mut mid3);
                let extra4 = self.conv(
                    "decoder.out4.weight", &mid3, h3mid, t, od, 1, 0, 1, 1,
                );
                for i in 0..od * t {
                    out[i] += extra4[i];
                }
            }
            let mut lm0 = out[0..self.n_bins * t].to_vec();
            let mut ph0 = out[self.n_bins * t..2 * self.n_bins * t].to_vec();
            if prof { eprintln!("[prof]  out_heads {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
            if self.has_tensor("decoder.spec_post.conv_in.weight") {
                self.spectral_post_net(&mut lm0, &mut ph0, self.n_bins, t);
            }
            if prof { eprintln!("[prof]  spec_post {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
            if self.has_tensor("decoder.freq_conv.conv_in.weight") {
                self.freq_context_net(&mut lm0, &mut ph0, self.n_bins, t);
            }
            if prof { eprintln!("[prof]  freq_conv {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
            if self.has_tensor("decoder.harm_gen.last.weight") {
                self.harmonic_gen_net(&mut lm0, &dx, &logf0, &v_prob_g, self.n_bins, t);
            }
            if prof { eprintln!("[prof]  harm_gen {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
            (lm0, ph0)
        };
        // Python order: mel_head (or legacy spec_post/freq_conv/harm) then phase_inc cumulative.
        if self.has_tensor("decoder.phase_inc.weight") {
            let pinc = self.conv(
                "decoder.phase_inc.weight", &dx, 256, t, self.n_bins, 1, 0, 1, 1,
            );
            for f in 0..self.n_bins {
                let mut acc = 0.0f32;
                let row = &mut ph[f * t..(f + 1) * t];
                for ti in 0..t {
                    acc += pinc[f * t + ti];
                    row[ti] += acc;
                }
            }
        }
        if prof { eprintln!("[prof]  phase_inc {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
        // mel 分支没有 1025 域 PhaseRefineNet（由 hidden 域 mel_phase_res 替代）。
        if !is_mel && self.has_tensor("decoder.phase_refine.conv_in.weight") {
            self.phase_refine_net(&mut lm, &mut ph, self.n_bins, t);
        }
        if prof { eprintln!("[prof]  phase_refine {:.2}ms", tp.elapsed().as_secs_f64() * 1000.0); tp = crate::time::Instant::now(); }
        if self.has_tensor("decoder.phase_gen.conv_in.weight") {
            self.phase_gen_net(&lm, &mut ph, self.n_bins, t);
        }
        // 说话人输出频谱 FiLM：与 Python AcousticDecoder.forward_parts 同口径
        // （spec_post/freq_conv/phase_inc/phase_refine 之后逐 bin 缩放+偏置）。
        if self.has_tensor("decoder.spk_out_film.weight") {
            let sw = self.shape("decoder.spk_out_film.weight");
            if sw.len() == 2 && sw[1] == 2 * self.n_bins && sw[0] > 0 {
                let sid = speaker_id.min(sw[0] - 1);
                let base = sid * 2 * self.n_bins;
                let w = self.a("decoder.spk_out_film.weight");
                for f in 0..self.n_bins {
                    let g = w[base + f];
                    let b = w[base + self.n_bins + f];
                    let sc = 1.0f32 + g.tanh();
                    for ti in 0..t {
                        let i = f * t + ti;
                        lm[i] = lm[i] * sc + b;
                    }
                }
            }
        }
        if prof { eprintln!("[prof] decoder_heads {:.2}ms", tm.elapsed().as_secs_f64() * 1000.0); }
        if self.ss_gate_db > 0.0 {
            let atten = self.ss_gate_db * std::f32::consts::LN_10 / 20.0;
            for ti in 0..t {
                let vv = v_prob_g[ti].clamp(0.0, 1.0);
                if vv <= 0.0 { continue; }
                let f0 = (400.0 * pr_cond[1][ti].exp()).clamp(60.0, 480.0);
                for f in 0..self.n_bins {
                    let freq = f as f32 * SR as f32 / self.n_fft as f32;
                    let band = sigmoid((freq - self.ss_lo) / 120.0)
                        * sigmoid((self.ss_hi - freq) / 120.0);
                    if band <= 1e-6 { continue; }
                    let r = freq / f0;
                    let dk = (r - r.round()).abs();
                    let q = (dk - 0.5) / 0.16;
                    let wv = (-0.5 * q * q).exp();
                    lm[f * t + ti] -= atten * wv * band * vv;
                }
            }
        }
        (lm, ph, t, lf_res, gate,
         pr_cond[1].clone(), pr_cond[2].clone())
    }

    /// Frequency-axis residual conv stack (FreqContextNet).
    fn freq_context_net(&self, lm: &mut [f32], ph: &mut [f32], n_bins: usize, t: usize) {
        self.freq_context_net_prefix("decoder.freq_conv", lm, ph, n_bins, t);
    }

    fn freq_context_net_prefix(&self, prefix: &str, lm: &mut [f32], ph: &mut [f32],
                               n_bins: usize, t: usize) {
        let ws = self.shape(&format!("{prefix}.conv_in.weight"));
        if ws.len() != 4 || t == 0 {
            return;
        }
        let hid = ws[0];
        let ft = n_bins * t;
        let mut inp = vec![0.0f32; 3 * ft];
        for i in 0..ft {
            inp[i] = lm[i].clamp(-8.0, 5.0);
            inp[ft + i] = ph[i].cos();
            inp[2 * ft + i] = ph[i].sin();
        }
        let prof = std::env::var("TTS_PROFILE").is_ok();
        let w_in = self.a(&format!("{prefix}.conv_in.weight"));
        let b_in = self.a(&format!("{prefix}.conv_in.bias"));
        let t0 = crate::time::Instant::now();
        let mut x = conv1x1_tiled(&inp, 3, ft, w_in, b_in, hid);
        if prof { eprintln!("[prof]    freq_in {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0); }
        let mut bi = 0usize;
        while self.has_tensor(&format!("{prefix}.blocks.{bi}.dw.weight")) {
            let p = format!("{prefix}.blocks.{bi}");
            let dws = self.shape(&format!("{p}.dw.weight"));
            let kf = dws[2];
            let kt = dws[3];
            let dil_f = 1usize << bi;
            let t1 = crate::time::Instant::now();
            let dw = depthwise_conv2d_freq_time(
                &x, hid, n_bins, t,
                self.a(&format!("{p}.dw.weight")), self.a(&format!("{p}.dw.bias")),
                kf, kt, dil_f,
            );
            if prof { eprintln!("[prof]    freq_dw{bi} {:.2}ms", t1.elapsed().as_secs_f64() * 1000.0); }
            let i1 = crate::time::Instant::now();
            let h1 = dw;
            let mid = self.shape(&format!("{p}.pw1.weight"))[0];
            let pw1w = self.a(&format!("{p}.pw1.weight"));
            let pw1b = self.a(&format!("{p}.pw1.bias"));
            let pw2w = self.a(&format!("{p}.pw2.weight"));
            let pw2b = self.a(&format!("{p}.pw2.bias"));
            pw1_gelu_pw2_residual(&h1, &mut x, hid, mid, ft, pw1w, pw1b, pw2w, pw2b);
            if prof { eprintln!("[prof]    freq_pw{bi}_gelu {:.2}ms", i1.elapsed().as_secs_f64() * 1000.0); }
            bi += 1;
        }
        let ow = self.a(&format!("{prefix}.out.weight"));
        let ob = self.a(&format!("{prefix}.out.bias"));
        let t3 = crate::time::Instant::now();
        let o = conv1x1_tiled(&x, hid, ft, ow, ob, 2);
        for i in 0..ft {
            lm[i] += o[i];
            ph[i] += o[ft + i];
        }
        if prof { eprintln!("[prof]    freq_out {:.2}ms", t3.elapsed().as_secs_f64() * 1000.0); }
    }

    /// 纯 mel 瓶颈头（MelBottleneckHead）：
    /// hidden → mel [M,T] → (mel_spec_post + mel_freq_conv + harmonic mel extra +
    /// mel_phase_res) → logmag/phase [1025,T]. Matches `aultts/mel_bottleneck.py`.
    fn mel_head_forward(
        &self, hidden: &[f32], logf0: &[f32], voicing: &[f32], t: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let ch = 256usize;
        let x = &hidden[..ch * t];
        let mut h1 = self.conv(
            "decoder.mel_head.hid1.weight", x, ch, t, ch, 1, 0, 1, 1,
        );
        gelu_slice(&mut h1);
        let mut h2 = self.conv(
            "decoder.mel_head.hid2.weight", x, ch, t, 2 * ch, 1, 0, 1, 1,
        );
        gelu_slice(&mut h2);
        let mut h3 = self.conv(
            "decoder.mel_head.mid2.weight", &h2, 2 * ch, t, 2 * ch, 1, 0, 1, 1,
        );
        gelu_slice(&mut h3);
        let n_mels = self.shape("decoder.mel_head.mel_out1.weight")[0];
        let mut mel = self.conv(
            "decoder.mel_head.mel_out1.weight", x, ch, t, n_mels, 1, 0, 1, 1,
        );
        let m2 = self.conv(
            "decoder.mel_head.mel_out2.weight", &h1, ch, t, n_mels, 1, 0, 1, 1,
        );
        let m3 = self.conv(
            "decoder.mel_head.mel_out3.weight", &h3, 2 * ch, t, n_mels, 1, 0, 1, 1,
        );
        for i in 0..n_mels * t {
            mel[i] += m2[i] + m3[i];
        }
        if self.has_tensor("decoder.mel_head.mel_spec_post.conv_in.weight") {
            self.mel_spec_post_net(&mut mel, n_mels, t);
        }
        if self.has_tensor("decoder.mel_head.mel_freq_conv.conv_in.weight") {
            self.mel_freq_context_net(&mut mel, n_mels, t);
        }
        if self.has_tensor("decoder.harm_gen.last.weight") {
            self.harmonic_gen_net_mel(&mut mel, x, logf0, voicing, n_mels, self.n_bins, t);
        }
        if self.has_tensor("decoder.mel_head.mel_unet.enc0.0.dw.weight") {
            let prof = std::env::var("TTS_PROFILE").is_ok();
            let t0 = crate::time::Instant::now();
            self.mel_unet_refine(&mut mel, n_mels, t);
            if prof { eprintln!("[prof]    mel_unet {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0); }
        }
        let mut dph: Option<Vec<f32>> = None;
        if self.has_tensor("decoder.mel_head.mel_phase_res.inp.weight") {
            let hid = self.shape("decoder.mel_head.mel_phase_res.inp.weight")[0];
            let mut rh = self.conv(
                "decoder.mel_head.mel_phase_res.inp.weight", x, ch, t, hid, 1, 0, 1, 1,
            );
            gelu_slice(&mut rh);
            let mut rh2 = self.conv(
                "decoder.mel_head.mel_phase_res.dw.weight", &rh, hid, t, hid, 5, 2, 1, hid,
            );
            gelu_slice(&mut rh2);
            let dmel = self.conv_nobias(
                "decoder.mel_head.mel_phase_res.out_mel.weight", &rh2, hid, t, n_mels, 1, 0, 1, 1,
            );
            for i in 0..n_mels * t {
                mel[i] += dmel[i];
            }
            let dp = self.conv_nobias(
                "decoder.mel_head.mel_phase_res.out_phase.weight", &rh2, hid, t,
                self.n_bins, 1, 0, 1, 1,
            );
            dph = Some(dp.to_vec());
        }
        let dec_dim = self.shape("decoder.mel_head.dec_in.weight")[0];
        let mut md = mel.clone();
        gelu_slice(&mut md);
        let mut z = self.conv(
            "decoder.mel_head.dec_in.weight", &md, n_mels, t, dec_dim, 1, 0, 1, 1,
        );
        gelu_slice(&mut z);
        let mut z2 = self.conv(
            "decoder.mel_head.dec_block.weight", &z, dec_dim, t, dec_dim, 5, 2, 1, 1,
        );
        gelu_slice(&mut z2);
        let mut lm = self.conv(
            "decoder.mel_head.lm_linear.weight", &mel, n_mels, t, self.n_bins, 1, 0, 1, 1,
        );
        let lres = self.conv(
            "decoder.mel_head.lm_res.weight", &z2, dec_dim, t, self.n_bins, 1, 0, 1, 1,
        );
        for i in 0..self.n_bins * t {
            lm[i] += lres[i];
        }
        if self.has_tensor("decoder.mel_head.dr1_in.weight") {
            let r = self.shape("decoder.mel_head.dr1_in.weight")[0];
            let a = self.conv(
                "decoder.mel_head.dr1_in.weight", x, ch, t, r, 1, 0, 1, 1,
            );
            let o = self.conv(
                "decoder.mel_head.dr1_out.weight", &a, r, t, self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                lm[i] += o[i];
            }
        }
        if self.has_tensor("decoder.mel_head.dr2_in.weight") {
            let r = self.shape("decoder.mel_head.dr2_in.weight")[0];
            let a = self.conv(
                "decoder.mel_head.dr2_in.weight", &h1, ch, t, r, 1, 0, 1, 1,
            );
            let o = self.conv(
                "decoder.mel_head.dr2_out.weight", &a, r, t, self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                lm[i] += o[i];
            }
        }
        if self.has_tensor("decoder.mel_head.dr3_in.weight") {
            let r = self.shape("decoder.mel_head.dr3_in.weight")[0];
            let a = self.conv(
                "decoder.mel_head.dr3_in.weight", &h3, 2 * ch, t, r, 1, 0, 1, 1,
            );
            let o = self.conv(
                "decoder.mel_head.dr3_out.weight", &a, r, t, self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                lm[i] += o[i];
            }
        }
        // Optional parallel mel detail decoders:
        // dec2: gelu(dec2_in(gelu(mel))) -> +gelu(b1) -> +gelu(b2) -> dec2_out
        if self.has_tensor("decoder.mel_head.dec2_in.weight") {
            let d2 = self.shape("decoder.mel_head.dec2_in.weight")[0];
            let kt = self.shape("decoder.mel_head.dec2_b1.weight")[2];
            let mut mdin = mel.clone();
            gelu_slice(&mut mdin);
            let mut q = self.conv(
                "decoder.mel_head.dec2_in.weight", &mdin, n_mels, t, d2, 1, 0, 1, 1,
            );
            gelu_slice(&mut q);
            let mut b1 = self.conv(
                "decoder.mel_head.dec2_b1.weight", &q, d2, t, d2, kt, kt / 2, 1, 1,
            );
            gelu_slice(&mut b1);
            for i in 0..d2 * t {
                q[i] += b1[i];
            }
            let mut b2 = self.conv(
                "decoder.mel_head.dec2_b2.weight", &q, d2, t, d2, kt,
                (kt / 2) * 2, 2, 1,
            );
            gelu_slice(&mut b2);
            for i in 0..d2 * t {
                q[i] += b2[i];
            }
            let o = self.conv(
                "decoder.mel_head.dec2_out.weight", &q, d2, t, self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                lm[i] += o[i];
            }
        }
        // dec3 second parallel detail decoder (dilation 1/3)
        if self.has_tensor("decoder.mel_head.dec3_in.weight") {
            let d3 = self.shape("decoder.mel_head.dec3_in.weight")[0];
            let kt = self.shape("decoder.mel_head.dec3_b1.weight")[2];
            let mut mdin = mel.clone();
            gelu_slice(&mut mdin);
            let mut q = self.conv(
                "decoder.mel_head.dec3_in.weight", &mdin, n_mels, t, d3, 1, 0, 1, 1,
            );
            gelu_slice(&mut q);
            let mut b1 = self.conv(
                "decoder.mel_head.dec3_b1.weight", &q, d3, t, d3, kt, kt / 2, 1, 1,
            );
            gelu_slice(&mut b1);
            for i in 0..d3 * t {
                q[i] += b1[i];
            }
            let mut b2 = self.conv(
                "decoder.mel_head.dec3_b2.weight", &q, d3, t, d3, kt,
                (kt / 2) * 3, 3, 1,
            );
            gelu_slice(&mut b2);
            for i in 0..d3 * t {
                q[i] += b2[i];
            }
            let o = self.conv(
                "decoder.mel_head.dec3_out.weight", &q, d3, t, self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                lm[i] += o[i];
            }
        }
        let mut ph = self.conv(
            "decoder.mel_head.phase_out1.weight", x, ch, t, self.n_bins, 1, 0, 1, 1,
        );
        let p2 = self.conv(
            "decoder.mel_head.phase_out2.weight", &h1, ch, t, self.n_bins, 1, 0, 1, 1,
        );
        let p3 = self.conv(
            "decoder.mel_head.phase_out3.weight", &h3, 2 * ch, t, self.n_bins, 1, 0, 1, 1,
        );
        for i in 0..self.n_bins * t {
            ph[i] += p2[i] + p3[i];
        }
        if let Some(dp) = dph {
            for i in 0..self.n_bins * t {
                ph[i] += dp[i];
            }
        }
        // Optional expanded hidden-domain phase residual.
        if self.has_tensor("decoder.mel_head.mel_phase_res2.inp.weight") {
            let hid = self.shape("decoder.mel_head.mel_phase_res2.inp.weight")[0];
            let kt = self.shape("decoder.mel_head.mel_phase_res2.dw1.weight")[2];
            let mut h = self.conv(
                "decoder.mel_head.mel_phase_res2.inp.weight", x, ch, t, hid, 1, 0, 1, 1,
            );
            gelu_slice(&mut h);
            let mut h1 = self.conv(
                "decoder.mel_head.mel_phase_res2.pw1.weight", &h, hid, t, hid, 1, 0, 1, 1,
            );
            gelu_slice(&mut h1);
            let mut d1 = self.conv(
                "decoder.mel_head.mel_phase_res2.dw1.weight", &h1, hid, t, hid, kt,
                kt / 2, 1, hid,
            );
            gelu_slice(&mut d1);
            for i in 0..hid * t {
                h1[i] += d1[i];
            }
            let mut h2 = self.conv(
                "decoder.mel_head.mel_phase_res2.pw2.weight", &h1, hid, t, hid, 1, 0, 1, 1,
            );
            gelu_slice(&mut h2);
            let mut d2 = self.conv(
                "decoder.mel_head.mel_phase_res2.dw2.weight", &h2, hid, t, hid, kt,
                (kt / 2) * 2, 2, hid,
            );
            gelu_slice(&mut d2);
            for i in 0..hid * t {
                h1[i] += d2[i];
            }
            let o = self.conv(
                "decoder.mel_head.mel_phase_res2.out_phase.weight", &h1, hid, t,
                self.n_bins, 1, 0, 1, 1,
            );
            for i in 0..self.n_bins * t {
                ph[i] += o[i];
            }
        }
        (lm.take(), ph.take())
    }

    /// MelSpectralPostNet: clamp mel → 2D conv(kf×kt)+GELU+1×1 残差 → deep
    /// MelFreqContextNet（1×1→blocks→1×1，残差加回 mel）。
    fn mel_spec_post_net(&self, mel: &mut [f32], f: usize, t: usize) {
        if f == 0 || t == 0 {
            return;
        }
        let prefix = "decoder.mel_head.mel_spec_post";
        let ws = self.shape(&format!("{prefix}.conv_in.weight"));
        if ws.len() != 4 {
            return;
        }
        let hid = ws[0];
        let cin = ws[1];
        let kf = ws[2];
        let kt = ws[3];
        assert_eq!(cin, 1, "mel_spec_post expects 1 input channel");
        let ft = f * t;
        let mut inp = vec![0.0f32; ft];
        for i in 0..ft {
            inp[i] = mel[i].clamp(-8.0, 5.0);
        }
        conv2d_conv_add(
            &inp, f, t, cin, hid, kf, kt,
            self.a(&format!("{prefix}.conv_in.weight")),
            self.a(&format!("{prefix}.conv_in.bias")),
            self.a(&format!("{prefix}.out.weight")),
            self.a(&format!("{prefix}.out.bias")),
            mel,
        );
        let dp = format!("{prefix}.deep");
        if !self.has_tensor(&format!("{dp}.conv_in.weight")) {
            return;
        }
        let dws = self.shape(&format!("{dp}.conv_in.weight"));
        let hid2 = dws[0];
        let mut inp2 = vec![0.0f32; ft];
        for i in 0..ft {
            inp2[i] = mel[i].clamp(-8.0, 5.0);
        }
        let mut x = conv1x1_tiled(
            &inp2, 1, ft,
            self.a(&format!("{dp}.conv_in.weight")),
            self.a(&format!("{dp}.conv_in.bias")),
            hid2,
        );
        let mut bi = 0usize;
        while self.has_tensor(&format!("{dp}.blocks.{bi}.dw.weight")) {
            let p = format!("{dp}.blocks.{bi}");
            let dws = self.shape(&format!("{p}.dw.weight"));
            let kf2 = dws[2];
            let kt2 = dws[3];
            let dil = 1usize << bi;
            let h1 = depthwise_conv2d_freq_time(
                &x, hid2, f, t,
                self.a(&format!("{p}.dw.weight")),
                self.a(&format!("{p}.dw.bias")),
                kf2, kt2, dil,
            );
            let mid = self.shape(&format!("{p}.pw1.weight"))[0];
            pw1_gelu_pw2_residual(
                &h1, &mut x, hid2, mid, ft,
                self.a(&format!("{p}.pw1.weight")),
                self.a(&format!("{p}.pw1.bias")),
                self.a(&format!("{p}.pw2.weight")),
                self.a(&format!("{p}.pw2.bias")),
            );
            bi += 1;
        }
        let o = conv1x1_tiled(
            &x, hid2, ft,
            self.a(&format!("{dp}.out.weight")),
            self.a(&format!("{dp}.out.bias")),
            1,
        );
        for i in 0..ft {
            mel[i] += o[i];
        }
    }

    /// MelFreqContextNet: clamp mel → 1×1→hid → n×[depthwise kf×3 dilation_f + GELU
    /// + pw1 GELU + pw2 + residual] → 1×1→1 残差加回 mel。
    fn mel_freq_context_net(&self, mel: &mut [f32], f: usize, t: usize) {
        if f == 0 || t == 0 {
            return;
        }
        let prefix = "decoder.mel_head.mel_freq_conv";
        let ws = self.shape(&format!("{prefix}.conv_in.weight"));
        if ws.len() != 4 {
            return;
        }
        let hid = ws[0];
        let ft = f * t;
        let mut inp = vec![0.0f32; ft];
        for i in 0..ft {
            inp[i] = mel[i].clamp(-8.0, 5.0);
        }
        let mut x = conv1x1_tiled(
            &inp, 1, ft,
            self.a(&format!("{prefix}.conv_in.weight")),
            self.a(&format!("{prefix}.conv_in.bias")),
            hid,
        );
        let mut bi = 0usize;
        while self.has_tensor(&format!("{prefix}.blocks.{bi}.dw.weight")) {
            let p = format!("{prefix}.blocks.{bi}");
            let dws = self.shape(&format!("{p}.dw.weight"));
            let kf = dws[2];
            let kt = dws[3];
            let dil = 1usize << bi;
            let h1 = depthwise_conv2d_freq_time(
                &x, hid, f, t,
                self.a(&format!("{p}.dw.weight")),
                self.a(&format!("{p}.dw.bias")),
                kf, kt, dil,
            );
            let mid = self.shape(&format!("{p}.pw1.weight"))[0];
            pw1_gelu_pw2_residual(
                &h1, &mut x, hid, mid, ft,
                self.a(&format!("{p}.pw1.weight")),
                self.a(&format!("{p}.pw1.bias")),
                self.a(&format!("{p}.pw2.weight")),
                self.a(&format!("{p}.pw2.bias")),
            );
            bi += 1;
        }
        let o = conv1x1_tiled(
            &x, hid, ft,
            self.a(&format!("{prefix}.out.weight")),
            self.a(&format!("{prefix}.out.bias")),
            1,
        );
        for i in 0..ft {
            mel[i] += o[i];
        }
    }

    /// MelUNetRefiner: lightweight depthwise-separable 2-level U-Net producing
    /// multiplicative mask (0,2) on linear mel magnitude (mask=2*sigmoid(logits)).
    fn mel_unet_block(
        &self, x: &[f32], cin: usize, cout: usize, f: usize, t: usize,
        prefix: &str, residual: bool, dil_f: usize,
    ) -> ScratchVec {
        let dw_w = self.a(&format!("{prefix}.dw.weight"));
        let dw_b = self.a(&format!("{prefix}.dw.bias"));
        let y = depthwise_conv2d_freq_time(
            x, cin, f, t, dw_w, dw_b, 3, 3, dil_f,
        );
        let pw_w = self.a(&format!("{prefix}.pw.weight"));
        let pw_b = self.a(&format!("{prefix}.pw.bias"));
        let ft = f * t;
        let mut out = if cin == 1 {
            // 1→C pointwise fast path (avoids generic chunk allocation/rayon overhead)
            let mut o = ScratchVec::uninit(cout * ft);
            for co in 0..cout {
                let wv = pw_w[co];
                let b = pw_b[co];
                let row = &mut o[co * ft..(co + 1) * ft];
                row.fill(b);
                if wv != 0.0 { axpy(row, &y, wv); }
            }
            o
        } else {
            conv1x1_tiled(&y, cin, ft, pw_w, pw_b, cout)
        };
        if residual && cin == cout {
            for i in 0..out.len() {
                out[i] += x[i];
            }
        }
        out
    }

    fn mel_unet_pool2d(x: &[f32], c: usize, f: usize, t: usize) -> (ScratchVec, usize, usize) {
        let fo = (f + 1) / 2;
        let to = (t + 1) / 2;
        let mut y = ScratchVec::uninit(c * fo * to);
        let do_ch = |ch: usize, dst: &mut [f32]| {
            let src = &x[ch * f * t..(ch + 1) * f * t];
            for fi in 0..fo {
                let f0 = fi * 2;
                let f1 = (f0 + 2).min(f);
                let nf = f1 - f0;
                for ti in 0..to {
                    let t0 = ti * 2;
                    let t1 = (t0 + 2).min(t);
                    let mut s = 0.0f32;
                    for ff in f0..f1 {
                        let r = &src[ff * t + t0..ff * t + t1];
                        for tt in 0..r.len() { s += r[tt]; }
                    }
                    let n = nf * (t1 - t0);
                    dst[fi * to + ti] = if n > 0 { s / n as f32 } else { 0.0 };
                }
            }
        };
        if crate::threads::threads() > 1 && c * fo * to >= 16384 {
            use rayon::prelude::*;
            y.par_chunks_mut(fo * to).enumerate().for_each(|(ch, dst)| do_ch(ch, dst));
        } else {
            for ch in 0..c {
                do_ch(ch, &mut y[ch * fo * to..(ch + 1) * fo * to]);
            }
        }
        (y, fo, to)
    }

    fn mel_unet_upsample_into(dst: &mut [f32], x: &[f32], c: usize, fi: usize, ti: usize,
                              fo: usize, to: usize) {
        if fo == 2 * fi && to == 2 * ti {
            // U-Net 主下采样是精确 2×，最近邻上采样直接 2×2 写，避免索引 gather。
            let do_ch = |ch: usize, dst: &mut [f32]| {
                let src = &x[ch * fi * ti..(ch + 1) * fi * ti];
                for sf in 0..fi {
                    let srow = &src[sf * ti..(sf + 1) * ti];
                    let base0 = 2 * sf * to;
                    let (d0, rest) = dst[base0..].split_at_mut(to);
                    let d0 = &mut d0[..to];
                    let d1 = &mut rest[..to];
                    for j in 0..ti {
                        let v = srow[j];
                        d0[2 * j] = v;
                        d0[2 * j + 1] = v;
                        d1[2 * j] = v;
                        d1[2 * j + 1] = v;
                    }
                }
            };
            if crate::threads::threads() > 1 && c * fo * to >= 16384 {
                use rayon::prelude::*;
                dst.par_chunks_mut(fo * to).enumerate().for_each(|(ch, d)| do_ch(ch, d));
            } else {
                for ch in 0..c {
                    do_ch(ch, &mut dst[ch * fo * to..(ch + 1) * fo * to]);
                }
            }
            return;
        }
        let sf: Vec<usize> = (0..fo).map(|ff| ((ff * fi) / fo).min(fi - 1)).collect();
        let st: Vec<usize> = (0..to).map(|tt| ((tt * ti) / to).min(ti - 1)).collect();
        let do_ch = |ch: usize, dst: &mut [f32]| {
            let src = &x[ch * fi * ti..(ch + 1) * fi * ti];
            for ff in 0..fo {
                let srow = &src[sf[ff] * ti..(sf[ff] + 1) * ti];
                let drow = &mut dst[ff * to..(ff + 1) * to];
                for tt in 0..to {
                    drow[tt] = srow[st[tt]];
                }
            }
        };
        if crate::threads::threads() > 1 && c * fo * to >= 16384 {
            use rayon::prelude::*;
            dst.par_chunks_mut(fo * to).enumerate().for_each(|(ch, d)| do_ch(ch, d));
        } else {
            for ch in 0..c {
                do_ch(ch, &mut dst[ch * fo * to..(ch + 1) * fo * to]);
            }
        }
    }

    fn mel_unet_conv3x3_out(&self, x: &[f32], cin: usize, f: usize, t: usize,
                            prefix: &str) -> ScratchVec {
        let w = self.a(&format!("{prefix}.weight"));
        let b = self.a(&format!("{prefix}.bias"))[0];
        let mut y = ScratchVec::uninit(f * t);
        let do_f = |fi: usize, dst: &mut [f32]| {
            dst.fill(b);
            for ch in 0..cin {
                let wc = ch * 9;
                for df in 0..3 {
                    let sf = fi as isize + df as isize - 1;
                    if sf < 0 || sf >= f as isize { continue; }
                    let sf = sf as usize;
                    let xrow = &x[ch * f * t + sf * t..ch * f * t + (sf + 1) * t];
                    for dt in 0..3 {
                        let wv = w[wc + df * 3 + dt];
                        if wv == 0.0 { continue; }
                        let off = dt as isize - 1;
                        if off == 0 {
                            axpy(dst, xrow, wv);
                        } else if off > 0 {
                            let o = off as usize;
                            if o < t { axpy(&mut dst[..t - o], &xrow[o..], wv); }
                        } else {
                            let o = (-off) as usize;
                            if o < t { axpy(&mut dst[o..], &xrow[..t - o], wv); }
                        }
                    }
                }
            }
        };
        if crate::threads::threads() > 1 && f * t >= 8192 && f >= 4 {
            use rayon::prelude::*;
            y.par_chunks_mut(t).enumerate().for_each(|(fi, dst)| do_f(fi, dst));
        } else {
            for fi in 0..f {
                do_f(fi, &mut y[fi * t..(fi + 1) * t]);
            }
        }
        y
    }

    fn mel_unet_refine(&self, mel: &mut [f32], f: usize, t: usize) {
        if f == 0 || t == 0 { return; }
        let pfx = "decoder.mel_head.mel_unet";
        let c0 = self.shape(&format!("{pfx}.enc0.0.pw.weight"))[0];
        let c1 = self.shape(&format!("{pfx}.enc1.0.pw.weight"))[0];
        let c2 = self.shape(&format!("{pfx}.bottleneck.0.pw.weight"))[0];
        let prof = std::env::var("TTS_PROFILE").is_ok();
        let tp = crate::time::Instant::now();
        // input: clamped log-mel [1, F, T]
        let mut inp = ScratchVec::uninit(f * t);
        for i in 0..f * t {
            inp[i] = mel[i].clamp(-8.0, 5.0);
        }
        let s0a = self.mel_unet_block(&inp, 1, c0, f, t, &format!("{pfx}.enc0.0"), false, 1);
        let s0b = self.mel_unet_block(&s0a, c0, c0, f, t, &format!("{pfx}.enc0.1"), true, 1);
        let s0 = if self.has_tensor(&format!("{pfx}.extra_enc0.dw.weight")) {
            self.mel_unet_block(&s0b, c0, c0, f, t, &format!("{pfx}.extra_enc0"), true, 2)
        } else { s0b };
        let (p0, f0, t0) = Self::mel_unet_pool2d(&s0, c0, f, t);
        if prof { eprintln!("[prof]      unet enc0 {:.2}ms", tp.elapsed().as_secs_f64()*1000.0); }
        let tp = crate::time::Instant::now();
        let s1a = self.mel_unet_block(&p0, c0, c1, f0, t0, &format!("{pfx}.enc1.0"), false, 1);
        let s1b = self.mel_unet_block(&s1a, c1, c1, f0, t0, &format!("{pfx}.enc1.1"), true, 1);
        let s1 = if self.has_tensor(&format!("{pfx}.extra_enc1.dw.weight")) {
            self.mel_unet_block(&s1b, c1, c1, f0, t0, &format!("{pfx}.extra_enc1"), true, 2)
        } else { s1b };
        let (p1, f1, t1) = Self::mel_unet_pool2d(&s1, c1, f0, t0);
        if prof { eprintln!("[prof]      unet enc1 {:.2}ms", tp.elapsed().as_secs_f64()*1000.0); }
        let tp = crate::time::Instant::now();
        let ba = self.mel_unet_block(&p1, c1, c2, f1, t1,
                                     &format!("{pfx}.bottleneck.0"), false, 1);
        let b0 = self.mel_unet_block(&ba, c2, c2, f1, t1,
                                     &format!("{pfx}.bottleneck.1"), true, 1);
        let b1 = if self.has_tensor(&format!("{pfx}.extra_bn2.dw.weight")) {
            self.mel_unet_block(&b0, c2, c2, f1, t1, &format!("{pfx}.extra_bn2"), true, 2)
        } else { b0 };
        let mut b = if self.has_tensor(&format!("{pfx}.extra_bn4.dw.weight")) {
            self.mel_unet_block(&b1, c2, c2, f1, t1, &format!("{pfx}.extra_bn4"), true, 4)
        } else { b1 };
        if self.has_tensor(&format!("{pfx}.bottleneck_wide.0.dw.weight")) {
            let wm = self.shape(&format!("{pfx}.bottleneck_wide.0.pw.weight"))[0];
            let w0 = self.mel_unet_block(&b, c2, wm, f1, t1,
                                         &format!("{pfx}.bottleneck_wide.0"), false, 1);
            let w1 = self.mel_unet_block(&w0, wm, wm, f1, t1,
                                         &format!("{pfx}.bottleneck_wide.1"), true, 1);
            let w2 = self.mel_unet_block(&w1, wm, c2, f1, t1,
                                         &format!("{pfx}.bottleneck_wide.2"), false, 1);
            for i in 0..b.len() { b[i] += w2[i]; }
        }
        let mut cat1 = ScratchVec::uninit((c2 + c1) * f0 * t0);
        let n1 = c2 * f0 * t0;
        Self::mel_unet_upsample_into(&mut cat1[..n1], &b, c2, f1, t1, f0, t0);
        cat1[n1..].copy_from_slice(&s1);
        let d1a = self.mel_unet_block(&cat1, c2 + c1, c1, f0, t0,
                                      &format!("{pfx}.dec1.0"), false, 1);
        let d1b = self.mel_unet_block(&d1a, c1, c1, f0, t0,
                                      &format!("{pfx}.dec1.1"), true, 1);
        let d1 = if self.has_tensor(&format!("{pfx}.extra_dec1.dw.weight")) {
            self.mel_unet_block(&d1b, c1, c1, f0, t0, &format!("{pfx}.extra_dec1"), true, 2)
        } else { d1b };
        if prof { eprintln!("[prof]      unet b+dec1 {:.2}ms", tp.elapsed().as_secs_f64()*1000.0); }
        let tp = crate::time::Instant::now();
        let tq = crate::time::Instant::now();
        let mut cat0 = ScratchVec::uninit((c1 + c0) * f * t);
        let n0 = c1 * f * t;
        Self::mel_unet_upsample_into(&mut cat0[..n0], &d1, c1, f0, t0, f, t);
        cat0[n0..].copy_from_slice(&s0);
        if prof { eprintln!("[prof]      unet u0 {:.2}ms", tq.elapsed().as_secs_f64()*1000.0); }
        let tq = crate::time::Instant::now();
        let d0a = self.mel_unet_block(&cat0, c1 + c0, c0, f, t,
                                      &format!("{pfx}.dec0.0"), false, 1);
        if prof { eprintln!("[prof]      unet d0.0 {:.2}ms", tq.elapsed().as_secs_f64()*1000.0); }
        let tq = crate::time::Instant::now();
        let d0b = self.mel_unet_block(&d0a, c0, c0, f, t,
                                     &format!("{pfx}.dec0.1"), true, 1);
        let d0 = if self.has_tensor(&format!("{pfx}.extra_dec0.dw.weight")) {
            self.mel_unet_block(&d0b, c0, c0, f, t, &format!("{pfx}.extra_dec0"), true, 2)
        } else { d0b };
        if prof { eprintln!("[prof]      unet d0.1 {:.2}ms", tq.elapsed().as_secs_f64()*1000.0); }
        let tq = crate::time::Instant::now();
        let logits = self.mel_unet_conv3x3_out(&d0, c0, f, t, &format!("{pfx}.out"));
        if prof { eprintln!("[prof]      unet outconv {:.2}ms", tq.elapsed().as_secs_f64()*1000.0); }
        let tq = crate::time::Instant::now();
        let apply = |mv: &mut [f32], lv: &[f32]| {
            for i in 0..mv.len() {
                let x = mv[i].clamp(-8.0, 5.0);
                let mag = (x.exp() - 1e-4).max(1e-8);
                let mask = 2.0 / (1.0 + (-lv[i]).exp());
                mv[i] = (mag * mask + 1e-4).ln();
            }
        };
        if crate::threads::threads() > 1 && f * t >= 4096 {
            use rayon::prelude::*;
            mel.par_chunks_mut(1024).zip(logits.par_chunks(1024))
                .for_each(|(mv, lv)| apply(mv, lv));
        } else {
            apply(mel, &logits);
        }
        if prof { eprintln!("[prof]      unet maskapply {:.2}ms", tq.elapsed().as_secs_f64()*1000.0); }
        if prof { eprintln!("[prof]      unet dec0+out {:.2}ms", tp.elapsed().as_secs_f64()*1000.0); }
    }

    /// 谐波梳 mel 域投影（Python `HarmonicGenerator.forward_mel`）：
    /// contrast[nb,T] → signed bins → ×(comb-0.2)×gate → M[n_mels,bins] 稀疏投影加到 mel。
    fn harmonic_gen_net_mel(
        &self, mel: &mut [f32], hidden: &[f32], logf0: &[f32], voicing: &[f32],
        n_mels: usize, n_bins: usize, t: usize,
    ) {
        if t == 0 || hidden.len() < 256 * t {
            return;
        }
        let Some(proj) = self.mel_proj.as_ref() else { return; };
        let mut h = hidden[..256 * t].to_vec();
        let mut bi = 0usize;
        while self.has_tensor(&format!("decoder.harm_gen.blocks.{bi}.inp.weight")) {
            let p = format!("decoder.harm_gen.blocks.{bi}");
            let hid = self.shape(&format!("{p}.inp.weight"))[0];
            let mut h0 = self.conv(&format!("{p}.inp.weight"), &h, 256, t, hid, 1, 0, 1, 1);
            gelu_slice(&mut h0);
            let mut h1 = self.conv(
                &format!("{p}.dw.weight"), &h0, hid, t, hid, 3, 1, 1, hid,
            );
            gelu_slice(&mut h1);
            let res = self.conv(&format!("{p}.out.weight"), &h1, hid, t, 256, 1, 0, 1, 1);
            for i in 0..256 * t {
                h[i] += res[i];
            }
            bi += 1;
        }
        let nb = self.shape("decoder.harm_gen.last.weight")[0];
        if nb == 0 {
            return;
        }
        let contrast = self.conv("decoder.harm_gen.last.weight", &h, 256, t, nb, 1, 0, 1, 1);
        let order = if self.has_tensor("decoder.harm_order_head.weight") {
            let n_ord = self.shape("decoder.harm_order_head.weight")[0];
            Some(self.conv(
                "decoder.harm_order_head.weight", hidden, 256, t, n_ord, 1, 0, 1, 1,
            ))
        } else {
            None
        };
        let n_ord = order.as_ref().map(|o| if t > 0 { o.len() / t } else { 0 }).unwrap_or(0);
        let lc0 = 100.0f32.ln();
        let lc1 = 12000.0f32.ln();
        let nfft = ((n_bins.saturating_sub(1)) * 2) as f32;
        let lc_of = |j: usize| -> f32 {
            if nb <= 1 {
                lc0
            } else {
                lc0 + (lc1 - lc0) * (j as f32) / (nb as f32 - 1.0)
            }
        };
        let mut blo = vec![0usize; n_bins];
        let mut bhi = vec![0usize; n_bins];
        let mut bw0 = vec![0.0f32; n_bins];
        let mut bw1 = vec![0.0f32; n_bins];
        for fi in 0..n_bins {
            let freq = fi as f32 * SR as f32 / nfft;
            let lf = freq.max(1.0).ln();
            let mut idx = 0usize;
            while idx < nb && lc_of(idx) < lf {
                idx += 1;
            }
            let lo = idx.saturating_sub(1).min(nb - 1);
            let hi = idx.min(nb - 1);
            let denom = (lc_of(hi) - lc_of(lo)).max(1e-6);
            let w = ((lf - lc_of(lo)) / denom).clamp(0.0, 1.0);
            blo[fi] = lo;
            bhi[fi] = hi;
            bw0[fi] = 1.0 - w;
            bw1[fi] = w;
        }
        let mut dbin = vec![0.0f32; n_bins];
        for ti in 0..t {
            let f0 = (400.0 * logf0[ti].clamp(-2.5, 1.0).exp()).clamp(60.0, 500.0);
            let gate = voicing[ti].clamp(0.0, 1.0);
            if gate == 0.0 {
                continue;
            }
            let sigma = (0.16 * f0).clamp(10.0, 38.0);
            for fi in 0..n_bins {
                let mut cb = bw0[fi] * contrast[blo[fi] * t + ti]
                    + bw1[fi] * contrast[bhi[fi] * t + ti];
                let freq = fi as f32 * SR as f32 / nfft;
                if let Some(o) = order.as_ref() {
                    let ko = (freq / f0).round_ties_even();
                    if ko >= 1.0 && ko <= n_ord as f32 {
                        cb += o[(ko as usize - 1) * t + ti];
                    }
                }
                let k = (freq / f0).round_ties_even().max(1.0);
                let dist = (freq - k * f0).abs();
                let comb = (-0.5 * (dist / sigma) * (dist / sigma)).exp();
                dbin[fi] = gate * cb * (comb - 0.2);
            }
            for (m, row) in proj.rows.iter().enumerate().take(n_mels) {
                let mut s = 0.0f32;
                for &(fi, w) in row {
                    s += w * dbin[fi];
                }
                mel[m * t + ti] += s;
            }
        }
    }

    /// 谐波梳发生器（F0/voicing 条件；残差 HarmonicResBlock + 32 log 频带 signed contrast）。
    fn harmonic_gen_net(&self, lm: &mut [f32], hidden: &[f32], logf0: &[f32],
                        voicing: &[f32], n_bins: usize, t: usize) {
        if t == 0 || hidden.len() < 256 * t {
            return;
        }
        let mut h = hidden[..256 * t].to_vec();
        let mut bi = 0usize;
        let prof = std::env::var("TTS_PROFILE").is_ok();
        while self.has_tensor(&format!("decoder.harm_gen.blocks.{bi}.inp.weight")) {
            let p = format!("decoder.harm_gen.blocks.{bi}");
            let hid = self.shape(&format!("{p}.inp.weight"))[0];
            let mut h0 = self.conv(&format!("{p}.inp.weight"), &h, 256, t, hid, 1, 0, 1, 1);
            gelu_slice(&mut h0);
            let mut h1 = self.conv(&format!("{p}.dw.weight"), &h0, hid, t, hid, 3, 1, 1, hid);
            gelu_slice(&mut h1);
            let res = self.conv(&format!("{p}.out.weight"), &h1, hid, t, 256, 1, 0, 1, 1);
            for i in 0..256 * t {
                h[i] += res[i];
            }
            bi += 1;
        }
        let nb = self.shape("decoder.harm_gen.last.weight")[0];
        if nb == 0 {
            return;
        }
        let contrast = self.conv("decoder.harm_gen.last.weight", &h, 256, t, nb, 1, 0, 1, 1);
        let order = if self.has_tensor("decoder.harm_order_head.weight") {
            let n_ord = self.shape("decoder.harm_order_head.weight")[0];
            Some(self.conv(
                "decoder.harm_order_head.weight", hidden, 256, t, n_ord, 1, 0, 1, 1,
            ))
        } else {
            None
        };
        let n_ord = order.as_ref().map(|o| if t > 0 { o.len() / t } else { 0 }).unwrap_or(0);
        let lc0 = 100.0f32.ln();
        let lc1 = 12000.0f32.ln();
        let nfft = ((n_bins.saturating_sub(1)) * 2) as f32;
        let lc_of = |j: usize| -> f32 {
            if nb <= 1 { lc0 } else { lc0 + (lc1 - lc0) * (j as f32) / (nb as f32 - 1.0) }
        };
        let mut blo = vec![0usize; n_bins];
        let mut bhi = vec![0usize; n_bins];
        let mut bw0 = vec![0.0f32; n_bins];
        let mut bw1 = vec![0.0f32; n_bins];
        for fi in 0..n_bins {
            let freq = fi as f32 * SR as f32 / nfft;
            let lf = freq.max(1.0).ln();
            let mut idx = 0usize;
            while idx < nb && lc_of(idx) < lf { idx += 1; }
            let lo = idx.saturating_sub(1).min(nb - 1);
            let hi = idx.min(nb - 1);
            let denom = (lc_of(hi) - lc_of(lo)).max(1e-6);
            let w = ((lf - lc_of(lo)) / denom).clamp(0.0, 1.0);
            blo[fi] = lo; bhi[fi] = hi;
            bw0[fi] = 1.0 - w; bw1[fi] = w;
        }
        let t0 = crate::time::Instant::now();
        for ti in 0..t {
            let f0 = (400.0 * logf0[ti].clamp(-2.5, 1.0).exp()).clamp(60.0, 500.0);
            let gate = voicing[ti].clamp(0.0, 1.0);
            if gate == 0.0 { continue; }
            let sigma = (0.16 * f0).clamp(10.0, 38.0);
            for fi in 0..n_bins {
                let mut cb = bw0[fi] * contrast[blo[fi] * t + ti]
                    + bw1[fi] * contrast[bhi[fi] * t + ti];
                let freq = fi as f32 * SR as f32 / nfft;
                if let Some(o) = order.as_ref() {
                    let ko = (freq / f0).round_ties_even();
                    if ko >= 1.0 && ko <= n_ord as f32 {
                        cb += o[(ko as usize - 1) * t + ti];
                    }
                }
                let k = (freq / f0).round_ties_even().max(1.0);
                let dist = (freq - k * f0).abs();
                let comb = (-0.5 * (dist / sigma) * (dist / sigma)).exp();
                lm[fi * t + ti] += gate * cb * (comb - 0.2);
            }
        }
        if prof { eprintln!("[prof]    harm_comb {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0); }
    }

    /// M2 2D spectral post-net: freq(k=7)×time(k=3) residual on (logmag, phase).
    /// Weights: conv_in [hid,3,kf,kt] + bias[hid], out 1x1 [2,hid,1,1] + bias[2].
    fn spectral_post_net(&self, lm: &mut [f32], ph: &mut [f32], n_bins: usize, t: usize) {
        let ws = self.shape("decoder.spec_post.conv_in.weight");
        if ws.len() != 4 {
            return;
        }
        let hid = ws[0];
        let cin = ws[1];
        let kf = ws[2];
        let kt = ws[3];
        assert_eq!(cin, 3, "spec_post expects 3 input channels");
        let win = self.a("decoder.spec_post.conv_in.weight");
        let bin = self.a("decoder.spec_post.conv_in.bias");
        let wout = self.a("decoder.spec_post.out.weight");
        let bout = self.a("decoder.spec_post.out.bias");
        let f = n_bins;
        let ft = f * t;
        let low_bins = low_smooth_bins(n_bins);
        let orig_lm = lm[..low_bins * t].to_vec();
        let orig_ph = ph[..low_bins * t].to_vec();
        let mut inp = vec![0.0f32; 3 * ft];
        for i in 0..ft {
            inp[i] = lm[i].clamp(-8.0, 5.0);
            inp[ft + i] = ph[i].cos();
            inp[2 * ft + i] = ph[i].sin();
        }
        conv2d_post_fused(&inp, f, t, cin, hid, kf, kt, win, bin, wout, bout, lm, ph);
        if self.has_tensor("decoder.spec_post.deep.conv_in.weight") {
            self.freq_context_net_prefix("decoder.spec_post.deep", lm, ph, n_bins, t);
        }
        smooth_lowband_delta_temporal(&orig_lm, &orig_ph, lm, ph, low_bins, t);
    }

    /// Phase refinement module using adjacent-frame phase consistency features.
    fn phase_refine_net(&self, lm: &mut [f32], ph: &mut [f32], n_bins: usize, t: usize) {
        let ws = self.shape("decoder.phase_refine.conv_in.weight");
        if ws.len() != 4 {
            return;
        }
        let hid = ws[0];
        let cin = ws[1];
        let kf = ws[2];
        let kt = ws[3];
        assert_eq!(cin, 5, "phase_refine expects 5 input channels");
        let win = self.a("decoder.phase_refine.conv_in.weight");
        let bin = self.a("decoder.phase_refine.conv_in.bias");
        let wout = self.a("decoder.phase_refine.out.weight");
        let bout = self.a("decoder.phase_refine.out.bias");
        let f = n_bins;
        let ft = f * t;
        let low_bins = low_smooth_bins(n_bins);
        let orig_lm = lm[..low_bins * t].to_vec();
        let orig_ph = ph[..low_bins * t].to_vec();
        let mut inp = vec![0.0f32; 5 * ft];
        for i in 0..ft {
            inp[i] = lm[i].clamp(-8.0, 5.0);
            inp[ft + i] = ph[i].cos();
            inp[2 * ft + i] = ph[i].sin();
        }
        for fi in 0..f {
            let base = fi * t;
            inp[3 * ft + base] = 1.0f32;
            for ti in 1..t {
                let idx = base + ti;
                let p = idx - 1;
                let c = inp[ft + idx];
                let s = inp[2 * ft + idx];
                let cp = inp[ft + p];
                let sp = inp[2 * ft + p];
                inp[3 * ft + idx] = c * cp + s * sp;
                inp[4 * ft + idx] = s * cp - c * sp;
            }
        }
        conv2d_post_fused(&inp, f, t, cin, hid, kf, kt, win, bin, wout, bout, lm, ph);
        if self.has_tensor("decoder.phase_refine.deep.conv_in.weight") {
            self.freq_context_net_prefix("decoder.phase_refine.deep", lm, ph, n_bins, t);
        }
        smooth_lowband_delta_temporal(&orig_lm, &orig_ph, lm, ph, low_bins, t);
    }

    /// Lightweight phase generator: accumulates phase increments over time.
    fn phase_gen_net(&self, lm: &[f32], ph: &mut [f32], f: usize, t: usize) {
        let ws = self.shape("decoder.phase_gen.conv_in.weight");
        if ws.len() != 4 || t == 0 {
            return;
        }
        let hid = ws[0];
        let ft = f * t;
        let mut inp = vec![0.0f32; 5 * ft];
        for i in 0..ft {
            inp[i] = lm[i].clamp(-8.0, 5.0);
            inp[ft + i] = ph[i].cos();
            inp[2 * ft + i] = ph[i].sin();
        }
        for fi in 0..f {
            for ti in 0..t {
                let idx = fi * t + ti;
                let (cc, ss) = if t > 1 && ti > 0 {
                    let p = fi * t + ti - 1;
                    let (c, s) = (ph[idx].cos(), ph[idx].sin());
                    let (cp, sp) = (ph[p].cos(), ph[p].sin());
                    (c * cp + s * sp, s * cp - c * sp)
                } else {
                    (1.0f32, 0.0f32)
                };
                inp[3 * ft + idx] = cc;
                inp[4 * ft + idx] = ss;
            }
        }
        let w_in = self.a("decoder.phase_gen.conv_in.weight");
        let b_in = self.a("decoder.phase_gen.conv_in.bias");
        let mut h0 = conv1x1_tiled(&inp, 5, ft, w_in, b_in, hid);
        gelu_slice(&mut h0);
        let dws = self.shape("decoder.phase_gen.dw.weight");
        let kf = dws[2];
        let kt = dws[3];
        let h1 = depthwise_conv2d_freq_time(
            &h0, hid, f, t,
            self.a("decoder.phase_gen.dw.weight"), self.a("decoder.phase_gen.dw.bias"),
            kf, kt, 1,
        );
        let mut h2 = conv1x1_tiled(
            &h1, hid, ft,
            self.a("decoder.phase_gen.pw.weight"), self.a("decoder.phase_gen.pw.bias"), hid,
        );
        gelu_slice(&mut h2);
        let dinc = conv1x1_tiled(
            &h2, hid, ft,
            self.a("decoder.phase_gen.out.weight"), self.a("decoder.phase_gen.out.bias"), 1,
        );
        for fi in 0..f {
            let mut acc = 0.0f32;
            let row = fi * t;
            for ti in 0..t {
                acc += 4.0f32 * dinc[row + ti];
                ph[row + ti] += acc;
            }
        }
    }

    /// Fixed punctuation pause table in milliseconds (matches Python punct_dur.py).
    /// Brackets/quotes and trailing sentence-final punctuation use 0 frames.
    const PUNCT_MS: [u32; 11] = [0, 256, 128, 128, 0, 0, 128, 256, 256, 128, 256];

    fn punct_frames(&self, tok: usize) -> usize {
        let ms = *Self::PUNCT_MS.get(tok).unwrap_or(&0) as f32;
        if ms <= 0.0 {
            return 0;
        }
        let frame_ms = 1000.0 * self.hop as f32 / SR as f32;
        (ms / frame_ms).round() as usize
    }

    /// Maximum single-phone duration in frames (~299 ms).
    fn max_phone_frames(&self) -> usize {
        ((14.0 * 512.0 / self.hop as f32).round() as usize).max(1)
    }

    /// 合成波形：tokens/时长 -> logmag/phase -> iSTFT -> 归一化 wav（含 12 帧边缘）。
    pub fn synth_from_tokens(
        &self, tokens: &[u16], word_start: &[bool], syl_start: &[bool], tail_punct: &[u8],
        voice: &str,
    ) -> Vec<f32> {
        self.synth_from_tokens_spk(tokens, word_start, syl_start, tail_punct, voice, 0)
    }

    pub fn synth_from_tokens_spk(
        &self, tokens: &[u16], word_start: &[bool], syl_start: &[bool], tail_punct: &[u8],
        voice: &str, speaker_id: usize,
    ) -> Vec<f32> {
        let prof = std::env::var("TTS_PROFILE").is_ok();
        let t0 = crate::time::Instant::now();
        // 专家权重按 n_experts 截断；row table 内部各自截断；F0 校正保留原始音色 ID
        let sid = speaker_id.min(self.n_experts.saturating_sub(1));
        self.expert_sid.store(sid, std::sync::atomic::Ordering::Relaxed);
        let (htok, dur_log) = self.encode_tokens(tokens, word_start, syl_start, tail_punct,
                                                 speaker_id);
        if prof { eprintln!("[prof] encode_tokens {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0); }
        let mut durs = Vec::with_capacity(tokens.len());
        let last_nonpunct = tokens.iter().rposition(|&t| !(1..=10).contains(&t));
        for (i, &v) in dur_log.iter().enumerate() {
            let x = v.clamp(-5.0, 5.0);
            let mut d = (x.exp_m1()).max(0.0).round_ties_even() as usize;
            let punct = (1..=10).contains(&tokens[i]);
            if punct {
                // Trailing sentence-final punctuation stays at 0 frames.
                let trailing = last_nonpunct.map_or(true, |lp| i > lp);
                d = if trailing { 0 } else { self.punct_frames(tokens[i] as usize) };
            } else {
                // 短音素保护：与 Python frontend.floor_phone_durations 一致
                let nm = self.ids.names.get(tokens[i] as usize).map(String::as_str).unwrap_or("");
                // Scale minimum phone frames to the current hop size.
                let scale = 512.0 / self.hop as f32;
                let floor_base = match nm {
                    "zh_p" => 2, "zh_t" => 2, "zh_k" => 3, "zh_q" => 3,
                    "zh_x" => 3, "zh_ch" => 3, "zh_sh" => 3, "zh_c" => 2,
                    _ => 1,
                };
                let floor = if floor_base > 1 {
                    ((floor_base as f32 * scale).round() as usize).max(1)
                } else { 1 };
                if d < floor {
                    d = floor;
                }
                // 单音素硬上限：与 Python cap_phone_durations 一致
                let max_frames = self.max_phone_frames();
                if (11..=308).contains(&tokens[i]) && d > max_frames {
                    d = max_frames;
                }
            }
            durs.push(d);
        }
        let t1 = crate::time::Instant::now();
        let (mut lm, ph, t, mut lf_res, gate, ss_f0, ss_v) = self.forward_with_htok_spk(
            tokens, word_start, syl_start, tail_punct, &durs, 0.0, 0.0, &htok,
            speaker_id,
        );
        let has_gate = gate.is_some();
        // 有学习式 gate 时不再把标点帧 logmag 硬置地板（门控由模型预测连续包络完成）；
        // Fallback when the checkpoint has no learned gate.
        let mut punct_frames = vec![false; t];
        {
            let mut acc = 0usize;
            for (i, &tok) in tokens.iter().enumerate() {
                let d = *durs.get(i).unwrap_or(&0);
                if (1..=10).contains(&tok) {
                    for ti in acc..(acc + d).min(t) {
                        punct_frames[ti] = true;
                        if !has_gate {
                            for f in 0..self.n_bins {
                                lm[f * t + ti] = -8.0;
                            }
                        }
                    }
                }
                acc += d;
            }
        }
        // Python synth.py: lf_res[:, :, :T//2+1] scaled by gate[:, ::2]（无 gate 则旧标点 mask）。
        if let Some(lr) = lf_res.as_mut() {
            let jr = lr.len() / LF_N_BINS;
            for j in 0..jr {
                let ti = 2 * j;
                if let Some(g) = gate.as_ref() {
                    let gv = if ti < t { g[ti] } else { 1.0 };
                    for f in 0..LF_N_BINS {
                        lr[f * jr + j] *= gv;
                    }
                } else if ti < t && punct_frames[ti] {
                    for f in 0..LF_N_BINS {
                        lr[f * jr + j] = 0.0;
                    }
                }
            }
        }
        if prof { eprintln!("[prof] forward {:.2}ms", t1.elapsed().as_secs_f64() * 1000.0); }
        let t2 = crate::time::Instant::now();
        let mut re = vec![0.0f32; self.n_bins * t];
        let mut im = vec![0.0f32; self.n_bins * t];
        let mut magv = vec![0.0f32; self.n_bins * t];
        let floor = (-8.0f32).exp();
        for f in 0..self.n_bins {
            for ti in 0..t {
                let i = f * t + ti;
                let base = (lm[i].clamp(-8.0, 5.0).exp() - floor).max(0.0);
                let sp_gate = sigmoid((lm[i] - (-5.5)) / 0.5);
                let mut mag = base * sp_gate;
                if let Some(g) = gate.as_ref() {
                    mag *= g[ti];
                }
                magv[i] = mag;
            }
        }
        // Pure-mel phase-consistency projection returns final
        // consistent waveform directly (same K/beta/std as Python).
        // NV1 SoundSpace checkpoints route through PhaseSpace+VoiceLineSpace
        // decomposition/calibration before phase-space consistency projection.
        let mut wav = if self.ss_gate_db > 0.0 {
            self.sound_space_synthesize(&magv, &ph, &ss_f0, &ss_v, t)
        } else {
            fast_phase_project(&magv, &ph, self.n_bins, t,
                               self.n_fft, self.hop, 1, 0.9, 12)
        };
        if prof { eprintln!("[prof] istft {:.2}ms", t2.elapsed().as_secs_f64() * 1000.0); }
        if let Some(lr) = lf_res.as_ref() {
            let tlf = crate::time::Instant::now();
            lf_apply_delta(&mut wav, lr);
            if prof { eprintln!("[prof] lf_delta {:.2}ms", tlf.elapsed().as_secs_f64() * 1000.0); }
        }
        // Mirrors aultts/synth.py: boundary declick + 15 ms raised-cosine fade,
        // 去除 iSTFT 首尾/音素边界的单样本阶跃（咔哒/毛刺）。
        declick_boundaries(&mut wav, &durs, self.hop, 2.2);
        // APK 已去掉人声 EQ / 美化滤镜（voice_polish）；仅保留模型输出、防咔哒与安全衰减。
        // 全局统一硬削波（简单 clamp ±1），不再做峰值归一化/软削波。
        for v in wav.iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        let nf = ((0.015 * SR as f32) as usize).min(wav.len() / 2);
        if nf > 1 {
            let last = wav.len() - 1;
            for i in 0..nf {
                let ramp = 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / (nf - 1) as f32).cos();
                wav[i] *= ramp;
                wav[last - i] *= ramp;
            }
        }
        // 首尾边缘静音：与 Python synth.py edge_fr=6 一致（6 * hop）。
        let edge = 6 * self.hop;
        let mut out = vec![0.0f32; edge * 2 + wav.len()];
        out[edge..edge + wav.len()].copy_from_slice(&wav);
        out
    }
}

/// Port of aultts/synth.py::declick_boundaries: at token boundaries with a
/// sample jump > thr×local median diff, apply 5-tap [1,4,6,4,1]/16 smoothing.
fn declick_boundaries(wav: &mut [f32], durs: &[usize], hop: usize, thr: f32) {
    let n = wav.len();
    let mut acc = 0usize;
    let mut bounds = Vec::with_capacity(durs.len());
    for (j, &d) in durs.iter().enumerate() {
        if j > 0 { bounds.push(acc * hop); }
        acc += d;
    }
    bounds.sort_unstable();
    bounds.dedup();
    for b in bounds {
        if b < 64 || b + 64 > n { continue; }
        let mut diffs = [0f32; 127];
        for i in 0..127 {
            diffs[i] = (wav[b - 64 + i + 1] - wav[b - 64 + i]).abs();
        }
        diffs.sort_by(|a, c| a.partial_cmp(c).unwrap_or(std::cmp::Ordering::Equal));
        let loc = diffs[63] + 1e-5;
        if (wav[b] - wav[b - 1]).abs() / loc > thr {
            let g = [
                wav[b - 2], wav[b - 2], wav[b - 2], wav[b - 1], wav[b],
                wav[b + 1], wav[b + 2], wav[b + 2], wav[b + 2],
            ];
            let ker = [1.0f32, 4.0, 6.0, 4.0, 1.0];
            let s = b - 2;
            for i in 0..5 {
                let mut v = 0.0f32;
                for j in 0..5 {
                    v += ker[j] * g[i + j];
                }
                wav[s + i] = v / 16.0;
            }
        }
    }
}

pub fn write_wav(path: &Path, wav: &[f32]) {
    let mut out = Vec::with_capacity(44 + wav.len() * 2);
    let n = (wav.len() * 2) as u32;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + n).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(SR as u32).to_le_bytes());
    out.extend_from_slice(&((SR * 2) as u32).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&n.to_le_bytes());
    for &v in wav {
        let q = (v.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lf_zero_residual_is_exact_identity() {
        let t = 80usize;
        let l = t * 512;
        let wav: Vec<f32> = (0..l)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR as f32).sin())
            .collect();
        let j = t / 2 + 1;
        let lf_res = vec![0.0f32; LF_N_BINS * j];
        let mut out = wav.clone();
        lf_apply_delta(&mut out, &lf_res);
        assert_eq!(out, wav);
    }

    #[test]
    fn lf_nonzero_delta_changes_low_band() {
        let t = 64usize;
        let l = t * 512;
        let wav: Vec<f32> = (0..l)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR as f32).sin())
            .collect();
        let j = t / 2 + 1;
        assert_eq!(j, 1 + l / LF_HOP);
        let mut lf_res = vec![0.0f32; LF_N_BINS * j];
        let bin = 38usize; // ~445Hz
        for jj in 0..j {
            lf_res[bin * j + jj] = 2.0;
        }
        let mut out = wav.clone();
        lf_apply_delta(&mut out, &lf_res);
        assert_eq!(out.len(), l);
        assert!(out.iter().all(|v| v.is_finite()));
        let maxdiff = out
            .iter()
            .zip(wav.iter())
            .fold(0.0f32, |a, (&o, &w)| a.max((o - w).abs()));
        assert!(maxdiff > 1e-4, "nonzero LF residual should inject low-band delta");
    }

    #[test]
    fn lf_delta_matches_python_reference() {
        // Reference values from the Python LF STFT/iSTFT path
        // (torch CPU, same deterministic input/residual).
        let t_frames = 32usize;
        let l = t_frames * 512;
        let j = t_frames / 2 + 1;
        let sr = SR as f32;
        let wav: Vec<f32> = (0..l)
            .map(|i| {
                let t = i as f32 / sr;
                0.05 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.02 * (2.0 * std::f32::consts::PI * 1000.0 * t).cos()
            })
            .collect();
        let mut lf_res = vec![0.0f32; LF_N_BINS * j];
        for f in 0..LF_N_BINS {
            for jj in 0..j {
                lf_res[f * j + jj] = (((f * 17 + jj) % 11) as i32 - 5) as f32 * 0.05;
            }
        }
        let mut out = wav;
        lf_apply_delta(&mut out, &lf_res);
        let idx = [0usize, 100, 1000, 4096, 8192, 12000, 15000, 16300];
        let expect = [
            0.01927626f32, -0.03479372, 0.03664699, 0.01571682,
            0.04051221, 0.01801053, 0.02092712, -0.03053039,
        ];
        for (k, &e) in idx.iter().zip(expect.iter()) {
            assert!(
                (out[*k] - e).abs() < 1e-5,
                "sample {k}: rust {} vs python {e}", out[*k]
            );
        }
    }
}
