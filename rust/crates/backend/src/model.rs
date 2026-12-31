use rayon::prelude::*;
use std::fs;


pub const EMB: usize = 256;
pub const CH: usize = 256;
pub const T_REF: usize = 285;      // “创汇世界第一，单件价值很低。” 的总帧数
pub const BINS: usize = 241;
/// 解码器 / ProsoNet 词表（418 = 内容音素 + 控制 token 400–417）。
pub const NCLS: usize = 418;
/// DurNet 词表（只给内容音素，停顿/控制 token 进 DurNet 前被过滤）。
pub const DUR_NCLS: usize = 311;
pub const BLOCKS: usize = 6;
/// 词性表大小（前端 PKU tags）与 FiLM 辅助特征宽度：end(5) + start(5) + POS(33)。
pub const N_POS: usize = 33;
pub const D_AUX: usize = 43;

pub struct W {
    emb: Vec<f32>,        // [NCLS, EMB]
    pros_w: Vec<f32>,     // [EMB,3]
    pros_b: Vec<f32>,
    bnd_w: Vec<f32>,      // [EMB,2]
    bnd_b: Vec<f32>,
    inp_w: Vec<f32>,     // [CH,EMB,3]
    inp_b: Vec<f32>,
    epos: Vec<f32>,      // [N_POS,EMB]
    ebnd_end: Vec<f32>,  // [5,EMB]
    ebnd_start: Vec<f32>,// [5,EMB]
    pctx0_w: Vec<f32>,   // [32,3,5]
    pctx0_b: Vec<f32>,   // [32]
    pctx2_w: Vec<f32>,   // [EMB,32,1]
    pctx2_b: Vec<f32>,   // [EMB]
    film_w: Vec<f32>,    // [2*EMB,D_AUX,1]
    film_b: Vec<f32>,    // [2*EMB]
    blk: Vec<Blk>,
    out_w: Vec<f32>,     // [2*BINS, CH, 1]
    out_b: Vec<f32>,
    q_out: QMat,
}

pub struct Blk {
    dil: usize,
    gamma: Vec<f32>,
    dw_w: Vec<f32>,      // [EMB,1,5]
    dw_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    pw1_w: Vec<f32>,     // [2*EMB, EMB]
    pw1_b: Vec<f32>,
    pw2_w: Vec<f32>,     // [EMB, 2*EMB]
    pw2_b: Vec<f32>,
    q_pw1: QMat,
    q_pw2: QMat,
}


#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// dst[k] += a * src[k]（AVX2 版本）
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], a: f32) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    let va = _mm256_set1_ps(a);
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let d = _mm256_loadu_ps(dst.as_ptr().add(i));
        let r = _mm256_fmadd_ps(va, x, d);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), r);
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += a * *src.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_neon(dst: &mut [f32], src: &[f32], a: f32) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let va = vdupq_n_f32(a);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), va, vld1q_f32(sp.add(i))));
        vst1q_f32(dp.add(i + 4), vfmaq_f32(vld1q_f32(dp.add(i + 4)), va, vld1q_f32(sp.add(i + 4))));
        vst1q_f32(dp.add(i + 8), vfmaq_f32(vld1q_f32(dp.add(i + 8)), va, vld1q_f32(sp.add(i + 8))));
        vst1q_f32(dp.add(i + 12), vfmaq_f32(vld1q_f32(dp.add(i + 12)), va, vld1q_f32(sp.add(i + 12))));
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), va, vld1q_f32(sp.add(i))));
        i += 4;
    }
    while i < n {
        *dp.add(i) += a * *sp.add(i);
        i += 1;
    }
}

#[inline]
fn axpy(dst: &mut [f32], src: &[f32], a: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_avx2(dst, src, a) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { axpy_neon(dst, src, a) };
            return;
        }
    }
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] += a * src[i];
    }
}

fn take<'a>(d: &'a [f32], pos: &mut usize, n: usize) -> &'a [f32] {
    let s = &d[*pos..*pos + n];
    *pos += n;
    s
}

pub fn load(path: &str) -> W {
    let bytes = fs::read(path).expect("权重文件读不到");
    assert_eq!(bytes.len() % 4, 0);
    let mut d = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        d.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let mut p = 0usize;
    let emb = take(&d, &mut p, NCLS * EMB).to_vec();
    let pros_w = take(&d, &mut p, EMB * 3).to_vec();
    let pros_b = take(&d, &mut p, EMB).to_vec();
    let bnd_w = take(&d, &mut p, EMB * 2).to_vec();
    let bnd_b = take(&d, &mut p, EMB).to_vec();
    let epos = take(&d, &mut p, N_POS * EMB).to_vec();
    let ebnd_end = take(&d, &mut p, 5 * EMB).to_vec();
    let ebnd_start = take(&d, &mut p, 5 * EMB).to_vec();
    let pctx0_w = take(&d, &mut p, 32 * 3 * 5).to_vec();
    let pctx0_b = take(&d, &mut p, 32).to_vec();
    let pctx2_w = take(&d, &mut p, EMB * 32).to_vec();
    let pctx2_b = take(&d, &mut p, EMB).to_vec();
    let film_w = take(&d, &mut p, 2 * EMB * D_AUX).to_vec();
    let film_b = take(&d, &mut p, 2 * EMB).to_vec();
    let inp_w = take(&d, &mut p, CH * EMB * 3).to_vec();
    let inp_b = take(&d, &mut p, CH).to_vec();
    let mut blk = Vec::new();
    for _ in 0..BLOCKS {
        let dil = 1usize;   // 当前结构：6 块全 1 空洞（感受野 25 帧 = 250 ms）
        // 必须严格按导出顺序读：gamma, dw(w,b), ln(w,b), pw1(w,b), pw2(w,b)
        let gamma = take(&d, &mut p, CH).to_vec();
        let dw_w = take(&d, &mut p, CH * 5).to_vec();
        let dw_b = take(&d, &mut p, CH).to_vec();
        let ln_w = take(&d, &mut p, CH).to_vec();
        let ln_b = take(&d, &mut p, CH).to_vec();
        let pw1_w = take(&d, &mut p, 2 * CH * CH).to_vec();
        let pw1_b = take(&d, &mut p, 2 * CH).to_vec();
        let pw2_w = take(&d, &mut p, CH * 2 * CH).to_vec();
        let pw2_b = take(&d, &mut p, CH).to_vec();
        let q_pw1 = quantize(&pw1_w, 2 * CH, CH);
        let q_pw2 = quantize(&pw2_w, CH, 2 * CH);
        blk.push(Blk { dil, gamma, dw_w, dw_b, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, q_pw1, q_pw2 });
    }
    let out_w = take(&d, &mut p, 2 * BINS * CH).to_vec();
    let out_b = take(&d, &mut p, 2 * BINS).to_vec();
    let q_out = quantize(&out_w, 2 * BINS, CH);
    assert_eq!(p * 4, bytes.len(), "权重长度不符（尾部 {} 字节未消费）", bytes.len() - p * 4);
    W { emb, pros_w, pros_b, bnd_w, bnd_b, inp_w, inp_b,
        epos, ebnd_end, ebnd_start, pctx0_w, pctx0_b, pctx2_w, pctx2_b,
        film_w, film_b, blk, out_w, out_b, q_out }
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    // PyTorch nn.GELU() 默认是精确 erf 形式，这里用 Abramowitz-Stegun 7.1.26 近似
    let t = 1.0 / (1.0 + 0.3275911 * (x.abs()) * 0.70710678);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592) * t * (-(x * x) * 0.5).exp();
    let erf = if x >= 0.0 { y } else { -y };
    0.5 * x * (1.0 + erf)
}

/// 稠密 conv1d：weight [cout, cin, k]，pad 由调用方处理（这里 k=3,pad=1）
fn conv1d_dense(x: &[f32], t: usize, cin: usize, cout: usize, k: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    // 外层按 8 个输出通道分块：x 的一行只读一次就喂给 8 行累加器，
    // 整个 x（几百 KB，放不进 L1）在 L2 上的流量降到 1/8。
    // 累加顺序（ci 外层、kk 内层）与逐通道版本完全相同，结果逐位一致。
    let pad = k / 2;
    let mut y = vec![0f32; cout * t];
    const TILE: usize = 8;
    let body = |co0: usize, n: usize, ys: &mut [f32]| {
        for j in 0..n { ys[j * t..(j + 1) * t].fill(b[co0 + j]); }
        for ci in 0..cin {
            let xr = &x[ci * t..(ci + 1) * t];
            for kk in 0..k {
                let off = kk as isize - pad as isize;
                let (start, end, x0) = if off >= 0 {
                    let o = off as usize;
                    (0, t.saturating_sub(o), o.min(t))
                } else {
                    let o = (-off) as usize;
                    (o.min(t), t, 0)
                };
                if start >= end { continue; }
                let xsrc = &xr[x0..x0 + (end - start)];
                for j in 0..n {
                    let wv = w[(co0 + j) * cin * k + ci * k + kk];
                    if wv == 0.0 { continue; }
                    let dst = &mut ys[j * t + start..j * t + end];
                    for (yv, &xv) in dst.iter_mut().zip(xsrc) {
                        *yv += wv * xv;
                    }
                }
            }
        }
    };
    if worth_parallel(cout * cin * k * t) {
        y.par_chunks_mut(t * TILE).enumerate().for_each(|(blk, yb)| {
            let n = yb.len() / t;
            body(blk * TILE, n, yb);
        });
    } else {
        let mut co0 = 0usize;
        while co0 < cout {
            let n = (cout - co0).min(TILE);
            body(co0, n, &mut y[co0 * t..(co0 + n) * t]);
            co0 += TILE;
        }
    }
    y
}

pub fn depthwise(x: &mut [f32], t: usize, c: usize, w: &[f32], b: &[f32], dil: usize) {
    // 原地按通道做：先把自己这一行拷进线程私有小缓冲（t 个 f32），再写回。
    // 内区（5 个 tap 都在界内）用 5 个连续平移循环，编译器能直接向量化；
    // 只有边缘 pad 个点是带边界的标量。
    let work = c * t * 5;
    // 一次拷完整块（原来每个通道都新建一个 Vec，c 个通道 = c 次分配）
    let all: Vec<f32> = x.to_vec();
    let body = |ci: usize, yc: &mut [f32]| {
        let wk = &w[ci * 5..ci * 5 + 5];
        let bc = b[ci];
        let src = &all[ci * t..(ci + 1) * t];
        let pad = 2 * dil;
        let lo = pad.min(t);
        let hi = t.saturating_sub(pad);
        for ti in 0..lo {
            let mut acc = bc;
            for kk in 0..5 {
                let s_ = ti as isize + kk as isize * dil as isize - pad as isize;
                if s_ >= 0 && s_ < t as isize {
                    acc += wk[kk] * src[s_ as usize];
                }
            }
            yc[ti] = acc;
        }
        if lo < hi {
            for v in yc[lo..hi].iter_mut() { *v = bc; }
            for kk in 0..5 {
                let wv = wk[kk];
                if wv == 0.0 { continue; }
                let off = kk as isize * dil as isize - pad as isize;
                if off >= 0 {
                    let o = off as usize;
                    for ti in lo..hi { yc[ti] += wv * src[ti + o]; }
                } else {
                    let o = (-off) as usize;
                    for ti in lo..hi { yc[ti] += wv * src[ti - o]; }
                }
            }
        }
        for ti in hi.max(lo)..t {
            let mut acc = bc;
            for kk in 0..5 {
                let s_ = ti as isize + kk as isize * dil as isize - pad as isize;
                if s_ >= 0 && s_ < t as isize {
                    acc += wk[kk] * src[s_ as usize];
                }
            }
            yc[ti] = acc;
        }
    };
    if work < 2_000_000 {
        for ci in 0..c { body(ci, &mut x[ci * t..(ci + 1) * t]); }
    } else {
        x.par_chunks_mut(t).enumerate().for_each(|(ci, yc)| body(ci, yc));
    }
}

pub fn layer_norm(x: &mut [f32], t: usize, c: usize, g: &[f32], b: &[f32]) {
    // 一次算 4 帧：同一通道的 4 帧在内存里连续，内层就能变成 f32x4
    // （NEON/SSE/AVX 都能自动向量化）。逐帧版本是跨 t 的步长访问，没法向量化。
    let one = |x: &mut [f32], ti: usize| {
        let mut mean = 0f32;
        for ci in 0..c { mean += x[ci * t + ti]; }
        mean /= c as f32;
        let mut var = 0f32;
        for ci in 0..c {
            let d = x[ci * t + ti] - mean;
            var += d * d;
        }
        var = var / c as f32 + 1e-5;
        let inv = 1.0 / var.sqrt();
        for ci in 0..c {
            x[ci * t + ti] = (x[ci * t + ti] - mean) * inv * g[ci] + b[ci];
        }
    };
    let mut ti = 0usize;
    while ti + 4 <= t {
        let mut mean = [0f32; 4];
        for ci in 0..c {
            let row = &x[ci * t + ti..ci * t + ti + 4];
            for l in 0..4 { mean[l] += row[l]; }
        }
        for m in mean.iter_mut() { *m /= c as f32; }
        let mut var = [0f32; 4];
        for ci in 0..c {
            let row = &x[ci * t + ti..ci * t + ti + 4];
            for l in 0..4 {
                let d = row[l] - mean[l];
                var[l] += d * d;
            }
        }
        let mut inv = [0f32; 4];
        for l in 0..4 { inv[l] = 1.0 / (var[l] / c as f32 + 1e-5).sqrt(); }
        for ci in 0..c {
            let (gg, bb) = (g[ci], b[ci]);
            let row = &mut x[ci * t + ti..ci * t + ti + 4];
            for l in 0..4 { row[l] = (row[l] - mean[l]) * inv[l] * gg + bb; }
        }
        ti += 4;
    }
    while ti < t {
        one(x, ti);
        ti += 1;
    }
}

pub fn matmul_1x1(x: &[f32], t: usize, cin: usize, cout: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; cout * t];
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var("TTS_SCALAR").is_err()
            && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { matmul_avx2(x, t, cin, cout, w, b, &mut y) };
            return y;
        }
    }
    let body = |co: usize, yc: &mut [f32]| {
        let wc = &w[co * cin..(co + 1) * cin];
        yc.fill(b[co]);
        for ci in 0..cin {
            let wv = wc[ci];
            if wv == 0.0 { continue; }
            let xc = &x[ci * t..(ci + 1) * t];
            for ti in 0..t { yc[ti] += wv * xc[ti]; }
        }
    };
    // 小算子不要 fork/join：手机上线程唤醒 50–200 µs，DurNet/ProsoNet 的
    // 几百 k MAC 的层并行一次比算它还贵。
    if worth_parallel(cout * cin * t) {
        y.par_chunks_mut(t).enumerate().for_each(|(co, yc)| body(co, yc));
    } else {
        for co in 0..cout { body(co, &mut y[co * t..(co + 1) * t]); }
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_avx2(x: &[f32], t: usize, cin: usize, cout: usize, w: &[f32], b: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    for co in 0..cout {
        let wc = &w[co * cin..(co + 1) * cin];
        let yc = &mut y[co * t..(co + 1) * t];
        let mut tb = 0usize;
        while tb + 8 <= t {
            let mut acc = _mm256_set1_ps(*b.get_unchecked(co));
            for ci in 0..cin {
                let wv = _mm256_set1_ps(*wc.get_unchecked(ci));
                let xp = x.as_ptr().add(ci * t + tb);
                let xv = _mm256_loadu_ps(xp);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            _mm256_storeu_ps(yc.as_mut_ptr().add(tb), acc);
            tb += 8;
        }
        while tb < t {
            let mut acc = *b.get_unchecked(co);
            for ci in 0..cin {
                acc += *wc.get_unchecked(ci) * *x.get_unchecked(ci * t + tb);
            }
            yc[tb] = acc;
            tb += 1;
        }
    }
}


pub struct QMat {
    // Borrow mapped V6W/V6Q weights directly when aligned; quantized paths use Cow::Owned.
    pub q: std::borrow::Cow<'static, [i8]>,
    pub s: std::borrow::Cow<'static, [f32]>,
}

pub fn quantize(w: &[f32], cout: usize, cin: usize) -> QMat {
    let mut q = vec![0i8; cout * cin];
    let mut s = vec![1f32; cout];
    for co in 0..cout {
        let row = &w[co * cin..(co + 1) * cin];
        let mx = row.iter().fold(0f32, |a, &b| a.max(b.abs()));
        let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        s[co] = sc;
        for ci in 0..cin {
            q[co * cin + ci] = (row[ci] / sc).round().clamp(-127.0, 127.0) as i8;
        }
    }
    QMat { q: std::borrow::Cow::Owned(q), s: std::borrow::Cow::Owned(s) }
}

// ── int8 1×1：**按输出通道并行**（占全链 95% 的计算，必须切对地方）──
// 每个任务独立算一段连续输出行，写 y 是连续的；x 的 int8 量化结果只读共享。

pub(crate) fn q8_prepare(x: &[f32], t: usize, cin: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    let tp = crate::time::Instant::now();
    // aarch64 group=0 默认路径：复用 group 版 16×16 NEON 转置量化，替代逐元素
    // 标量 round/clamp；仅 cin 为 16 倍数时进入，其余走通用路径。
    #[cfg(target_arch = "aarch64")]
    if t > 0 && cin >= 16 && cin % 16 == 0 {
        let (xq, xs) = q8_prepare_grouped_neon(x, t, cin, cin);
        if q8_prof_on() {
            Q8_PREP_NS.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return (xq, xs, Vec::new());
    }
    let par = rayon::current_num_threads() > 1 && t * cin >= 16384;
    let out = if par {
        q8_prepare_parallel(x, t, cin, 0)
    } else {
        q8_prepare_inner(x, t, cin)
    };
    if q8_prof_on() {
        Q8_PREP_NS.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    out
}

fn q8_prepare_parallel(x: &[f32], t: usize, cin: usize, group: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    use rayon::prelude::*;
    let ng = if group == 0 { 1 } else { cin / group };
    let nt = rayon::current_num_threads().max(1);
    let chunk = ((t + nt - 1) / nt).max(1);
    let mut xq = vec![0i8; t * cin];
    let mut xs = vec![1f32; t * ng];
    let mut cx = if group == 0 { vec![0i32; t] } else { Vec::new() };
    if group == 0 {
        xq.par_chunks_mut(chunk * cin)
            .zip(xs.par_chunks_mut(chunk))
            .zip(cx.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(bi, ((xq_c, xs_c), cx_c))| {
                let t0 = bi * chunk;
                let len = xs_c.len();
                let mut mx = vec![0f32; len];
                for ci in 0..cin {
                    let row = &x[ci * t + t0..ci * t + t0 + len];
                    for j in 0..len {
                        let v = row[j].abs();
                        if v > mx[j] { mx[j] = v; }
                    }
                }
                let mut inv = vec![0f32; len];
                for j in 0..len {
                    if mx[j] > 0.0 {
                        xs_c[j] = mx[j] / 127.0;
                        inv[j] = 127.0 / mx[j];
                    } else {
                        xs_c[j] = 1.0;
                    }
                    cx_c[j] = 0;
                }
                const CB: usize = 16;
                let mut cb = 0usize;
                while cb < cin {
                    let ce = (cb + CB).min(cin);
                    for j in 0..len {
                        let iv = inv[j];
                        let dst = &mut xq_c[j * cin + cb..j * cin + ce];
                        let mut sum = 0i32;
                        for k in 0..dst.len() {
                            let v = (x[(cb + k) * t + t0 + j] * iv)
                                .round().clamp(-127.0, 127.0) as i32;
                            dst[k] = v as i8;
                            sum += v;
                        }
                        cx_c[j] += sum;
                    }
                    cb += CB;
                }
            });
    } else {
        xq.par_chunks_mut(chunk * cin)
            .zip(xs.par_chunks_mut(chunk * ng))
            .enumerate()
            .for_each(|(bi, (xq_c, xs_c))| {
                let t0 = bi * chunk;
                let len = xs_c.len() / ng;
                let mut mx = vec![0f32; len * ng];
                for ci in 0..cin {
                    let g = ci / group;
                    let row = &x[ci * t + t0..ci * t + t0 + len];
                    for j in 0..len {
                        let v = row[j].abs();
                        let idx = j * ng + g;
                        if v > mx[idx] { mx[idx] = v; }
                    }
                }
                let mut inv = vec![0f32; len * ng];
                for i in 0..mx.len() {
                    if mx[i] > 0.0 {
                        xs_c[i] = mx[i] / 127.0;
                        inv[i] = 127.0 / mx[i];
                    } else {
                        xs_c[i] = 1.0;
                    }
                }
                const CB: usize = 16;
                let mut cb = 0usize;
                while cb < cin {
                    let ce = (cb + CB).min(cin);
                    let g = cb / group;
                    for j in 0..len {
                        let iv = inv[j * ng + g];
                        let dst = &mut xq_c[j * cin + cb..j * cin + ce];
                        for k in 0..dst.len() {
                            dst[k] = (x[(cb + k) * t + t0 + j] * iv)
                                .round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                    cb += CB;
                }
            });
    }
    (xq, xs, cx)
}

fn q8_prepare_inner(x: &[f32], t: usize, cin: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    // 两遍、**按行流式读**：x 是 [cin][t]（列主序），逐帧读是 1.2 KB 跨步 → 每次都换 cache line。
    // 第一遍求每帧 max（顺序读 x），第二遍量化（顺序读 x、按帧写 xq）。
    let mut mx = vec![0f32; t];
    for ci in 0..cin {
        let row = &x[ci * t..(ci + 1) * t];
        for ti in 0..t {
            let v = row[ti].abs();
            if v > mx[ti] { mx[ti] = v; }
        }
    }
    let mut xs = vec![1f32; t];
    let mut inv = vec![0f32; t];
    for ti in 0..t {
        if mx[ti] > 0.0 {
            xs[ti] = mx[ti] / 127.0;
            inv[ti] = 127.0 / mx[ti];
        }
    }
    let mut xq = vec![0i8; t * cin];
    let mut cx = vec![0i32; t];
    const TB: usize = 16;
    const CB: usize = 16;
    let mut tb = 0usize;
    while tb < t {
        let te = (tb + TB).min(t);
        let mut cb = 0usize;
        while cb < cin {
            let ce = (cb + CB).min(cin);
            for ti in tb..te {
                let iv = inv[ti];
                let dst = &mut xq[ti * cin + cb..ti * cin + ce];
                let mut cxv = 0i32;
                for j in 0..dst.len() {
                    let v = (x[(cb + j) * t + ti] * iv).round().clamp(-127.0, 127.0) as i32;
                    dst[j] = v as i8;
                    cxv += v;
                }
                cx[ti] += cxv;
            }
            cb += CB;
        }
        tb += TB;
    }
    (xq, xs, cx)
}

/// 工作量太小的 op 不值得 fork/join（手机上线程唤醒 50–200 µs，16 次就吃掉 20 ms）。
/// 阈值可用 `TTS_MIN_PAR` 覆盖（设备上调参用，默认 4M）。
fn worth_parallel(macs: usize) -> bool {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min = *MIN.get_or_init(|| {
        std::env::var("TTS_MIN_PAR").ok().and_then(|v| v.parse().ok()).unwrap_or(4_000_000)
    });
    macs >= min
}

/// 每个任务算多少行：4×线程数，给大小核留工作窃取空间。
fn q8_tile(cout: usize) -> usize {
    let nt = rayon::current_num_threads().max(1);
    let mult: usize = std::env::var("TTS_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    cout.div_ceil(nt * mult.max(1)).max(1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn q8_rows_avx512(xq: &[i8], xs: &[f32], cx: &[i32], qm: &QMat, b: &[f32],
                         t: usize, cin: usize, co0: usize, yb: &mut [f32]) {
    use std::arch::x86_64::*;
    let rows = yb.len() / t;
    for r in 0..rows {
        let co = co0 + r;
        let wrow = &qm.q[co * cin..(co + 1) * cin];
        let ws = qm.s[co];
        let yrow = &mut yb[r * t..(r + 1) * t];
        for ti in 0..t {
            let xr = &xq[ti * cin..(ti + 1) * cin];
            let flip = _mm512_set1_epi8(-128i8);
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let mut ci = 0usize;
            while ci + 256 <= cin {
                let p = wrow.as_ptr().add(ci) as *const std::arch::x86_64::__m512i;
                let q = xr.as_ptr().add(ci) as *const std::arch::x86_64::__m512i;
                a0 = _mm512_dpbusd_epi32(a0, _mm512_xor_si512(_mm512_loadu_si512(p), flip), _mm512_loadu_si512(q));
                a1 = _mm512_dpbusd_epi32(a1, _mm512_xor_si512(_mm512_loadu_si512(p.add(1)), flip), _mm512_loadu_si512(q.add(1)));
                a2 = _mm512_dpbusd_epi32(a2, _mm512_xor_si512(_mm512_loadu_si512(p.add(2)), flip), _mm512_loadu_si512(q.add(2)));
                a3 = _mm512_dpbusd_epi32(a3, _mm512_xor_si512(_mm512_loadu_si512(p.add(3)), flip), _mm512_loadu_si512(q.add(3)));
                ci += 256;
            }
            while ci + 64 <= cin {
                let wv = _mm512_loadu_si512(wrow.as_ptr().add(ci) as *const std::arch::x86_64::__m512i);
                let wu = _mm512_xor_si512(wv, flip);
                let xv = _mm512_loadu_si512(xr.as_ptr().add(ci) as *const std::arch::x86_64::__m512i);
                a0 = _mm512_dpbusd_epi32(a0, wu, xv);
                ci += 64;
            }
            let acc = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
            let mut tail_x = 0i32;
            let mut tail_dw = 0i32;
            while ci < cin {
                let xv = xr[ci] as i32;
                tail_x += xv;
                tail_dw += (wrow[ci] as i32) * xv;
                ci += 1;
            }
            let vec_d = _mm512_reduce_add_epi32(acc) - 128 * (cx[ti] - tail_x);
            let total = vec_d + tail_dw;
            yrow[ti] = ws * xs[ti] * total as f32 + b[co];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn matmul_q8(x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32]) -> Vec<f32> {
    let (xq, xs, cx) = q8_prepare(x, t, cin);
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        let tile = q8_tile(cout);
        y.par_chunks_mut(t * tile).enumerate().for_each(|(blk, yb)| {
            q8_rows_avx512(&xq, &xs, &cx, qm, b, t, cin, blk * tile, yb);
        });
    } else {
        q8_rows_avx512(&xq, &xs, &cx, qm, b, t, cin, 0, &mut y);
    }
    y
}

/// 单行 × 单帧的 dotprod 点积（4 路累加，尾巴标量）。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_dot_row_frame(wrow: &[i8], xr: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let cin = wrow.len();
    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);
    let mut ci = 0usize;
    while ci + 64 <= cin {
        let p = wrow.as_ptr().add(ci);
        let q = xr.as_ptr().add(ci);
        a0 = vdotq_s32(a0, vld1q_s8(p), vld1q_s8(q));
        a1 = vdotq_s32(a1, vld1q_s8(p.add(16)), vld1q_s8(q.add(16)));
        a2 = vdotq_s32(a2, vld1q_s8(p.add(32)), vld1q_s8(q.add(32)));
        a3 = vdotq_s32(a3, vld1q_s8(p.add(48)), vld1q_s8(q.add(48)));
        ci += 64;
    }
    while ci + 16 <= cin {
        a0 = vdotq_s32(a0, vld1q_s8(wrow.as_ptr().add(ci)), vld1q_s8(xr.as_ptr().add(ci)));
        ci += 16;
    }
    let mut d = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    while ci < cin { d += (wrow[ci] as i32) * (xr[ci] as i32); ci += 1; }
    d
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_rows_neon(xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
                       t: usize, cin: usize, co0: usize, yb: &mut [f32]) {
    use std::arch::aarch64::*;
    let rows = yb.len() / t;
    let mut r0 = 0usize;
    // 4 行 × 4 帧：w 和 x 各被复用 4 次，每条 dot 的平均 load 从 2 条降到 0.5 条。
    while r0 + 4 <= rows {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            let mut ci = 0usize;
            while ci + 16 <= cin {
                let x0 = vld1q_s8(xq.as_ptr().add(t0 * cin + ci));
                let x1 = vld1q_s8(xq.as_ptr().add((t0 + 1) * cin + ci));
                let x2 = vld1q_s8(xq.as_ptr().add((t0 + 2) * cin + ci));
                let x3 = vld1q_s8(xq.as_ptr().add((t0 + 3) * cin + ci));
                for j in 0..4 {
                    let w = vld1q_s8(qm.q.as_ptr().add((co0 + r0 + j) * cin + ci));
                    acc[j][0] = vdotq_s32(acc[j][0], w, x0);
                    acc[j][1] = vdotq_s32(acc[j][1], w, x1);
                    acc[j][2] = vdotq_s32(acc[j][2], w, x2);
                    acc[j][3] = vdotq_s32(acc[j][3], w, x3);
                }
                ci += 16;
            }
            for j in 0..4 {
                let co = co0 + r0 + j;
                let (ws, bv) = (qm.s[co], b[co]);
                for tt in 0..4 {
                    let mut d = vaddvq_s32(acc[j][tt]);
                    let mut k = ci;
                    while k < cin {
                        d += (qm.q[co * cin + k] as i32) * (xq[(t0 + tt) * cin + k] as i32);
                        k += 1;
                    }
                    yb[(r0 + j) * t + t0 + tt] = ws * xs[t0 + tt] * d as f32 + bv;
                }
            }
            t0 += 4;
        }
        // 帧尾巴
        for j in 0..4 {
            let co = co0 + r0 + j;
            let wrow = &qm.q[co * cin..(co + 1) * cin];
            for ti in t0..t {
                let d = q8_dot_row_frame(wrow, &xq[ti * cin..(ti + 1) * cin]);
                yb[(r0 + j) * t + ti] = qm.s[co] * xs[ti] * d as f32 + b[co];
            }
        }
        r0 += 4;
    }
    // 行尾巴
    while r0 < rows {
        let co = co0 + r0;
        let wrow = &qm.q[co * cin..(co + 1) * cin];
        for ti in 0..t {
            let d = q8_dot_row_frame(wrow, &xq[ti * cin..(ti + 1) * cin]);
            yb[r0 * t + ti] = qm.s[co] * xs[ti] * d as f32 + b[co];
        }
        r0 += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_neon(x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32]) -> Vec<f32> {
    let (xq, xs, _cx) = q8_prepare(x, t, cin);
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        let tile = q8_tile(cout);
        y.par_chunks_mut(t * tile).enumerate().for_each(|(blk, yb)| {
            q8_rows_neon(&xq, &xs, qm, b, t, cin, blk * tile, yb);
        });
    } else {
        q8_rows_neon(&xq, &xs, qm, b, t, cin, 0, &mut y);
    }
    y
}

/// armv7 NEON 版 int8 行内核（C 实现，见 `src/arm_neon.c`；稳定版 Rust 没有 arm NEON intrinsics）。
#[cfg(target_arch = "arm")]
mod arm {
    unsafe extern "C" {
        fn bren_q8_rows_neon(
            xq: *const i8, xs: *const f32, w: *const i8, ws: *const f32, bias: *const f32,
            t: usize, cin: usize, co0: usize, yb: *mut f32, rows: usize,
        );
    }

    pub fn q8_rows(xq: &[i8], xs: &[f32], w: &[i8], ws: &[f32], b: &[f32],
                   t: usize, cin: usize, co0: usize, yb: &mut [f32]) {
        let rows = yb.len() / t;
        unsafe {
            bren_q8_rows_neon(xq.as_ptr(), xs.as_ptr(), w.as_ptr(), ws.as_ptr(),
                                  b.as_ptr(), t, cin, co0, yb.as_mut_ptr(), rows)
        }
    }
}

#[cfg(target_arch = "arm")]
fn matmul_q8_arm(x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32]) -> Vec<f32> {
    let (xq, xs, _cx) = q8_prepare(x, t, cin);
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        let tile = q8_tile(cout);
        y.par_chunks_mut(t * tile).enumerate().for_each(|(blk, yb)| {
            arm::q8_rows(&xq, &xs, &qm.q, &qm.s, b, t, cin, blk * tile, yb);
        });
    } else {
        arm::q8_rows(&xq, &xs, &qm.q, &qm.s, b, t, cin, 0, &mut y);
    }
    y
}

// ───────────────────────── DurNet（0.4M）─────────────────────────
const DH: usize = 192;
const DB: usize = 4;

pub struct DurNet {
    emb: Vec<f32>,     // [311, DH]
    inp_w: Vec<f32>,   // [DH, DH+2, 3]
    inp_b: Vec<f32>,
    blk: Vec<Blk>,
    out_w: Vec<f32>,   // [1, DH, 1]
    out_b: Vec<f32>,
}

pub fn load_dur(path: &str) -> DurNet {
    let bytes = fs::read(path).expect("DurNet 权重读不到");
    let mut d = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        d.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let mut p = 0usize;
    let emb = take(&d, &mut p, DUR_NCLS * DH).to_vec();
    let inp_w = take(&d, &mut p, DH * (DH + 2) * 3).to_vec();
    let inp_b = take(&d, &mut p, DH).to_vec();
    let mut blk = Vec::new();
    for _ in 0..DB {
        blk.push(Blk {
            dil: 1,
            gamma: take(&d, &mut p, DH).to_vec(),
            dw_w: take(&d, &mut p, DH * 5).to_vec(),
            dw_b: take(&d, &mut p, DH).to_vec(),
            ln_w: take(&d, &mut p, DH).to_vec(),
            ln_b: take(&d, &mut p, DH).to_vec(),
            pw1_w: take(&d, &mut p, 2 * DH * DH).to_vec(),
            pw1_b: take(&d, &mut p, 2 * DH).to_vec(),
            pw2_w: take(&d, &mut p, DH * 2 * DH).to_vec(),
            pw2_b: take(&d, &mut p, DH).to_vec(),
            q_pw1: QMat { q: std::borrow::Cow::Borrowed(&[]), s: std::borrow::Cow::Borrowed(&[]) },
            q_pw2: QMat { q: std::borrow::Cow::Borrowed(&[]), s: std::borrow::Cow::Borrowed(&[]) },
        });
    }
    let out_w = take(&d, &mut p, DH).to_vec();
    let out_b = take(&d, &mut p, 1).to_vec();
    DurNet { emb, inp_w, inp_b, blk, out_w, out_b }
}

impl DurNet {
pub fn forward(&self, ids: &[usize]) -> Vec<f32> {
        let t = ids.len();
        let cin = DH + 2;
        let mut x = vec![0f32; cin * t];
        for ti in 0..t {
            let e = &self.emb[ids[ti] * DH..(ids[ti] + 1) * DH];
            for c in 0..DH { x[c * t + ti] = e[c]; }
            let rel = if t > 1 { ti as f32 / (t - 1) as f32 } else { 0.0 };
            x[DH * t + ti] = rel;
            x[(DH + 1) * t + ti] = (t as f32).ln() / 5.0;
        }
        // conv1d(DH+2 -> DH, k=3)
        let mut h = conv1d_dense(&x, t, cin, DH, 3, &self.inp_w, &self.inp_b);
        for blk in &self.blk {
            let mut y = h.clone();
            depthwise(&mut y, t, DH, &blk.dw_w, &blk.dw_b, blk.dil);
            layer_norm(&mut y, t, DH, &blk.ln_w, &blk.ln_b);
            let mut z = matmul_1x1(&y, t, DH, 2 * DH, &blk.pw1_w, &blk.pw1_b);
            for v in z.iter_mut() { *v = gelu(*v); }
            let w2 = matmul_1x1(&z, t, 2 * DH, DH, &blk.pw2_w, &blk.pw2_b);
            for c in 0..DH {
                let g = blk.gamma[c];
                for ti in 0..t { h[c * t + ti] += g * w2[c * t + ti]; }
            }
        }
        // out: 1x1 -> 1
        (0..t).map(|ti| {
            let mut acc = self.out_b[0];
            for c in 0..DH { acc += self.out_w[c] * h[c * t + ti]; }
            acc
        }).collect()
    }
}


pub fn mm(x: &[f32], t: usize, cin: usize, cout: usize, w: &[f32], b: &[f32], qm: &QMat) -> Vec<f32> {
    if std::env::var("TTS_F32").is_err() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512bw") {
                return unsafe { matmul_q8(x, t, cin, cout, qm, b) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return unsafe { matmul_q8_neon(x, t, cin, cout, qm, b) };
            }
        }
        #[cfg(target_arch = "arm")]
        {
            // armeabi-v7a 构建显式开了 NEON（apk/app/build.gradle: +neon,+vfp4），
            // 与其它自动向量化代码同一前提，这里不再运行时判断。
            return unsafe { matmul_q8_arm(x, t, cin, cout, qm, b) };
        }
    }
    matmul_1x1(x, t, cin, cout, w, b)
}

/// Portable fallback (no VNNI / no ARM dotprod): still uses quantized weights.
pub fn matmul_q8_scalar(x: &[f32], t: usize, cin: usize, cout: usize,
                        qm: &QMat, b: &[f32]) -> Vec<f32> {
    let (xq, xs, _cx) = q8_prepare(x, t, cin);
    let mut y = vec![0f32; cout * t];
    for co in 0..cout {
        let wrow = &qm.q[co * cin..(co + 1) * cin];
        let ws = qm.s[co];
        let yrow = &mut y[co * t..(co + 1) * t];
        for ti in 0..t {
            let xr = &xq[ti * cin..(ti + 1) * cin];
            let mut d = 0i32;
            for ci in 0..cin {
                d += (wrow[ci] as i32) * (xr[ci] as i32);
            }
            yrow[ti] = ws * xs[ti] * d as f32 + b[co];
        }
    }
    y
}

/// Dispatch to the fastest available W8A8 kernel (NEON dotprod / AVX512 VNNI / scalar).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_tiled_4x4_neon(
    xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
    t: usize, cin: usize, co0: usize, rows: usize, y: &mut [f32],
) {
    use std::arch::aarch64::*;
    let xp = xq.as_ptr();
    let wp = qm.q.as_ptr();
    if rows == 4 {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut a00 = vdupq_n_s32(0);
            let mut a01 = vdupq_n_s32(0);
            let mut a02 = vdupq_n_s32(0);
            let mut a03 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a11 = vdupq_n_s32(0);
            let mut a12 = vdupq_n_s32(0);
            let mut a13 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a21 = vdupq_n_s32(0);
            let mut a22 = vdupq_n_s32(0);
            let mut a23 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            let mut a31 = vdupq_n_s32(0);
            let mut a32 = vdupq_n_s32(0);
            let mut a33 = vdupq_n_s32(0);
            let mut ci = 0usize;
            while ci + 16 <= cin {
                let x0 = vld1q_s8(xp.add(t0 * cin + ci));
                let x1 = vld1q_s8(xp.add((t0 + 1) * cin + ci));
                let x2 = vld1q_s8(xp.add((t0 + 2) * cin + ci));
                let x3 = vld1q_s8(xp.add((t0 + 3) * cin + ci));
                let w0 = vld1q_s8(wp.add(co0 * cin + ci));
                let w1 = vld1q_s8(wp.add((co0 + 1) * cin + ci));
                let w2 = vld1q_s8(wp.add((co0 + 2) * cin + ci));
                let w3 = vld1q_s8(wp.add((co0 + 3) * cin + ci));
                a00 = vdotq_s32(a00, w0, x0);
                a01 = vdotq_s32(a01, w0, x1);
                a02 = vdotq_s32(a02, w0, x2);
                a03 = vdotq_s32(a03, w0, x3);
                a10 = vdotq_s32(a10, w1, x0);
                a11 = vdotq_s32(a11, w1, x1);
                a12 = vdotq_s32(a12, w1, x2);
                a13 = vdotq_s32(a13, w1, x3);
                a20 = vdotq_s32(a20, w2, x0);
                a21 = vdotq_s32(a21, w2, x1);
                a22 = vdotq_s32(a22, w2, x2);
                a23 = vdotq_s32(a23, w2, x3);
                a30 = vdotq_s32(a30, w3, x0);
                a31 = vdotq_s32(a31, w3, x1);
                a32 = vdotq_s32(a32, w3, x2);
                a33 = vdotq_s32(a33, w3, x3);
                ci += 16;
            }
            let mut d = [
                [vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)],
                [vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)],
                [vaddvq_s32(a20), vaddvq_s32(a21), vaddvq_s32(a22), vaddvq_s32(a23)],
                [vaddvq_s32(a30), vaddvq_s32(a31), vaddvq_s32(a32), vaddvq_s32(a33)],
            ];
            while ci < cin {
                for j in 0..4 {
                    let wv = qm.q[(co0 + j) * cin + ci] as i32;
                    for f in 0..4 {
                        d[j][f] += wv * xq[(t0 + f) * cin + ci] as i32;
                    }
                }
                ci += 1;
            }
            for j in 0..4 {
                let ws = qm.s[co0 + j];
                let bv = b[co0 + j];
                for f in 0..4 {
                    *y.get_unchecked_mut(j * t + t0 + f) =
                        bv + ws * xs[t0 + f] * d[j][f] as f32;
                }
            }
            t0 += 4;
        }
        // 帧尾巴：用跟主循环相同的 4-lane dotprod 内核，避免标量尾。
        for ti in t0..t {
            let xr = &xq[ti * cin..(ti + 1) * cin];
            for j in 0..4 {
                let co = co0 + j;
                let d = q8_dot_row_frame(&qm.q[co * cin..(co + 1) * cin], xr);
                *y.get_unchecked_mut(j * t + ti) =
                    b[co] + qm.s[co] * xs[ti] * d as f32;
            }
        }
    } else {
        // 输出行尾巴（如 513 个频点输出留下 1 行）：逐行 dotprod 仍走 NEON，避免标量。
        for j in 0..rows {
            let co = co0 + j;
            let wrow = &qm.q[co * cin..(co + 1) * cin];
            for ti in 0..t {
                let xr = &xq[ti * cin..(ti + 1) * cin];
                let d = q8_dot_row_frame(wrow, xr);
                *y.get_unchecked_mut(j * t + ti) =
                    b[co] + qm.s[co] * xs[ti] * d as f32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_tiled_neon(
    x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32],
) -> Vec<f32> {
    let (xq, xs, _cx) = q8_prepare(x, t, cin);
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        y.par_chunks_mut(t * 4).enumerate().for_each(|(blk, yb)| {
            let co0 = blk * 4;
            let rows = yb.len() / t;
            q8_tiled_4x4_neon(&xq, &xs, qm, b, t, cin, co0, rows, yb);
        });
    } else {
        for (blk, yb) in y.chunks_mut(t * 4).enumerate() {
            let co0 = blk * 4;
            let rows = yb.len() / t;
            q8_tiled_4x4_neon(&xq, &xs, qm, b, t, cin, co0, rows, yb);
        }
    }
    y
}

pub fn matmul_q8_auto(x: &[f32], t: usize, cin: usize, cout: usize,
                      qm: &QMat, b: &[f32]) -> Vec<f32> {
    if std::env::var("TTS_Q8_SCALAR").is_ok() {
        return matmul_q8_scalar(x, t, cin, cout, qm, b);
    }
    #[cfg(target_arch = "x86_64")]
    {
        // AVX512-VNNI 把权重符号翻成无符号后 dpbusd，再减去 128*向量段 x 之和；
        // cin 需为 16 倍数以覆盖 160/192/256/512（尾段由标量补齐并补偿）。
        if cin >= 64 && cin % 16 == 0
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512bw")
        {
            return unsafe { matmul_q8(x, t, cin, cout, qm, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { matmul_q8_tiled_neon(x, t, cin, cout, qm, b) };
        }
    }
    #[cfg(target_arch = "arm")]
    {
        return matmul_q8_arm(x, t, cin, cout, qm, b);
    }
    matmul_q8_scalar(x, t, cin, cout, qm, b)
}

pub static Q8_PREP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn q8_prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TTS_PROFILE").is_ok())
}

/// Per-frame/group activation quantization for W8A8 grouped kernels.
/// group=0 keeps old per-frame single scale; group=32 gives one scale per 32 channels.
pub(crate) fn q8_prepare_grouped(x: &[f32], t: usize, cin: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    let tp = crate::time::Instant::now();
    #[cfg(target_arch = "aarch64")]
    let out = if group > 0 && group % 16 == 0 && cin % group == 0 {
        q8_prepare_grouped_neon(x, t, cin, group)
    } else {
        q8_prepare_grouped_generic(x, t, cin, group)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let out = q8_prepare_grouped_generic(x, t, cin, group);
    if q8_prof_on() {
        Q8_PREP_NS.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    out
}

fn q8_prepare_grouped_generic(x: &[f32], t: usize, cin: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    let par = group > 0 && rayon::current_num_threads() > 1 && t * cin >= 16384;
    if par {
        let (xq, xs, _cx) = q8_prepare_parallel(x, t, cin, group);
        (xq, xs)
    } else {
        q8_prepare_grouped_inner(x, t, cin, group)
    }
}

/// aarch64 NEON grouped activation quantization: vectorized channel-row max,
/// NEON f32→i32 round/clamp, and 16×16 blocks so both x reads and xq writes stay contiguous.
#[cfg(target_arch = "aarch64")]
fn q8_prepare_grouped_neon(x: &[f32], t: usize, cin: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    let ng = cin / group;
    let par = rayon::current_num_threads() > 1 && t * cin >= 16384;
    if par {
        use rayon::prelude::*;
        let nt = rayon::current_num_threads().max(1);
        let chunk = t.div_ceil(nt).max(1);
        let mut xq = vec![0i8; t * cin];
        let mut xs = vec![1f32; t * ng];
        xq.par_chunks_mut(chunk * cin)
            .zip(xs.par_chunks_mut(chunk * ng))
            .enumerate()
            .for_each(|(bi, (xq_c, xs_c))| {
                let t0 = bi * chunk;
                let len = xs_c.len() / ng;
                if len > 0 {
                    unsafe {
                        q8_prepare_grouped_block_neon(x, xq_c, xs_c, t, t0, len, cin, group);
                    }
                }
            });
        (xq, xs)
    } else {
        let mut xq = vec![0i8; t * cin];
        let mut xs = vec![1f32; t * ng];
        if t > 0 {
            unsafe { q8_prepare_grouped_block_neon(x, &mut xq, &mut xs, t, 0, t, cin, group); }
        }
        (xq, xs)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8_quant16_neon(row: &[f32], inv: &[f32], out: &mut [i8; 16]) {
    use std::arch::aarch64::*;
    let vlo = vdupq_n_s32(-127);
    let vhi = vdupq_n_s32(127);
    let rp = row.as_ptr();
    let ip = inv.as_ptr();
    let q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(rp), vld1q_f32(ip))), vlo), vhi);
    let q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(rp.add(4)), vld1q_f32(ip.add(4)))), vlo), vhi);
    let q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(rp.add(8)), vld1q_f32(ip.add(8)))), vlo), vhi);
    let q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(rp.add(12)), vld1q_f32(ip.add(12)))), vlo), vhi);
    let h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
    let h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
    let b = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
    vst1q_s8(out.as_mut_ptr(), b);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8_prepare_grouped_block_neon(
    x: &[f32], xq: &mut [i8], xs: &mut [f32],
    t_total: usize, t0: usize, len: usize, cin: usize, group: usize,
) {
    use std::arch::aarch64::*;
    let ng = cin / group;
    let mut mxg = vec![0f32; len];
    let mut invg = vec![0f32; len];
    for g in 0..ng {
        mxg.fill(0.0);
        for ci in g * group..(g + 1) * group {
            let row = &x[ci * t_total + t0..ci * t_total + t0 + len];
            let mut j = 0usize;
            while j + 4 <= len {
                let rv = vabsq_f32(vld1q_f32(row.as_ptr().add(j)));
                let mv = vld1q_f32(mxg.as_ptr().add(j));
                vst1q_f32(mxg.as_mut_ptr().add(j), vmaxq_f32(mv, rv));
                j += 4;
            }
            while j < len {
                let v = row[j].abs();
                if v > mxg[j] { mxg[j] = v; }
                j += 1;
            }
        }
        for j in 0..len {
            let m = mxg[j];
            if m > 0.0 {
                xs[j * ng + g] = m / 127.0;
                invg[j] = 127.0 / m;
            } else {
                xs[j * ng + g] = 1.0;
                invg[j] = 0.0;
            }
        }
        let mut tb = 0usize;
        while tb + 16 <= len {
            let mut cb = 0usize;
            while cb < group {
                let mut qblock = [[0i8; 16]; 16];
                for j in 0..16 {
                    let ci = g * group + cb + j;
                    let row = &x[ci * t_total + t0 + tb..ci * t_total + t0 + tb + 16];
                    let mut qrow = [0i8; 16];
                    q8_quant16_neon(row, &invg[tb..tb + 16], &mut qrow);
                    for k in 0..16 {
                        qblock[k][j] = qrow[k];
                    }
                }
                for k in 0..16 {
                    let dst = &mut xq[(tb + k) * cin + g * group + cb..(tb + k) * cin + g * group + cb + 16];
                    dst.copy_from_slice(&qblock[k]);
                }
                cb += 16;
            }
            tb += 16;
        }
        // time tail (<16 frames): scalar, same rounding/scale
        let mut ti = tb;
        while ti < len {
            let iv = invg[ti];
            for ci in g * group..(g + 1) * group {
                let v = (x[ci * t_total + t0 + ti] * iv).clamp(-127.0, 127.0);
                xq[ti * cin + ci] = (v + if v >= 0.0 { 0.5 } else { -0.5 }) as i8;
            }
            ti += 1;
        }
    }
}

fn q8_prepare_grouped_inner(x: &[f32], t: usize, cin: usize, group: usize) -> (Vec<i8>, Vec<f32>) {
    if group == 0 {
        let (xq, xs, _cx) = q8_prepare(x, t, cin);
        return (xq, xs);
    }
    assert!(group > 0 && cin % group == 0, "cin {cin} not divisible by group {group}");
    let ng = cin / group;
    let mut mx = vec![0f32; t * ng];
    for ci in 0..cin {
        let g = ci / group;
        let row = &x[ci * t..(ci + 1) * t];
        for ti in 0..t {
            let v = row[ti].abs();
            let idx = ti * ng + g;
            if v > mx[idx] { mx[idx] = v; }
        }
    }
    let mut xs = vec![1f32; t * ng];
    let mut inv = vec![0f32; t * ng];
    for i in 0..mx.len() {
        if mx[i] > 0.0 {
            xs[i] = mx[i] / 127.0;
            inv[i] = 127.0 / mx[i];
        }
    }
    let mut xq = vec![0i8; t * cin];
    const TB: usize = 16;
    const CB: usize = 16;
    let mut tb = 0usize;
    while tb < t {
        let te = (tb + TB).min(t);
        let mut cb = 0usize;
        while cb < cin {
            let ce = (cb + CB).min(cin);
            let g = cb / group;
            for ti in tb..te {
                let iv = inv[ti * ng + g];
                let dst = &mut xq[ti * cin + cb..ti * cin + ce];
                for j in 0..dst.len() {
                    dst[j] = (x[(cb + j) * t + ti] * iv).round().clamp(-127.0, 127.0) as i8;
                }
            }
            cb += CB;
        }
        tb += TB;
    }
    (xq, xs)
}

fn q8_group_scalar_rows(
    xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
    t: usize, cin: usize, ng: usize, group: usize,
    co0: usize, rows: usize, y: &mut [f32],
) {
    for j in 0..rows {
        let co = co0 + j;
        let wrow = &qm.q[co * cin..(co + 1) * cin];
        let ws = qm.s[co];
        for ti in 0..t {
            let xr = &xq[ti * cin..(ti + 1) * cin];
            let xsr = &xs[ti * ng..(ti + 1) * ng];
            let mut s = b[co];
            for g in 0..ng {
                let a = g * group;
                let mut d = 0i32;
                for ci in a..a + group {
                    d += (wrow[ci] as i32) * (xr[ci] as i32);
                }
                s += ws * xsr[g] * d as f32;
            }
            y[j * t + ti] = s;
        }
    }
}

pub fn matmul_q8_group_scalar(x: &[f32], t: usize, cin: usize, cout: usize,
                              qm: &QMat, b: &[f32], group: usize) -> Vec<f32> {
    let (xq, xs) = q8_prepare_grouped(x, t, cin, group);
    let ng = cin / group;
    let mut y = vec![0f32; cout * t];
    q8_group_scalar_rows(&xq, &xs, qm, b, t, cin, ng, group, 0, cout, &mut y);
    y
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_group32_block_neon(
    xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
    t: usize, cin: usize, ng: usize, co0: usize, rows: usize, y: &mut [f32],
) {
    use std::arch::aarch64::*;
    let xp = xq.as_ptr();
    let wp = qm.q.as_ptr();
    if rows == 4 {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut acc = [[0f32; 4]; 4];
            for g in 0..ng {
                let off = g * 32;
                let xr0 = xp.add(t0 * cin + off);
                let xr1 = xr0.add(cin);
                let xr2 = xr1.add(cin);
                let xr3 = xr2.add(cin);
                let x0a = vld1q_s8(xr0);
                let x0b = vld1q_s8(xr0.add(16));
                let x1a = vld1q_s8(xr1);
                let x1b = vld1q_s8(xr1.add(16));
                let x2a = vld1q_s8(xr2);
                let x2b = vld1q_s8(xr2.add(16));
                let x3a = vld1q_s8(xr3);
                let x3b = vld1q_s8(xr3.add(16));
                let s0 = *xs.get_unchecked(t0 * ng + g);
                let s1 = *xs.get_unchecked((t0 + 1) * ng + g);
                let s2 = *xs.get_unchecked((t0 + 2) * ng + g);
                let s3 = *xs.get_unchecked((t0 + 3) * ng + g);
                for j in 0..4 {
                    let wr = wp.add((co0 + j) * cin + off);
                    let wa = vld1q_s8(wr);
                    let wb = vld1q_s8(wr.add(16));
                    let ws = qm.s[co0 + j];
                    let d0 = {
                        let mut d = vdupq_n_s32(0);
                        d = vdotq_s32(d, wa, x0a);
                        d = vdotq_s32(d, wb, x0b);
                        vaddvq_s32(d) as f32
                    };
                    let d1 = {
                        let mut d = vdupq_n_s32(0);
                        d = vdotq_s32(d, wa, x1a);
                        d = vdotq_s32(d, wb, x1b);
                        vaddvq_s32(d) as f32
                    };
                    let d2 = {
                        let mut d = vdupq_n_s32(0);
                        d = vdotq_s32(d, wa, x2a);
                        d = vdotq_s32(d, wb, x2b);
                        vaddvq_s32(d) as f32
                    };
                    let d3 = {
                        let mut d = vdupq_n_s32(0);
                        d = vdotq_s32(d, wa, x3a);
                        d = vdotq_s32(d, wb, x3b);
                        vaddvq_s32(d) as f32
                    };
                    acc[j][0] += ws * s0 * d0;
                    acc[j][1] += ws * s1 * d1;
                    acc[j][2] += ws * s2 * d2;
                    acc[j][3] += ws * s3 * d3;
                }
            }
            for j in 0..4 {
                let bv = b[co0 + j];
                let base = j * t + t0;
                for f in 0..4 {
                    *y.get_unchecked_mut(base + f) = acc[j][f] + bv;
                }
            }
            t0 += 4;
        }
        // frame tail
        for ti in t0..t {
            for j in 0..4 {
                let co = co0 + j;
                let wr = wp.add(co * cin);
                let ws = qm.s[co];
                let mut accf = b[co];
                for g in 0..ng {
                    let wa = vld1q_s8(wr.add(g * 32));
                    let wb = vld1q_s8(wr.add(g * 32 + 16));
                    let xr = xp.add(ti * cin + g * 32);
                    let xa = vld1q_s8(xr);
                    let xb = vld1q_s8(xr.add(16));
                    let mut d = vdupq_n_s32(0);
                    d = vdotq_s32(d, wa, xa);
                    d = vdotq_s32(d, wb, xb);
                    accf += ws * *xs.get_unchecked(ti * ng + g) * vaddvq_s32(d) as f32;
                }
                *y.get_unchecked_mut(j * t + ti) = accf;
            }
        }
    } else {
        // rows tail: scalar grouped
        let mut tmp = vec![0f32; rows * t];
        // Cheap path: all rows here are the last <4 output channels.
        for j in 0..rows {
            let co = co0 + j;
            let wrow = &qm.q[co * cin..(co + 1) * cin];
            let ws = qm.s[co];
            for ti in 0..t {
                let xr = &xq[ti * cin..(ti + 1) * cin];
                let xsr = &xs[ti * ng..(ti + 1) * ng];
                let mut s = b[co];
                for g in 0..ng {
                    let a = g * 32;
                    let mut d = 0i32;
                    for ci in a..a + 32 {
                        d += (wrow[ci] as i32) * (xr[ci] as i32);
                    }
                    s += ws * xsr[g] * d as f32;
                }
                tmp[j * t + ti] = s;
            }
        }
        y[..rows * t].copy_from_slice(&tmp);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_group32_neon(
    x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32],
) -> Vec<f32> {
    let (xq, xs) = q8_prepare_grouped(x, t, cin, 32);
    let ng = cin / 32;
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        y.par_chunks_mut(t * 4).enumerate().for_each(|(blk, yb)| {
            let co0 = blk * 4;
            let rows = yb.len() / t;
            if rows == 4 {
                q8_group32_block_neon(&xq, &xs, qm, b, t, cin, ng, co0, rows, yb);
            } else {
                // tails: use scalar helper in-place
                let tmp = {
                    let mut tmp = vec![0f32; rows * t];
                    for j in 0..rows {
                        let co = co0 + j;
                        let wrow = &qm.q[co * cin..(co + 1) * cin];
                        let ws = qm.s[co];
                        for ti in 0..t {
                            let xr = &xq[ti * cin..(ti + 1) * cin];
                            let xsr = &xs[ti * ng..(ti + 1) * ng];
                            let mut s = b[co];
                            for g in 0..ng {
                                let a = g * 32;
                                let mut d = 0i32;
                                for ci in a..a + 32 {
                                    d += (wrow[ci] as i32) * (xr[ci] as i32);
                                }
                                s += ws * xsr[g] * d as f32;
                            }
                            tmp[j * t + ti] = s;
                        }
                    }
                    tmp
                };
                yb[..rows * t].copy_from_slice(&tmp);
            }
        });
    } else {
        for (blk, yb) in y.chunks_mut(t * 4).enumerate() {
            let co0 = blk * 4;
            let rows = yb.len() / t;
            q8_group32_block_neon(&xq, &xs, qm, b, t, cin, ng, co0, rows, yb);
        }
    }
    y
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_group_tail_neon(
    xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
    t: usize, cin: usize, ng: usize, group: usize,
    co0: usize, rows: usize, y: &mut [f32],
) {
    use std::arch::aarch64::*;
    assert!(rows > 0 && rows < 4);
    let xp = xq.as_ptr();
    let wp = qm.q.as_ptr();
    let mut t0 = 0usize;
    while t0 + 4 <= t {
        let mut out = [[0f32; 4]; 3];
        for g in 0..ng {
            let gb = g * group;
            let ge = gb + group;
            let mut a0 = [vdupq_n_s32(0); 4];
            let mut a1 = [vdupq_n_s32(0); 4];
            let mut a2 = [vdupq_n_s32(0); 4];
            let mut ci = gb;
            while ci + 16 <= ge {
                let x0 = vld1q_s8(xp.add(t0 * cin + ci));
                let x1 = vld1q_s8(xp.add((t0 + 1) * cin + ci));
                let x2 = vld1q_s8(xp.add((t0 + 2) * cin + ci));
                let x3 = vld1q_s8(xp.add((t0 + 3) * cin + ci));
                let w0 = vld1q_s8(wp.add(co0 * cin + ci));
                a0[0] = vdotq_s32(a0[0], w0, x0);
                a0[1] = vdotq_s32(a0[1], w0, x1);
                a0[2] = vdotq_s32(a0[2], w0, x2);
                a0[3] = vdotq_s32(a0[3], w0, x3);
                if rows >= 2 {
                    let w1 = vld1q_s8(wp.add((co0 + 1) * cin + ci));
                    a1[0] = vdotq_s32(a1[0], w1, x0);
                    a1[1] = vdotq_s32(a1[1], w1, x1);
                    a1[2] = vdotq_s32(a1[2], w1, x2);
                    a1[3] = vdotq_s32(a1[3], w1, x3);
                }
                if rows >= 3 {
                    let w2 = vld1q_s8(wp.add((co0 + 2) * cin + ci));
                    a2[0] = vdotq_s32(a2[0], w2, x0);
                    a2[1] = vdotq_s32(a2[1], w2, x1);
                    a2[2] = vdotq_s32(a2[2], w2, x2);
                    a2[3] = vdotq_s32(a2[3], w2, x3);
                }
                ci += 16;
            }
            let s0 = *xs.get_unchecked(t0 * ng + g);
            let s1 = *xs.get_unchecked((t0 + 1) * ng + g);
            let s2 = *xs.get_unchecked((t0 + 2) * ng + g);
            let s3 = *xs.get_unchecked((t0 + 3) * ng + g);
            let ws0 = qm.s[co0];
            out[0][0] += ws0 * s0 * vaddvq_s32(a0[0]) as f32;
            out[0][1] += ws0 * s1 * vaddvq_s32(a0[1]) as f32;
            out[0][2] += ws0 * s2 * vaddvq_s32(a0[2]) as f32;
            out[0][3] += ws0 * s3 * vaddvq_s32(a0[3]) as f32;
            if rows >= 2 {
                let ws1 = qm.s[co0 + 1];
                out[1][0] += ws1 * s0 * vaddvq_s32(a1[0]) as f32;
                out[1][1] += ws1 * s1 * vaddvq_s32(a1[1]) as f32;
                out[1][2] += ws1 * s2 * vaddvq_s32(a1[2]) as f32;
                out[1][3] += ws1 * s3 * vaddvq_s32(a1[3]) as f32;
            }
            if rows >= 3 {
                let ws2 = qm.s[co0 + 2];
                out[2][0] += ws2 * s0 * vaddvq_s32(a2[0]) as f32;
                out[2][1] += ws2 * s1 * vaddvq_s32(a2[1]) as f32;
                out[2][2] += ws2 * s2 * vaddvq_s32(a2[2]) as f32;
                out[2][3] += ws2 * s3 * vaddvq_s32(a2[3]) as f32;
            }
        }
        for r in 0..rows {
            let bv = b[co0 + r];
            for f in 0..4 {
                *y.get_unchecked_mut(r * t + t0 + f) = out[r][f] + bv;
            }
        }
        t0 += 4;
    }
    for ti in t0..t {
        for r in 0..rows {
            let co = co0 + r;
            let wrow = &qm.q[co * cin..(co + 1) * cin];
            let xr = &xq[ti * cin..(ti + 1) * cin];
            let ws = qm.s[co];
            let mut acc = b[co];
            for g in 0..ng {
                let a = g * group;
                let mut d = 0i32;
                for ci in a..a + group {
                    d += (wrow[ci] as i32) * (xr[ci] as i32);
                }
                acc += ws * xs[ti * ng + g] * d as f32;
            }
            *y.get_unchecked_mut(r * t + ti) = acc;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8_group_block_neon(
    xq: &[i8], xs: &[f32], qm: &QMat, b: &[f32],
    t: usize, cin: usize, ng: usize, group: usize,
    co0: usize, rows: usize, y: &mut [f32],
) {
    use std::arch::aarch64::*;
    if rows != 4 {
        q8_group_tail_neon(xq, xs, qm, b, t, cin, ng, group, co0, rows, y);
        return;
    }
    let xp = xq.as_ptr();
    let wp = qm.q.as_ptr();
    let mut t0 = 0usize;
    while t0 + 4 <= t {
        let mut out = [[0f32; 4]; 4];
        for g in 0..ng {
            let gb = g * group;
            let ge = gb + group;
            let mut a00 = vdupq_n_s32(0);
            let mut a01 = vdupq_n_s32(0);
            let mut a02 = vdupq_n_s32(0);
            let mut a03 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a11 = vdupq_n_s32(0);
            let mut a12 = vdupq_n_s32(0);
            let mut a13 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a21 = vdupq_n_s32(0);
            let mut a22 = vdupq_n_s32(0);
            let mut a23 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            let mut a31 = vdupq_n_s32(0);
            let mut a32 = vdupq_n_s32(0);
            let mut a33 = vdupq_n_s32(0);
            let mut ci = gb;
            while ci + 16 <= ge {
                let x0 = vld1q_s8(xp.add(t0 * cin + ci));
                let x1 = vld1q_s8(xp.add((t0 + 1) * cin + ci));
                let x2 = vld1q_s8(xp.add((t0 + 2) * cin + ci));
                let x3 = vld1q_s8(xp.add((t0 + 3) * cin + ci));
                let w0 = vld1q_s8(wp.add(co0 * cin + ci));
                let w1 = vld1q_s8(wp.add((co0 + 1) * cin + ci));
                let w2 = vld1q_s8(wp.add((co0 + 2) * cin + ci));
                let w3 = vld1q_s8(wp.add((co0 + 3) * cin + ci));
                a00 = vdotq_s32(a00, w0, x0);
                a01 = vdotq_s32(a01, w0, x1);
                a02 = vdotq_s32(a02, w0, x2);
                a03 = vdotq_s32(a03, w0, x3);
                a10 = vdotq_s32(a10, w1, x0);
                a11 = vdotq_s32(a11, w1, x1);
                a12 = vdotq_s32(a12, w1, x2);
                a13 = vdotq_s32(a13, w1, x3);
                a20 = vdotq_s32(a20, w2, x0);
                a21 = vdotq_s32(a21, w2, x1);
                a22 = vdotq_s32(a22, w2, x2);
                a23 = vdotq_s32(a23, w2, x3);
                a30 = vdotq_s32(a30, w3, x0);
                a31 = vdotq_s32(a31, w3, x1);
                a32 = vdotq_s32(a32, w3, x2);
                a33 = vdotq_s32(a33, w3, x3);
                ci += 16;
            }
            // group ended (group must be a multiple of 16; checked by caller)
            let ws0 = qm.s[co0];
            let ws1 = qm.s[co0 + 1];
            let ws2 = qm.s[co0 + 2];
            let ws3 = qm.s[co0 + 3];
            let s0 = *xs.get_unchecked(t0 * ng + g);
            let s1 = *xs.get_unchecked((t0 + 1) * ng + g);
            let s2 = *xs.get_unchecked((t0 + 2) * ng + g);
            let s3 = *xs.get_unchecked((t0 + 3) * ng + g);
            out[0][0] += ws0 * s0 * vaddvq_s32(a00) as f32;
            out[0][1] += ws0 * s1 * vaddvq_s32(a01) as f32;
            out[0][2] += ws0 * s2 * vaddvq_s32(a02) as f32;
            out[0][3] += ws0 * s3 * vaddvq_s32(a03) as f32;
            out[1][0] += ws1 * s0 * vaddvq_s32(a10) as f32;
            out[1][1] += ws1 * s1 * vaddvq_s32(a11) as f32;
            out[1][2] += ws1 * s2 * vaddvq_s32(a12) as f32;
            out[1][3] += ws1 * s3 * vaddvq_s32(a13) as f32;
            out[2][0] += ws2 * s0 * vaddvq_s32(a20) as f32;
            out[2][1] += ws2 * s1 * vaddvq_s32(a21) as f32;
            out[2][2] += ws2 * s2 * vaddvq_s32(a22) as f32;
            out[2][3] += ws2 * s3 * vaddvq_s32(a23) as f32;
            out[3][0] += ws3 * s0 * vaddvq_s32(a30) as f32;
            out[3][1] += ws3 * s1 * vaddvq_s32(a31) as f32;
            out[3][2] += ws3 * s2 * vaddvq_s32(a32) as f32;
            out[3][3] += ws3 * s3 * vaddvq_s32(a33) as f32;
        }
        for j in 0..4 {
            let bv = b[co0 + j];
            for f in 0..4 {
                *y.get_unchecked_mut(j * t + t0 + f) = out[j][f] + bv;
            }
        }
        t0 += 4;
    }
    for ti in t0..t {
        for j in 0..4 {
            let co = co0 + j;
            let wrow = &qm.q[co * cin..(co + 1) * cin];
            let xr = &xq[ti * cin..(ti + 1) * cin];
            let ws = qm.s[co];
            let mut accf = b[co];
            for g in 0..ng {
                let a = g * group;
                let mut d = 0i32;
                for ci in a..a + group {
                    d += (wrow[ci] as i32) * (xr[ci] as i32);
                }
                accf += ws * xs[ti * ng + g] * d as f32;
            }
            *y.get_unchecked_mut(j * t + ti) = accf;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_group_neon(
    x: &[f32], t: usize, cin: usize, cout: usize, qm: &QMat, b: &[f32], group: usize,
) -> Vec<f32> {
    let (xq, xs) = q8_prepare_grouped(x, t, cin, group);
    let ng = cin / group;
    let mut y = vec![0f32; cout * t];
    if worth_parallel(cout * cin * t) {
        let nt = rayon::current_num_threads().max(1);
        let mult: usize = std::env::var("TTS_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let target = (nt * mult.max(1)).max(1);
        let chunk_rows = cout.div_ceil(target * 4).max(1) * 4;
        y.par_chunks_mut(t * chunk_rows).enumerate().for_each(|(bi, yb)| {
            let base_rows = bi * chunk_rows;
            let mut off = 0usize;
            while off < yb.len() {
                let rows = ((yb.len() - off) / t).min(4);
                let co0 = base_rows + off / t;
                q8_group_block_neon(
                    &xq, &xs, qm, b, t, cin, ng, group, co0, rows,
                    &mut yb[off..off + rows * t],
                );
                off += rows * t;
            }
        });
    } else {
        for (blk, yb) in y.chunks_mut(t * 4).enumerate() {
            let co0 = blk * 4;
            let rows = yb.len() / t;
            q8_group_block_neon(&xq, &xs, qm, b, t, cin, ng, group, co0, rows, yb);
        }
    }
    y
}

pub fn matmul_q8_auto_group(x: &[f32], t: usize, cin: usize, cout: usize,
                            qm: &QMat, b: &[f32], group: usize) -> Vec<f32> {
    if group == 0 {
        return matmul_q8_auto(x, t, cin, cout, qm, b);
    }
    if group % 16 != 0 || cin % group != 0 {
        return matmul_q8_group_scalar(x, t, cin, cout, qm, b, group);
    }
    if std::env::var("TTS_Q8_SCALAR").is_ok() {
        return matmul_q8_group_scalar(x, t, cin, cout, qm, b, group);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { matmul_q8_group_neon(x, t, cin, cout, qm, b, group) };
        }
    }
    matmul_q8_group_scalar(x, t, cin, cout, qm, b, group)
}

pub fn emb_sum(w: &W, ids: &[usize], pr: &[f32], bnd: &[f32], t: usize) -> Vec<f32> {
    // 加宽 pr：Conv1d(3→32,k=5) → GELU → Conv1d(32→EMB,1)
    let x32 = conv1d_dense(pr, t, 3, 32, 5, &w.pctx0_w, &w.pctx0_b);
    let x32: Vec<f32> = x32.iter().map(|&v| gelu(v)).collect();
    let pctx = conv1d_dense(&x32, t, 32, EMB, 1, &w.pctx2_w, &w.pctx2_b);
    let has_pos = bnd.len() >= 4 * t;
    let has_mark = bnd.len() >= 6 * t;
    let mut h = vec![0f32; EMB * t];
    for ti in 0..t {
        let e = &w.emb[ids[ti] * EMB..(ids[ti] + 1) * EMB];
        let (pid, eid, sid) = if has_mark {
            ((bnd[3 * t + ti] as usize).min(N_POS - 1),
             (bnd[4 * t + ti] as usize).min(4),
             (bnd[5 * t + ti] as usize).min(4))
        } else if has_pos {
            ((bnd[3 * t + ti] as usize).min(N_POS - 1), 0, 0)
        } else {
            (0, 0, 0)
        };
        for c in 0..EMB {
            let mut v = e[c]
                + w.pros_w[c * 3] * pr[ti]
                + w.pros_w[c * 3 + 1] * pr[t + ti]
                + w.pros_w[c * 3 + 2] * pr[2 * t + ti]
                + w.pros_b[c]
                + pctx[c * t + ti];
            if has_pos {
                v += w.epos[pid * EMB + c];
            }
            if has_mark {
                v += w.ebnd_end[eid * EMB + c] + w.ebnd_start[sid * EMB + c];
            }
            if !bnd.is_empty() {
                // bnd 两路：typ（结构等级）/ gap（实测停顿长度）
                v += w.bnd_w[c * 2] * bnd[ti]
                    + w.bnd_w[c * 2 + 1] * bnd[t + ti]
                    + w.bnd_b[c];
            }
            h[c * t + ti] = v;
        }
    }
    // FiLM：h ← h*(1+γ) + β，γ/β 由 [end, start, POS] 的 one-hot 线性给出。
    if has_mark {
        let mut u = vec![0f32; D_AUX * t];
        for ti in 0..t {
            let e = (bnd[4 * t + ti] as usize).min(4);
            let s = (bnd[5 * t + ti] as usize).min(4);
            let p = (bnd[3 * t + ti] as usize).min(N_POS - 1);
            u[e * t + ti] = 1.0;
            u[(5 + s) * t + ti] = 1.0;
            u[(10 + p) * t + ti] = 1.0;
        }
        let gb = conv1d_dense(&u, t, D_AUX, 2 * EMB, 1, &w.film_w, &w.film_b);
        for ti in 0..t {
            for c in 0..EMB {
                let g = gb[c * t + ti];
                let b = gb[(EMB + c) * t + ti];
                h[c * t + ti] = h[c * t + ti] * (1.0 + g) + b;
            }
        }
    }
    h
}


fn write_f32(dir: &str, name: &str, v: &[f32]) {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v { out.extend_from_slice(&x.to_le_bytes()); }
    let _ = fs::write(format!("{dir}/{name}.bin"), out);
}

/// 调试日志：`TTS_PROF_FILE` 指向文件时写文件（Android 上 stderr 会被丢掉），否则 stderr。
pub fn tts_log(s: &str) {
    if let Ok(p) = std::env::var("TTS_PROF_FILE") {
        if !p.is_empty() {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "{s}");
            }
            return;
        }
    }
    eprintln!("{s}");
}

pub fn forward(w: &W, ids: &[usize], pr: &[f32], bnd: &[f32], t: usize) -> Vec<f32> {
    let prof = std::env::var("TTS_PROF").is_ok();
    let mut acc = [0f64; 6];
    let mut tick = || crate::time::Instant::now();
    let mut lap = |t0: crate::time::Instant, k: usize| { if prof { acc[k] += t0.elapsed().as_secs_f64() * 1000.0; } };
    let mut t0 = tick();
    let mut h = emb_sum(w, ids, pr, bnd, t);
    lap(t0, 0);
    let dump = std::env::var("TTS_DUMP").ok();
    if let Some(d) = &dump { write_f32(d, "0_emb", &h); }
    t0 = tick();
    h = conv1d_dense(&h, t, EMB, CH, 3, &w.inp_w, &w.inp_b);
    lap(t0, 1);
    if let Some(d) = &dump { write_f32(d, "1_inp", &h); }
    for blk in &w.blk {
        t0 = tick();
        let mut x = h.clone();
        depthwise(&mut x, t, CH, &blk.dw_w, &blk.dw_b, blk.dil);
        layer_norm(&mut x, t, CH, &blk.ln_w, &blk.ln_b);
        lap(t0, 2);
        if let Some(d) = &dump { write_f32(d, "2_dw", &x); }
        t0 = tick();
        let mut y = mm(&x, t, CH, 2 * CH, &blk.pw1_w, &blk.pw1_b, &blk.q_pw1);
        lap(t0, 3);
        for v in y.iter_mut() {
            *v = gelu(*v);
        }
        t0 = tick();
        let z = mm(&y, t, 2 * CH, CH, &blk.pw2_w, &blk.pw2_b, &blk.q_pw2);
        lap(t0, 4);
        for ci in 0..CH {
            let g = blk.gamma[ci];
            for ti in 0..t {
                h[ci * t + ti] += g * z[ci * t + ti];
            }
        }
    }
    t0 = tick();
    let o = mm(&h, t, CH, 2 * BINS, &w.out_w, &w.out_b, &w.q_out);
    lap(t0, 5);
    if prof {
        tts_log(&format!("  prof(ms)：emb {:.1} inp {:.1} dw+ln {:.1} pw1 {:.1} pw2 {:.1} out {:.1}",
                  acc[0], acc[1], acc[2], acc[3], acc[4], acc[5]));
    }
    o
}


// ───────────────────── ProsoNet（0.6M，逐帧能量/F0/清浊）─────────────────────
const PH: usize = 192;
const PB: usize = 5;
const PF: usize = 128;     // F0 头的通道数
const F0C: usize = 290;    // F0 头输入：192 + 32*3 + 2
const PSYL: usize = 48;    // 音节接口宽度

pub struct ProsoNet {
    emb: Vec<f32>,
    inp_w: Vec<f32>,
    inp_b: Vec<f32>,
    blk: Vec<Blk>,
    gproj_w: Vec<f32>,
    gproj_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    // F0 专用头 + 声调基形 + 音节接口（2026-12-09）
    f0_etone: Vec<f32>,   // [6,32]
    f0_eprev: Vec<f32>,
    f0_enext: Vec<f32>,
    f0_inp_w: Vec<f32>,   // [128,290,3]
    f0_inp_b: Vec<f32>,
    f0_blk: Vec<Blk>,
    f0_out_w: Vec<f32>,   // [1,128]
    f0_out_b: Vec<f32>,
    f0_basis: Vec<f32>,   // [6,5]
    syl_in_w: Vec<f32>,   // [48,576]
    syl_in_b: Vec<f32>,
    syl_out_w: Vec<f32>,  // [1,48]
    syl_out_b: Vec<f32>,
    tone_tab: Vec<usize>, // [NCLS]
}

pub fn load_proso(path: &str) -> ProsoNet {
    let bytes = fs::read(path).expect("ProsoNet 权重读不到");
    let mut d = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) { d.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]])); }
    let mut p = 0usize;
    let emb = take(&d, &mut p, NCLS * PH).to_vec();
    let inp_w = take(&d, &mut p, PH * (PH + 3) * 3).to_vec();
    let inp_b = take(&d, &mut p, PH).to_vec();
    let mut blk = Vec::new();
    for _ in 0..PB {
        let gamma = take(&d, &mut p, PH).to_vec();
        let dw_w = take(&d, &mut p, PH * 5).to_vec();
        let dw_b = take(&d, &mut p, PH).to_vec();
        let ln_w = take(&d, &mut p, PH).to_vec();
        let ln_b = take(&d, &mut p, PH).to_vec();
        let pw1_w = take(&d, &mut p, 2 * PH * PH).to_vec();
        let pw1_b = take(&d, &mut p, 2 * PH).to_vec();
        let pw2_w = take(&d, &mut p, PH * 2 * PH).to_vec();
        let pw2_b = take(&d, &mut p, PH).to_vec();
        let q1 = quantize(&pw1_w, 2 * PH, PH);
        let q2 = quantize(&pw2_w, PH, 2 * PH);
        blk.push(Blk { dil: 1, gamma, dw_w, dw_b, ln_w, ln_b,
                       pw1_w, pw1_b, pw2_w, pw2_b, q_pw1: q1, q_pw2: q2 });
    }
    let gproj_w = take(&d, &mut p, PH * PH).to_vec();
    let gproj_b = take(&d, &mut p, PH).to_vec();
    let out_w = take(&d, &mut p, 3 * PH).to_vec();
    let out_b = take(&d, &mut p, 3).to_vec();
    let f0_etone = take(&d, &mut p, 6 * 32).to_vec();
    let f0_eprev = take(&d, &mut p, 6 * 32).to_vec();
    let f0_enext = take(&d, &mut p, 6 * 32).to_vec();
    let f0_inp_w = take(&d, &mut p, PF * F0C * 3).to_vec();
    let f0_inp_b = take(&d, &mut p, PF).to_vec();
    let mut f0_blk = Vec::new();
    for i in 0..4 {
        let dil = 1usize << i;       // 1/2/4/8
        let gamma = take(&d, &mut p, PF).to_vec();
        let dw_w = take(&d, &mut p, PF * 5).to_vec();
        let dw_b = take(&d, &mut p, PF).to_vec();
        let ln_w = take(&d, &mut p, PF).to_vec();
        let ln_b = take(&d, &mut p, PF).to_vec();
        let pw1_w = take(&d, &mut p, 2 * PF * PF).to_vec();
        let pw1_b = take(&d, &mut p, 2 * PF).to_vec();
        let pw2_w = take(&d, &mut p, PF * 2 * PF).to_vec();
        let pw2_b = take(&d, &mut p, PF).to_vec();
        let q1 = quantize(&pw1_w, 2 * PF, PF);
        let q2 = quantize(&pw2_w, PF, 2 * PF);
        f0_blk.push(Blk { dil, gamma, dw_w, dw_b, ln_w, ln_b,
                          pw1_w, pw1_b, pw2_w, pw2_b, q_pw1: q1, q_pw2: q2 });
    }
    let f0_out_w = take(&d, &mut p, PF).to_vec();
    let f0_out_b = take(&d, &mut p, 1).to_vec();
    let f0_basis = take(&d, &mut p, 6 * 5).to_vec();
    let syl_in_w = take(&d, &mut p, PSYL * 3 * PH).to_vec();
    let syl_in_b = take(&d, &mut p, PSYL).to_vec();
    let syl_out_w = take(&d, &mut p, PSYL).to_vec();
    let syl_out_b = take(&d, &mut p, 1).to_vec();
    let tone_tab: Vec<usize> = take(&d, &mut p, NCLS).iter().map(|&x| x as usize).collect();
    assert_eq!(p * 4, bytes.len(), "ProsoNet 权重长度不符（尾部未消费）");
    ProsoNet { emb, inp_w, inp_b, blk, gproj_w, gproj_b, out_w, out_b,
               f0_etone, f0_eprev, f0_enext, f0_inp_w, f0_inp_b, f0_blk,
               f0_out_w, f0_out_b, f0_basis, syl_in_w, syl_in_b,
               syl_out_w, syl_out_b, tone_tab }
}

impl ProsoNet {
    /// feats: [3, T]（音素内位置 / log 时长 / 句内位置）→ 输出 [3, T]
    pub fn forward(&self, ids: &[usize], feats: &[f32], t: usize) -> Vec<f32> {
        let cin = PH + 3;
        let mut x = vec![0f32; cin * t];
        for ti in 0..t {
            let e = &self.emb[ids[ti] * PH..(ids[ti] + 1) * PH];
            for c in 0..PH { x[c * t + ti] = e[c]; }
            x[PH * t + ti] = feats[ti];
            x[(PH + 1) * t + ti] = feats[t + ti];
            x[(PH + 2) * t + ti] = feats[2 * t + ti];
        }
        let mut h = conv1d_dense(&x, t, cin, PH, 3, &self.inp_w, &self.inp_b);
        for blk in &self.blk {
            let mut y = h.clone();
            depthwise(&mut y, t, PH, &blk.dw_w, &blk.dw_b, blk.dil);
            layer_norm(&mut y, t, PH, &blk.ln_w, &blk.ln_b);
            let mut z = mm(&y, t, PH, 2 * PH, &blk.pw1_w, &blk.pw1_b, &blk.q_pw1);
            for v in z.iter_mut() { *v = gelu(*v); }
            let w2 = mm(&z, t, 2 * PH, PH, &blk.pw2_w, &blk.pw2_b, &blk.q_pw2);
            for c in 0..PH {
                let g = blk.gamma[c];
                for ti in 0..t { h[c * t + ti] += g * w2[c * t + ti]; }
            }
        }
        // 句级偏置：mean over T → Linear → 加回每一帧
        let mut mean = vec![0f32; PH];
        for c in 0..PH {
            let mut s = 0f32;
            for ti in 0..t { s += h[c * t + ti]; }
            mean[c] = s / t as f32;
        }
        let mut g = vec![0f32; PH];
        for c in 0..PH {
            let mut s = self.gproj_b[c];
            for k in 0..PH { s += self.gproj_w[c * PH + k] * mean[k]; }
            g[c] = s;
        }
        for c in 0..PH {
            let gv = g[c];
            for ti in 0..t { h[c * t + ti] += gv; }
        }
        // 三个头打包成 [e, f0_base, v]
        let o = matmul_1x1(&h, t, PH, 3, &self.out_w, &self.out_b);
        let mut e = vec![0f32; t];
        let mut f = vec![0f32; t];
        let mut v = vec![0f32; t];
        for ti in 0..t { e[ti] = o[ti]; f[ti] = o[t + ti]; v[ti] = o[2 * t + ti]; }

        // F0 专用头
        let mut fin = vec![0f32; F0C * t];
        for ti in 0..t {
            for c in 0..PH { fin[c * t + ti] = h[c * t + ti]; }
            let tone = self.tone_tab[ids[ti]];
            let prev = if ti > 0 { self.tone_tab[ids[ti - 1]] } else { 0 };
            let nxt = if ti + 1 < t { self.tone_tab[ids[ti + 1]] } else { 0 };
            for c in 0..32 {
                fin[(PH + c) * t + ti] = self.f0_etone[tone * 32 + c];
                fin[(PH + 32 + c) * t + ti] = self.f0_eprev[prev * 32 + c];
                fin[(PH + 64 + c) * t + ti] = self.f0_enext[nxt * 32 + c];
            }
            fin[(PH + 96) * t + ti] = feats[ti];
            fin[(PH + 97) * t + ti] = 1.0 / (1.0 + (-v[ti]).exp());
        }
        if let Ok(dir) = std::env::var("TTS_DUMP_PROSO") {
            let mut bb = Vec::with_capacity(fin.len() * 4);
            for x in &fin { bb.extend_from_slice(&x.to_le_bytes()); }
            std::fs::write(format!("{dir}/fin.bin"), bb).unwrap();
        }
        let mut fh = conv1d_dense(&fin, t, F0C, PF, 3, &self.f0_inp_w, &self.f0_inp_b);
        let pdump = std::env::var("TTS_DUMP_PROSO").ok();
        for (bi, blk) in self.f0_blk.iter().enumerate() {
            let mut y = fh.clone();
            depthwise(&mut y, t, PF, &blk.dw_w, &blk.dw_b, blk.dil);
            layer_norm(&mut y, t, PF, &blk.ln_w, &blk.ln_b);
            let mut z = mm(&y, t, PF, 2 * PF, &blk.pw1_w, &blk.pw1_b, &blk.q_pw1);
            for q in z.iter_mut() { *q = gelu(*q); }
            let w2 = mm(&z, t, 2 * PF, PF, &blk.pw2_w, &blk.pw2_b, &blk.q_pw2);
            for c in 0..PF {
                let gg = blk.gamma[c];
                for ti in 0..t { fh[c * t + ti] += gg * w2[c * t + ti]; }
            }
            if let Some(dir) = &pdump { write_f32(dir, &format!("f0blk{bi}"), &fh); }
        }
        let fres = matmul_1x1(&fh, t, PF, 1, &self.f0_out_w, &self.f0_out_b);

        // 声调基形：线性插值 5 个控制点
        let basis_at = |tone: usize, pos: f32| -> f32 {
            let k = 5usize;
            let wv = pos.clamp(0.0, 1.0) * (k - 1) as f32;
            let i0 = (wv.floor() as usize).min(k - 2);
            let fr = wv - i0 as f32;
            let b = &self.f0_basis[tone * k..(tone + 1) * k];
            b[i0] * (1.0 - fr) + b[i0 + 1] * fr
        };

        // 音节级接口：按相同 id 的 run 池化 → (前,当,后) → 48 → 1
        let mut seg = vec![0usize; t];
        let mut ns = 1usize;
        for ti in 1..t {
            if ids[ti] != ids[ti - 1] { ns += 1; }
            seg[ti] = ns - 1;
        }
        let mut cnt = vec![0f32; ns];
        for ti in 0..t { cnt[seg[ti]] += 1.0; }
        let mut pool = vec![0f32; ns * PH];
        for ti in 0..t {
            let s = seg[ti];
            for c in 0..PH { pool[s * PH + c] += h[c * t + ti]; }
        }
        for s in 0..ns {
            let d = cnt[s].max(1.0);
            for c in 0..PH { pool[s * PH + c] /= d; }
        }
        let mut ctx = vec![0f32; ns * 3 * PH];
        for s in 0..ns {
            for c in 0..PH {
                ctx[s * 3 * PH + c] = if s > 0 { pool[(s - 1) * PH + c] } else { 0.0 };
                ctx[s * 3 * PH + PH + c] = pool[s * PH + c];
                ctx[s * 3 * PH + 2 * PH + c] =
                    if s + 1 < ns { pool[(s + 1) * PH + c] } else { 0.0 };
            }
        }
        let mut zs = vec![0f32; ns * PSYL];
        for s in 0..ns {
            for o_ in 0..PSYL {
                let mut acc = self.syl_in_b[o_];
                for k in 0..3 * PH { acc += self.syl_in_w[o_ * 3 * PH + k] * ctx[s * 3 * PH + k]; }
                zs[s * PSYL + o_] = gelu(acc);
            }
        }
        let mut d0 = vec![0f32; ns];
        for s in 0..ns {
            let mut acc = self.syl_out_b[0];
            for o_ in 0..PSYL { acc += self.syl_out_w[o_] * zs[s * PSYL + o_]; }
            d0[s] = acc;
        }

        let mut out = vec![0f32; 3 * t];
        for ti in 0..t {
            let tone = self.tone_tab[ids[ti]];
            out[ti] = e[ti];
            out[t + ti] = f[ti] + basis_at(tone, feats[ti]) + fres[ti] + d0[seg[ti]];
            out[2 * t + ti] = v[ti];
        }
        if let Ok(dir) = std::env::var("TTS_DUMP_PROSO") {
            let write = |name: &str, v: &[f32]| {
                let mut b = Vec::with_capacity(v.len() * 4);
                for x in v { b.extend_from_slice(&x.to_le_bytes()); }
                std::fs::write(format!("{dir}/{name}.bin"), b).unwrap();
            };
            let basisv: Vec<f32> = (0..t).map(|ti| basis_at(self.tone_tab[ids[ti]], feats[ti])).collect();
            let sylf: Vec<f32> = (0..t).map(|ti| d0[seg[ti]]).collect();
            write("head_f", &f);
            write("basis", &basisv);
            write("f0head", &fres);
            write("syl", &sylf);
        }
        out
    }
}

// ───────────── ProsoNet v3：音节级 F0（anchor + 每音节起点/斜率）+ 帧级能量/清浊 ─────────────
pub struct ProsoV3 {
    emb: Vec<f32>,
    inp_w: Vec<f32>,
    inp_b: Vec<f32>,
    blk: Vec<Blk>,
    gproj_w: Vec<f32>,
    gproj_b: Vec<f32>,
    frame_w: Vec<f32>,   // [3, PH]（能量 / 清浊 / F0 残差）
    frame_b: Vec<f32>,
    syl_w: Vec<f32>,     // [2, PH]
    syl_b: Vec<f32>,
    anchor_w: Vec<f32>,  // [1, PH]
    anchor_b: Vec<f32>,
}

pub fn load_proso_v3(path: &str) -> ProsoV3 {
    let bytes = fs::read(path).expect("ProsoNet v3 权重读不到");
    let mut d = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) { d.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]])); }
    let mut p = 0usize;
    let emb = take(&d, &mut p, NCLS * PH).to_vec();
    let inp_w = take(&d, &mut p, PH * (PH + 3) * 3).to_vec();
    let inp_b = take(&d, &mut p, PH).to_vec();
    let mut blk = Vec::new();
    for _ in 0..PB {
        let gamma = take(&d, &mut p, PH).to_vec();
        let dw_w = take(&d, &mut p, PH * 5).to_vec();
        let dw_b = take(&d, &mut p, PH).to_vec();
        let ln_w = take(&d, &mut p, PH).to_vec();
        let ln_b = take(&d, &mut p, PH).to_vec();
        let pw1_w = take(&d, &mut p, 2 * PH * PH).to_vec();
        let pw1_b = take(&d, &mut p, 2 * PH).to_vec();
        let pw2_w = take(&d, &mut p, PH * 2 * PH).to_vec();
        let pw2_b = take(&d, &mut p, PH).to_vec();
        let q1 = quantize(&pw1_w, 2 * PH, PH);
        let q2 = quantize(&pw2_w, PH, 2 * PH);
        blk.push(Blk { dil: 1, gamma, dw_w, dw_b, ln_w, ln_b,
                       pw1_w, pw1_b, pw2_w, pw2_b, q_pw1: q1, q_pw2: q2 });
    }
    let gproj_w = take(&d, &mut p, PH * PH).to_vec();
    let gproj_b = take(&d, &mut p, PH).to_vec();
    let frame_w = take(&d, &mut p, 3 * PH).to_vec();
    let frame_b = take(&d, &mut p, 3).to_vec();
    let syl_w = take(&d, &mut p, 2 * PH).to_vec();
    let syl_b = take(&d, &mut p, 2).to_vec();
    let anchor_w = take(&d, &mut p, PH).to_vec();
    let anchor_b = take(&d, &mut p, 1).to_vec();
    ProsoV3 { emb, inp_w, inp_b, blk, gproj_w, gproj_b,
              frame_w, frame_b, syl_w, syl_b, anchor_w, anchor_b }
}

impl ProsoV3 {
    /// 返回 (帧级 [2,T]：能量/清浊 logit, 音节级 [2,S]：相对起点/斜率, anchor)。
    pub fn forward(&self, ids: &[usize], feats: &[f32], syl_of: &[usize], n_syl: usize,
                   t: usize, valid_end: usize) -> (Vec<f32>, Vec<f32>, f32) {
        let cin = PH + 3;
        let mut x = vec![0f32; cin * t];
        for ti in 0..t {
            let e = &self.emb[ids[ti] * PH..(ids[ti] + 1) * PH];
            for c in 0..PH { x[c * t + ti] = e[c]; }
            x[PH * t + ti] = feats[ti];
            x[(PH + 1) * t + ti] = feats[t + ti];
            x[(PH + 2) * t + ti] = feats[2 * t + ti];
        }
        let mut h = conv1d_dense(&x, t, cin, PH, 3, &self.inp_w, &self.inp_b);
        for blk in &self.blk {
            let mut y = h.clone();
            depthwise(&mut y, t, PH, &blk.dw_w, &blk.dw_b, 1);
            layer_norm(&mut y, t, PH, &blk.ln_w, &blk.ln_b);
            let mut z = matmul_1x1(&y, t, PH, 2 * PH, &blk.pw1_w, &blk.pw1_b);
            for v in z.iter_mut() { *v = gelu(*v); }
            let w2 = matmul_1x1(&z, t, 2 * PH, PH, &blk.pw2_w, &blk.pw2_b);
            for c in 0..PH {
                let g = blk.gamma[c];
                for ti in 0..t { h[c * t + ti] += g * w2[c * t + ti]; }
            }
        }
        // 句级偏置（与 v2 相同的 gproj）
        // 两个均值，别混：
        //   · gproj 用**全帧**均值（Python `h.mean(2)`）
        //   · anchor 用 **0..最后一个音节结束** 的均值（Python 的 `sent`）
        let mut mean = vec![0f32; PH];
        for ti in 0..t {
            for c in 0..PH { mean[c] += h[c * t + ti]; }
        }
        if t > 0 { for c in 0..PH { mean[c] /= t as f32; } }
        let ve = valid_end.min(t).max(1);
        let mut g = vec![0f32; PH];
        for c in 0..PH {
            let mut acc = self.gproj_b[c];
            for k in 0..PH { acc += self.gproj_w[c * PH + k] * mean[k]; }
            g[c] = acc;
        }
        for c in 0..PH {
            let gv = g[c];
            for ti in 0..t { h[c * t + ti] += gv; }
        }
        // anchor 的句级均值必须在 **加完 g 之后** 算（Python 是 h + g 再 mean）
        let mut sent = vec![0f32; PH];
        for ti in 0..ve {
            for c in 0..PH { sent[c] += h[c * t + ti]; }
        }
        for c in 0..PH { sent[c] /= ve as f32; }
        // 帧级头（能量 / 清浊）
        let frame = matmul_1x1(&h, t, PH, 3, &self.frame_w, &self.frame_b);
        // 音节池化 → 音节头
        let mut pooled = vec![0f32; PH * n_syl.max(1)];
        let mut ns = vec![0f32; n_syl.max(1)];
        for ti in 0..t {
            let s = syl_of[ti];
            if s == usize::MAX || s >= n_syl { continue; }
            ns[s] += 1.0;
            for c in 0..PH { pooled[c * n_syl + s] += h[c * t + ti]; }
        }
        for s in 0..n_syl {
            let d = ns[s].max(1.0);
            for c in 0..PH { pooled[c * n_syl + s] /= d; }
        }
        let syl = if n_syl > 0 {
            matmul_1x1(&pooled, n_syl, PH, 2, &self.syl_w, &self.syl_b)
        } else { vec![0f32; 2] };
        // 句级 anchor
        let mut anchor = self.anchor_b[0];
        for c in 0..PH { anchor += self.anchor_w[c] * sent[c]; }
        if std::env::var("TTS_DUMP_SENT").is_ok() {
            let mut raw = Vec::new();
            raw.extend_from_slice(&(ve as u32).to_le_bytes());
            for &v in &sent { raw.extend_from_slice(&v.to_le_bytes()); }
            let _ = std::fs::write("/tmp/tts_sent.bin", raw);
        }
        (frame, syl, anchor)
    }
}

#[cfg(test)]
mod q8_tests {
    use super::*;

    #[test]
    fn q8_scalar_matches_fp32_roughly() {
        let (t, cin, cout) = (7usize, 32usize, 8usize);
        let x: Vec<f32> = (0..cin * t).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 2.0).collect();
        let w: Vec<f32> = (0..cout * cin).map(|i| ((i * 53 % 89) as f32 / 89.0 - 0.5) * 0.2).collect();
        let b: Vec<f32> = (0..cout).map(|i| (i as f32) * 0.01).collect();
        let y_fp = matmul_1x1(&x, t, cin, cout, &w, &b);
        let qm = quantize(&w, cout, cin);
        let y_q = matmul_q8_scalar(&x, t, cin, cout, &qm, &b);
        let rel: f32 = y_fp.iter().zip(&y_q).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
            / y_fp.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-6);
        println!("q8 scalar max rel err={rel}");
        assert!(rel < 0.05, "q8 scalar error too big: {rel}");
    }
}
