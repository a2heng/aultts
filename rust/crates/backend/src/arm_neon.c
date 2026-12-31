// TTS int8 GEMM 内核（armeabi-v7a）。
//
// 稳定版 Rust 的 core::arch::arm NEON intrinsics 还没开放，所以这一档用 NDK clang 编 C；
// build.rs 只在 target_arch = "arm" 时编译。
//
// 算法与 Rust 里 aarch64 的 q8_rows_neon 相同：每帧先量化，这里算
//   y[row][ti] = ws[row] * xs[ti] * Σ w[row][ci] * xq[ti][ci] + bias[row]
// i8 点积用 vmlal_s16（8 位先升 16 位，再乘加进 32 位），armv7 没有 vdotq_s32。
//
// 寄存器预算：armv7 只有 16 个 q 寄存器。这里做 4 行 × 1 帧：
// 每行 2 个累加器（低/高半），共 8 个；4 个权重 + 1 个 x 向量 = 13 个。
// x 向量被 4 行复用，平均每条 vmlal 只需要 0.2 次 x 载入。

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

static inline int32_t hsum_s32(int32x4_t a, int32x4_t b) {
    int32x2_t s = vadd_s32(vget_low_s32(a), vget_high_s32(a));
    s = vadd_s32(s, vadd_s32(vget_low_s32(b), vget_high_s32(b)));
    return vget_lane_s32(s, 0) + vget_lane_s32(s, 1);
}

// xq [t][cin] int8（每帧一行），w [cout][cin] int8，ws/bias 每行一个。
void bren_q8_rows_neon(const int8_t *xq, const float *xs, const int8_t *w,
                           const float *ws, const float *bias, int t, int cin,
                           int co0, float *yb, int rows) {
    int r0 = 0;
    for (; r0 + 4 <= rows; r0 += 4) {
        const int8_t *w0 = w + (size_t)(co0 + r0) * cin;
        const int8_t *w1 = w0 + cin;
        const int8_t *w2 = w1 + cin;
        const int8_t *w3 = w2 + cin;
        for (int ti = 0; ti < t; ti++) {
            const int8_t *xr = xq + (size_t)ti * cin;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
            int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
            int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
            int ci = 0;
            for (; ci + 16 <= cin; ci += 16) {
                const int8x16_t xv = vld1q_s8(xr + ci);
                const int16x8_t xl = vmovl_s8(vget_low_s8(xv));
                const int16x8_t xh = vmovl_s8(vget_high_s8(xv));
                {
                    const int8x16_t wv = vld1q_s8(w0 + ci);
                    const int16x8_t wl = vmovl_s8(vget_low_s8(wv));
                    const int16x8_t wh = vmovl_s8(vget_high_s8(wv));
                    a0 = vmlal_s16(a0, vget_low_s16(wl), vget_low_s16(xl));
                    a1 = vmlal_s16(a1, vget_high_s16(wl), vget_high_s16(xl));
                    a0 = vmlal_s16(a0, vget_low_s16(wh), vget_low_s16(xh));
                    a1 = vmlal_s16(a1, vget_high_s16(wh), vget_high_s16(xh));
                }
                {
                    const int8x16_t wv = vld1q_s8(w1 + ci);
                    const int16x8_t wl = vmovl_s8(vget_low_s8(wv));
                    const int16x8_t wh = vmovl_s8(vget_high_s8(wv));
                    b0 = vmlal_s16(b0, vget_low_s16(wl), vget_low_s16(xl));
                    b1 = vmlal_s16(b1, vget_high_s16(wl), vget_high_s16(xl));
                    b0 = vmlal_s16(b0, vget_low_s16(wh), vget_low_s16(xh));
                    b1 = vmlal_s16(b1, vget_high_s16(wh), vget_high_s16(xh));
                }
                {
                    const int8x16_t wv = vld1q_s8(w2 + ci);
                    const int16x8_t wl = vmovl_s8(vget_low_s8(wv));
                    const int16x8_t wh = vmovl_s8(vget_high_s8(wv));
                    c0 = vmlal_s16(c0, vget_low_s16(wl), vget_low_s16(xl));
                    c1 = vmlal_s16(c1, vget_high_s16(wl), vget_high_s16(xl));
                    c0 = vmlal_s16(c0, vget_low_s16(wh), vget_low_s16(xh));
                    c1 = vmlal_s16(c1, vget_high_s16(wh), vget_high_s16(xh));
                }
                {
                    const int8x16_t wv = vld1q_s8(w3 + ci);
                    const int16x8_t wl = vmovl_s8(vget_low_s8(wv));
                    const int16x8_t wh = vmovl_s8(vget_high_s8(wv));
                    d0 = vmlal_s16(d0, vget_low_s16(wl), vget_low_s16(xl));
                    d1 = vmlal_s16(d1, vget_high_s16(wl), vget_high_s16(xl));
                    d0 = vmlal_s16(d0, vget_low_s16(wh), vget_low_s16(xh));
                    d1 = vmlal_s16(d1, vget_high_s16(wh), vget_high_s16(xh));
                }
            }
            int s0 = hsum_s32(a0, a1), s1 = hsum_s32(b0, b1);
            int s2 = hsum_s32(c0, c1), s3 = hsum_s32(d0, d1);
            for (; ci < cin; ci++) {
                const int xv = (int)xr[ci];
                s0 += (int)w0[ci] * xv;
                s1 += (int)w1[ci] * xv;
                s2 += (int)w2[ci] * xv;
                s3 += (int)w3[ci] * xv;
            }
            const float xsf = xs[ti];
            yb[(size_t)r0 * t + ti] = ws[co0 + r0] * xsf * (float)s0 + bias[co0 + r0];
            yb[(size_t)(r0 + 1) * t + ti] = ws[co0 + r0 + 1] * xsf * (float)s1 + bias[co0 + r0 + 1];
            yb[(size_t)(r0 + 2) * t + ti] = ws[co0 + r0 + 2] * xsf * (float)s2 + bias[co0 + r0 + 2];
            yb[(size_t)(r0 + 3) * t + ti] = ws[co0 + r0 + 3] * xsf * (float)s3 + bias[co0 + r0 + 3];
        }
    }
    // 行尾巴：单行
    for (; r0 < rows; r0++) {
        const int8_t *w0 = w + (size_t)(co0 + r0) * cin;
        const float ws0 = ws[co0 + r0];
        const float bv = bias[co0 + r0];
        for (int ti = 0; ti < t; ti++) {
            const int8_t *xr = xq + (size_t)ti * cin;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int ci = 0;
            for (; ci + 16 <= cin; ci += 16) {
                const int8x16_t wv = vld1q_s8(w0 + ci);
                const int8x16_t xv = vld1q_s8(xr + ci);
                const int16x8_t wl = vmovl_s8(vget_low_s8(wv));
                const int16x8_t wh = vmovl_s8(vget_high_s8(wv));
                const int16x8_t xl = vmovl_s8(vget_low_s8(xv));
                const int16x8_t xh = vmovl_s8(vget_high_s8(xv));
                a0 = vmlal_s16(a0, vget_low_s16(wl), vget_low_s16(xl));
                a1 = vmlal_s16(a1, vget_high_s16(wl), vget_high_s16(xl));
                a0 = vmlal_s16(a0, vget_low_s16(wh), vget_low_s16(xh));
                a1 = vmlal_s16(a1, vget_high_s16(wh), vget_high_s16(xh));
            }
            int d = hsum_s32(a0, a1);
            for (; ci < cin; ci++) d += (int)w0[ci] * (int)xr[ci];
            yb[(size_t)r0 * t + ti] = ws0 * xs[ti] * (float)d + bv;
        }
    }
}
