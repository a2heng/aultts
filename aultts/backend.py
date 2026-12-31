#!/usr/bin/env python3
"""IDS v3 TTS acoustic model (inference).

TokenEncoder -> DurationHead -> frame expansion -> FrameTrunk -> ProsodyHead
-> AcousticDecoder -> (log magnitude, phase) -> iSTFT.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aultts.audio import SR, HOP, NFFT, N_BINS
from aultts.ids import N_CLS, id_to_name
from aultts.mel_bottleneck import MelBottleneckHead, mel_projection_matrix


class Block(nn.Module):
    """Gated residual depthwise Conv1d block (dilated temporal trunk)."""

    def __init__(self, c: int, dilation: int = 1, mid: int | None = None):
        super().__init__()
        m = int(mid) if mid is not None else 2 * c
        self.c = c
        self.mid = m
        self.dw = nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation, groups=c)
        self.ln = nn.LayerNorm(c)
        self.pw1 = nn.Conv1d(c, m, 1)
        self.pw2 = nn.Conv1d(m, c, 1)
        self.gamma = nn.Parameter(torch.full((1, c, 1), 1e-2))

    def forward(self, x):
        h = self.dw(x)
        h = self.ln(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.gamma * h


LOGMAG_MIN, LOGMAG_MAX = -8.0, 5.0
# Low-band branch: below ~2 kHz on a 2048 NFFT / 1024 HOP grid; high band
# remains on the main 1024/512 grid. A raised-cosine crossover blends the
# residual band smoothly; residual=0 is exact identity.
LF_NFFT = 2048
LF_HOP = 1024
LF_MAX_HZ = 2500.0
LF_N_BINS = int(math.floor(LF_MAX_HZ * LF_NFFT / SR)) + 1
LF_XOVER_LO_HZ = 1700.0
LF_XOVER_HI_HZ = 2400.0
LF_RES_MAX = 2.5
SYNTH_GATE_LOG = -5.5
SYNTH_GATE_WIDTH = 0.5
F0_MIN, F0_MAX = 50.0, 500.0
LOUD_ACTIVE = -3.0
# Inference-time per-speaker F0 range (Hz): clamps the voiced-frame median
# while preserving relative intonation contours.
_F0_CAL_LO_HZ = (236.5, 91.9)   # NV1, NAN1
_F0_CAL_HI_HZ = (289.3, 106.1)
# Maximum single-phone duration in frames (~299 ms on this grid).
MAX_PHONE_FRAMES = max(1, int(round(14 * 512 / HOP)))
PHASE_GEN_SCALE = 4.0


def cap_phone_durations(tokens, durs, max_frames: int = MAX_PHONE_FRAMES):
    return [min(int(d), int(max_frames)) if 11 <= int(t) <= 308 else int(d)
            for t, d in zip(tokens, durs)]


DEFAULT_DEC_DILATIONS = (1, 4, 1, 2, 1, 4, 1, 2, 4, 8, 1, 2)
DEFAULT_FRAME_DILATIONS = (1, 2, 4, 8)
_HANN_CACHE: dict = {}


def logmag_to_mag(x):
    """Inverse log-magnitude transform: subtract the additive floor."""
    floor = math.exp(LOGMAG_MIN)
    return (torch.exp(x.clamp(LOGMAG_MIN, LOGMAG_MAX)) - floor).clamp_min(0.0)


def logmag_to_synth_mag(x):
    """Inference synthesis magnitude: exact floor inverse + soft spectral gate."""
    mag = logmag_to_mag(x)
    return mag * torch.sigmoid((x - SYNTH_GATE_LOG) / SYNTH_GATE_WIDTH)


_LF_XOVER_CACHE: dict = {}


def lf_crossfade_weight(device, dtype=torch.float32):
    """[LF_N_BINS] smooth raised-cosine crossover: 1 below 1.7k -> 0 above 2.4k.

    Keeps complete harmonics near ~2k (no brick-wall split); bins above 2.4k
    have exactly zero residual so main 1024/512 waveform stays untouched there.
    """
    key = (str(device), str(dtype))
    w = _LF_XOVER_CACHE.get(key)
    if w is None:
        f = torch.arange(LF_N_BINS, device=device, dtype=torch.float32) * (SR / LF_NFFT)
        t = ((f - LF_XOVER_LO_HZ) / (LF_XOVER_HI_HZ - LF_XOVER_LO_HZ)).clamp(0.0, 1.0)
        w = (0.5 * (1.0 + torch.cos(math.pi * t))).to(dtype)
        _LF_XOVER_CACHE[key] = w
    return w


def lf_stft(wav):
    """Low-band analysis grid: NFFT2048/HOP1024, keep bins 0..LF_N_BINS-1 (<2kHz)."""
    w = hann_cached(LF_NFFT, wav.device)
    s = torch.stft(wav, LF_NFFT, LF_HOP, LF_NFFT, window=w, center=True,
                   return_complex=True)
    return s[:, :LF_N_BINS, :]


def lf_istft(logmag_low, phase_low, length: int, gated: bool = True):
    """Synthesize low-band (<2kHz) waveform on NFFT2048/HOP1024 grid."""
    lm = logmag_low.float()
    ph = phase_low.float()
    if gated:
        mag = logmag_to_synth_mag(lm)
    else:
        mag = (torch.exp(lm.clamp(LOGMAG_MIN, LOGMAG_MAX)) - math.exp(LOGMAG_MIN)).clamp_min(0.0)
    spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
    full = torch.zeros(spec.shape[0], LF_NFFT // 2 + 1, spec.shape[2],
                       dtype=spec.dtype, device=spec.device)
    full[:, :LF_N_BINS, :] = spec
    z = torch.zeros(spec.shape[0], LF_NFFT // 2 + 1, 1,
                    dtype=spec.dtype, device=spec.device)
    w = torch.istft(torch.cat([full, z], 2), n_fft=LF_NFFT, hop_length=LF_HOP,
                    win_length=LF_NFFT, window=hann_cached(LF_NFFT, spec.device),
                    center=True, length=int(length))
    return w[:, :int(length)]


def arch_kwargs(arch: dict | None) -> dict:
    """Map checkpoint `arch` metadata to TtsModelV3 constructor arguments."""
    a = arch or {}
    is_conv = "use_ctx_conv" in a
    if is_conv:
        use_ctx_gru = bool(a.get("use_ctx_gru", False))
        use_word_gru = bool(a.get("use_word_gru", False))
        use_ctx_conv = bool(a.get("use_ctx_conv", True))
    else:
        use_ctx_gru = bool(a.get("use_ctx_gru", True))
        use_word_gru = bool(a.get("use_word_gru", True))
        use_ctx_conv = False
    return dict(
        tok_dim=a.get("tok_dim", 192),
        ch=a.get("ch", 256),
        f0_hidden=a.get("f0_hidden", 128),
        dec_dilations=tuple(a.get("dec_dilations", DEFAULT_DEC_DILATIONS)),
        frame_dilations=tuple(a.get("frame_dilations", DEFAULT_FRAME_DILATIONS)),
        use_wide_out=bool(a.get("use_wide_out", True)),
        use_harmonic_gen=bool(a.get("use_harmonic_gen", False)),
        use_lf=bool(a.get("use_lf", False)),
        use_spec_post=bool(a.get("use_spec_post", False)),
        use_mel_bottleneck=bool(a.get("use_mel_bottleneck", False)),
        mel_bins=int(a.get("mel_bins", 128)),
        mel_dec_dim=int(a.get("mel_dec_dim", 256)),
        mel_dec_kt=int(a.get("mel_dec_kt", 5)),
        mel_phase_hidden=bool(a.get("mel_phase_hidden", True)),
        mel_dec2_dim=int(a.get("mel_dec2_dim", 0)),
        mel_dec3_dim=int(a.get("mel_dec3_dim", 0)),
        mel_phase_res2_hid=int(a.get("mel_phase_res2_hid", 0)),
        use_mel_unet=bool(a.get("use_mel_unet", False)),
        use_phase_inc=bool(a.get("use_phase_inc", False)),
        use_phase_refine=bool(a.get("use_phase_refine", False)),
        use_phase_gen=bool(a.get("use_phase_gen", False)),
        use_freq_conv=bool(a.get("use_freq_conv", False)),
        use_bnd_ctx=bool(a.get("use_bnd_ctx", False)),
        use_gate=bool(a.get("use_gate", False)),
        use_sep_tone=bool(a.get("use_sep_tone", False)),
        n_speakers=int(a.get("n_speakers", 0)),
        speaker_hint=int(a.get("speaker_hint", -1)),
        use_sound_space=bool(a.get("use_sound_space", False)),
        sound_space_gate_db=float(a.get("sound_space_gate_db", 0.0)),
        sound_space_lo_hz=float(a.get("sound_space_lo_hz", 3000.0)),
        sound_space_hi_hz=float(a.get("sound_space_hi_hz", 12000.0)),
        infer_loud_scale=float(a.get("infer_loud_scale", 1.0)),
        infer_loud_bias=float(a.get("infer_loud_bias", 0.0)),
        use_ctx_gru=use_ctx_gru,
        use_word_gru=use_word_gru,
        use_ctx_conv=use_ctx_conv,
        ctx_conv_dilations=tuple(a.get("ctx_conv_dilations", (4, 8))),
        ctx_conv_kernel=int(a.get("ctx_conv_kernel", 7)),
        dec_mids=tuple(a["dec_mids"]) if a.get("dec_mids") is not None else None,
        frame_mids=tuple(a["frame_mids"]) if a.get("frame_mids") is not None else None,
        tok_mids=tuple(a["tok_mids"]) if a.get("tok_mids") is not None else None,
        ctx_conv_mids=tuple(a["ctx_conv_mids"]) if a.get("ctx_conv_mids") is not None else None,
        prosody_mids=tuple(a["prosody_mids"]) if a.get("prosody_mids") is not None else None,
        prosody_f0_mids=tuple(a["prosody_f0_mids"]) if a.get("prosody_f0_mids") is not None else None,
    )


_HARM_MAT_CACHE: dict = {}


def harmonic_band_matrix(device, dtype=torch.float32, n_bands: int = 32,
                         fmin: float = 100.0, fmax: float = 12000.0):
    """[N_BINS, n_bands] triangular interpolation in log-frequency bands."""
    key = (str(device), str(dtype), int(n_bands), float(fmin), float(fmax))
    m = _HARM_MAT_CACHE.get(key)
    if m is not None:
        return m
    freqs = torch.arange(N_BINS, device=device, dtype=torch.float32) * (SR / NFFT)
    centers = torch.exp(torch.linspace(math.log(fmin), math.log(fmax), n_bands,
                                       device=device))
    lf = torch.log(freqs.clamp_min(1.0))
    lc = torch.log(centers)
    # triangular hat between neighbouring band centers
    out = torch.zeros(N_BINS, n_bands, device=device, dtype=torch.float32)
    idx = torch.searchsorted(lc, lf)
    lo = (idx - 1).clamp(0, n_bands - 1)
    hi = idx.clamp(0, n_bands - 1)
    denom = (lc[hi] - lc[lo]).clamp_min(1e-6)
    w = ((lf - lc[lo]) / denom).clamp(0.0, 1.0)
    rows = torch.arange(N_BINS, device=device)
    out[rows, lo] += (1.0 - w)
    out[rows, hi] += w
    # edge clamp: below first / above last center
    below = lf <= lc[0]
    above = lf >= lc[-1]
    out[below] = 0.0; out[below, 0] = 1.0
    out[above] = 0.0; out[above, -1] = 1.0
    m = out.to(dtype=dtype)
    _HARM_MAT_CACHE[key] = m
    return m


class HarmonicResBlock(nn.Module):
    """谐波梳预测头的残差块（窄瓶颈 128，depthwise k3 + 残差）。"""
    def __init__(self, ch: int, hid: int = 128):
        super().__init__()
        self.inp = nn.Conv1d(int(ch), int(hid), 1)
        self.dw = nn.Conv1d(int(hid), int(hid), 3, padding=1, groups=int(hid))
        self.out = nn.Conv1d(int(hid), int(ch), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = F.gelu(self.inp(x))
        h = F.gelu(self.dw(h))
        return x + self.out(h)


class HarmonicGenerator(nn.Module):
    """F0/voicing-conditioned STFT-domain harmonic comb generator."""

    def __init__(self, ch: int, n_bands: int = 32, n_blocks: int = 2):
        super().__init__()
        self.n_bands = int(n_bands)
        self.blocks = nn.ModuleList([HarmonicResBlock(ch) for _ in range(int(n_blocks))])
        self.last = nn.Conv1d(int(ch), self.n_bands, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def _contrast(self, hidden, f0_hz, voicing):
        h = hidden
        for blk in self.blocks:
            h = blk(h)
        contrast = self.last(h)  # [B, BANDS, T] signed band contrast (0 at init)
        stat = contrast.detach().abs().mean()
        f = torch.nan_to_num(f0_hz.float(), nan=120.0, posinf=500.0,
                             neginf=60.0).clamp(60.0, 500.0).unsqueeze(1)  # [B,1,T]
        freqs = (torch.arange(N_BINS, device=hidden.device, dtype=hidden.dtype)
                 * (SR / NFFT)).view(1, -1, 1)
        ratio = torch.nan_to_num(freqs / f, nan=0.0, posinf=1e5, neginf=0.0)
        k = ratio.round().clamp(1.0, 1e4)
        dist = (freqs - k * f).abs()
        sigma = (0.16 * f).clamp(10.0, 38.0)
        comb = torch.exp(-0.5 * (dist / sigma) ** 2)
        gate = voicing.clamp(0.0, 1.0).unsqueeze(1)
        return contrast, comb, gate, stat, freqs, f

    @staticmethod
    def _order_bins(order, freqs, f):
        if order is None:
            return None
        B, K, T = order.shape
        ratio = torch.nan_to_num(freqs / f, nan=0.0, posinf=1e5, neginf=0.0)
        k = ratio.round()                     # [B,F,T]
        ok = (k >= 1) & (k <= float(K))
        idx = (k - 1).clamp(0, K - 1).long()  # [B,F,T]
        idx = torch.nan_to_num(idx, nan=0.0).clamp(0, K - 1)
        ob = order.gather(1, idx)             # [B,F,T]
        return ob * ok.to(order.dtype)

    def forward(self, hidden, f0_hz, voicing, order=None):
        contrast, comb, gate, stat, freqs, f = self._contrast(hidden, f0_hz, voicing)
        mat = harmonic_band_matrix(hidden.device, hidden.dtype, self.n_bands)
        contrast_bins = torch.einsum("fk,bkt->bft", mat, contrast)
        order_bins = self._order_bins(order, freqs, f)
        if order_bins is not None:
            contrast_bins = contrast_bins + order_bins
        delta = gate * contrast_bins * (comb - 0.2)
        return delta, stat

    def forward_mel(self, hidden, f0_hz, voicing, n_mels: int = 256, order=None):
        """Mel-domain harmonic contrast residual [B,n_mels,T] (no 1025 conv)."""
        contrast, comb, gate, stat, freqs, f = self._contrast(hidden, f0_hz, voicing)
        mat = harmonic_band_matrix(hidden.device, hidden.dtype, self.n_bands)
        contrast_bins = torch.einsum("fk,bkt->bft", mat, contrast)
        order_bins = self._order_bins(order, freqs, f)
        if order_bins is not None:
            contrast_bins = contrast_bins + order_bins
        delta_bins = gate * contrast_bins * (comb - 0.2)
        M = mel_projection_matrix(N_BINS, NFFT, hidden.device, int(n_mels),
                                  fmin=0.0, fmax=12000.0).to(delta_bins.dtype)
        delta_mel = torch.einsum("mf,bft->bmt", M, delta_bins)
        return delta_mel, stat


def hann_cached(n: int, device, dtype=torch.float32):
    key = (int(n), str(device), str(dtype))
    w = _HANN_CACHE.get(key)
    if w is None:
        w = torch.hann_window(n, device=device, dtype=dtype)
        _HANN_CACHE[key] = w
    return w


def tone_final_tables(n_cls: int = N_CLS):
    """中文韵母 token -> (tone 1..5, final class >=1)；非中文韵母/声母/标点为 0。"""
    names = id_to_name()
    finals: dict[str, int] = {}
    tones: list[int] = []
    fins: list[int] = []
    for i in range(n_cls):
        nm = names.get(i, "")
        if nm.startswith("zh_") and nm[-1:].isdigit():
            base = nm[3:-1]
            if base not in finals:
                finals[base] = len(finals) + 1
            tones.append(int(nm[-1]))
            fins.append(finals[base])
        else:
            tones.append(0)
            fins.append(0)
    return tones, fins, finals


def tone_table(n_cls: int = N_CLS) -> list[int]:
    return tone_final_tables(n_cls)[0]


def final_table(n_cls: int = N_CLS) -> list[int]:
    return tone_final_tables(n_cls)[1]


_TONE_LIST, _FINAL_LIST, FINAL_NAMES = tone_final_tables()
N_FINAL = len(FINAL_NAMES) + 1
_TONE_ARR = np.asarray(_TONE_LIST, dtype=np.int64)
_FINAL_ARR = np.asarray(_FINAL_LIST, dtype=np.int64)


def phone_tone_tables(n_cls: int = N_CLS):
    """词表 token -> (无声调音素 base id, 声调 1..5/0, base 名列表)。

    中文带调韵母（如 zh_ong1）拆成「无声调音素 zh_ong」+「声调 1」；
    声母/英文/标点等非带调 token 音素为自身、声调为 0。
    """
    names = id_to_name()
    base_map: dict[str, int] = {}
    base_names: list[str] = []
    base_ids: list[int] = []
    tones: list[int] = []
    for i in range(n_cls):
        nm = names.get(i, "")
        if nm.startswith("zh_") and nm[-1:].isdigit():
            base, tone = nm[:-1], int(nm[-1])
        else:
            base, tone = nm, 0
        bi = base_map.get(base)
        if bi is None:
            bi = len(base_names)
            base_map[base] = bi
            base_names.append(base)
        base_ids.append(bi)
        tones.append(tone)
    return base_ids, tones, base_names


_PHONE_BASE_IDS, _PHONE_TONES, PHONE_BASE_NAMES = phone_tone_tables()
N_PHONE_BASE = len(PHONE_BASE_NAMES)
_PHONE_BASE_ARR = np.asarray(_PHONE_BASE_IDS, dtype=np.int64)
_PHONE_TONE_ARR = np.asarray(_PHONE_TONES, dtype=np.int64)


def split_legacy_token_embedding(weight):
    """Split combined token embedding into base-phone and tone embeddings."""
    import torch
    w = weight.detach().float().cpu()
    D = w.shape[1]
    base = torch.zeros(N_PHONE_BASE, D)
    has_tone = {}
    for tid in range(min(w.shape[0], N_CLS)):
        bi = int(_PHONE_BASE_ARR[tid]); tone = int(_PHONE_TONE_ARR[tid])
        if tone == 0:
            base[bi] = w[tid]
        else:
            has_tone.setdefault(bi, []).append((tone, w[tid]))
    for bi, rows in has_tone.items():
        base[bi] = torch.stack([r for _, r in rows]).mean(0)
    tone = torch.zeros(6, D)
    sums = torch.zeros(6, D); cnts = [0] * 6
    for bi, rows in has_tone.items():
        for t, v in rows:
            sums[t] += v - base[bi]; cnts[t] += 1
    for t in range(1, 6):
        if cnts[t]:
            tone[t] = sums[t] / cnts[t]
    return base, tone


class GRN1d(nn.Module):
    """ConvNeXt V2-style masked Global Response Normalization for 1D tokens."""

    def __init__(self, c: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, c, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1))

    def forward(self, x, mask):
        m = mask[:, None, :]
        denom = m.sum(2, keepdim=True).clamp_min(1.0)
        gx = torch.sqrt((x * x * m).sum(2, keepdim=True) / denom + 1e-6)
        nx = gx / (gx.mean(1, keepdim=True) + 1e-6)
        return x + self.gamma * (x * nx) + self.beta * m


class FastConvBlock(nn.Module):
    """快速卷积上下文块：大核 depthwise 膨胀卷积 + 1×1 扩张/压缩 + GRN。

    替代 TokenEncoder 的序列 BiGRU / 词级 BiGRU：无序列递归和 packed
    variable-length 小循环，所有 token 帧并行，移动端 NEON/SIMD 友好。
    """

    def __init__(self, c: int, dilation: int = 1, kernel: int = 7, expand: int = 2,
                 mid: int | None = None):
        super().__init__()
        m = int(mid) if mid is not None else expand * c
        self.c = c
        self.mid = m
        self.dw = nn.Conv1d(c, c, kernel, padding=dilation * (kernel - 1) // 2,
                            dilation=dilation, groups=c)
        self.ln = nn.LayerNorm(c)
        self.pw1 = nn.Conv1d(c, m, 1)
        self.grn = GRN1d(m)
        self.pw2 = nn.Conv1d(m, c, 1)
        self.gamma = nn.Parameter(torch.full((1, c, 1), 1e-2))

    def forward(self, x, mask):
        h = self.dw(x)
        h = self.ln(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(self.grn(F.gelu(self.pw1(h)), mask))
        return (x + self.gamma * h) * mask[:, None, :]


class TokenEncoder(nn.Module):
    def __init__(self, dim=192, n_blocks=4, dilations=(1, 2, 4, 1),
                 use_ctx_gru=True, use_word_gru=True,
                 use_ctx_conv=False, ctx_conv_dilations=(4, 8), ctx_conv_kernel=7,
                 block_mids=None, ctx_conv_mids=None, use_sep_tone=False):
        super().__init__()
        self.use_ctx_gru = use_ctx_gru
        self.use_word_gru = use_word_gru
        self.use_ctx_conv = use_ctx_conv
        self.use_sep_tone = bool(use_sep_tone)
        if self.use_sep_tone:
            # 分离式音+调：无声调音素 embedding + 声调 embedding 相加。
            # 音素内容（声母/韵母/英文/标点）与声调解耦，不再共用同一行 token 向量。
            self.base_emb = nn.Embedding(N_PHONE_BASE, dim)
            self.tone_emb = nn.Embedding(6, dim)
            nn.init.normal_(self.base_emb.weight, std=0.02)
            nn.init.zeros_(self.tone_emb.weight)
            self.register_buffer("base_tab", torch.tensor(_PHONE_BASE_ARR, dtype=torch.long),
                                 persistent=False)
            self.register_buffer("tone_tab", torch.tensor(_PHONE_TONE_ARR, dtype=torch.long),
                                 persistent=False)
            self.emb = None
        else:
            self.emb = nn.Embedding(N_CLS, dim, padding_idx=0)
        self.tail_emb = nn.Embedding(11, dim)
        self.struct = nn.Linear(2, dim)
        # Tail-phone flag projection (zero-initialized)
        self.tail_proj = nn.Linear(1, dim)
        nn.init.zeros_(self.tail_proj.weight)
        nn.init.zeros_(self.tail_proj.bias)
        # 双向 GRU 提供 token 序列级上下文，补局部卷积在跨音节/句子衔接上的不足
        if use_ctx_gru:
            self.ctx_gru = nn.GRU(dim, dim, num_layers=1, batch_first=True, bidirectional=True)
            self.ctx_proj = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.ctx_proj.weight)
            nn.init.zeros_(self.ctx_proj.bias)
        # Word-level structural features (zero-initialized)
        self.word_feat = nn.Linear(4, dim)
        nn.init.zeros_(self.word_feat.weight)
        nn.init.zeros_(self.word_feat.bias)
        # 词级 BiGRU：以整词为单位提供跨词上下文与短语级韵律走势
        if use_word_gru:
            self.word_gru = nn.GRU(dim, dim, num_layers=1, batch_first=True, bidirectional=True)
            self.word_ctx_proj = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.word_ctx_proj.weight)
            nn.init.zeros_(self.word_ctx_proj.bias)
        self.inp = nn.Conv1d(dim, dim, 3, padding=1)
        self.blocks = nn.ModuleList([
            Block(dim, d, mid=(block_mids[i] if block_mids is not None and i < len(block_mids) else None))
            for i, d in enumerate(dilations)
        ])
        if use_ctx_conv:
            self.ctx_conv_blocks = nn.ModuleList([
                FastConvBlock(dim, d, ctx_conv_kernel,
                              mid=(ctx_conv_mids[i] if ctx_conv_mids is not None and i < len(ctx_conv_mids) else None))
                for i, d in enumerate(ctx_conv_dilations)
            ])

    def _token_embed(self, tokens):
        if self.use_sep_tone:
            t = tokens.clamp(0, N_CLS - 1)
            return self.base_emb(self.base_tab[t]) + self.tone_emb(self.tone_tab[t])
        return self.emb(tokens)

    def forward(self, tokens, word_start, syl_start, tail_punct, tok_mask):
        x = (self._token_embed(tokens) + self.tail_emb(tail_punct.clamp(0, 10))
             + self.struct(torch.stack([word_start.float(), syl_start.float()], -1)))
        # 每个音节/分句/句尾最后一个音素 token 都标记为尾音位置（后接任意标点或行尾）
        N = tokens.shape[1]
        is_phone = (tokens >= 11) & (tokens <= 308) & (tok_mask > 0)
        is_punct = (tokens >= 1) & (tokens <= 10) & (tok_mask > 0)
        next_punct = torch.zeros_like(is_punct)
        if N > 1:
            next_punct[:, :-1] = is_punct[:, 1:]
        pos = torch.arange(1, N + 1, device=tokens.device).expand_as(tokens) * is_phone.long()
        last = pos.max(1, keepdim=True).values
        tail_flag = (is_phone & (next_punct | ((pos == last) & (last > 0)))).to(x.dtype)
        x = x + self.tail_proj(tail_flag[:, :, None])
        # Sequence-level context residual (zero-initialized projection)
        if self.use_ctx_gru:
            lengths = tok_mask.sum(1).long().clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True,
                                                       enforce_sorted=False)
            gout, _ = self.ctx_gru(packed)
            gout, _ = nn.utils.rnn.pad_packed_sequence(gout, batch_first=True, total_length=N)
            x = x + self.ctx_proj(gout) * tok_mask[:, :, None]
        # 词级结构：词内位置、词长、词首/词尾标志（按 phone token 计数）
        Bn, Nn = tokens.shape
        phone = (tokens >= 11) & (tokens <= 308) & (tok_mask > 0.5)
        ws = (word_start > 0.5) & phone
        prev_phone = torch.zeros_like(phone)
        if Nn > 1:
            prev_phone[:, 1:] = phone[:, :-1]
        new_word = phone & (ws | ~prev_phone)
        idx_n = torch.arange(Nn, device=tokens.device).expand(Bn, Nn)
        start_idx = torch.where(new_word, idx_n, torch.zeros_like(idx_n))
        start_idx = torch.cummax(start_idx, dim=1).values
        next_new = torch.zeros_like(new_word)
        next_phone = torch.zeros_like(phone)
        if Nn > 1:
            next_new[:, :-1] = new_word[:, 1:]
            next_phone[:, :-1] = phone[:, 1:]
        word_end = phone & (~next_phone | next_new)
        end_masked = torch.where(word_end, idx_n, torch.full_like(idx_n, Nn))
        end_idx = torch.flip(torch.cummin(torch.flip(end_masked, dims=[1]), dim=1).values, dims=[1])
        wpos = (idx_n - start_idx).clamp_min(0)
        wlen = (end_idx - start_idx + 1).clamp_min(1)
        pos_frac = wpos.float() / (wlen - 1).clamp_min(1).float()
        is_wstart = (idx_n == start_idx) & phone
        wfeat = torch.stack([pos_frac, torch.log1p(wlen.float()) / 3.0,
                             is_wstart.float(), word_end.float()], -1)
        x = x + self.word_feat(wfeat) * tok_mask[:, :, None]
        # 词级 BiGRU 上下文（按词平均池化 token 表示，输出广播回词内各 token）
        if self.use_word_gru:
            wid_raw = torch.cumsum(new_word.long(), dim=1) - 1
            wid = torch.where(phone, wid_raw, torch.full_like(wid_raw, -1))
            nwords = new_word.sum(1)
            maxw = int(nwords.max().item())
            if maxw > 0:
                b_ids = torch.arange(Bn, device=tokens.device)[:, None].expand(Bn, Nn)
                flat_key = (wid + b_ids * maxw)[phone]
                vals = x[phone]
                wsum = x.new_zeros((Bn * maxw, x.shape[-1]))
                wsum.index_add_(0, flat_key, vals)
                wcnt = x.new_zeros(Bn * maxw)
                wcnt.index_add_(0, flat_key, torch.ones_like(flat_key, dtype=x.dtype))
                wmean = wsum / wcnt.clamp_min(1.0)[:, None]
                wmean = wmean.view(Bn, maxw, x.shape[-1])
                wlens = nwords.clamp_min(1).cpu()
                packed_w = nn.utils.rnn.pack_padded_sequence(
                    wmean, wlens, batch_first=True, enforce_sorted=False)
                wgout, _ = self.word_gru(packed_w)
                wgout, _ = nn.utils.rnn.pad_packed_sequence(wgout, batch_first=True,
                                                           total_length=maxw)
                wctx = self.word_ctx_proj(wgout).reshape(Bn * maxw, x.shape[-1])
                safe_idx = (wid.clamp_min(0) + b_ids * maxw).reshape(-1)
                wg_tok = wctx[safe_idx].view(Bn, Nn, x.shape[-1]).transpose(1, 2)
                x = x + (wg_tok * phone[:, None, :].to(x.dtype)).transpose(1, 2)
        x = x.transpose(1, 2) * tok_mask[:, None, :]
        x = self.inp(x) * tok_mask[:, None, :]
        for b in self.blocks:
            x = b(x) * tok_mask[:, None, :]
        if self.use_ctx_conv:
            for b in self.ctx_conv_blocks:
                x = b(x, tok_mask)
        # 句级池化上下文
        denom = tok_mask.sum(1).clamp_min(1.0)[:, None]
        ctx = (x * tok_mask[:, None, :]).sum(2) / denom
        x = x + ctx[:, :, None]
        return x


class ProsodyHead(nn.Module):
    def __init__(self, ch=256, hidden=128, block_mids=None, f0_block_mids=None):
        super().__init__()
        self.head3 = nn.Conv1d(ch, 3, 1)
        self.etone = nn.Embedding(6, 32)
        self.inp = nn.Conv1d(ch + 32 + 2, hidden, 3, padding=1)
        self.blocks = nn.ModuleList([
            Block(hidden, d, mid=(block_mids[i] if block_mids is not None and i < len(block_mids) else None))
            for i, d in enumerate((1, 4))
        ])
        self.out = nn.Conv1d(hidden, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.f0_basis = nn.Parameter(torch.zeros(6, 5))
        # 按韵母 + 声调分别建模 F0：final embedding、final×tone 轮廓基、final 基线偏置
        self.efinal = nn.Embedding(N_FINAL, ch)
        nn.init.zeros_(self.efinal.weight)
        self.f0_basis_ft = nn.Parameter(torch.zeros(N_FINAL, 6, 5))
        self.f0_final_bias = nn.Parameter(torch.zeros(N_FINAL))
        # Syllable-level F0 basis (normalized position within the syllable)
        self.f0_basis_syl = nn.Parameter(torch.zeros(6, 5))
        self.f0_basis_ft_syl = nn.Parameter(torch.zeros(N_FINAL, 6, 5))
        self.syl_proj = nn.Linear(1, ch)
        nn.init.zeros_(self.syl_proj.weight); nn.init.zeros_(self.syl_proj.bias)
        # 相邻音节声调上下文（零初始化，治跨音节 F0 脱节/跳变）
        self.eprev_tone = nn.Embedding(6, ch)
        self.enext_tone = nn.Embedding(6, ch)
        nn.init.zeros_(self.eprev_tone.weight); nn.init.zeros_(self.enext_tone.weight)
        # 词内相对位置（0..1，覆盖整个词）+ 词首/词尾/词长条件
        self.word_proj = nn.Linear(1, ch)
        nn.init.zeros_(self.word_proj.weight); nn.init.zeros_(self.word_proj.bias)
        self.word_ctx_proj = nn.Linear(3, ch)
        nn.init.zeros_(self.word_ctx_proj.weight); nn.init.zeros_(self.word_ctx_proj.bias)
        # Global sentence-level bias (zero-initialized)
        self.gproj = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.gproj.weight); nn.init.zeros_(self.gproj.bias)
        # Deeper F0 residual branch (zero-initialized output)
        self.f0_blocks = nn.ModuleList([
            Block(hidden, d, mid=(f0_block_mids[i] if f0_block_mids is not None and i < len(f0_block_mids) else None))
            for i, d in enumerate((1, 2, 4))
        ])
        self.f0_out = nn.Conv1d(hidden, 1, 1)
        nn.init.zeros_(self.f0_out.weight); nn.init.zeros_(self.f0_out.bias)
        self.register_buffer("tone_tab", torch.tensor(tone_table(), dtype=torch.long),
                             persistent=False)
        self.register_buffer("final_tab", torch.tensor(final_table(), dtype=torch.long),
                             persistent=False)

    def _basis(self, tone, pos, fin=None, basis=None, basis_ft=None):
        basis = self.f0_basis if basis is None else basis
        basis_ft = self.f0_basis_ft if basis_ft is None else basis_ft
        K = basis.shape[1]
        w = pos.clamp(0, 1) * (K - 1)
        i0 = w.floor().long().clamp(0, K - 2)
        fr = w - i0.float()
        b = basis[tone]
        if fin is not None:
            b = b + basis_ft[fin, tone] * (fin > 0).to(b.dtype)[..., None]
        lo = b.gather(-1, i0[..., None]).squeeze(-1)
        hi = b.gather(-1, (i0 + 1)[..., None]).squeeze(-1)
        return lo * (1 - fr) + hi * fr

    def forward(self, h, frame_ids, rel_pos, frame_tone=None, frame_final=None,
                syl_rel=None, prev_tone=None, next_tone=None, word_rel=None,
                word_ctx=None, spk_bias=None):
        o3 = self.head3(h)
        if spk_bias is not None:
            o3 = o3 + spk_bias[:, :, None]
        loud = o3[:, 0]
        f_base = o3[:, 1]
        v_logit = o3[:, 2]
        v_prob = torch.sigmoid(v_logit)
        tone = self.tone_tab[frame_ids] if frame_tone is None else frame_tone
        fin = torch.zeros_like(tone) if frame_final is None else frame_final
        srel = rel_pos if syl_rel is None else syl_rel
        h_in = h + self.syl_proj(srel[:, :, None]).transpose(1, 2)
        if prev_tone is not None:
            h_in = h_in + self.eprev_tone(prev_tone).transpose(1, 2)
        if next_tone is not None:
            h_in = h_in + self.enext_tone(next_tone).transpose(1, 2)
        if word_rel is not None:
            h_in = h_in + self.word_proj(word_rel[:, :, None]).transpose(1, 2)
        if word_ctx is not None:
            h_in = h_in + self.word_ctx_proj(word_ctx).transpose(1, 2)
        z = torch.cat([h_in + self.efinal(fin).transpose(1, 2),
                       self.etone(tone).transpose(1, 2),
                       rel_pos[:, None, :], v_prob[:, None, :]], 1)
        z = self.inp(z)
        for b in self.blocks:
            z = b(z)
        zc = z + self.gproj(z.mean(2))[:, :, None]
        f_res = self.out(zc).squeeze(1)
        zr = zc
        for b in self.f0_blocks:
            zr = b(zr)
        f_res2 = self.f0_out(zr).squeeze(1)
        f_bias = self.f0_final_bias[fin] * (fin > 0).to(h.dtype)
        b_tok = self._basis(tone, srel, fin, self.f0_basis, self.f0_basis_ft)
        b_syl = self._basis(tone, srel, fin, self.f0_basis_syl, self.f0_basis_ft_syl)
        logf0 = f_base + b_tok + b_syl + f_bias + f_res + f_res2
        return loud, logf0, v_logit, v_prob


_LOW_DELTA_SMOOTH_CACHE: dict = {}


def smooth_lowband_delta(delta, fmax_hz: float = 700.0):
    """对 spectral_post / phase_refine 的残差在 <700Hz 做 5 帧 [0.2]*5 时域平滑
    （replicate 边沿，零额外参数/近零计算）。抑制帧级残差抖动造成的 hop-rate
    23.4Hz 隆隆/粗糙声；高频残差原样保留，不损瞬态/细节。
    """
    T = delta.shape[-1]
    if T < 2:
        return delta
    key = (str(delta.device), str(delta.dtype), int(delta.shape[1]))
    cached = _LOW_DELTA_SMOOTH_CACHE.get(key)
    if cached is None:
        n_bins = int(delta.shape[1])
        freqs = torch.arange(n_bins, device=delta.device, dtype=torch.float32) * (SR / NFFT)
        mask = (freqs < float(fmax_hz)).to(delta.dtype)
        ker = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2], device=delta.device,
                           dtype=delta.dtype).view(1, 1, 1, 5)
        cached = (mask, ker)
        _LOW_DELTA_SMOOTH_CACHE[key] = cached
    mask, ker = cached
    xp = F.pad(delta[:, None, :, :], (2, 2, 0, 0), mode="replicate")
    sm = F.conv2d(xp, ker)[:, 0]
    return delta + (sm - delta) * mask[None, :, None]


class SpectralPostNet(nn.Module):
    """Frequency-axis 2D residual convolution (freq k7 x time k3, hid=8).

    Inputs [clamp(logmag), cos(phase), sin(phase)]; residuals add to
    logmag/phase. Output layers are zero-initialized (identity at init).
    """

    def __init__(self, hid: int = 8, kf: int = 7, kt: int = 3):
        super().__init__()
        self.conv_in = nn.Conv2d(3, int(hid), (int(kf), int(kt)),
                                 padding=(int(kf) // 2, int(kt) // 2))
        self.out = nn.Conv2d(int(hid), 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Deeper residual stack (dilated depthwise blocks; output zero-init).
        self.deep = FreqContextNet(hid=int(hid), kf=int(kf), kt=int(kt), n_blocks=3)
        nn.init.zeros_(self.deep.out.weight)
        nn.init.zeros_(self.deep.out.bias)

    def forward(self, lm, ph):
        lm0, ph0 = lm, ph
        inp = torch.stack([lm.clamp(LOGMAG_MIN, LOGMAG_MAX),
                           torch.cos(ph), torch.sin(ph)], dim=1)
        o = self.out(F.gelu(self.conv_in(inp)))
        lm = lm + o[:, 0]
        ph = ph + o[:, 1]
        lm, ph = self.deep(lm, ph)
        # Smooth sub-700 Hz residual jitter (symmetric with the Rust backend).
        lm = lm0 + smooth_lowband_delta(lm - lm0)
        ph = ph0 + smooth_lowband_delta(ph - ph0)
        return lm, ph


class FreqResBlock(nn.Module):
    """高效深度可分离频率-时间残差块（depthwise dilated Conv2d + 1x1 pointwise）。

    - depthwise：（kf=9, kt=3）沿频率轴空洞卷积（dilation_f=1/2），groups=hid；
      只在频率轴铺开感受野（±4 / ±8 bins，串联覆盖 ±12 bins≈±280Hz），每个通道独立，
      算力从 full 2D conv 的 O(H^2·kf·kt) 降到 O(H·kf·kt)；
    - pointwise：1x1 扩张/压缩（H→2H→H）做通道混合，导出为 4D 1x1 权重并在
      Rust 中走 `conv1x1_tiled`（aarch64 NEON 8×8 / x86 AVX2 + rayon 并行）核；
    - 残差连接 + GELU，适合 SIMD 沿 time 连续向量化（Rust 端 axpy_neon）。
    """

    def __init__(self, ch: int, kf: int = 9, kt: int = 3, dilation_f: int = 1):
        super().__init__()
        self.kf = int(kf)
        self.kt = int(kt)
        self.dilation_f = int(dilation_f)
        self.dw = nn.Conv2d(int(ch), int(ch), (self.kf, self.kt),
                            padding=(self.kf // 2 * self.dilation_f, self.kt // 2),
                            dilation=(self.dilation_f, 1), groups=int(ch))
        self.pw1 = nn.Conv2d(int(ch), int(ch) * 2, 1)
        self.pw2 = nn.Conv2d(int(ch) * 2, int(ch), 1)

    def forward(self, x):
        y = F.gelu(self.dw(x))
        y = F.gelu(self.pw1(y))
        y = self.pw2(y)
        return x + y


class FreqContextNet(nn.Module):
    """Frequency-axis residual conv stack (4 dilated blocks, hid=12)."""

    def __init__(self, hid: int = 12, kf: int = 9, kt: int = 3, n_blocks: int = 4):
        super().__init__()
        self.conv_in = nn.Conv2d(3, int(hid), 1)
        self.blocks = nn.ModuleList([
            FreqResBlock(hid, kf=kf, kt=kt, dilation_f=1 << i)
            for i in range(int(n_blocks))
        ])
        # Zero-initialized output projection on deeper blocks.
        for blk in self.blocks[2:]:
            nn.init.zeros_(blk.pw2.weight)
            nn.init.zeros_(blk.pw2.bias)
        self.out = nn.Conv2d(int(hid), 2, 1)
        nn.init.normal_(self.out.weight, std=0.003)
        nn.init.zeros_(self.out.bias)

    def forward(self, lm, ph):
        inp = torch.stack([lm.clamp(LOGMAG_MIN, LOGMAG_MAX),
                           torch.cos(ph), torch.sin(ph)], dim=1)
        x = self.conv_in(inp)
        for blk in self.blocks:
            x = blk(x)
        o = self.out(x)
        return lm + o[:, 0], ph + o[:, 1]


class PhaseRefineNet(nn.Module):
    """Phase refinement network using adjacent-frame phase consistency features."""

    def __init__(self, hid: int = 12, kf: int = 5, kt: int = 3):
        super().__init__()
        self.conv_in = nn.Conv2d(5, int(hid), (int(kf), int(kt)),
                                 padding=(int(kf) // 2, int(kt) // 2))
        self.out = nn.Conv2d(int(hid), 2, 1)
        nn.init.normal_(self.out.weight, std=0.003)
        nn.init.zeros_(self.out.bias)
        # Additional residual stack (output zero-initialized).
        self.deep = FreqContextNet(hid=int(hid), kf=int(kf), kt=int(kt), n_blocks=3)
        nn.init.zeros_(self.deep.out.weight)
        nn.init.zeros_(self.deep.out.bias)

    def forward(self, lm, ph):
        lm0, ph0 = lm, ph
        c = torch.cos(ph)
        s = torch.sin(ph)
        cc = torch.ones_like(ph)
        ss = torch.zeros_like(ph)
        if ph.shape[2] > 1:
            cc[:, :, 1:] = c[:, :, 1:] * c[:, :, :-1] + s[:, :, 1:] * s[:, :, :-1]
            ss[:, :, 1:] = s[:, :, 1:] * c[:, :, :-1] - c[:, :, 1:] * s[:, :, :-1]
        inp = torch.stack([lm.clamp(LOGMAG_MIN, LOGMAG_MAX), c, s, cc, ss], dim=1)
        o = self.out(F.gelu(self.conv_in(inp)))
        lm = lm + o[:, 0]
        ph = ph + o[:, 1]
        lm, ph = self.deep(lm, ph)
        lm = lm0 + smooth_lowband_delta(lm - lm0)
        ph = ph0 + smooth_lowband_delta(ph - ph0)
        return lm, ph


class PhaseGeneratorNet(nn.Module):
    """Lightweight phase generator: accumulates phase increments over time."""

    def __init__(self, hid: int = 8, kf: int = 7, kt: int = 5):
        super().__init__()
        self.conv_in = nn.Conv2d(5, int(hid), 1)
        self.dw = nn.Conv2d(int(hid), int(hid), (int(kf), int(kt)),
                            padding=(int(kf) // 2, int(kt) // 2), groups=int(hid))
        self.pw = nn.Conv2d(int(hid), int(hid), 1)
        self.out = nn.Conv2d(int(hid), 1, 1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    def forward(self, lm, ph):
        c = torch.cos(ph)
        s = torch.sin(ph)
        cc = torch.ones_like(ph)
        ss = torch.zeros_like(ph)
        if ph.shape[2] > 1:
            cc[:, :, 1:] = c[:, :, 1:] * c[:, :, :-1] + s[:, :, 1:] * s[:, :, :-1]
            ss[:, :, 1:] = s[:, :, 1:] * c[:, :, :-1] - c[:, :, 1:] * s[:, :, :-1]
        inp = torch.stack([lm.clamp(LOGMAG_MIN, LOGMAG_MAX), c, s, cc, ss], dim=1)
        h = F.gelu(self.conv_in(inp))
        h = F.gelu(self.dw(h))
        h = F.gelu(self.pw(h))
        dinc = self.out(h)[:, 0]
        return lm, ph + PHASE_GEN_SCALE * torch.cumsum(dinc, dim=2)


class BoundaryContextNet(nn.Module):
    """Phone-boundary and coarticulation residual added to frame features."""

    FEAT_DIM = 12

    def __init__(self, n_cls=N_CLS, emb_dim: int = 32, feat_dim: int = 12,
                 hid: int = 64, ch: int = 256):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.feat_dim = int(feat_dim)
        self.emb_prev = nn.Embedding(int(n_cls), int(emb_dim))
        self.emb_next = nn.Embedding(int(n_cls), int(emb_dim))
        self.inp = nn.Conv1d(2 * int(emb_dim) + int(feat_dim), int(hid), 1)
        self.out = nn.Conv1d(int(hid), int(ch), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, prev_tok, next_tok, feat, mask):
        e = torch.cat([self.emb_prev(prev_tok).transpose(1, 2),
                       self.emb_next(next_tok).transpose(1, 2),
                       feat], dim=1)
        h = F.gelu(self.inp(e))
        return self.out(h) * mask[:, None, :]


class EnvelopeGateHead(nn.Module):
    """Per-frame envelope gate: sigmoid(logit) multiplies STFT magnitude."""

    def __init__(self, ch: int = 256, hid: int = 32):
        super().__init__()
        self.center = nn.Parameter(torch.full((1,), -2.8))
        self.log_width = nn.Parameter(torch.full((1,), math.log(0.35)))
        self.inp = nn.Conv1d(int(ch) + 1, int(hid), 1)
        self.out = nn.Conv1d(int(hid), 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hidden, loud):
        base = (loud - self.center) / torch.exp(self.log_width)
        x = torch.cat([hidden, loud[:, None, :]], dim=1)
        res = self.out(F.gelu(self.inp(x)))[:, 0]
        return base + res


class AcousticDecoder(nn.Module):
    def __init__(self, ch=256, n_blocks=2,
                 dilations=DEFAULT_DEC_DILATIONS, use_wide_out=True,
                 use_harmonic_gen=False, mids=None, use_lf=False,
                 use_spec_post=False, use_phase_inc=False,
                 use_phase_refine=False, use_phase_gen=False, use_freq_conv=False,
                 use_gate=False, n_speakers=0, use_mel_bottleneck=False,
                 mel_bins=128, mel_dec_dim=256, mel_dec_kt=5,
                 mel_phase_hidden=True, mel_dec2_dim=0, mel_phase_res2_hid=0,
                 mel_dec3_dim=0, use_mel_unet=False):
        super().__init__()
        self.use_wide_out = use_wide_out
        self.use_mel_bottleneck = bool(use_mel_bottleneck)
        self.use_mel_unet = bool(use_mel_unet)
        self.mel_bins = int(mel_bins)
        self.mel_dec_dim = int(mel_dec_dim)
        self.mel_dec_kt = int(mel_dec_kt)
        self.mel_phase_hidden = bool(mel_phase_hidden)
        self.mel_dec2_dim = int(mel_dec2_dim)
        self.mel_dec3_dim = int(mel_dec3_dim)
        self.mel_phase_res2_hid = int(mel_phase_res2_hid)
        self.use_harmonic_gen = use_harmonic_gen
        self.n_speakers = int(n_speakers)
        self.use_lf = bool(use_lf)
        self.use_phase_inc = bool(use_phase_inc)
        self.use_phase_refine = bool(use_phase_refine)
        self.use_phase_gen = bool(use_phase_gen)
        self.use_freq_conv = bool(use_freq_conv)
        self.use_gate = bool(use_gate)
        self.spk_film = None
        if self.n_speakers > 0:
            self.spk_film = nn.ModuleList([
                nn.Embedding(self.n_speakers, 2 * ch) for _ in range(len(dilations) + 1)
            ])
            for m in self.spk_film:
                nn.init.zeros_(m.weight)
        self.spec_post = (SpectralPostNet()
                          if (use_spec_post and not use_mel_bottleneck) else None)
        self.freq_conv = (FreqContextNet()
                          if (self.use_freq_conv and not use_mel_bottleneck) else None)
        self.gate_head = EnvelopeGateHead(ch) if self.use_gate else None
        if self.use_phase_inc:
            # 随机小初始化：相位增量残差头（hidden→513 bins）；输出经时间轴积分后加到 phase。
            self.phase_inc = nn.Conv1d(ch, N_BINS, 1)
            nn.init.normal_(self.phase_inc.weight, std=2e-5)
            nn.init.zeros_(self.phase_inc.bias)
        self.phase_refine = (PhaseRefineNet()
                             if (use_phase_refine and not use_mel_bottleneck) else None)
        self.phase_gen = PhaseGeneratorNet() if self.use_phase_gen else None
        self.harm_gen = HarmonicGenerator(ch) if use_harmonic_gen else None
        if self.use_lf:
            # Low-band residual head: decoder hidden at hop1024 (every 2nd main frame)
            # -> logmag residual [LF_N_BINS]; zero-init = identity to main waveform.
            self.lf_out = nn.Conv1d(ch, LF_N_BINS, 1)
            nn.init.zeros_(self.lf_out.weight)
            nn.init.zeros_(self.lf_out.bias)
        self.pr_proj = nn.Linear(3, ch)
        # Per-layer PR FiLM(scale, shift), zero-initialized.
        self.pr_film = nn.ModuleList([nn.Linear(3, 2 * ch) for _ in range(len(dilations) + 1)])
        for m in self.pr_film:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        blocks = []
        for i, d in enumerate(dilations):
            m = int(mids[i]) if mids is not None and i < len(mids) else None
            blk = Block(ch, d, mid=m)
            # Zero-initialized output projection on deeper blocks.
            if i >= 2:
                nn.init.zeros_(blk.pw2.weight)
                nn.init.zeros_(blk.pw2.bias)
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        if self.use_mel_bottleneck:
            # 自编码 mel 中间表示：hidden -> mel [M] -> linear spectrum [2*1025]
            self.mel_head = MelBottleneckHead(
                ch, n_mels=self.mel_bins, dec_dim=self.mel_dec_dim,
                kt=self.mel_dec_kt, n_bins=N_BINS,
                phase_from_hidden=self.mel_phase_hidden,
                use_spec_post=use_spec_post,
                use_freq_conv=self.use_freq_conv,
                use_phase_refine=use_phase_refine,
                dec2_dim=self.mel_dec2_dim,
                phase_res2_hid=self.mel_phase_res2_hid,
                dec3_dim=self.mel_dec3_dim,
                use_mel_unet=self.use_mel_unet)
        else:
            self.mel_head = None
            self.out = nn.Conv1d(ch, 2 * N_BINS, 1)
            # Nonlinear output residual branch (zero-initialized)
            self.out_hid = nn.Conv1d(ch, ch, 1)
            self.out2 = nn.Conv1d(ch, 2 * N_BINS, 1)
            nn.init.zeros_(self.out2.weight)
            nn.init.zeros_(self.out2.bias)
            # Wider nonlinear output residual branch (zero-initialized)
            if use_wide_out:
                self.out_hid2 = nn.Conv1d(ch, 2 * ch, 1)
                self.out_mid2 = nn.Conv1d(2 * ch, 2 * ch, 1)
                self.out3 = nn.Conv1d(2 * ch, 2 * N_BINS, 1)
                nn.init.zeros_(self.out3.weight)
                nn.init.zeros_(self.out3.bias)
        # Per-harmonic-order comb residual coefficients (k=1..24): independent
        # coefficient per harmonic order on top of the 32 coarse log bands.
        # Zero-initialized residual coefficients.
        self.harm_order_head = (nn.Conv1d(ch, 24, 1)
                                if self.harm_gen is not None else None)
        if self.harm_order_head is not None:
            nn.init.zeros_(self.harm_order_head.weight)
            nn.init.zeros_(self.harm_order_head.bias)

    @staticmethod
    def _film(x, p, lin, spk_vec=None):
        scale, shift = lin(p).transpose(1, 2).chunk(2, dim=1)
        gamma = 1.0 + torch.tanh(scale)
        beta = shift
        if spk_vec is not None:
            gs, bs = spk_vec.chunk(2, dim=1)
            gsv = (1.0 + torch.tanh(gs))[:, :, None]
            bsv = bs[:, :, None]
            gamma = gamma * gsv
            beta = beta * gsv + bsv
        return x * gamma + beta

    def forward_parts(self, h, pr_cond, harmonic_f0_hz=None, harmonic_v=None,
                      gate_loud=None, speaker_id=None):
        p = pr_cond.transpose(1, 2)
        x = h + self.pr_proj(p).transpose(1, 2)
        has_spk = self.spk_film is not None and speaker_id is not None
        sv = self.spk_film[0](speaker_id) if has_spk else None
        x = self._film(x, p, self.pr_film[0], sv)
        for i, b in enumerate(self.blocks):
            x = b(x)
            sv = self.spk_film[i + 1](speaker_id) if has_spk else None
            x = self._film(x, p, self.pr_film[i + 1], sv)
        mel_pred = None
        mel_refined = None
        harm_stat = None
        harm_order = None
        if (self.harm_order_head is not None and harmonic_f0_hz is not None
                and harmonic_v is not None):
            harm_order = self.harm_order_head(x)
        if self.use_mel_bottleneck:
            mel_extra = None
            if (self.harm_gen is not None and harmonic_f0_hz is not None
                    and harmonic_v is not None):
                mel_extra, harm_stat = self.harm_gen.forward_mel(
                    x, harmonic_f0_hz, harmonic_v, n_mels=self.mel_head.n_mels,
                    order=harm_order)
            mo = self.mel_head(x, mel_extra=mel_extra)
            lm, ph = mo["logmag"], mo["phase"]
            mel_pred = mo["logmel"]
            mel_refined = mo.get("logmel_refined")
            if harm_stat is None:
                harm_stat = lm.sum() * 0.0
        else:
            o = self.out(x) + self.out2(F.gelu(self.out_hid(x)))
            if self.use_wide_out:
                o = o + self.out3(F.gelu(self.out_mid2(F.gelu(self.out_hid2(x)))))
            lm, ph = o[:, :N_BINS], o[:, N_BINS:]
            if self.spec_post is not None:
                lm, ph = self.spec_post(lm, ph)
            if self.freq_conv is not None:
                lm, ph = self.freq_conv(lm, ph)
            harm_stat = lm.sum() * 0.0
            if (self.harm_gen is not None and harmonic_f0_hz is not None
                    and harmonic_v is not None):
                hd, harm_stat = self.harm_gen(
                    x, harmonic_f0_hz, harmonic_v, order=harm_order)
                lm = lm + hd
        if self.use_phase_inc:
            pinc = self.phase_inc(x)
            ph = ph + torch.cumsum(pinc, dim=2)
        if self.use_mel_bottleneck:
            pass
        elif self.phase_refine is not None:
            lm, ph = self.phase_refine(lm, ph)
        if self.phase_gen is not None:
            lm, ph = self.phase_gen(lm, ph)
        # 说话人专属条件仅保留最初的 4 组行表（spk_tok/spk_pros/
        # spk_frame_film/decoder.spk_film）。
        pinc = (ph[:, :, 1:] - ph[:, :, :-1]) if lm.shape[2] > 1 else ph[:, :, :0]
        gate_logit = None
        gate = None
        if self.gate_head is not None:
            gl = pr_cond[:, 0] if gate_loud is None else gate_loud
            gate_logit = self.gate_head(x, gl)
            gate = torch.sigmoid(gate_logit)
        lf_res = None
        if self.use_lf:
            T = x.shape[2]
            J = T // 2 + 1  # exact NFFT2048/HOP1024 frame count for T*HOP samples
            xl = x[:, :, ::2].detach()
            if xl.shape[2] < J:
                xl = F.pad(xl, (0, J - xl.shape[2]))
            lf_raw = self.lf_out(xl)[:, :, :J]
            wcv = lf_crossfade_weight(lf_raw.device, torch.float32)[None, :, None]
            lf_res = wcv * LF_RES_MAX * torch.tanh(lf_raw)
        return (lm, ph, pinc, harm_stat, lf_res, gate_logit, gate, mel_pred,
                mel_refined)

    def forward(self, h, pr_cond):
        lm, ph, *_ = self.forward_parts(h, pr_cond)
        mag = logmag_to_synth_mag(lm.float())
        return torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))


class DurNetV3(nn.Module):
    """Optional standalone duration head (TokenEncoder + dur_head)."""

    def __init__(self, tok_dim=192, use_ctx_gru=True, use_word_gru=True):
        super().__init__()
        self.tok_dim = tok_dim
        self.use_ctx_gru = use_ctx_gru
        self.use_word_gru = use_word_gru
        self.token_enc = TokenEncoder(tok_dim, use_ctx_gru=use_ctx_gru,
                                      use_word_gru=use_word_gru)
        # Structural features: punctuation / sentence-end / start position / distance to end.
        self.extra = nn.Linear(4, tok_dim)
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)
        self.dur_head = nn.Linear(tok_dim, 1)

    def forward(self, tokens, word_start, syl_start, tail_punct, tok_mask):
        h = self.token_enc(tokens, word_start, syl_start, tail_punct, tok_mask)
        B, N = tokens.shape
        idx = torch.arange(N, device=tokens.device).unsqueeze(0).expand(B, N)
        lens = tok_mask.sum(1, keepdim=True).long().clamp_min(1)
        is_pu = ((tokens >= 1) & (tokens <= 10)).float()
        is_last = (idx >= lens - 1).float() * tok_mask
        pos = idx.float() / (lens.float() - 1).clamp_min(1.0)
        from_end = (lens - 1 - idx).float().clamp_min(0) / 10.0
        feat = torch.stack([is_pu, is_last, pos.clamp(0, 1),
                            from_end.clamp(0, 3.0) / 3.0], -1)
        h = h.transpose(1, 2) + self.extra(feat) * tok_mask.unsqueeze(-1)
        return self.dur_head(h).squeeze(-1)


class TtsModelV3(nn.Module):
    def __init__(self, tok_dim=192, ch=256, f0_hidden=128,
                 dec_dilations=DEFAULT_DEC_DILATIONS,
                 frame_dilations=DEFAULT_FRAME_DILATIONS,
                 use_wide_out=True, use_ctx_gru=False, use_word_gru=False,
                 use_ctx_conv=True, ctx_conv_dilations=(4, 8), ctx_conv_kernel=7,
                 use_harmonic_gen=False,
                 use_lf=False,
                 use_spec_post=False,
                 use_mel_bottleneck=False, mel_bins=128, mel_dec_dim=256,
                 mel_dec_kt=5, mel_phase_hidden=True,
                 mel_dec2_dim=0, mel_phase_res2_hid=0, mel_dec3_dim=0,
                 use_mel_unet=False,
                 use_phase_inc=False,
                 use_phase_refine=False,
                 use_phase_gen=False,
                 use_freq_conv=False,
                 use_bnd_ctx=False,
                 use_gate=False,
                 use_sep_tone=False,
                 n_speakers=0,
                 speaker_hint=-1,
                 use_sound_space=False,
                 sound_space_gate_db=0.0,
                 sound_space_lo_hz=3000.0,
                 sound_space_hi_hz=12000.0,
                 infer_loud_scale=1.0,
                 infer_loud_bias=0.0,
                 dec_mids=None, frame_mids=None, tok_mids=None,
                 ctx_conv_mids=None, prosody_mids=None, prosody_f0_mids=None):
        super().__init__()
        self.use_harmonic_gen = bool(use_harmonic_gen)
        self.use_lf = bool(use_lf)
        self.use_spec_post = bool(use_spec_post)
        self.use_mel_bottleneck = bool(use_mel_bottleneck)
        self.mel_mel_bins = int(mel_bins)
        self.mel_dec_dim = int(mel_dec_dim)
        self.mel_dec_kt = int(mel_dec_kt)
        self.mel_phase_hidden = bool(mel_phase_hidden)
        self.mel_dec2_dim = int(mel_dec2_dim)
        self.mel_dec3_dim = int(mel_dec3_dim)
        self.mel_phase_res2_hid = int(mel_phase_res2_hid)
        self.use_mel_unet = bool(use_mel_unet)
        self.use_phase_inc = bool(use_phase_inc)
        self.use_phase_refine = bool(use_phase_refine)
        self.use_phase_gen = bool(use_phase_gen)
        self.use_freq_conv = bool(use_freq_conv)
        self.use_bnd_ctx = bool(use_bnd_ctx)
        self.use_gate = bool(use_gate)
        self.use_sep_tone = bool(use_sep_tone)
        self.n_speakers = int(n_speakers)
        self.speaker_hint = int(speaker_hint)
        self.use_sound_space = bool(use_sound_space)
        self.infer_loud_scale = float(infer_loud_scale)
        self.infer_loud_bias = float(infer_loud_bias)
        self.sound_space_gate_db = float(sound_space_gate_db)
        self.sound_space_lo_hz = float(sound_space_lo_hz)
        self.sound_space_hi_hz = float(sound_space_hi_hz)
        self.arch_cfg = {
            "n_fft": int(NFFT),
            "hop": int(HOP),
            "use_lf": self.use_lf,
            "use_spec_post": self.use_spec_post,
            "use_mel_bottleneck": self.use_mel_bottleneck,
            "mel_bins": self.mel_mel_bins,
            "mel_dec_dim": self.mel_dec_dim,
            "mel_dec_kt": self.mel_dec_kt,
            "mel_phase_hidden": self.mel_phase_hidden,
            "mel_dec2_dim": self.mel_dec2_dim,
            "mel_dec3_dim": self.mel_dec3_dim,
            "mel_phase_res2_hid": self.mel_phase_res2_hid,
            "use_mel_unet": self.use_mel_unet,
            "use_phase_inc": self.use_phase_inc,
            "use_phase_refine": self.use_phase_refine,
            "use_phase_gen": self.use_phase_gen,
            "use_freq_conv": self.use_freq_conv,
            "use_bnd_ctx": self.use_bnd_ctx,
            "use_gate": self.use_gate,
            "use_sep_tone": self.use_sep_tone,
            "n_speakers": self.n_speakers,
            "speaker_hint": self.speaker_hint,
            "use_sound_space": self.use_sound_space,
            "sound_space_gate_db": self.sound_space_gate_db,
            "sound_space_lo_hz": self.sound_space_lo_hz,
            "sound_space_hi_hz": self.sound_space_hi_hz,
            "infer_loud_scale": self.infer_loud_scale,
            "infer_loud_bias": self.infer_loud_bias,
            "tok_dim": tok_dim, "ch": ch, "f0_hidden": f0_hidden,
            "dec_dilations": tuple(dec_dilations),
            "frame_dilations": tuple(frame_dilations),
            "use_wide_out": bool(use_wide_out),
            "use_harmonic_gen": self.use_harmonic_gen,
            "use_ctx_gru": bool(use_ctx_gru),
            "use_word_gru": bool(use_word_gru),
            "use_ctx_conv": bool(use_ctx_conv),
            "ctx_conv_dilations": tuple(ctx_conv_dilations),
            "ctx_conv_kernel": int(ctx_conv_kernel),
        }
        for k, v in (("dec_mids", dec_mids), ("frame_mids", frame_mids),
                     ("tok_mids", tok_mids), ("ctx_conv_mids", ctx_conv_mids),
                     ("prosody_mids", prosody_mids), ("prosody_f0_mids", prosody_f0_mids)):
            if v is not None:
                self.arch_cfg[k] = tuple(int(x) for x in v)
        self.token_enc = TokenEncoder(tok_dim, use_ctx_gru=use_ctx_gru,
                                      use_word_gru=use_word_gru,
                                      use_ctx_conv=use_ctx_conv,
                                      ctx_conv_dilations=ctx_conv_dilations,
                                      ctx_conv_kernel=ctx_conv_kernel,
                                      block_mids=tok_mids, ctx_conv_mids=ctx_conv_mids,
                                      use_sep_tone=self.use_sep_tone)
        # Per-speaker expert branches (single speaker active per request).
        self.spk_tok = self.spk_frame_film = None
        self.n_experts = self.n_speakers if self.n_speakers > 0 else 1
        if self.n_speakers > 0:
            self.spk_tok = nn.Embedding(self.n_speakers, tok_dim)
            nn.init.zeros_(self.spk_tok.weight)
            self.spk_frame_film = nn.ModuleList([
                nn.Embedding(self.n_speakers, 2 * ch) for _ in range(len(frame_dilations) + 1)
            ])
            for m in self.spk_frame_film:
                nn.init.zeros_(m.weight)
        # 按说话人完整专家分支（MoE 式稀疏；单说话人 batch / 推理只选一路）
        # 共享仅保留 TokenEncoder；frame_in/frame_trunk/frame_bnd/Prosody/duration/decoder 全部按音色独立
        self.dur_heads = nn.ModuleList([
            nn.Linear(tok_dim, 1) for _ in range(self.n_experts)
        ])
        self.dur_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(tok_dim, 64), nn.GELU(), nn.Linear(64, 1))
            for _ in range(self.n_experts)
        ])
        for m in self.dur_mlps:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        self.prosody_heads = nn.ModuleList([
            ProsodyHead(ch, f0_hidden, block_mids=prosody_mids,
                        f0_block_mids=prosody_f0_mids)
            for _ in range(self.n_experts)
        ])
        self.frame_ins = nn.ModuleList([
            nn.Conv1d(tok_dim + 4, ch, 3, padding=1) for _ in range(self.n_experts)
        ])
        self.frame_bnds = (nn.ModuleList([BoundaryContextNet(ch=ch)
                                          for _ in range(self.n_experts)])
                           if self.use_bnd_ctx else None)
        self.frame_trunks = nn.ModuleList([
            nn.ModuleList([
                Block(ch, d, mid=(frame_mids[i] if frame_mids is not None and i < len(frame_mids) else None))
                for i, d in enumerate(frame_dilations)
            ]) for _ in range(self.n_experts)
        ])
        self.decoder_heads = nn.ModuleList([
            AcousticDecoder(ch, dilations=tuple(dec_dilations),
                            use_wide_out=use_wide_out,
                            use_harmonic_gen=use_harmonic_gen,
                            mids=dec_mids, use_lf=use_lf,
                            use_spec_post=use_spec_post,
                            use_mel_bottleneck=use_mel_bottleneck,
                            mel_bins=mel_bins, mel_dec_dim=mel_dec_dim,
                            mel_dec_kt=mel_dec_kt, mel_phase_hidden=mel_phase_hidden,
                            mel_dec2_dim=mel_dec2_dim,
                            mel_dec3_dim=mel_dec3_dim,
                            mel_phase_res2_hid=mel_phase_res2_hid,
                            use_mel_unet=use_mel_unet,
                            use_phase_inc=use_phase_inc,
                            use_phase_refine=use_phase_refine,
                            use_phase_gen=use_phase_gen,
                            use_freq_conv=use_freq_conv,
                            use_gate=use_gate,
                            n_speakers=self.n_speakers)
            for _ in range(self.n_experts)
        ])

    def _speaker_ids(self, speaker_id, B, device):
        if self.n_speakers <= 0:
            return None
        if speaker_id is None:
            return torch.zeros(B, dtype=torch.long, device=device)
        if not torch.is_tensor(speaker_id):
            sid_i = int(speaker_id)
            if self.n_speakers > 0:
                sid_i = max(0, min(sid_i, self.n_speakers - 1))
            return torch.full((B,), sid_i, dtype=torch.long, device=device)
        sid = speaker_id.to(device=device, dtype=torch.long).reshape(-1)
        if sid.numel() == 1:
            sid = sid.expand(B)
        return sid.clamp(0, self.n_speakers - 1)

    @staticmethod
    def _spk_film(x, spk_vec):
        g, b = spk_vec.chunk(2, dim=1)
        return x * (1.0 + torch.tanh(g))[:, :, None] + b[:, :, None]

    def _speaker_index(self, sid) -> int:
        if sid is None or int(sid.min()) != int(sid.max()):
            raise ValueError("speaker-specific heads require single-speaker batch")
        return int(sid[0].item())

    def encode_tokens(self, tokens, word_start, syl_start, tail_punct, tok_mask,
                      speaker_id=None):
        htok_base = self.token_enc(tokens, word_start, syl_start, tail_punct, tok_mask)
        sid = self._speaker_ids(speaker_id, tokens.shape[0], tokens.device)
        s = self._speaker_index(sid) if sid is not None else 0
        ht = htok_base.transpose(1, 2)
        dur_log = (self.dur_heads[s](ht).squeeze(-1)
                   + self.dur_mlps[s](ht).squeeze(-1))
        if sid is not None:
            htok = htok_base + self.spk_tok(sid)[:, :, None]
        else:
            htok = htok_base
        return htok, dur_log

    def forward(self, tokens, dur, word_start, syl_start, tail_punct, tok_mask,
                frame_ids, pitch_semi: float = 0.0, volume_db: float = 0.0,
                speaker_id=None, f0_calib: bool = False):
        """Inference forward: token durations expand to frame conditioning;
        pitch/volume adjustments apply before the acoustic decoder."""
        B, N = tokens.shape
        sid = self._speaker_ids(speaker_id, B, tokens.device)
        htok, dur_log = self.encode_tokens(tokens, word_start, syl_start, tail_punct,
                                           tok_mask, speaker_id=sid)
        device = tokens.device
        # 每 token 到下一个标点的 token 距离（归一化，向量化，替代逐列反向扫描）
        is_p = (tokens >= 1) & (tokens <= 10) & (tok_mask > 0.5)
        idx_n = torch.arange(N, device=device).expand(B, N)
        nxt_full = torch.where(is_p, idx_n, torch.full_like(idx_n, N))
        nxt = torch.flip(torch.cummin(torch.flip(nxt_full, dims=[1]), dim=1).values, dims=[1])
        dist_next = torch.where(nxt < N, (nxt - idx_n).float(),
                                torch.full_like(idx_n, float(N))) / max(1, N)
        # 帧展开：CPU/numpy 一次性拼好，再一次性 H2D，避免逐行逐字段的小 kernel
        durs_cpu = dur.detach().cpu().numpy()
        lens = tok_mask.sum(1).detach().cpu().numpy().astype(int)
        tokens_np = tokens.detach().cpu().numpy()
        syl_start_np = syl_start.detach().cpu().numpy()
        word_start_np = word_start.detach().cpu().numpy()
        dist_cpu = dist_next.detach().cpu().numpy()
        T_list = []
        for b in range(B):
            n = max(0, int(lens[b]))
            T_list.append(int(np.clip(durs_cpu[b, :n], 0, None).astype(np.int64).sum()) if n else 0)
        Tm = max(1, max(T_list)) if T_list else 1
        tok_idx_np = np.zeros((B, Tm), np.int64)
        rel_np = np.zeros((B, Tm), np.float32)
        logd_np = np.zeros((B, Tm), np.float32)
        relu_np = np.zeros((B, Tm), np.float32)
        dnp_np = np.zeros((B, Tm), np.float32)
        fid_np = np.zeros((B, Tm), np.int64)
        syl_np = np.full((B, Tm), -1, np.int64)
        fmask_np = np.zeros((B, Tm), np.float32)
        tone_np = np.zeros((B, Tm), np.int64)
        final_np = np.zeros((B, Tm), np.int64)
        own_tone_np = np.zeros((B, Tm), np.int64)
        sylrel_np = np.zeros((B, Tm), np.float32)
        prev_tone_np = np.zeros((B, Tm), np.int64)
        next_tone_np = np.zeros((B, Tm), np.int64)
        tail_frames_np = np.zeros((B, Tm), np.float32)
        tail_tok_np = np.zeros((B, N), bool)
        word_tok_np = np.full((B, N), -1, np.int64)
        word_frames_np = np.full((B, Tm), -1, np.int64)
        word_rel_np = np.zeros((B, Tm), np.float32)
        word_ctx_np = np.zeros((B, Tm, 3), np.float32)
        use_bnd = self.frame_bnds is not None
        if use_bnd:
            prev_tok_np = np.zeros((B, Tm), np.int64)
            next_tok_np = np.zeros((B, Tm), np.int64)
            bfeat_np = np.zeros((B, BoundaryContextNet.FEAT_DIM, Tm), np.float32)
        max_words = 0
        for b in range(B):
            n = max(0, int(lens[b]))
            Tb = T_list[b]
            if n <= 0 or Tb <= 0:
                continue
            d = np.clip(durs_cpu[b, :n], 0, None).astype(np.int64)
            tk = tokens_np[b, :n].astype(np.int64)
            # 中文分句/句尾尾音 token：音素后紧跟任意标点（或行末最后一个音素）
            is_p_tok = (tk >= 1) & (tk <= 10)
            next_p = np.zeros(n, bool)
            if n > 1:
                next_p[:-1] = is_p_tok[1:]
            phone_idx = np.where((tk >= 11) & (tk <= 308))[0]
            last_p = int(phone_idx[-1]) if len(phone_idx) else -1
            tok_tail = (tk >= 11) & (tk <= 257) & (next_p | (np.arange(n) == last_p))
            tail_tok_np[b, :n] = tok_tail
            # 词分组（标点不属于任何词，按 word_start 与标点后重置划分）
            ws_tok = word_start_np[b, :n] > 0.5
            w_group = np.full(n, -1, np.int64)
            cur_w = -1
            prev_punct = False
            for i in range(n):
                if is_p_tok[i]:
                    prev_punct = True
                    continue
                if ws_tok[i] or cur_w < 0 or prev_punct:
                    cur_w += 1
                w_group[i] = cur_w
                prev_punct = False
            word_tok_np[b, :n] = w_group
            if bool((w_group >= 0).any()):
                max_words = max(max_words, int(w_group.max()) + 1)
            tsyl = np.empty(n, np.int64)
            cur_s = -1
            for i in range(n):
                if 1 <= int(tk[i]) <= 10:
                    tsyl[i] = -1
                else:
                    if float(syl_start_np[b, i]) > 0.5 or cur_s < 0:
                        cur_s += 1
                    tsyl[i] = cur_s
            tok_idx = np.repeat(np.arange(n, dtype=np.int64), d)
            starts = np.concatenate(([0], np.cumsum(d[:-1]))) if n > 1 else np.zeros(1, np.int64)
            ends = starts + d
            d_rep = np.repeat(d, d)
            offs = np.arange(Tb, dtype=np.float32) - np.repeat(starts, d).astype(np.float32)
            rel = np.where(d_rep > 1, offs / np.maximum(d_rep - 1, 1).astype(np.float32),
                           0.0).astype(np.float32)
            logdv = np.repeat(np.log1p(d.astype(np.float32)) / 5.0, d)
            reluv = np.arange(Tb, dtype=np.float32) / max(1, Tb - 1)
            dnpt = np.repeat(dist_cpu[b, :n], d)
            fids_b = np.repeat(tk, d)
            if use_bnd:
                # 全帧向量化构造边界/协同发音特征（避免逐 token×12 条 numpy 小算子；
                # 数学上与逐 token 展开完全一致，纯 CPU 约 17ms→1.4ms/step）。
                prev_tok = np.zeros(n, np.int64)
                next_tok = np.zeros(n, np.int64)
                if n > 1:
                    prev_tok[1:] = tk[:-1]
                    next_tok[:-1] = tk[1:]
                punct_end = np.where(is_p_tok, ends, 0)
                prev_base = np.zeros(n, np.int64)
                if n > 1:
                    prev_base[1:] = np.maximum.accumulate(punct_end)[:-1]
                next_base = np.minimum.accumulate(
                    np.where(is_p_tok, starts, Tb)[::-1])[::-1]
                prev_tok_np[b, :Tb] = np.where(tok_idx > 0, tk[np.maximum(tok_idx - 1, 0)], 0)
                next_tok_np[b, :Tb] = np.where(tok_idx + 1 < n,
                                               tk[np.minimum(tok_idx + 1, n - 1)], 0)
                to_b = (d_rep - 1).astype(np.float32) - offs
                isp_f = np.repeat(is_p_tok.astype(np.float32), d)
                frame_i = np.arange(Tb, dtype=np.float32)
                dprev = np.clip(frame_i - np.repeat(prev_base, d).astype(np.float32), 0.0, None)
                dnext = np.clip(np.repeat(next_base, d).astype(np.float32) - frame_i, 0.0, None)
                dprev *= (1.0 - isp_f)
                dnext *= (1.0 - isp_f)
                denom = np.maximum(d_rep - 1, 1).astype(np.float32)
                right_rel = np.where(d_rep > 1, to_b / denom, 0.0).astype(np.float32)
                bfeat_np[b, 0, :Tb] = np.exp(-offs / 1.5)
                bfeat_np[b, 1, :Tb] = np.exp(-offs / 4.0)
                bfeat_np[b, 2, :Tb] = np.exp(-to_b / 1.5)
                bfeat_np[b, 3, :Tb] = np.exp(-to_b / 4.0)
                bfeat_np[b, 4, :Tb] = np.minimum(offs, 8.0) / 8.0
                bfeat_np[b, 5, :Tb] = np.minimum(to_b, 8.0) / 8.0
                bfeat_np[b, 6, :Tb] = np.exp(-dprev / 1.5)
                bfeat_np[b, 7, :Tb] = np.exp(-dprev / 5.0)
                bfeat_np[b, 8, :Tb] = np.exp(-dnext / 1.5)
                bfeat_np[b, 9, :Tb] = np.exp(-dnext / 5.0)
                bfeat_np[b, 10, :Tb] = isp_f
                bfeat_np[b, 11, :Tb] = right_rel
            # 按音节传播声调/韵母：声母+韵母整段共享同一 tone/final，标点/英文为 0
            tone_tok = _TONE_ARR[tk]
            final_tok = _FINAL_ARR[tk]
            tsyl_rep = np.repeat(tsyl, d)
            nsyl = int(tsyl.max()) + 1 if len(tsyl) else 0
            if nsyl > 0:
                s_tone = np.zeros(nsyl, np.int64)
                s_final = np.zeros(nsyl, np.int64)
                for i in range(n):
                    if tsyl[i] >= 0 and tone_tok[i] > 0:
                        s_tone[tsyl[i]] = tone_tok[i]
                        s_final[tsyl[i]] = final_tok[i]
                valid_s = tsyl_rep >= 0
                ts_clip = np.maximum(tsyl_rep, 0)
                tone_frame = np.where(valid_s, s_tone[ts_clip], 0)
                final_frame = np.where(valid_s, s_final[ts_clip], 0)
                # 音节内相对位置：整个音节（声母+韵母）从 0 到 1，而不是每个 token 重置
                syl_rel = np.zeros(Tb, np.float32)
                for s_id in range(nsyl):
                    ii = np.where(tsyl == s_id)[0]
                    if len(ii) == 0:
                        continue
                    a0s = int(starts[ii[0]])
                    b0s = int(ends[ii[-1]])
                    if b0s - a0s > 1:
                        syl_rel[a0s:b0s] = np.arange(b0s - a0s, dtype=np.float32) / (b0s - a0s - 1)
                # 相邻音节 tone 上下文（当前音节编号 +/-1）
                if nsyl > 1:
                    prev_s = np.maximum(ts_clip - 1, 0)
                    next_s = np.minimum(ts_clip + 1, nsyl - 1)
                    prev_tone = np.where(valid_s & (ts_clip > 0), s_tone[prev_s], 0)
                    next_tone = np.where(valid_s & (ts_clip + 1 < nsyl), s_tone[next_s], 0)
                else:
                    prev_tone = np.zeros(Tb, np.int64)
                    next_tone = np.zeros(Tb, np.int64)
            else:
                tone_frame = np.zeros(Tb, np.int64)
                final_frame = np.zeros(Tb, np.int64)
                syl_rel = np.zeros(Tb, np.float32)
                prev_tone = np.zeros(Tb, np.int64)
                next_tone = np.zeros(Tb, np.int64)
            tok_idx_np[b, :Tb] = tok_idx
            rel_np[b, :Tb] = rel
            logd_np[b, :Tb] = logdv
            relu_np[b, :Tb] = reluv
            dnp_np[b, :Tb] = dnpt
            fid_np[b, :Tb] = fids_b
            syl_np[b, :Tb] = tsyl_rep
            tone_np[b, :Tb] = tone_frame
            final_np[b, :Tb] = final_frame
            own_tone_np[b, :Tb] = np.repeat(tone_tok, d)
            sylrel_np[b, :Tb] = syl_rel
            prev_tone_np[b, :Tb] = prev_tone
            next_tone_np[b, :Tb] = next_tone
            tail_frames_np[b, :Tb] = np.repeat(tok_tail.astype(np.float32), d)
            word_frames_np[b, :Tb] = np.repeat(w_group, d)
            word_rel = np.zeros(Tb, np.float32)
            wctx = np.zeros((Tb, 3), np.float32)
            for wid_val in np.unique(w_group[w_group >= 0]):
                ii = np.where(w_group == wid_val)[0]
                a0w = int(starts[ii[0]])
                b0w = int(ends[ii[-1]])
                wlen_f = max(1, b0w - a0w)
                if b0w - a0w > 1:
                    word_rel[a0w:b0w] = np.arange(b0w - a0w, dtype=np.float32) / (b0w - a0w - 1)
                if b0w > a0w:
                    wctx[a0w, 0] = 1.0
                    wctx[b0w - 1, 1] = 1.0
                    wctx[a0w:b0w, 2] = np.log1p(wlen_f) / 5.0
            word_rel_np[b, :Tb] = word_rel
            word_ctx_np[b, :Tb] = wctx
            fmask_np[b, :Tb] = 1.0
        tok_idx_t = torch.from_numpy(tok_idx_np).to(device)
        rel_t = torch.from_numpy(rel_np).to(device)
        logd_t = torch.from_numpy(logd_np).to(device)
        relu_t = torch.from_numpy(relu_np).to(device)
        dnp_t = torch.from_numpy(dnp_np).to(device)
        fids_t = torch.from_numpy(fid_np).to(device)
        syl_t = torch.from_numpy(syl_np).to(device)
        tone_t = torch.from_numpy(tone_np).to(device)
        final_t = torch.from_numpy(final_np).to(device)
        own_tone_t = torch.from_numpy(own_tone_np).to(device)
        sylrel_t = torch.from_numpy(sylrel_np).to(device)
        prev_tone_t = torch.from_numpy(prev_tone_np).to(device)
        next_tone_t = torch.from_numpy(next_tone_np).to(device)
        fmask = torch.from_numpy(fmask_np).to(device)
        tail_tok_t = torch.from_numpy(tail_tok_np).to(device)
        tail_frames_t = torch.from_numpy(tail_frames_np).to(device)
        word_tok_t = torch.from_numpy(word_tok_np).to(device)
        word_frames_t = torch.from_numpy(word_frames_np).to(device)
        word_rel_t = torch.from_numpy(word_rel_np).to(device)
        word_ctx_t = torch.from_numpy(word_ctx_np).to(device)
        C = htok.shape[1]
        h_exp = htok.gather(2, tok_idx_t[:, None, :].expand(B, C, Tm)) * fmask[:, None, :]
        frame_in = torch.cat([h_exp, torch.stack([rel_t, logd_t, relu_t, dnp_t], 1)], 1)
        e = self._speaker_index(sid) if sid is not None else 0
        x = self.frame_ins[e](frame_in) * fmask[:, None, :]
        if self.spk_frame_film is not None:
            x = self._spk_film(x, self.spk_frame_film[0](sid)) * fmask[:, None, :]
        if use_bnd:
            bnd = self.frame_bnds[e](
                torch.from_numpy(prev_tok_np).to(device),
                torch.from_numpy(next_tok_np).to(device),
                torch.from_numpy(bfeat_np).to(device), fmask)
            x = (x + bnd) * fmask[:, None, :]
        for bi, b in enumerate(self.frame_trunks[e]):
            x = b(x) * fmask[:, None, :]
            if self.spk_frame_film is not None:
                x = self._spk_film(x, self.spk_frame_film[bi + 1](sid)) * fmask[:, None, :]
        prosody = self.prosody_heads[e]
        loud, logf0, v_logit, v_prob = prosody(
            x, fids_t, rel_t, frame_tone=tone_t, frame_final=final_t, syl_rel=sylrel_t,
            prev_tone=prev_tone_t, next_tone=next_tone_t, word_rel=word_rel_t,
            word_ctx=word_ctx_t, spk_bias=None)
        # 控制量在 pr 条件进入解码器之前注入（半音加在 logF0，dB 加在 dB/20 响度）
        if pitch_semi:
            logf0 = logf0 + float(pitch_semi) * math.log(2.0) / 12.0
        if volume_db:
            loud = loud + float(volume_db) / 20.0
        punct = (fids_t >= 1) & (fids_t <= 10) & (fmask > 0)
        keep_pros = (~punct).float() * fmask
        # 静音/衰减尾部按响度门控 F0/清浊；响度本身保留真实衰减，让尾音自然收弱
        active_p = torch.sigmoid((loud - LOUD_ACTIVE) * 8.0) * fmask
        # 清浊/PR 条件做 3 帧 [0.25,0.5,0.25] 归一化平滑：
        # 防止孤立单帧 v_prob 低于 0.5 时硬门控把 F0 条件瞬间切到 0（会出咔哒/跳碟声）
        sm_w = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=v_prob.dtype).view(1, 1, 3)
        def _smooth3(z, m):
            num = F.conv1d((z * m)[:, None, :], sm_w, padding=1).squeeze(1)
            den = F.conv1d(m[:, None, :], sm_w, padding=1).squeeze(1).clamp_min(1e-6)
            return num / den * m
        v_raw = v_prob * active_p * keep_pros
        v_sm = _smooth3(v_raw, fmask) * keep_pros
        v_prob_g = v_sm
        v_mask = keep_pros * (v_sm > 0.5).float()
        if f0_calib:
            if speaker_id is None:
                cal_sid = self.speaker_hint if self.speaker_hint >= 0 else 0
            elif torch.is_tensor(speaker_id):
                cal_sid = int(speaker_id.reshape(-1)[0].item()) if speaker_id.numel() > 0 else 0
            else:
                cal_sid = int(speaker_id)
            ecal = 0 if cal_sid <= 0 else 1
            ps = float(pitch_semi) * math.log(2.0) / 12.0
            lo = math.log(_F0_CAL_LO_HZ[ecal] / 400.0) + ps
            hi = math.log(_F0_CAL_HI_HZ[ecal] / 400.0) + ps
            logf0 = logf0.clone()
            for b in range(B):
                vb = (v_mask[b] > 0.5) & (fmask[b] > 0.5)
                if int(vb.sum()) >= 2:
                    med = torch.median(logf0[b, vb])
                    tgt = med.clamp(min=lo, max=hi)
                    if float(tgt) != float(med):
                        logf0[b] = logf0[b] + (tgt - med)
        f0_cond = logf0 * v_mask
        pr_cond = torch.stack([loud * fmask, f0_cond, v_prob_g], 1)
        pr_cond_dec = pr_cond
        if (abs(float(self.infer_loud_scale) - 1.0) > 1e-9
                or abs(float(self.infer_loud_bias)) > 1e-9):
            pr_cond_dec = torch.stack([
                pr_cond_dec[:, 0] * self.infer_loud_scale + self.infer_loud_bias,
                pr_cond_dec[:, 1], pr_cond_dec[:, 2]], 1)
        harm_f0 = None
        harm_v = None
        if self.use_harmonic_gen:
            # Align harmonic comb generation to the effective PR condition.
            eff_f0 = torch.nan_to_num(pr_cond_dec[:, 1].detach().float(),
                                      nan=-1.0, posinf=1.0, neginf=-2.5)
            harm_f0 = (400.0 * torch.exp(eff_f0.clamp(-2.5, 1.0))).clamp(60.0, 500.0)
            harm_v = torch.nan_to_num(pr_cond_dec[:, 2].detach().float(),
                                      nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        lm, ph, pinc, harm_stat, lf_res, gate_logit, gate, mel_pred, mel_refined = \
            self.decoder_heads[e].forward_parts(
                x, pr_cond_dec, harmonic_f0_hz=harm_f0, harmonic_v=harm_v, gate_loud=loud,
                speaker_id=sid)
        return {
            "dur_log": dur_log,
            "loud": loud, "logf0": logf0, "v_logit": v_logit, "v_prob": v_prob,
            "pr_cond": pr_cond, "pr_cond_dec": pr_cond_dec,
            "logmag": lm, "phase": ph, "phase_inc": pinc,
            "mel_pred": mel_pred,
            "mel_refined": mel_refined,
            "harm_alpha": harm_stat, "lf_res": lf_res,
            "gate_logit": gate_logit, "gate": gate,
            "frame_mask": fmask, "frame_ids": fids_t, "frame_syl": syl_t, "punct": punct,
            "frame_tone": tone_t, "frame_final": final_t, "frame_tone_own": own_tone_t,
            "frame_rel": rel_t, "frame_syl_rel": sylrel_t,
            "frame_utt_rel": relu_t,
            "tail_tok": tail_tok_t, "tail_frames": tail_frames_t,
            "word_tok": word_tok_t, "frame_word": word_frames_t,
            "frame_word_rel": word_rel_t, "n_words": max(1, max_words),
        }


# Iterative STFT phase-consistency projection (fast Griffin-Lim with momentum).
# Model output is still pure-mel log-magnitude + phase; this projection only
# enforces that the phase is compatible with that magnitude under 50%-overlap
# iSTFT/STFT (removes ~4-5% incoherent overlap cancellation / broadband hiss).
PHASE_PROJ_ITERS = 1
PHASE_PROJ_BETA = 0.9
PHASE_PROJ_STD_ITERS = 12
PHASE_PAD_FRAMES = 2


def _istft_from_spec(spec: torch.Tensor, length: int) -> torch.Tensor:
    T = spec.shape[2]
    z = torch.zeros(spec.shape[0], spec.shape[1], 1, dtype=spec.dtype,
                    device=spec.device)
    return torch.istft(torch.cat([spec, z], 2), n_fft=NFFT, hop_length=HOP,
                       win_length=NFFT, window=hann_cached(NFFT, spec.device),
                       center=True, length=length)[:, :T * HOP]


def _phase_project_impl(mag: torch.Tensor, phase: torch.Tensor,
                        iters: int | None = None,
                        beta: float | None = None,
                        std_iters: int | None = None):
    """Run fast-GL projection; return (final_phase, last_waveform_or_None)."""
    if iters is None:
        iters = int(os.environ.get("V6_PHASE_PROJ_ITERS", PHASE_PROJ_ITERS))
    if beta is None:
        beta = float(os.environ.get("V6_PHASE_PROJ_BETA", PHASE_PROJ_BETA))
    if std_iters is None:
        std_iters = int(os.environ.get("V6_PHASE_PROJ_STD",
                                        PHASE_PROJ_STD_ITERS))
    if int(iters) <= 0 and int(std_iters) <= 0:
        return phase, None
    T = phase.shape[2]
    p = phase
    p_prev = phase
    last_w = None
    for _ in range(int(iters)):
        pu = p if beta == 0.0 else p + float(beta) * (p - p_prev)
        spec = torch.complex(mag * torch.cos(pu), mag * torch.sin(pu))
        w = _istft_from_spec(spec, T * HOP)
        S = torch.stft(w, NFFT, HOP, NFFT, window=hann_cached(NFFT, w.device),
                       center=True, return_complex=True)[:, :, :T]
        # +1e-8 real floor: finite gradient if a bin is exactly zero.
        p_new = torch.atan2(S.imag, S.real + 1e-8)
        p_prev = p
        p = p_new
        last_w = w
    for _ in range(int(std_iters)):
        spec = torch.complex(mag * torch.cos(p), mag * torch.sin(p))
        w = _istft_from_spec(spec, T * HOP)
        S = torch.stft(w, NFFT, HOP, NFFT, window=hann_cached(NFFT, w.device),
                       center=True, return_complex=True)[:, :, :T]
        p = torch.atan2(S.imag, S.real + 1e-8)
        last_w = w
    return p, last_w


def _project_with_pad(mag: torch.Tensor, phase: torch.Tensor,
                      iters, beta, std_iters, pad_frames):
    """Boundary-safe GL projection: reflect-pad P edge frames on both sides,
    project the extended sequence, then crop phase/waveform back to original T.
    Removes half-window frame0/frameLast boundary residual without changing
    output duration or introducing onset transients.
    """
    T = int(phase.shape[2])
    P = int(pad_frames) if pad_frames is not None else int(
        os.environ.get("V6_PHASE_PAD_FRAMES", PHASE_PAD_FRAMES))
    if P > 0 and T > 1:
        P = min(P, T - 1)
        me = torch.cat([torch.flip(mag[:, :, :P], [2]), mag,
                        torch.flip(mag[:, :, -P:], [2])], 2)
        pe = torch.cat([torch.flip(phase[:, :, :P], [2]), phase,
                        torch.flip(phase[:, :, -P:], [2])], 2)
    else:
        P = 0
        me, pe = mag, phase
    p, w = _phase_project_impl(me, pe, iters, beta, std_iters)
    if P > 0:
        p = p[:, :, P:P + T]
        if w is not None:
            w = w[:, P * HOP:(P + T) * HOP]
    return p, w


def fast_phase_project(mag: torch.Tensor, phase: torch.Tensor,
                       iters: int | None = None,
                       beta: float | None = None,
                       std_iters: int | None = None,
                       pad_frames: int | None = None) -> torch.Tensor:
    """Return projected phase p (compatibility helper)."""
    p, _ = _project_with_pad(mag, phase, iters, beta, std_iters, pad_frames)
    return p


def fast_phase_project_wave(mag: torch.Tensor, phase: torch.Tensor,
                            iters: int | None = None,
                            beta: float | None = None,
                            std_iters: int | None = None,
                            pad_frames: int | None = None):
    """Return the final Griffin-Lim consistent waveform (cropped to T*HOP).

    Boundary-safe: reflects P edge frames before GL and crops back, so the
    half-window first/last frames have full audio context inside projection.
    """
    _, w = _project_with_pad(mag, phase, iters, beta, std_iters, pad_frames)
    return w


class ISTFT(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logmag, phase, lf_res=None, gate=None):
        mag = logmag_to_synth_mag(logmag)
        if gate is not None:
            mag = mag * gate[:, None, :].to(mag.dtype)
        w = fast_phase_project_wave(mag, phase)
        if w is None:
            spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
            z = torch.zeros(spec.shape[0], spec.shape[1], 1, dtype=spec.dtype, device=spec.device)
            T = spec.shape[2]
            w = torch.istft(torch.cat([spec, z], 2), n_fft=NFFT, hop_length=HOP, win_length=NFFT,
                            window=hann_cached(NFFT, spec.device),
                            center=True, length=T * HOP)[:, :T * HOP]
        T = phase.shape[2]
        if lf_res is None:
            return w
        # Low-band (~2kHz) refinement on 2048/1024 grid: analyze current main
        # waveform, add learned logmag residual (already smoothly tapered over
        # 1.7-2.4kHz to avoid hard split/harmonic truncation), resynthesize low
        # band and apply its delta. Residual=0 is exact identity to main wave.
        L = T * HOP
        floor = math.exp(LOGMAG_MIN)
        S = lf_stft(w)
        J = S.shape[2]
        lr = lf_res.float()
        if lr.shape[2] < J:
            lr = F.pad(lr, (0, J - lr.shape[2]))
        lr = lr[:, :, :J]
        base_lm = torch.log(S.abs().float() + floor)
        base_ph = torch.angle(S)
        lf_lm = base_lm + lr
        w_base = lf_istft(base_lm, base_ph, L, gated=True)
        w_new = lf_istft(lf_lm, base_ph, L, gated=True)
        return w + (w_new - w_base)
