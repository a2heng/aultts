#!/usr/bin/env python3
"""Self-contained mel bottleneck + linear-spectrum decoder.

- hidden representation -> 160-bin log-mel intermediate [B,M,T] (NFFT1024/HOP512)
- log-mel -> linear log-magnitude via affine pseudo-inverse quantile constants
  plus zero-initialized residual heads
- phase branch with hidden-domain residual refinements
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from aultts.audio import NFFT as _AUDIO_NFFT, N_BINS as _AUDIO_N_BINS  # noqa: E402

N_BINS = _AUDIO_N_BINS
SR = 24000
_MEL_CLAMP = (-8.0, 5.0)
# affine constants for logmel ≈ a * (M @ logmag) + b
MEL_AFFINE = {
    128: (1.0202, 0.1465),
    192: (1.01603, 0.11414),
    256: (1.01309, 0.09005),
    320: (1.01251, 0.07808),
}

_MEL_PROJ_CACHE: dict = {}


def mel_projection_matrix(n_bins: int = N_BINS, n_fft: int = _AUDIO_NFFT,
                          device="cpu", n_mels: int = 256,
                          fmin: float = 0.0, fmax: float = 12000.0):
    """[n_mels, n_bins] row-normalized triangular mel filter (mel_sr=1)."""
    key = (int(n_bins), int(n_fft), str(device), int(n_mels),
           float(fmin), float(fmax))
    m = _MEL_PROJ_CACHE.get(key)
    if m is not None:
        return m
    freqs = torch.arange(n_bins, device=device, dtype=torch.float32) * (SR / n_fft)
    def hz2mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)
    def mel2hz(v):
        return 700.0 * (10.0 ** (v / 2595.0) - 1.0)
    lo, hi = hz2mel(fmin), hz2mel(fmax)
    hz = [mel2hz(lo + (hi - lo) * i / (n_mels + 1)) for i in range(n_mels + 2)]
    rows = []
    for b in range(n_mels):
        left, center, right = hz[b], hz[b + 1], hz[b + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        dn = (right - freqs) / max(right - center, 1e-6)
        w = torch.clamp(torch.minimum(up, dn), min=0.0)
        s = w.sum()
        if float(s) > 0:
            w = w / s
        rows.append(w)
    m = torch.stack(rows, 0)
    _MEL_PROJ_CACHE[key] = m
    return m


class _MelFreqResBlock(nn.Module):
    """频率轴空洞残差块（在 mel 带频率轴上跑；结构与 V6 FreqResBlock 同键）。"""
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


class MelFreqContextNet(nn.Module):
    """Mel-domain magnitude residual net [B,M,T] (M=160, no 513-bin conv)."""
    def __init__(self, hid: int = 12, kf: int = 9, kt: int = 3,
                 n_blocks: int = 4):
        super().__init__()
        self.conv_in = nn.Conv2d(1, int(hid), 1)
        self.blocks = nn.ModuleList([
            _MelFreqResBlock(hid, kf=kf, kt=kt, dilation_f=1 << i)
            for i in range(int(n_blocks))
        ])
        self.out = nn.Conv2d(int(hid), 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.clamp(*_MEL_CLAMP)[:, None, :, :]
        x = self.conv_in(x)
        for blk in self.blocks:
            x = blk(x)
        return mel + self.out(x)[:, 0]


class MelSpectralPostNet(nn.Module):
    """Mirror SpectralPostNet in mel domain: local 2D conv + deep residual."""
    def __init__(self, hid: int = 8, kf: int = 7, kt: int = 3,
                 n_blocks: int = 3):
        super().__init__()
        self.conv_in = nn.Conv2d(1, int(hid), (int(kf), int(kt)),
                                 padding=(int(kf) // 2, int(kt) // 2))
        self.out = nn.Conv2d(int(hid), 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.deep = MelFreqContextNet(hid=hid, kf=kf, kt=kt, n_blocks=n_blocks)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.clamp(*_MEL_CLAMP)[:, None, :, :]
        mel = mel + self.out(F.gelu(self.conv_in(x)))[:, 0]
        return self.deep(mel)


class MelPhaseResidualNet(nn.Module):
    """Cheap hidden-domain residual (1D time conv) for mel + phase.

    Replaces the old 1025xT 2D PhaseRefineNet with a hidden-domain temporal
    network; outputs both a mel residual and a phase residual (zero-init).
    """
    def __init__(self, ch: int = 256, n_mels: int = 256,
                 n_bins: int = N_BINS, hid: int = 4):
        super().__init__()
        self.inp = nn.Conv1d(int(ch), int(hid), 1)
        self.dw = nn.Conv1d(int(hid), int(hid), 5, padding=2, groups=int(hid))
        self.out_mel = nn.Conv1d(int(hid), int(n_mels), 1, bias=False)
        self.out_phase = nn.Conv1d(int(hid), int(n_bins), 1, bias=False)
        nn.init.zeros_(self.out_mel.weight)
        nn.init.zeros_(self.out_phase.weight)

    def forward(self, hidden: torch.Tensor):
        h = F.gelu(self.inp(hidden))
        h = F.gelu(self.dw(h))
        return self.out_mel(h), self.out_phase(h)


class MelPhaseResidual2Net(nn.Module):
    """Expanded nonlinear hidden-domain temporal residual for phase.

    Separate from mel_phase_res (keeps tensor shapes compatible);
    output zero-init so initial residual is an exact identity.
    """
    def __init__(self, ch: int = 256, n_bins: int = N_BINS, hid: int = 256,
                 kt: int = 5):
        super().__init__()
        self.inp = nn.Conv1d(int(ch), int(hid), 1)
        self.pw1 = nn.Conv1d(int(hid), int(hid), 1)
        self.dw1 = nn.Conv1d(int(hid), int(hid), int(kt), padding=int(kt) // 2,
                             groups=int(hid))
        self.pw2 = nn.Conv1d(int(hid), int(hid), 1)
        self.dw2 = nn.Conv1d(int(hid), int(hid), int(kt),
                             padding=(int(kt) // 2) * 2, dilation=2,
                             groups=int(hid))
        self.out_phase = nn.Conv1d(int(hid), int(n_bins), 1)
        nn.init.zeros_(self.out_phase.weight)
        nn.init.zeros_(self.out_phase.bias)

    def forward(self, hidden: torch.Tensor):
        h = F.gelu(self.pw1(F.gelu(self.inp(hidden))))
        h = h + F.gelu(self.dw1(h))
        h = h + F.gelu(self.dw2(F.gelu(self.pw2(h))))
        return self.out_phase(h)


class _MelUNetBlock(nn.Module):
    """Depthwise-separable 3x3 + 1x1 block (same-channel residual) for mel U-Net."""
    def __init__(self, cin: int, cout: int, k: int = 3, dilation_f: int = 1):
        super().__init__()
        self.cin = int(cin)
        self.cout = int(cout)
        self.k = int(k)
        self.dilation_f = int(dilation_f)
        self.dw = nn.Conv2d(int(cin), int(cin), int(k),
                            padding=(int(k) // 2 * self.dilation_f, int(k) // 2),
                            dilation=(self.dilation_f, 1), groups=int(cin))
        self.pw = nn.Conv2d(int(cin), int(cout), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(F.gelu(self.dw(x)))
        return x + y if self.cin == self.cout else y


class MelUNetRefiner(nn.Module):
    """Depthwise-separable 2-level U-Net on [B,1,M,T] log-mel.

    Outputs a multiplicative mask in (0, 2) applied to linear mel magnitude
    (mask = 2*sigmoid(logits)); final logits layer is zero-initialized so
    mask=1.0 is an exact identity. Adds dilated residual blocks and a wide
    bottleneck branch, all zero-initialized.
    """
    def __init__(self, n_mels: int = 160, channels=(12, 20, 32)):
        super().__init__()
        self.n_mels = int(n_mels)
        c0, c1, c2 = [int(c) for c in channels]
        self.enc0 = nn.Sequential(_MelUNetBlock(1, c0), _MelUNetBlock(c0, c0))
        self.enc1 = nn.Sequential(_MelUNetBlock(c0, c1), _MelUNetBlock(c1, c1))
        self.bottleneck = nn.Sequential(_MelUNetBlock(c1, c2),
                                        _MelUNetBlock(c2, c2))
        self.dec1 = nn.Sequential(_MelUNetBlock(c2 + c1, c1),
                                  _MelUNetBlock(c1, c1))
        self.dec0 = nn.Sequential(_MelUNetBlock(c1 + c0, c0),
                                  _MelUNetBlock(c0, c0))
        self.out = nn.Conv2d(c0, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # v2 capacity (registered after `out`).
        self.extra_enc0 = _MelUNetBlock(c0, c0, dilation_f=2)
        self.extra_enc1 = _MelUNetBlock(c1, c1, dilation_f=2)
        self.extra_bn2 = _MelUNetBlock(c2, c2, dilation_f=2)
        self.extra_bn4 = _MelUNetBlock(c2, c2, dilation_f=4)
        self.extra_dec1 = _MelUNetBlock(c1, c1, dilation_f=2)
        self.extra_dec0 = _MelUNetBlock(c0, c0, dilation_f=2)
        self.bottleneck_wide = nn.Sequential(
            _MelUNetBlock(c2, 2 * c2),
            _MelUNetBlock(2 * c2, 2 * c2),
            _MelUNetBlock(2 * c2, c2),
        )
        for blk in (self.extra_enc0, self.extra_enc1, self.extra_bn2,
                    self.extra_bn4, self.extra_dec1, self.extra_dec0,
                    self.bottleneck_wide[-1]):
            nn.init.zeros_(blk.pw.weight)
            nn.init.zeros_(blk.pw.bias)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.clamp(*_MEL_CLAMP)[:, None, :, :]
        s0 = self.extra_enc0(self.enc0(x))      # [B,c0,M,T]
        p0 = F.avg_pool2d(s0, 2, 2, ceil_mode=True)
        s1 = self.extra_enc1(self.enc1(p0))     # [B,c1,M/2,T/2]
        p1 = F.avg_pool2d(s1, 2, 2, ceil_mode=True)
        b = self.bottleneck(p1)                 # [B,c2,M/4,T/4]
        b = self.extra_bn2(b)
        b = self.extra_bn4(b)
        b = b + self.bottleneck_wide(b)
        u1 = F.interpolate(b, size=s1.shape[-2:], mode="nearest")
        d1 = self.extra_dec1(self.dec1(torch.cat([u1, s1], dim=1)))
        u0 = F.interpolate(d1, size=s0.shape[-2:], mode="nearest")
        d0 = self.extra_dec0(self.dec0(torch.cat([u0, s0], dim=1)))
        logits = self.out(d0)[:, 0]             # [B,M,T]
        return 2.0 * torch.sigmoid(logits)      # mask in (0,2), zero-init -> 1.0


class MelBottleneckHead(nn.Module):
    def __init__(self, ch: int = 256, n_mels: int = 256, dec_dim: int = 192,
                 kt: int = 5, n_temporal: int = 1, n_bins: int = N_BINS,
                 phase_from_hidden: bool = True, res_ranks=(8, 20, 30),
                 use_spec_post: bool = True, use_freq_conv: bool = True,
                 use_phase_refine: bool = True, dec2_dim: int = 0,
                 phase_res2_hid: int = 0, dec3_dim: int = 0,
                 use_mel_unet: bool = False):
        super().__init__()
        self.ch = int(ch)
        self.n_mels = int(n_mels)
        self.dec_dim = int(dec_dim)
        self.kt = int(kt)
        self.n_bins = int(n_bins)
        self.phase_from_hidden = bool(phase_from_hidden)
        if not self.phase_from_hidden:
            raise NotImplementedError("V6 MelBottleneckHead requires phase_from_hidden=True")
        self.mel_spec_post = (MelSpectralPostNet(hid=8, kf=7, kt=3, n_blocks=3)
                              if use_spec_post else None)
        self.mel_freq_conv = (MelFreqContextNet(hid=12, kf=9, kt=3, n_blocks=4)
                              if use_freq_conv else None)
        self.mel_phase_res = (MelPhaseResidualNet(self.ch, self.n_mels, self.n_bins,
                                                  hid=4)
                              if use_phase_refine else None)
        # shared hidden nonlinear features
        self.hid1 = nn.Conv1d(self.ch, self.ch, 1)
        self.hid2 = nn.Conv1d(self.ch, 2 * self.ch, 1)
        self.mid2 = nn.Conv1d(2 * self.ch, 2 * self.ch, 1)
        # explicit mel intermediate from hidden + shared nonlinear features
        self.mel_out1 = nn.Conv1d(self.ch, self.n_mels, 1)
        self.mel_out2 = nn.Conv1d(self.ch, self.n_mels, 1)
        self.mel_out3 = nn.Conv1d(2 * self.ch, self.n_mels, 1)
        # mel -> linear logmag: affine pseudo-inverse + zero-init residual
        self.lm_linear = nn.Conv1d(self.n_mels, self.n_bins, 1)
        self.dec_in = nn.Conv1d(self.n_mels, self.dec_dim, 1)
        self.dec_block = nn.Conv1d(self.dec_dim, self.dec_dim, self.kt,
                                   padding=self.kt // 2)
        self.lm_res = nn.Conv1d(self.dec_dim, self.n_bins, 1)
        nn.init.zeros_(self.lm_res.weight)
        nn.init.zeros_(self.lm_res.bias)
        # budgeted low-rank hidden detail residual: recovers the part of old
        # direct-head logmag that lies outside the mel subspace (I - P M).
        r1, r2, r3 = [int(x) for x in (tuple(res_ranks) + (0, 0, 0))[:3]]
        self.hf_ranks = (r1, r2, r3)
        if r1 > 0:
            self.dr1_in = nn.Conv1d(self.ch, r1, 1)
            self.dr1_out = nn.Conv1d(r1, self.n_bins, 1)
        if r2 > 0:
            self.dr2_in = nn.Conv1d(self.ch, r2, 1)
            self.dr2_out = nn.Conv1d(r2, self.n_bins, 1)
        if r3 > 0:
            self.dr3_in = nn.Conv1d(2 * self.ch, r3, 1)
            self.dr3_out = nn.Conv1d(r3, self.n_bins, 1)
        # phase head branches
        self.phase_out1 = nn.Conv1d(self.ch, self.n_bins, 1)
        self.phase_out2 = nn.Conv1d(self.ch, self.n_bins, 1)
        self.phase_out3 = nn.Conv1d(2 * self.ch, self.n_bins, 1)
        # optional expanded nonlinear mel->spectrum detail decoder (zero-init)
        self.dec2_in = None
        self.dec2_b1 = None
        self.dec2_b2 = None
        self.dec2_out = None
        if int(dec2_dim) > 0:
            d2 = int(dec2_dim)
            self.dec2_in = nn.Conv1d(self.n_mels, d2, 1)
            self.dec2_b1 = nn.Conv1d(d2, d2, int(kt), padding=int(kt) // 2)
            self.dec2_b2 = nn.Conv1d(d2, d2, int(kt),
                                     padding=(int(kt) // 2) * 2, dilation=2)
            self.dec2_out = nn.Conv1d(d2, self.n_bins, 1)
            nn.init.zeros_(self.dec2_out.weight)
            nn.init.zeros_(self.dec2_out.bias)
        # optional expanded nonlinear phase residual (zero-init)
        self.mel_phase_res2 = (MelPhaseResidual2Net(self.ch, self.n_bins,
                                                     hid=int(phase_res2_hid))
                               if int(phase_res2_hid) > 0 else None)
        # optional second parallel mel->spectrum detail decoder (zero-init)
        self.dec3_in = None
        self.dec3_b1 = None
        self.dec3_b2 = None
        self.dec3_out = None
        if int(dec3_dim) > 0:
            d3 = int(dec3_dim)
            self.dec3_in = nn.Conv1d(self.n_mels, d3, 1)
            self.dec3_b1 = nn.Conv1d(d3, d3, int(kt), padding=int(kt) // 2)
            self.dec3_b2 = nn.Conv1d(d3, d3, int(kt),
                                     padding=(int(kt) // 2) * 3, dilation=3)
            self.dec3_out = nn.Conv1d(d3, self.n_bins, 1)
            nn.init.zeros_(self.dec3_out.weight)
            nn.init.zeros_(self.dec3_out.bias)
        # optional mel-domain residual U-Net refiner (zero-init = identity)
        self.use_mel_unet = bool(use_mel_unet)
        self.mel_unet = MelUNetRefiner(self.n_mels) if self.use_mel_unet else None

    def forward(self, hidden: torch.Tensor, mel_extra: torch.Tensor | None = None):
        h1 = F.gelu(self.hid1(hidden))
        h2 = F.gelu(self.hid2(hidden))
        h3 = F.gelu(self.mid2(h2))
        logmel = self.mel_out1(hidden) + self.mel_out2(h1) + self.mel_out3(h3)
        mel_dec = logmel
        if self.mel_spec_post is not None:
            mel_dec = self.mel_spec_post(mel_dec)
        if self.mel_freq_conv is not None:
            mel_dec = self.mel_freq_conv(mel_dec)
        if mel_extra is not None:
            mel_dec = mel_dec + mel_extra
        # Pure mel-domain U-Net mask first (before phase residual branch adds dmel/dph).
        mel_refined = mel_dec
        if self.mel_unet is not None:
            mask = self.mel_unet(mel_dec)
            # multiplicative mask on linear mel magnitude, exact identity at mask=1
            mag = (torch.exp(mel_dec.clamp(*_MEL_CLAMP)) - 1e-4).clamp_min(1e-8)
            mel_refined = torch.log(mag * mask + 1e-4)
        dmel = dph = None
        if self.mel_phase_res is not None:
            dmel, dph = self.mel_phase_res(hidden)
            mel_refined = mel_refined + dmel
        mel_dec = mel_refined
        z = F.gelu(self.dec_block(F.gelu(self.dec_in(F.gelu(mel_refined)))))
        logmag = self.lm_linear(mel_refined) + self.lm_res(z)
        if self.hf_ranks[0] > 0:
            logmag = logmag + self.dr1_out(self.dr1_in(hidden))
        if self.hf_ranks[1] > 0:
            logmag = logmag + self.dr2_out(self.dr2_in(h1))
        if self.hf_ranks[2] > 0:
            logmag = logmag + self.dr3_out(self.dr3_in(h3))
        if self.dec2_out is not None:
            z2 = F.gelu(self.dec2_in(F.gelu(mel_refined)))
            z2 = z2 + F.gelu(self.dec2_b1(z2))
            z2 = z2 + F.gelu(self.dec2_b2(z2))
            logmag = logmag + self.dec2_out(z2)
        if self.dec3_out is not None:
            z3 = F.gelu(self.dec3_in(F.gelu(mel_refined)))
            z3 = z3 + F.gelu(self.dec3_b1(z3))
            z3 = z3 + F.gelu(self.dec3_b2(z3))
            logmag = logmag + self.dec3_out(z3)
        phase = (self.phase_out1(hidden) + self.phase_out2(h1)
                 + self.phase_out3(h3))
        if dph is not None:
            phase = phase + dph
        if self.mel_phase_res2 is not None:
            phase = phase + self.mel_phase_res2(hidden)
        return {"logmel": logmel, "logmel_refined": mel_refined,
                "logmag": logmag, "phase": phase}



