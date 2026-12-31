#!/usr/bin/env python3
"""Complete sound-space framework for V6 TTS.

Three explicit spaces:

1. PhaseSpace (complete, invertible):
   - fundamental cycle phase ``cycle_phase`` accumulated from F0;
   - coherent harmonic lattice: per-harmonic amplitude and residual phase
     ``harmonic_amp[k], harmonic_phase[k]`` (phase relative to k*cycle_phase);
   - residual complex STFT carrying everything not represented by the lattice
     (complete phase space: harmonic_lattice_spec + residual_spec == STFT).

2. VoiceLineSpace (voice/source-tract sufficient statistics):
   - ERB-band log-power envelope of the harmonic (vocal-tract/source) component;
   - ERB-band log-power of the aperiodic/noise residual;
   - per-ERB-band aperiodicity ratio, source spectral tilt, breathiness, F0;
   - fixed-size speaker/voice-line embedding.

3. Standard-model bridge:
   ``render_model_wave`` consumes the standard V6 decoder outputs
   (logmag/phase/pr_cond/gate), applies the F0-locked harmonic/aperiodic
   separation (mainlobe-preserving valley gate, default 3-12kHz), analyzes
   them into PhaseSpace + VoiceLineSpace, and synthesizes the waveform. With
   gate_db=0 and the default phase projection it is bit-equivalent to the
   legacy ISTFT path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from aultts.audio import SR, HOP, NFFT, N_BINS

LOGMAG_MIN = -8.0
LOGMAG_MAX = 5.0
SYNTH_GATE_LOG = -5.5
SYNTH_GATE_WIDTH = 0.5
N_ERB = 48
N_HARM = 64

_HANN_CACHE: dict = {}
_ERB_CACHE: dict = {}


def _hann(n: int, device, dtype=torch.float32):
    key = (int(n), str(device), str(dtype))
    w = _HANN_CACHE.get(key)
    if w is None:
        w = torch.hann_window(int(n), device=device, dtype=dtype)
        _HANN_CACHE[key] = w
    return w


def _erb_hz_num(f):
    # Glasberg & Moore ERB-rate scale; f in Hz, returns ERB count.
    return 21.4 * torch.log10(1.0 + 0.00437 * f)


def _erb_hz_from_num(e):
    return (10.0 ** (e / 21.4) - 1.0) / 0.00437


def erb_matrix(n_bins: int = N_BINS, n_fft: int = NFFT,
               n_bands: int = N_ERB, fmin: float = 50.0,
               fmax: float = 12000.0, device="cpu") -> torch.Tensor:
    """Glasberg-Moore ERB triangular filterbank [n_bands, n_bins], row-sum=1."""
    key = (int(n_bins), int(n_fft), int(n_bands), float(fmin),
           float(fmax), str(device))
    m = _ERB_CACHE.get(key)
    if m is not None:
        return m
    freqs = torch.arange(n_bins, device=device, dtype=torch.float32) * (SR / n_fft)
    lo = float(_erb_hz_num(torch.tensor(fmin)))
    hi = float(_erb_hz_num(torch.tensor(fmax)))
    edges = _erb_hz_from_num(torch.linspace(lo, hi, int(n_bands) + 2))
    rows = []
    for b in range(int(n_bands)):
        left, center, right = float(edges[b]), float(edges[b + 1]), float(edges[b + 2])
        up = (freqs - left) / max(center - left, 1e-6)
        dn = (right - freqs) / max(right - center, 1e-6)
        w = torch.clamp(torch.minimum(up, dn), min=0.0)
        s = w.sum()
        if float(s) > 0:
            w = w / s
        rows.append(w)
    m = torch.stack(rows, 0)
    _ERB_CACHE[key] = m
    return m


def _freqs(n_bins: int = N_BINS, n_fft: int = NFFT, device="cpu"):
    return torch.arange(n_bins, device=device, dtype=torch.float32) * (SR / n_fft)


def _align_frames(x: torch.Tensor, T: int, default: float = 0.0):
    """[B,T0] -> [B,T] by edge padding / truncation."""
    if x.shape[1] >= T:
        return x[:, :T]
    return F.pad(x, (0, T - x.shape[1]), value=default)


def compute_cycle_phase(f0_hz: torch.Tensor, hop: int = HOP,
                        sr: int = SR) -> torch.Tensor:
    """Accumulated fundamental cycle phase (radians) at STFT frame centers."""
    f0 = torch.nan_to_num(f0_hz.float(), nan=100.0, posinf=480.0, neginf=60.0)
    step = (2.0 * math.pi * (float(hop) / float(sr))) * f0
    out = torch.zeros_like(f0)
    if f0.shape[1] > 1:
        out[:, 1:] = torch.cumsum(step[:, :-1], dim=1)
    return out


@dataclass
class PhaseSpaceParams:
    """Complete, invertible phase-space representation for a waveform batch."""
    f0_hz: torch.Tensor                 # [B,T] Hz
    voicing: torch.Tensor               # [B,T] in [0,1]
    cycle_phase: torch.Tensor           # [B,T] rad
    harmonic_amp: torch.Tensor          # [B,K,T] linear amplitude
    harmonic_phase: torch.Tensor        # [B,K,T] residual phase rel. k*cycle_phase
    residual_spec: torch.Tensor         # [B,F,T] complex STFT residual
    wav_length: torch.Tensor            # [B] int64
    harmonic_spec_full: Optional[torch.Tensor] = None
    n_fft: int = NFFT
    hop: int = HOP
    sr: int = SR

    def harmonic_spec(self) -> torch.Tensor:
        if self.harmonic_spec_full is not None:
            return self.harmonic_spec_full
        return build_harmonic_spec(self.f0_hz, self.cycle_phase,
                                   self.harmonic_amp, self.harmonic_phase,
                                   n_bins=self.residual_spec.shape[1],
                                   n_fft=self.n_fft)

    def complex_spec(self) -> torch.Tensor:
        return self.harmonic_spec() + self.residual_spec


@dataclass
class VoiceLineParams:
    """Voice-line / source-tract statistics derived from PhaseSpace."""
    tract_env_db: torch.Tensor          # [B,M,T] harmonic/tract ERB envelope
    noise_env_db: torch.Tensor          # [B,M,T] aperiodic residual envelope
    aperiodicity: torch.Tensor          # [B,M,T] in [0,1]
    source_tilt: torch.Tensor           # [B,T] source spectral tilt (log-power vs log-k)
    breathiness: torch.Tensor           # [B,T] global aperiodicity
    f0_hz: torch.Tensor                 # [B,T]
    voicing: torch.Tensor               # [B,T]
    embedding: torch.Tensor             # [B,D] fixed-size voice-line embedding


def build_harmonic_spec(f0_hz: torch.Tensor, cycle_phase: torch.Tensor,
                        harmonic_amp: torch.Tensor,
                        harmonic_phase: torch.Tensor,
                        n_bins: int = N_BINS, n_fft: int = NFFT,
                        sigma_peak: float = 0.10) -> torch.Tensor:
    """Synthesize the coherent harmonic-lattice complex STFT from parameters.

    Each FFT bin is assigned to the nearest harmonic k*F0 with a Gaussian peak
    weight; phase is k*cycle_phase + harmonic_phase[k] (complete harmonic
    phase lattice, coherent across time).
    """
    B, K, T = harmonic_amp.shape
    device = harmonic_amp.device
    f0 = torch.nan_to_num(f0_hz.float(), nan=100.0).clamp(60.0, 500.0)
    f0 = _align_frames(f0, T, 100.0)
    cyc = _align_frames(cycle_phase.float(), T, 0.0)
    freqs = _freqs(n_bins, n_fft, device)
    r = freqs[None, :, None] / f0[:, None, :]
    kf = torch.round(r)
    k_idx = kf.clamp(1, float(K)).long()
    amp = harmonic_amp.float().permute(0, 2, 1)          # [B,T,K]
    ph = harmonic_phase.float().permute(0, 2, 1)         # [B,T,K]
    idx = (k_idx - 1).permute(0, 2, 1)                   # [B,T,F]
    a = torch.gather(amp, 2, idx).permute(0, 2, 1)       # [B,F,T]
    p = torch.gather(ph, 2, idx).permute(0, 2, 1)
    valid = ((kf >= 1.0) & (kf <= float(K))
             & (freqs[None, :, None] < (SR * 0.5 - 100.0))).float()
    dist = freqs[None, :, None] - kf * f0[:, None, :]
    w = torch.exp(-0.5 * (dist / (max(float(sigma_peak), 1e-3)
                                    * f0[:, None, :])) ** 2)
    bin_ix = torch.arange(n_bins, device=device, dtype=torch.float32)[None, :, None]
    # torch.stft centered-window phase ramp across frequency bins
    ramp = -math.pi * bin_ix * (float(n_fft) - 1.0) / float(n_fft)
    phase = kf * cyc[:, None, :] + p + ramp
    mag = a * w * valid
    return torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))


def estimate_harmonic_lattice(spec: torch.Tensor, f0_hz: torch.Tensor,
                              voicing: torch.Tensor, n_harm: int = N_HARM,
                              sigma_peak: float = 0.18):
    """Extract compact harmonic lattice (amp/phase) from a complex STFT."""
    B, F, T = spec.shape
    device = spec.device
    f0 = torch.nan_to_num(f0_hz.float(), nan=100.0).clamp(60.0, 500.0)
    f0 = _align_frames(f0, T, 100.0)
    voicing = _align_frames(voicing.float(), T, 0.0).clamp(0.0, 1.0)
    df = SR / float(NFFT)
    cyc = compute_cycle_phase(f0)
    c = torch.zeros(B, n_harm, T, dtype=torch.complex64, device=device)
    peak_bins = torch.zeros(B, n_harm, T, dtype=torch.long, device=device)
    sr = spec.real
    si = spec.imag
    df = SR / float(NFFT)
    for k in range(1, n_harm + 1):
        f_k = k * f0                                    # [B,T]
        center = torch.round(f_k / df).long()           # [B,T]
        best_mag = torch.zeros_like(f_k)
        best_r = torch.zeros_like(f_k)
        best_i = torch.zeros_like(f_k)
        best_bin = center.clone()
        # local spectral peak within ±min(4 bins, 0.35*F0) around k*F0
        for off in range(-4, 5):
            b = center + off
            valid = (b >= 0) & (b < F) & ((abs(off) * df) <= (0.35 * f0 + 1e-6))
            bc = b.clamp(0, F - 1)
            idx = bc.unsqueeze(1)
            rr = torch.gather(sr, 1, idx).squeeze(1)
            ii = torch.gather(si, 1, idx).squeeze(1)
            mag = torch.sqrt(rr * rr + ii * ii)
            upd = valid & (mag > best_mag)
            best_mag = torch.where(upd, mag, best_mag)
            best_r = torch.where(upd, rr, best_r)
            best_i = torch.where(upd, ii, best_i)
            best_bin = torch.where(upd, bc, best_bin)
        c[:, k - 1, :] = torch.complex(best_r, best_i) * (best_mag > 0).to(torch.float32)
        peak_bins[:, k - 1, :] = best_bin
    harm_amp = c.abs()
    k_vec = torch.arange(1, n_harm + 1, device=device, dtype=torch.float32)[None, :, None]
    raw = torch.atan2(c.imag, c.real)
    ramp = -math.pi * peak_bins.float() * (float(NFFT) - 1.0) / float(NFFT)
    harm_phase = torch.remainder(raw - k_vec * cyc[:, None, :] - ramp + math.pi,
                                 2.0 * math.pi) - math.pi
    return harm_amp, harm_phase, cyc


def stft_complex(wav: torch.Tensor, n_fft: int = NFFT, hop: int = HOP) -> torch.Tensor:
    if wav.ndim == 1:
        wav = wav[None]
    return torch.stft(wav.float(), n_fft, hop, n_fft, window=_hann(n_fft, wav.device),
                      center=True, return_complex=True)


def istft_complex(spec: torch.Tensor, length: int,
                  n_fft: int = NFFT, hop: int = HOP) -> torch.Tensor:
    if spec.ndim == 2:
        spec = spec[None]
    return torch.istft(spec, n_fft, hop, n_fft, window=_hann(n_fft, spec.device),
                       center=True, length=int(length))


def analyze_phase_space_from_spec(spec: torch.Tensor, f0_hz: torch.Tensor,
                                  voicing: torch.Tensor,
                                  wav_length: int,
                                  n_harm: int = N_HARM,
                                  harmonic_mask_sigma: float = 0.14):
    """Complete analysis: STFT -> harmonic lattice + exact residual.

    The harmonic/vocal-tract component is the F0-comb weighted STFT
    ``S_h = M_h(F0, voicing) * S``; its compact lattice features
    (harmonic amp/phase) are extracted for conditioning/analysis, and
    ``residual = S - S_h`` is the complete aperiodic/noise complex component.
    """
    B, F, T = spec.shape
    f0 = _align_frames(torch.nan_to_num(f0_hz.float(), nan=100.0).clamp(60.0, 500.0), T, 100.0)
    voicing = _align_frames(voicing.float(), T, 0.0).clamp(0.0, 1.0)
    harm_amp, harm_phase, cyc = estimate_harmonic_lattice(spec, f0, voicing, n_harm=n_harm)
    freqs = _freqs(F, NFFT, spec.device)
    r = freqs[None, :, None] / f0[:, None, :]
    dk = (r - torch.round(r)).abs()
    # 1 at harmonic peaks, ~0 at inter-harmonic valleys; gate by voiced probability
    comb = torch.exp(-0.5 * (dk / max(float(harmonic_mask_sigma), 1e-3)) ** 2)
    m_h = comb * voicing[:, None, :]
    h_spec_full = spec * m_h
    residual = spec - h_spec_full
    return PhaseSpaceParams(f0, voicing, cyc, harm_amp, harm_phase,
                            residual,
                            torch.full((B,), int(wav_length), dtype=torch.long,
                                       device=spec.device),
                            harmonic_spec_full=h_spec_full)


def analyze_phase_space(wav: torch.Tensor, f0_hz: torch.Tensor,
                        voicing: torch.Tensor, n_harm: int = N_HARM):
    """Waveform -> PhaseSpaceParams (complete phase space)."""
    if wav.ndim == 1:
        wav = wav[None]
    spec = stft_complex(wav)
    return analyze_phase_space_from_spec(spec, f0_hz, voicing,
                                          wav.shape[-1], n_harm=n_harm)


def synthesize_phase_space(params: PhaseSpaceParams) -> torch.Tensor:
    """PhaseSpaceParams -> waveform [B,L] (exact inverse of analysis)."""
    spec = params.complex_spec()
    outs = []
    for b in range(spec.shape[0]):
        outs.append(istft_complex(spec[b], int(params.wav_length[b]),
                                  n_fft=params.n_fft, hop=params.hop).squeeze(0))
    return torch.stack(outs, 0)


def analyze_voice_line(phase: PhaseSpaceParams,
                       n_bands: int = N_ERB) -> VoiceLineParams:
    """Extract complete voice-line (source-tract/aperiodicity) statistics."""
    h_spec = phase.harmonic_spec()
    r_spec = phase.residual_spec
    B, F, T = h_spec.shape
    mat = erb_matrix(F, phase.n_fft, n_bands, device=h_spec.device)
    p_h = torch.einsum("mf,bft->bmt", mat, h_spec.abs().float().pow(2))
    p_r = torch.einsum("mf,bft->bmt", mat, r_spec.abs().float().pow(2))
    eps = 1e-12
    tract_db = 10.0 * torch.log10(p_h.clamp_min(eps))
    noise_db = 10.0 * torch.log10(p_r.clamp_min(eps))
    aper = p_r / (p_h + p_r + eps)
    breath = p_r.sum(1) / ((p_h + p_r).sum(1) + eps)

    # source spectral tilt: slope of log harmonic power vs log(k), k>=1
    k = torch.arange(1, phase.harmonic_amp.shape[1] + 1,
                     device=h_spec.device, dtype=torch.float32)
    e = phase.harmonic_amp.float().pow(2)
    x = torch.log(k)[None, :, None]
    w = e.clamp_min(1e-12)
    wsum = w.sum(1, keepdim=True).clamp_min(1e-12)
    xm = (w * x).sum(1, keepdim=True) / wsum
    ym = (w * torch.log(w)).sum(1, keepdim=True) / wsum
    num = (w * (x - xm) * (torch.log(w) - ym)).sum(1)
    den = (w * (x - xm).pow(2)).sum(1).clamp_min(1e-8)
    tilt = num / den                                              # [B,T]

    # fixed-size voice-line embedding (mean over voiced frames)
    active = ((phase.voicing > 0.3) & (p_h.sum(1) + p_r.sum(1) > 1e-10)).float()
    wf = active.sum(1, keepdim=True)
    wf = torch.where(wf > 0, wf, torch.ones_like(wf))
    def mean_frames(z):
        if z.ndim == 2:
            return (z * active).sum(1, keepdim=True) / wf
        return (z * active[:, None, :]).sum(2) / wf
    emb_parts = [
        mean_frames(tract_db).reshape(B, -1),
        mean_frames(noise_db).reshape(B, -1),
        mean_frames(aper).reshape(B, -1),
        mean_frames(tilt).reshape(B, 1),
        mean_frames(breath).reshape(B, 1),
    ]
    embedding = torch.cat(emb_parts, 1)
    return VoiceLineParams(tract_db, noise_db, aper, tilt, breath,
                           phase.f0_hz, phase.voicing, embedding)


def analyze_sound_space(wav: torch.Tensor, f0_hz: torch.Tensor,
                        voicing: torch.Tensor):
    phase = analyze_phase_space(wav, f0_hz, voicing)
    voice = analyze_voice_line(phase)
    return phase, voice


_ERB_INTERP_CACHE: dict = {}


def _erb_interp_matrix(n_bins: int = N_BINS, n_fft: int = NFFT,
                       n_bands: int = N_ERB, fmin: float = 50.0,
                       fmax: float = 12000.0, device="cpu") -> torch.Tensor:
    """Linear interpolation matrix [n_bins, n_bands] from ERB band centers."""
    key = (int(n_bins), int(n_fft), int(n_bands), float(fmin),
           float(fmax), str(device))
    w = _ERB_INTERP_CACHE.get(key)
    if w is not None:
        return w
    freqs = _freqs(n_bins, n_fft, device)
    lo = float(_erb_hz_num(torch.tensor(fmin)))
    hi = float(_erb_hz_num(torch.tensor(fmax)))
    # band centers are the interior triangle peaks of erb_matrix
    edges = _erb_hz_from_num(torch.linspace(lo, hi, int(n_bands) + 2))
    centers_e = torch.linspace(lo, hi, int(n_bands) + 2)[1:-1].to(device)
    fr = _erb_hz_num(freqs)
    idx = torch.searchsorted(centers_e, fr).clamp(1, int(n_bands) - 1)
    c_lo = centers_e[idx - 1]
    c_hi = centers_e[idx]
    t = ((fr - c_lo) / (c_hi - c_lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    mat = torch.zeros(n_bins, int(n_bands), device=device, dtype=torch.float32)
    ar = torch.arange(n_bins, device=device)
    mat[ar, idx - 1] = 1.0 - t
    mat[ar, idx] = t
    _ERB_INTERP_CACHE[key] = mat
    return mat


def _istft_spec_pad(spec: torch.Tensor, length: int) -> torch.Tensor:
    T = spec.shape[2]
    z = torch.zeros(spec.shape[0], spec.shape[1], 1,
                     dtype=spec.dtype, device=spec.device)
    return torch.istft(torch.cat([spec, z], 2), n_fft=NFFT, hop_length=HOP,
                       win_length=NFFT, window=_hann(NFFT, spec.device),
                       center=True, length=length)[:, :T * HOP]


def _phase_space_project_impl(mag: torch.Tensor, phase: torch.Tensor,
                              iters: int = 1, beta: float = 0.9,
                              std_iters: int = 12):
    """PhaseSpace consistency projection (same math as legacy GL proj)."""
    T = phase.shape[2]
    p = phase
    p_prev = phase
    last_w = None
    for _ in range(int(iters)):
        pu = p if beta == 0.0 else p + float(beta) * (p - p_prev)
        spec = torch.complex(mag * torch.cos(pu), mag * torch.sin(pu))
        w = _istft_spec_pad(spec, T * HOP)
        S = torch.stft(w, NFFT, HOP, NFFT, window=_hann(NFFT, w.device),
                       center=True, return_complex=True)[:, :, :T]
        p_prev = p
        p = torch.atan2(S.imag, S.real + 1e-8)
        last_w = w
    for _ in range(int(std_iters)):
        spec = torch.complex(mag * torch.cos(p), mag * torch.sin(p))
        w = _istft_spec_pad(spec, T * HOP)
        S = torch.stft(w, NFFT, HOP, NFFT, window=_hann(NFFT, w.device),
                       center=True, return_complex=True)[:, :, :T]
        p = torch.atan2(S.imag, S.real + 1e-8)
        last_w = w
    return p, last_w


def phase_space_project_wave(mag: torch.Tensor, phase: torch.Tensor,
                             iters: int = 1, beta: float = 0.9,
                             std_iters: int = 12, pad_frames: int = 2):
    """SoundSpace phase-consistency projection (boundary-reflect padded)."""
    T = int(phase.shape[2])
    P = int(pad_frames)
    if P > 0 and T > 1:
        P = min(P, T - 1)
        me = torch.cat([torch.flip(mag[:, :, :P], [2]), mag,
                        torch.flip(mag[:, :, -P:], [2])], 2)
        pe = torch.cat([torch.flip(phase[:, :, :P], [2]), phase,
                        torch.flip(phase[:, :, -P:], [2])], 2)
    else:
        P = 0
        me, pe = mag, phase
    _, w = _phase_space_project_impl(me, pe, iters, beta, std_iters)
    if P > 0 and w is not None:
        w = w[:, P * HOP:(P + T) * HOP]
    return w


def synthesize_from_voice_line(voice: VoiceLineParams,
                               phase: PhaseSpaceParams,
                               residual_phase: str = "phase",
                               noise_seed: int = 0,
                               return_components: bool = False,
                               complete: bool = False,
                               phase_project: bool = False,
                               proj_iters: int = 1,
                               proj_beta: float = 0.9,
                               proj_std_iters: int = 12,
                               proj_pad_frames: int = 2):
    """VoiceLineSpace + PhaseSpace harmonic lattice -> waveform decoder.

    Reconstructs:
      * harmonic component from tract_env_db + source_tilt + harmonic phase
        lattice (cycle_phase/harmonic_phase) constrained to ERB bands;
      * aperiodic/noise component from noise_env_db with deterministic noise
        phase or residual phase from the complete phase space.
    Returns waveform [B,L].
    """
    B, F, T = phase.residual_spec.shape
    device = phase.residual_spec.device
    mat = erb_matrix(F, phase.n_fft, voice.tract_env_db.shape[1], device=device)
    w_interp = _erb_interp_matrix(F, phase.n_fft, voice.tract_env_db.shape[1], device=device)
    if complete:
        # Complete PhaseSpace reconstruction driven/calibrated by VoiceLineSpace
        # envelopes: PhaseSpace supplies exact harmonic/residual complex detail,
        # VoiceLineSpace supplies tract/noise ERB band targets.
        h_spec = phase.harmonic_spec().to(torch.complex64)[:, :, :T]
        r_spec = phase.residual_spec.to(torch.complex64)[:, :, :T]
        eps = 1e-12
        def _calibrate(spec, target_db):
            tgt = torch.exp(target_db.float().clamp(-80.0, 80.0)
                            * math.log(10.0) / 10.0)[:, :, :T]
            ach = torch.einsum("mf,bft->bmt", mat, spec.abs().pow(2)).clamp_min(eps)
            ratio = (tgt / ach).clamp(0.25, 4.0)
            ratio = torch.where((ratio - 1.0).abs() < 1e-5,
                                torch.ones_like(ratio), ratio)
            gain = torch.einsum("fm,bmt->bft", w_interp, ratio).clamp(0.25, 4.0).sqrt()
            return spec * gain
        h_spec = _calibrate(h_spec, voice.tract_env_db)
        r_spec = _calibrate(r_spec, voice.noise_env_db)
        spec_all = h_spec + r_spec
        if phase_project:
            mag = spec_all.abs()
            ph0 = torch.angle(spec_all)
            w = phase_space_project_wave(mag, ph0, proj_iters, proj_beta,
                                         proj_std_iters, proj_pad_frames)
            target_len = int(phase.wav_length[0])
            if w.shape[1] < target_len:
                w = F.pad(w, (0, target_len - w.shape[1]))
            wav = w[:, :target_len]
        else:
            outs = []
            for b in range(B):
                outs.append(istft_complex(spec_all[b], int(phase.wav_length[b]),
                                          n_fft=phase.n_fft, hop=phase.hop).squeeze(0))
            wav = torch.stack(outs, 0)
        if return_components:
            return wav, h_spec, r_spec
        return wav
    f0 = voice.f0_hz.float().clamp(60.0, 500.0)
    f0 = _align_frames(f0, T, 100.0)
    voicing = _align_frames(voice.voicing.float(), T, 0.0).clamp(0.0, 1.0)
    cyc = _align_frames(phase.cycle_phase.float(), T, 0.0)
    K = int(phase.harmonic_phase.shape[1])
    harm_phase = phase.harmonic_phase.float()[:, :, :T]
    if harm_phase.shape[2] < T:
        harm_phase = F.pad(harm_phase, (0, T - harm_phase.shape[2]))
    eps = 1e-12
    p_h = torch.exp(voice.tract_env_db.float().clamp(-80.0, 80.0) * math.log(10.0) / 10.0)
    p_n = torch.exp(voice.noise_env_db.float().clamp(-80.0, 80.0) * math.log(10.0) / 10.0)
    p_h = p_h[:, :, :T]
    p_n = p_n[:, :, :T]
    # --- harmonic amplitudes constrained by tract ERB envelope + source tilt ---
    freqs = _freqs(F, phase.n_fft, device)
    df = SR / float(phase.n_fft)
    k_ar = torch.arange(1, K + 1, device=device, dtype=torch.float32)
    k_center_bin = torch.round((k_ar[None, :, None] * f0[:, None, :]) / df).long()
    k_valid = ((k_ar[None, :, None] * f0[:, None, :]) < (SR * 0.5 - 100.0)).float()
    kb = k_center_bin.clamp(0, F - 1)                          # [B,K,T]
    # assign each harmonic to its strongest ERB band
    e_cols = mat[:, kb.reshape(-1)].reshape(mat.shape[0], B, K, T)  # [M,B,K,T]
    band_of_k = e_cols.argmax(0)                               # [B,K,T]
    # source tilt prior per harmonic: k**tilt
    tilt = _align_frames(voice.source_tilt.float(), T, -2.0).clamp(-8.0, 8.0)
    log_s = tilt[:, None, :] * torch.log(k_ar[None, :, None])
    s_k = torch.exp(log_s.clamp(-30.0, 30.0)) * k_valid * voicing[:, None, :]
    # scatter source prior into assigned bands and distribute band power
    band_sum = torch.zeros(B, p_h.shape[1], T, device=device, dtype=torch.float32)
    band_sum.scatter_add_(1, band_of_k, s_k)
    denom_k = torch.gather(band_sum, 1, band_of_k).clamp_min(1e-12)
    target_band = torch.gather(p_h, 1, band_of_k)
    q_k = target_band * s_k / denom_k
    # kernel exact band-normalized allocation: W[m_k, k] = sum_f E[m_k,f] w_k(f)^2
    sigma = 0.10
    s_bins = sigma * f0 / df                           # [B,T]
    a_k = torch.zeros_like(q_k)
    for ki in range(K):
        center = k_center_bin[:, ki, :]                 # [B,T]
        mk = band_of_k[:, ki, :]                        # [B,T]
        wsum = torch.zeros((B, T), device=device, dtype=torch.float32)
        for off in range(-8, 9):
            b = center + off
            valid = (b >= 0) & (b < F)
            bc = b.clamp(0, F - 1)
            ek = mat[mk, bc]                            # [B,T]
            wt = torch.exp(-0.5 * (float(off) / s_bins.clamp_min(1e-3)) ** 2)
            wsum = wsum + (wt * wt * ek) * valid.float()
        a_k[:, ki, :] = torch.sqrt((q_k[:, ki, :] / wsum.clamp_min(1e-8)).clamp_min(0.0))
    amp_k = a_k
    for _ in range(3):
        h_spec = build_harmonic_spec(f0, cyc, amp_k, harm_phase, n_bins=F,
                                     n_fft=phase.n_fft, sigma_peak=sigma)
        bp = torch.einsum("mf,bft->bmt", mat, h_spec.abs().float().pow(2)).clamp_min(eps)
        ratio = (p_h / bp).clamp(0.1, 10.0)
        scale = torch.gather(ratio, 1, band_of_k).sqrt().clamp(0.2, 5.0)
        amp_k = amp_k * scale
    h_spec = build_harmonic_spec(f0, cyc, amp_k, harm_phase, n_bins=F,
                                 n_fft=phase.n_fft, sigma_peak=sigma)
    # --- aperiodic/noise component constrained by noise ERB envelope ---
    # interpolate ERB power to bins then multiplicative RL-style band match
    p_bin = torch.einsum("fm,bmt->bft", w_interp, p_n)
    for _ in range(10):
        bp = torch.einsum("mf,bft->bmt", mat, p_bin).clamp_min(eps)
        ratio = (p_n / bp).clamp(0.2, 5.0)
        p_bin = p_bin * torch.einsum("fm,bmt->bft", w_interp, ratio)
    p_bin = p_bin.clamp_min(0.0)
    if residual_phase == "phase":
        ph_r = torch.angle(phase.residual_spec[:, :, :T])
    else:
        fi = torch.arange(F, device=device, dtype=torch.float32)[:, None]
        ti = torch.arange(T, device=device, dtype=torch.float32)[None, :]
        h = torch.sin(fi * 12.9898 + ti * 78.233 + float(noise_seed) * 37.719) * 43758.5453
        base = torch.remainder(h, 1.0) * 2.0 * math.pi - math.pi
        ph_r = base[None].expand(B, F, T)
    n_mag = torch.sqrt(p_bin)
    r_spec = torch.complex(n_mag * torch.cos(ph_r), n_mag * torch.sin(ph_r))
    spec = h_spec + r_spec
    outs = []
    for b in range(B):
        outs.append(istft_complex(spec[b], int(phase.wav_length[b]),
                                  n_fft=phase.n_fft, hop=phase.hop).squeeze(0))
    wav = torch.stack(outs, 0)
    if return_components:
        return wav, h_spec, r_spec
    return wav


def harmonic_noise_gate_logmag(logmag: torch.Tensor, pr_cond: torch.Tensor,
                               db: float = 16.0, lo_hz: float = 3000.0,
                               hi_hz: float = 12000.0,
                               sigma: float = 0.16) -> torch.Tensor:
    """Model-level harmonicity prior on log-magnitude (not a waveform EQ).

    Uses the model's own prosody-conditioning F0/voicing (pr_cond: [B,3,T])
    to attenuate *inter-harmonic valleys* in [lo_hz, hi_hz] on voiced frames
    with a smooth Gaussian valley kernel (sigma in cyclic harmonic distance
    dk). Harmonic peaks and unvoiced fricatives stay untouched.
    """
    T = int(logmag.shape[2])
    if T < 1:
        return logmag
    f0 = torch.nan_to_num(pr_cond[:, 1, :T].detach().float(),
                          nan=math.log(100.0 / 400.0), posinf=1.0, neginf=-2.5)
    f0 = (400.0 * torch.exp(f0.clamp(-2.5, 1.0))).clamp(60.0, 480.0)
    v = torch.nan_to_num(pr_cond[:, 2, :T].detach().float(),
                         nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if f0.shape[1] < T:
        pad = T - f0.shape[1]
        f0 = F.pad(f0, (0, pad), value=100.0)
        v = F.pad(v, (0, pad), value=0.0)
    freqs = _freqs(logmag.shape[1], NFFT, logmag.device)
    r = freqs[None, :, None] / f0[:, None, :]
    k = torch.round(r)
    dk = (r - k).abs()
    wv = torch.exp(-0.5 * ((dk - 0.5) / max(float(sigma), 1e-3)) ** 2)
    band = (torch.sigmoid((freqs[None, :, None] - float(lo_hz)) / 120.0)
            * torch.sigmoid((float(hi_hz) - freqs[None, :, None]) / 120.0))
    att = wv * band * v[:, None, :]
    return logmag - (float(db) * math.log(10.0) / 20.0) * att.to(logmag.dtype)


def logmag_to_synth_mag(logmag: torch.Tensor) -> torch.Tensor:
    mag = (torch.exp(logmag.clamp(LOGMAG_MIN, LOGMAG_MAX))
           - math.exp(LOGMAG_MIN)).clamp_min(0.0)
    return mag * torch.sigmoid((logmag - SYNTH_GATE_LOG) / SYNTH_GATE_WIDTH)


def render_model_wave(logmag: torch.Tensor, phase: torch.Tensor,
                      pr_cond: torch.Tensor, gate: Optional[torch.Tensor] = None,
                      T: Optional[int] = None, gate_db: float = 16.0,
                      gate_lo: float = 3000.0, gate_hi: float = 12000.0,
                      phase_project: bool = True):
    """Bridge standard V6 decoder output -> SoundSpace -> waveform.

    Returns (wave [B,L], PhaseSpaceParams, VoiceLineParams).
    With gate_db=0 and phase_project=True this is identical to the legacy
    ISTFT path (fast_phase_project_wave on the same magnitude/phase).
    """
    if T is None:
        T = int(logmag.shape[2])
    lm = logmag[:, :, :T].float()
    ph = phase[:, :, :T].float()
    pr = pr_cond[:, :, :T].float()
    if gate_db > 0.0:
        lm = harmonic_noise_gate_logmag(lm, pr, db=gate_db,
                                        lo_hz=gate_lo, hi_hz=gate_hi)
    mag = logmag_to_synth_mag(lm)
    if gate is not None:
        mag = mag * gate[:, :T].unsqueeze(1).to(mag.dtype)
    spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
    f0 = 400.0 * torch.exp(torch.nan_to_num(pr[:, 1], nan=math.log(100.0 / 400.0),
                                             posinf=1.0, neginf=-2.5).clamp(-2.5, 1.0))
    v = torch.nan_to_num(pr[:, 2], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    length = int(T) * HOP
    pspace = analyze_phase_space_from_spec(spec, f0, v, length)
    vspace = analyze_voice_line(pspace)
    # Default synthesis goes through the VoiceLineSpace + PhaseSpace decoder
    # (complete mode: PhaseSpace complex detail + VoiceLineSpace envelope
    # calibration), with the same boundary-safe phase consistency projection.
    wav = synthesize_from_voice_line(
        vspace, pspace, residual_phase="phase", complete=True,
        phase_project=bool(phase_project), proj_iters=1, proj_beta=0.9,
        proj_std_iters=12, proj_pad_frames=2)
    return wav, pspace, vspace


__all__ = [
    "PhaseSpaceParams", "VoiceLineParams", "erb_matrix",
    "compute_cycle_phase", "build_harmonic_spec",
    "estimate_harmonic_lattice", "analyze_phase_space",
    "analyze_phase_space_from_spec", "synthesize_phase_space",
    "analyze_voice_line", "analyze_sound_space",
    "synthesize_from_voice_line", "phase_space_project_wave",
    "harmonic_noise_gate_logmag", "logmag_to_synth_mag", "render_model_wave",
    "stft_complex", "istft_complex",
]
