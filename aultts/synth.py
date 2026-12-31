#!/usr/bin/env python3
"""aultts Python inference: text -> 24 kHz mono WAV."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aultts.audio import SR, HOP, NFFT  # noqa: E402
from aultts.frontend_common import floor_phone_durations  # noqa: E402
from aultts.frontend import add_frontend_args, frontend_from_args  # noqa: E402
from aultts.ids import is_punct  # noqa: E402
from aultts.punct_dur import set_punct_durations  # noqa: E402
from aultts.backend import (  # noqa: E402
    TtsModelV3, arch_kwargs, ISTFT, LOGMAG_MIN, LOGMAG_MAX,
    MAX_PHONE_FRAMES, cap_phone_durations,
)

VOICES = {"NV1": 0, "NAN1": 1}


def load_model(ckpt: Path, dev="cpu"):
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    arch = ck.get("arch", {})
    ck_nfft = int(arch.get("n_fft", NFFT))
    ck_hop = int(arch.get("hop", HOP))
    if ck_nfft != NFFT:
        raise RuntimeError(f"checkpoint n_fft={ck_nfft} incompatible with model NFFT={NFFT}")
    if ck_hop != HOP:
        raise RuntimeError(f"checkpoint hop={ck_hop} incompatible with model HOP={HOP}")
    model = TtsModelV3(**arch_kwargs(arch))
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    allowed_new = (
        "decoder.pr_film.", "decoder.blocks.", "decoder.out_hid.", "decoder.out2.",
        "decoder.out_hid2.", "decoder.out_mid2.", "decoder.out3.",
        "decoder.harm_gen.", "decoder.lf_out.", "decoder.spec_post.",
        "token_enc.tail_proj.", "token_enc.ctx_gru.", "token_enc.ctx_proj.",
        "token_enc.ctx_conv_blocks.",
        "prosody.efinal.", "prosody.f0_basis_ft", "prosody.f0_final_bias",
        "prosody.f0_basis_syl", "prosody.f0_basis_ft_syl",
        "prosody.syl_proj.", "prosody.gproj.", "prosody.f0_blocks.",
        "prosody.f0_out.", "prosody.eprev_tone.", "prosody.enext_tone.",
        "prosody.word_proj.", "prosody.word_ctx_proj.",
        "decoder.phase_inc.", "decoder.phase_refine.", "decoder.phase_gen.",
        "decoder.freq_conv.", "decoder.gate_head.",
        "frame_bnd.",
        "token_enc.word_feat.", "token_enc.word_gru.",
        "token_enc.base_emb.", "token_enc.tone_emb.",
        "spk_tok.", "spk_frame_film.", "decoder.spk_film.",
        "prosody_heads.", "dur_heads.", "dur_mlps.",
        "frame_ins.", "frame_bnds.", "frame_trunks.", "decoder_heads.",
        "token_enc.word_ctx_proj.",
    )

    def _is_new_arch_key(k: str) -> bool:
        if k.startswith(allowed_new):
            return True
        return any(seg in k for seg in (
            ".freq_conv.blocks.", ".spec_post.blocks.", ".spec_post.deep.",
            ".phase_refine.blocks.", ".phase_refine.deep.", ".harm_gen."))

    bad = [k for k in missing if not _is_new_arch_key(k)] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint mismatch: {bad[:8]}")
    model.eval().to(dev)
    model.use_sound_space = bool(arch.get("use_sound_space", False))
    model.sound_space_gate_db = float(arch.get("sound_space_gate_db", 16.0))
    model.sound_space_lo_hz = float(arch.get("sound_space_lo_hz", 3000.0))
    model.sound_space_hi_hz = float(arch.get("sound_space_hi_hz", 12000.0))
    return model


def declick_boundaries(wav, bounds, thr=2.2):
    """Smooth isolated sample jumps at token boundaries."""
    wav = np.asarray(wav, dtype=np.float32)
    n = 0
    ker = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    for b in sorted(set(int(x) for x in bounds)):
        if b < 64 or b >= len(wav) - 64:
            continue
        d = np.abs(np.diff(wav[b - 64:b + 64]))
        loc = float(np.median(d)) + 1e-5
        if abs(float(wav[b] - wav[b - 1])) / loc > thr:
            seg = wav[b - 2:b + 3].copy()
            pad = np.pad(seg, (2, 2), mode="edge")
            wav[b - 2:b + 3] = np.convolve(pad, ker, mode="valid")
            n += 1
    return wav, n


def synth_text(model, frontend, text, dev="cpu", speed=1.0, pitch_semi=0.0, edge_fr=6,
               speaker_id=None, sound_space: bool | None = None,
               sound_space_gate_db: float | None = None,
               sound_space_lo_hz: float | None = None,
               sound_space_hi_hz: float | None = None):
    if sound_space is None:
        sound_space = bool(getattr(model, "use_sound_space", False))
    if sound_space_gate_db is None:
        sound_space_gate_db = float(getattr(model, "sound_space_gate_db", 16.0))
    if sound_space_lo_hz is None:
        sound_space_lo_hz = float(getattr(model, "sound_space_lo_hz", 3000.0))
    if sound_space_hi_hz is None:
        sound_space_hi_hz = float(getattr(model, "sound_space_hi_hz", 12000.0))
    tf = frontend.analyze(text)
    toks = tf.tokens
    if not toks:
        return np.zeros(0, np.float32), {}
    tok_t = torch.tensor([toks], dtype=torch.long, device=dev)
    wst = torch.tensor([[float(x) for x in tf.word_start]], device=dev)
    sst = torch.tensor([[float(x) for x in tf.syl_start]], device=dev)
    tail = torch.tensor([[int(x) for x in tf.tail_punct]], dtype=torch.long, device=dev)
    mask = torch.ones(1, len(toks), device=dev)
    with torch.no_grad():
        _, dur_log = model.encode_tokens(tok_t, wst, sst, tail, mask,
                                         speaker_id=speaker_id)
        dur = torch.expm1(dur_log.clamp(-5, 5)).clamp_min(0)
        dur = torch.round(dur * speed)
        isp = torch.tensor([[is_punct(t) for t in toks]], device=dev)
        dur = torch.where(isp, dur, dur.clamp_min(1.0))
        dlist = floor_phone_durations(
            [int(t) for t in toks], dur[0].to(torch.long).cpu().tolist())
        dlist = cap_phone_durations([int(t) for t in toks], dlist)
        dlist = set_punct_durations(toks, dlist, speed=float(speed))
        dur = torch.tensor([dlist], dtype=torch.long, device=dev)
        o = model(tok_t, dur, wst, sst, tail, mask,
                  torch.zeros(1, max(1, int(dur.sum().item())), dtype=torch.long, device=dev),
                  pitch_semi=pitch_semi, speaker_id=speaker_id, f0_calib=True)
        T = int(dur.sum().item())
        lm, ph = o["logmag"][:, :, :T], o["phase"][:, :, :T]
        gate = o.get("gate")
        if gate is not None:
            gate = gate[:, :T]
        else:
            punct = o.get("punct")
            if punct is not None:
                lm = lm.masked_fill(punct[:, None, :T].bool(), LOGMAG_MIN)
        lf_res = o.get("lf_res")
        if lf_res is not None:
            lf_res = lf_res[:, :, :(T // 2 + 1)]
            if gate is not None and lf_res.shape[2] > 0:
                gh = gate[:, 0::2]
                if gh.shape[1] < lf_res.shape[2]:
                    gh = torch.nn.functional.pad(
                        gh, (0, lf_res.shape[2] - gh.shape[1]), value=1.0)
                lf_res = lf_res * gh[:, None, :lf_res.shape[2]].to(lf_res.dtype)
        if sound_space and lf_res is None:
            from aultts.sound_space import render_model_wave
            wav_t, _, _ = render_model_wave(
                o["logmag"], o["phase"], o["pr_cond"], gate=gate, T=T,
                gate_db=float(sound_space_gate_db),
                gate_lo=float(sound_space_lo_hz),
                gate_hi=float(sound_space_hi_hz))
            wav = wav_t[0].cpu().numpy()
        else:
            wav = ISTFT()(lm, ph, lf_res=lf_res, gate=gate)[0].cpu().numpy()
    durs = dur[0].to(torch.long).cpu().tolist()
    bounds, acc = [], 0
    for j, dval in enumerate(durs):
        if j > 0:
            bounds.append(acc * HOP)
        acc += int(dval)
    wav, n_click = declick_boundaries(wav, bounds)
    wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
    nf = min(int(0.015 * SR), len(wav) // 2)
    if nf > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, nf, dtype=np.float32))
        wav[:nf] *= ramp
        wav[-nf:] *= ramp[::-1]
    edge = np.zeros(edge_fr * HOP, np.float32)
    wav = np.concatenate([edge, wav, edge])
    info = {"tokens": toks, "durations": [int(x) for x in dur[0].cpu().tolist()],
            "T": T, "declick": n_click}
    return wav.astype(np.float32), info


def main():
    ap = argparse.ArgumentParser(description="aultts: ultra lightweight TTS")
    ap.add_argument("text")
    ap.add_argument("--speaker", choices=sorted(VOICES), default="NV1")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="backend checkpoint (default: weights/backend_<speaker>.pt)")
    ap.add_argument("--out", type=Path, default=Path("aultts.wav"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pitch", type=float, default=0.0, help="pitch shift in semitones")
    ap.add_argument("--sound-space", dest="sound_space", action="store_true", default=None,
                    help="use SoundSpace renderer (default: follow checkpoint)")
    ap.add_argument("--legacy", dest="sound_space", action="store_false",
                    help="force legacy iSTFT renderer")
    ap.add_argument("--sound-space-gate-db", type=float, default=None,
                    help="harmonic valley gate depth in dB (default: follow checkpoint)")
    add_frontend_args(ap)
    a = ap.parse_args()
    ckpt = a.ckpt if a.ckpt is not None else ROOT / "weights" / f"backend_{a.speaker}.pt"
    model = load_model(ckpt, a.device)
    fe = frontend_from_args(a, device=a.device)
    wav, info = synth_text(
        model, fe, a.text, a.device, a.speed, a.pitch,
        speaker_id=VOICES[a.speaker], sound_space=a.sound_space,
        sound_space_gate_db=a.sound_space_gate_db)
    sf.write(str(a.out), wav, SR)
    print(f"wrote {a.out} {len(wav)/SR:.2f}s speaker={a.speaker} T={info.get('T')}")


if __name__ == "__main__":
    main()
