#!/usr/bin/env python3
"""Fixed frame durations for IDS v3 punctuation tokens."""
from __future__ import annotations

from aultts.audio import HOP, SR
from aultts.ids import is_punct

# Internal punctuation pauses (ms): period/quest/excl/ellipsis 256,
# comma/enum/colon/semi 128, brackets/quotes 0.
TARGET_MS = {
    1: 256, 2: 128, 3: 128, 4: 0, 5: 0, 6: 128, 7: 256, 8: 256, 9: 128, 10: 256,
}
FRAME_MS = 1000.0 * HOP / SR
PUNCT_DUR_FRAMES = {k: int(round(ms / FRAME_MS)) if ms > 0 else 0
                    for k, ms in TARGET_MS.items()}
PUNCT_DUR_MS = {k: round(v * FRAME_MS, 2) for k, v in PUNCT_DUR_FRAMES.items()}


def set_punct_durations(tokens, durs, speed: float = 1.0):
    """Override punctuation token durations with fixed pauses.

    Only internal punctuation gets pause frames; trailing sentence-final
    punctuation stays at 0 frames (the final phone duration carries the tail).
    """
    out = []
    scale = max(float(speed), 1e-3)
    tokens = list(tokens)
    for i, (t, d) in enumerate(zip(tokens, durs)):
        ti = int(t)
        frames = PUNCT_DUR_FRAMES.get(ti)
        if frames is not None:
            trailing = all(is_punct(int(x)) for x in tokens[i + 1:])
            if trailing:
                d = 0
            else:
                d = max(0, int(round(frames * scale)))
        out.append(int(d))
    return out


def fixed_punct_durations(tokens, speed: float = 1.0):
    return set_punct_durations(tokens, [0] * len(tokens), speed=speed)


__all__ = [
    "PUNCT_DUR_FRAMES", "PUNCT_DUR_MS", "FRAME_MS",
    "set_punct_durations", "fixed_punct_durations", "is_punct",
]
