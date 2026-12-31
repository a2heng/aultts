#!/usr/bin/env python3
"""Shared M2 frontend utilities.

Contains the TextFeatures contract, IDS v3 phone mapping for pinyin syllables
(including erhua ɻ), and duration helpers.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from aultts.audio import HOP, SR
from aultts.ids import id_of, name_of

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "rust/crates/frontend/data"
_FRAME_SCALE = 512.0 / float(HOP)  # scale duration floors to the current frame grid

_ZH_PHONE_MAP = None
_FLAT = {"zhi", "chi", "shi", "ri", "zi", "ci", "si"}
_EXTRA_ZH = {"m": ["m"], "n": ["n"], "ng": ["ng"], "hm": ["hm"], "hng": ["hng"]}


def _load_zh_phone_map():
    global _ZH_PHONE_MAP
    if _ZH_PHONE_MAP is None:
        mp = {}
        p = DATA_DIR / "zh_pinyin_phone_map.tsv"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or "\t" not in line:
                continue
            k, v = line.split("\t", 1)
            mp[k] = v.split()
        _ZH_PHONE_MAP = mp
    return _ZH_PHONE_MAP


def zh_syl_phones(syl: str) -> list[str]:
    """Map one base-tone pinyin syllable to IDS v3 phone names.

    Erhua suffix `ɻ` attaches to the previous syllable and reuses the IDS v3
    `zh_ɻ` phone (id 232).
    """
    mp = _load_zh_phone_map()
    syl = syl.replace("u:", "v")
    tone = syl[-1] if syl and syl[-1].isdigit() else "5"
    base = (syl[:-1] if syl and syl[-1].isdigit() else syl).replace("u:", "v")
    lookup_base = base[:-1] + "r" if base.endswith("ɻ") else base
    if len(base) > 1 and base.endswith(("r", "ɻ")) and base != "er":
        b = base[:-1]
        if b.endswith("ng"):
            b = b[:-2]
        elif b.endswith("n"):
            b = b[:-1]
        elif b.endswith("i") and b in _FLAT:
            b = b[:-1] + "e"
        elif (b.endswith("i") or b.endswith("v")) and b not in ("ei", "ui"):
            b = b + "e"
        if b in mp:
            ph = list(mp[b]) + ["ɻ"]
        else:
            ph = list(mp.get(lookup_base, []))
    else:
        ph = list(mp.get(base) or _EXTRA_ZH.get(base) or [])
    if not ph:
        return [f"<{base}>{tone}"]
    is_erhua = len(ph) >= 2 and ph[-1] == "ɻ"
    idx = len(ph) - 2 if is_erhua else len(ph) - 1
    ph[idx] = ph[idx] + tone
    return ["zh_" + x for x in ph]


class PinyinGate:
    """Normative per-char pinyin gate for inference (mirrors Rust PinyinGate).

    Allowed base readings come from `zh_standard_char_readings.tsv` (8105
    chars), plus derived tone5 when the base tone 1-4 is allowed. Characters
    outside the table keep the unrestricted model argmax.
    """
    def __init__(self, path: str | Path, py2id: dict[str, int]):
        self.allowed: dict[str, tuple[int, ...]] = {}
        p = Path(path)
        if not p.is_file():
            return
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or "\t" not in line:
                continue
            ch, rs = line.split("\t", 1)
            ch = ch.strip()
            if len(ch) != 1:
                continue
            ids: set[int] = set()
            for r in rs.split():
                if r in py2id:
                    ids.add(int(py2id[r]))
                if r and r[-1] in "1234":
                    derived = r[:-1] + "5"
                    if derived in py2id:
                        ids.add(int(py2id[derived]))
            if ids:
                self.allowed[ch] = tuple(sorted(ids))

    def get(self, ch: str) -> tuple[int, ...] | None:
        return self.allowed.get(ch)


class G2pwRuntimeGate:
    """Model-post runtime G2PW gate (mirrors Rust `G2pwRuntimeGate`).

    `zh_g2pw_gate.tsv` columns: word<TAB>reading<TAB>note. Applied to per-char
    model base readings AFTER PinyinGate and BEFORE PostRules, independent of
    model segmentation/POS. Longest word matches win; source order breaks
    ties by word text, matching Rust.
    """
    def __init__(self, path: str | Path, py2id: dict[str, int]):
        # (word, reading_ids, require_word_boundary)
        self.entries: list[tuple[str, tuple[int, ...], bool]] = []
        p = Path(path)
        if not p.is_file():
            return
        for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = raw.rstrip("\n").split("\t")
            if len(cols) < 2:
                raise ValueError(f"{p}:{lineno}: need word<TAB>reading")
            word = cols[0].strip()
            syls = [str(x).strip().lower().replace("u:", "v")
                    for x in cols[1].split()]
            if not word or len(syls) != len(word):
                raise ValueError(f"{p}:{lineno}: word/reading length mismatch: "
                                 f"{word!r} {cols[1]!r}")
            if any(s not in py2id for s in syls):
                missing = [s for s in syls if s not in py2id]
                raise ValueError(f"{p}:{lineno}: pinyin not in model vocab: {missing}")
            boundary = len(cols) >= 4 and cols[3].strip().lower() in ("w", "word", "boundary", "1")
            self.entries.append((word, tuple(int(py2id[s]) for s in syls), boundary))
        self.entries.sort(key=lambda x: (-len(x[0]), x[0]))
        self._by_first: dict[str, list[tuple[str, tuple[int, ...], bool]]] = {}
        for e in self.entries:
            if e[0]:
                self._by_first.setdefault(e[0][0], []).append(e)

    def has_candidate(self, text: str) -> bool:
        if not self._by_first:
            return False
        return any(ch in self._by_first for ch in text)

    @staticmethod
    def _boundary_ok(i: int, j: int, starts, ends) -> bool:
        if starts is None or ends is None:
            return True
        return bool(0 <= i < j and j <= len(ends) and i < len(starts)
                    and starts[i] and ends[j - 1])

    def matched_spans(self, text: str,
                      starts: list[bool] | None = None,
                      ends: list[bool] | None = None) -> list[tuple[int, int]]:
        hits: list[tuple[int, int]] = []
        if not self.entries:
            return hits
        i = 0
        n = len(text)
        while i < n:
            hit_len = 0
            for word, _, boundary in self._by_first.get(text[i], ()):
                if text.startswith(word, i):
                    j = i + len(word)
                    if boundary and not self._boundary_ok(i, j, starts, ends):
                        continue
                    hit_len = len(word)
                    break
            if hit_len:
                hits.append((i, i + hit_len))
                i += hit_len
            else:
                i += 1
        return hits

    def apply(self, text: str, py_abs: list[int | None],
              starts: list[bool] | None = None,
              ends: list[bool] | None = None) -> list[int | None]:
        if not self.entries:
            return py_abs
        out = list(py_abs)
        i = 0
        n = len(text)
        while i < n:
            hit = None
            for word, ids, boundary in self._by_first.get(text[i], ()):
                if text.startswith(word, i):
                    j = i + len(word)
                    if boundary and not self._boundary_ok(i, j, starts, ends):
                        continue
                    hit = (len(word), ids)
                    break
            if hit is None:
                i += 1
                continue
            l, ids = hit
            for k, pid in enumerate(ids):
                if i + k < n:
                    out[i + k] = pid
            i += l
        return out


@dataclass
class TextFeatures:
    text: str
    normalized: str
    tokens: list[int]
    word_id: list[int]
    word_start: list[bool]
    syl_id: list[int]
    syl_start: list[bool]
    tail_punct: list[int]
    words: list[str] = field(default_factory=list)
    pos: list[str] = field(default_factory=list)
    readings: list[str] = field(default_factory=list)
    word_phones: list[list[str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


_MIN_PHONE_FRAMES_NAME = {
    # minimum phone durations in frames at NFFT=1024/HOP=512 (~21.33 ms/frame)
    "zh_p": 2, "zh_t": 2, "zh_k": 3, "zh_q": 3, "zh_x": 3,
    "zh_ch": 3, "zh_sh": 3, "zh_c": 2,
}
_MIN_PHONE_FRAMES = {id_of(k): max(1, int(round(v * _FRAME_SCALE)))
                     for k, v in _MIN_PHONE_FRAMES_NAME.items()}


def floor_phone_durations(tokens: list[int], durs: list[int]) -> list[int]:
    out = []
    for t, d in zip(tokens, durs):
        if 11 <= int(t) <= 308:
            out.append(max(int(d), _MIN_PHONE_FRAMES.get(int(t), 1)))
        else:
            out.append(int(d))
    return out


def _token_tone(t: int) -> int:
    nm = name_of(int(t))
    return int(nm[-1]) if nm and nm[-1].isdigit() else 0


def neutral_syllable_groups(tokens: list[int]) -> list[tuple[int, int, int, int]]:
    """Return Chinese syllable token ranges (start, end, vowel_idx, tone)."""
    groups = []
    i = 0
    n = len(tokens)
    while i < n:
        t = int(tokens[i])
        if 11 <= t <= 257 and _token_tone(t) > 0:
            st = i
            while st - 1 >= 0:
                tp = int(tokens[st - 1])
                if 11 <= tp <= 257 and _token_tone(tp) == 0 and tp != 232:
                    st -= 1
                else:
                    break
            en = i
            while en + 1 < n and int(tokens[en + 1]) == 232:
                en += 1
            groups.append((st, en, i, _token_tone(t)))
            i = en + 1
        else:
            i += 1
    return groups


def scale_neutral_durations(tokens: list[int], durs: list[int],
                            first_scale: float = 0.82,
                            later_scale: float = 0.72,
                            min_total: int = 4) -> list[int]:
    out = [int(x) for x in durs]
    groups = neutral_syllable_groups(tokens)
    for gi, (st, en, vi, tn) in enumerate(groups):
        if tn != 5:
            continue
        prev_g = groups[gi - 1] if gi > 0 else None
        first = (prev_g is None or prev_g[3] != 5 or prev_g[1] + 1 != st)
        scale = first_scale if first else later_scale
        for k in range(vi, en + 1):
            if out[k] > 0:
                out[k] = max(1, int(round(out[k] * scale)))
        total = sum(out[st:en + 1])
        if total < min_total:
            k_add = max(range(st, en + 1), key=lambda i: out[i])
            out[k_add] += min_total - total
    return out
