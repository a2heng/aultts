#!/usr/bin/env python3
"""IDS v3 token table and punctuation/phone mapping.

- 0      PAD
- 1–10   punctuation pause tokens
- 11–257 Chinese phones (initial / toned final)
- 258–308 English IPA base phones
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS_TSV = ROOT / "weights/ids_v3.tsv"

N_CLS = 309
PAD_ID = 0

PUNCT_NAMES = [
    "P_PERIOD", "P_COMMA", "P_ENUM", "P_OPEN", "P_CLOSE",
    "P_COLON", "P_QUEST", "P_EXCL", "P_SEMI", "P_ELLIP",
]
PUNCT_NAME_TO_ID = {n: i + 1 for i, n in enumerate(PUNCT_NAMES)}
PUNCT_ID_TO_NAME = {i + 1: n for i, n in enumerate(PUNCT_NAMES)}

# 字符 -> 标点 ID。引号/括号统一到 P_OPEN(4)/P_CLOSE(5)；破折号并入逗号顿挫(2)。
PUNCT_CHAR_ID = {
    "。": 1, ".": 1, "．": 1,
    "，": 2, ",": 2, "､": 2, "—": 2, "–": 2, "-": 2, "－": 2,
    "、": 3,
    "（": 4, "(": 4, "［": 4, "[": 4, "{": 4, "「": 4, "『": 4, "“": 4, "‘": 4,
    "《": 4, "〈": 4, "【": 4,
    "）": 5, ")": 5, "］": 5, "]": 5, "}": 5, "」": 5, "』": 5, "”": 5, "’": 5,
    "》": 5, "〉": 5, "】": 5,
    "：": 6, ":": 6,
    "？": 7, "?": 7,
    "！": 8, "!": 8,
    "；": 9, ";": 9,
    "…": 10,
}
OPEN_QUOTES = set("（(［[{「『“‘《〈【")
CLOSE_QUOTES = set("）)］]}」』”’》〉】")
SENT_END_IDS = {1, 7, 8, 10}
CLAUSE_IDS = {2, 3, 6, 9}

# 与符号表 258–308 对应的 51 个英文基础 IPA 音素。
EN_VOWELS = {
    "aɪ", "aʊ", "eɪ", "i", "o", "oʊ", "u", "æ", "ɐ", "ɑ", "ɔ", "ɔɪ",
    "ə", "ɚ", "ɛ", "ɜ", "ɪ", "ɪə", "ʊ", "ʌ", "ᵻ",
}


_ROWS: list[tuple[int, str]] | None = None


def rows() -> list[tuple[int, str]]:
    global _ROWS
    if _ROWS is None:
        _ROWS = []
        for line in IDS_TSV.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            i, n = line.split("\t")
            _ROWS.append((int(i), n))
        if len(_ROWS) != N_CLS or _ROWS[0] != (0, "PAD"):
            raise ValueError(f"bad IDS v3 table: len={len(_ROWS)}")
    return _ROWS


def id_to_name() -> dict[int, str]:
    return dict(rows())


def name_to_id() -> dict[str, int]:
    return {n: i for i, n in rows()}


def name_of(pid: int) -> str:
    return id_to_name().get(int(pid), f"<{pid}>")


def id_of(name: str) -> int:
    return name_to_id()[name]


def is_punct(pid: int) -> bool:
    return 1 <= int(pid) <= 10


def is_phone(pid: int) -> bool:
    return 11 <= int(pid) <= 308


def is_valid_token(pid: int) -> bool:
    return 1 <= int(pid) <= 308


def is_zh_name(name: str) -> bool:
    return name.startswith("zh_")


def is_en_name(name: str) -> bool:
    return name.startswith("en_")


def is_final_name(name: str) -> bool:
    return (is_zh_name(name) and name[-1:].isdigit()) or (
        is_en_name(name) and name[3:] in EN_VOWELS
    )


def strip_ipa_marks(ipa_tokens) -> list[str]:
    """丢掉重音/长音符号；把词典中的变体统一到 IDS v3 的 51 个基础音素。"""
    out: list[str] = []
    for p in ipa_tokens:
        p = str(p)
        # 词典里可能的组合写法归一化
        p = p.replace("ɝ", "ɜ").replace("ɒ", "ɔ").replace("g", "ɡ")
        p = "".join(c for c in p if c not in "ˈˌː")
        if not p:
            continue
        out.append(p)
    return out


__all__ = [n for n in dir() if not n.startswith("_")]


def syllable_starts(tokens, word_starts=None, word_ids=None) -> list[bool]:
    """Deterministic syllable-start flags from IDS tokens (no sp).

    If word_starts/word_ids are provided, every non-punctuation word is
    guaranteed to start a syllable: English word-initial onset consonants are
    attached to the first vowel's syllable (fixes en_* onset syl_id=-1 bug).
    """
    names = [name_of(int(t)) for t in tokens]
    T = len(names)
    out = [False] * T
    prev_final = True
    seen_vowel = False
    onset = None
    en_run_first = None
    prev_wid = None
    for j, nm in enumerate(names):
        if is_punct(int(tokens[j])) or nm.startswith("P_") or nm == "PAD":
            prev_final = True
            seen_vowel = False
            onset = None
            en_run_first = None
            prev_wid = None
            continue
        word_change = False
        if word_ids is not None:
            wid = int(word_ids[j])
            word_change = (prev_wid is None or wid != prev_wid)
            prev_wid = wid
        elif word_starts is not None:
            word_change = bool(word_starts[j])
        if word_change:
            seen_vowel = False
            onset = None
            en_run_first = None
        if nm.startswith("zh_"):
            if is_final_name(nm):
                if prev_final:
                    out[j] = True
                prev_final = True
            else:
                out[j] = prev_final
                prev_final = False
            continue
        if nm.startswith("en_"):
            if word_change or en_run_first is None:
                en_run_first = j
                seen_vowel = False
                onset = None
                out[j] = True
            if is_final_name(nm):
                if seen_vowel:
                    out[onset if onset is not None else j] = True
                # first vowel in word: first onset token was already marked
                seen_vowel = True
                onset = None
            else:
                if seen_vowel and onset is None:
                    onset = j
            continue
        out[j] = prev_final
        prev_final = False
    return out
