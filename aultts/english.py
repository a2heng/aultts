#!/usr/bin/env python3
"""Pure-Python English G2P frontend (IPA lexicon, spelling rules, overrides)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "rust/crates/frontend/data"
sys.path.insert(0, str(ROOT))
from aultts.ids import id_of, name_to_id, strip_ipa_marks  # noqa: E402

ARPABET_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɜ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "u", "AX": "ə", "AXR": "ɚ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}
LETTER_ARPABET = {
    "A": "EY", "B": "B IY", "C": "S IY", "D": "D IY", "E": "IY", "F": "EH F",
    "G": "JH IY", "H": "EY CH", "I": "AY", "J": "JH EY", "K": "K EY",
    "L": "EH L", "M": "EH M", "N": "EH N", "O": "OW", "P": "P IY",
    "Q": "K Y UW", "R": "AA R", "S": "EH S", "T": "T IY", "U": "Y UW",
    "V": "V IY", "W": "D AH B AH L Y UW", "X": "EH K S", "Y": "W AY", "Z": "Z IY",
}
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")

COMPOUND = {
    "openai": ("open", "AI"), "chatgpt": ("chat", "GPT"), "github": ("git", "Hub"),
    "tiktok": ("tik", "Tok"), "linkedin": ("Linked", "In"),
    "javascript": ("Java", "Script"), "typescript": ("Type", "Script"),
    "macbook": ("mac", "Book"), "macos": ("mac", "OS"), "ios": ("i", "OS"),
    "iphone": ("i", "Phone"), "ipad": ("i", "Pad"), "ebay": ("e", "Bay"),
    "paypal": ("Pay", "Pal"), "wordpress": ("Word", "Press"),
    "postgresql": ("Postgres", "QL"), "graphql": ("Graph", "QL"),
    "devops": ("Dev", "Ops"),
}


def arpabet_to_ipa(tok: str) -> list[str]:
    """ARPAbet token (possibly with stress digit) -> IDS v3 IPA base token(s)."""
    base = tok.rstrip("0123456789")
    ipa = ARPABET_IPA.get(base.upper())
    if ipa is None:
        return [tok.lower()]
    return [ipa]


def _strip_marks_tokens(toks) -> list[str]:
    out = []
    for t in toks:
        for p in strip_ipa_marks([t]):
            if p:
                out.append(p)
    return out


class EnglishFrontend:
    def __init__(self, lts_ckpt: str | Path | None = None):
        self.lex: dict[str, list[str]] = {}
        p = DATA / "en_phone_lexicon_ipa.tsv"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                w, ph = line.split("\t", 1)
                self.lex[w.lower()] = _strip_marks_tokens(ph.split())
        self.overrides: dict[str, list[str]] = {}
        p = DATA / "en_overrides.tsv"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip() or line.startswith("#") or "\t" not in line:
                    continue
                w, ph = line.split("\t", 1)
                toks = [x for x in ph.split() if x]
                # overrides 使用 ARPAbet 或 IPA 都需要支持
                if all(x.rstrip("0123456789").upper() in ARPABET_IPA for x in toks):
                    ipa = [arpabet_to_ipa(x)[0] for x in toks]
                else:
                    ipa = _strip_marks_tokens(toks)
                self.overrides[w.lower()] = ipa
        self.spell, self.spell_force = set(), set()
        p = DATA / "en_spell.txt"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("!"):
                    self.spell_force.add(line[1:].strip().upper())
                else:
                    self.spell.add(line.upper())
        self.name2id = name_to_id()

    @staticmethod
    def _letter_names(word: str) -> list[str]:
        out = []
        for c in word.upper():
            for tok in LETTER_ARPABET.get(c, "").split():
                out.append(arpabet_to_ipa(tok)[0])
        return out

    @staticmethod
    def _split_camel(w: str) -> list[str]:
        if not w:
            return [w]
        out, start = [], 0
        n = len(w)
        for i in range(1, n):
            prev, cur = w[i - 1], w[i]
            if cur.isupper() and (prev.islower() or prev.isdigit()):
                out.append(w[start:i]); start = i
            elif prev.isupper() and cur.isupper() and i + 1 < n and w[i + 1].islower():
                out.append(w[start:i]); start = i
        out.append(w[start:])
        return [p for p in out if p]

    @staticmethod
    def spell_word_phones(w: str) -> list[str]:
        """Deterministic letter-name reading of an all-alphabetic word (with 's)."""
        raw = w.strip("'’")
        poss = False
        low = raw.lower()
        if low.endswith("'s") or low.endswith("’s"):
            raw = raw[:-2]
            low = raw.lower()
            poss = True
        if not raw or not raw.isalpha():
            return []
        ph = EnglishFrontend._letter_names(raw)
        if poss:
            ph = ph + (["ɪ", "z"] if low.endswith(("s", "x", "z", "ch", "sh")) else ["z"])
        return _strip_marks_tokens(ph)

    def _part(self, p: str) -> list[str]:
        if len(p) == 1 and p.isalpha():
            return self._letter_names(p)
        low = p.lower()
        if low == "mc":
            return ["m", "ʌ", "k"]
        if low == "git":
            return ["ɡ", "ɪ", "t"]
        if p.upper() in self.spell_force:
            return self._letter_names(p)
        # A camelCase component that is a real dictionary word (e.g. LabVIEW's
        # VIEW) should be read as a word, not spelled letter by letter.
        if low in self.lex:
            return list(self.lex[low])
        if low in self.overrides:
            return list(self.overrides[low])
        if p.isupper() and 2 <= len(p) <= 6 and p.isalpha():
            return self._letter_names(p)
        return self._letter_names(low)

    def _is_known_part(self, p: str) -> bool:
        if not p:
            return False
        if len(p) == 1 and p.isalpha():
            return True
        low = p.lower()
        if low in ("mc", "git"):
            return True
        if p.upper() in self.spell_force:
            return True
        if low in self.lex or low in self.overrides:
            return True
        if p.isupper() and 2 <= len(p) <= 6 and p.isalpha():
            return True
        return False

    def is_known_word(self, w: str) -> bool:
        """True when dictionary/override/acronym/spell rules define this word.

        Known words should use the dictionary IPA directly; the neural English
        heads are only needed for OOV words (word G2P or letter spelling).
        """
        raw = (w or "").strip("'’")
        low = raw.lower()
        if low.endswith("'s") or low.endswith("’s"):
            raw = raw[:-2]
            low = raw.lower()
        if not raw or not raw.isascii():
            return False
        if low in COMPOUND or low in self.overrides or low in self.lex:
            return True
        up = raw.upper()
        all_upper = all(c.isupper() for c in raw if c.isalpha())
        mixed = any(c.islower() for c in raw) and any(c.isupper() for c in raw)
        if up in self.spell_force:
            return True
        if up in self.spell and (all_upper or low not in self.lex):
            return True
        if raw.isupper() and 2 <= len(raw) <= 6 and raw.isalpha():
            return True
        parts = self._split_camel(raw)
        if len(parts) > 1:
            return all(self._is_known_part(p) for p in parts)
        return False

    def lookup_known(self, w: str) -> list[str] | None:
        if not self.is_known_word(w):
            return None
        return self.word_phones(w)

    def word_phones(self, w: str) -> list[str]:
        raw = w.strip("'’")
        poss = False
        low = raw.lower()
        if low.endswith("'s") or low.endswith("’s"):
            raw = raw[:-2]
            low = raw.lower()
            poss = True
        if low in COMPOUND:
            ph = []
            for p in COMPOUND[low]:
                ph += self._part(p)
        elif low in self.overrides:
            ph = list(self.overrides[low])
        elif low in self.lex:
            ph = list(self.lex[low])
        else:
            parts = self._split_camel(raw)
            if len(parts) > 1:
                ph = []
                for p in parts:
                    ph += self._part(p)
            elif raw.isupper() and 2 <= len(raw) <= 6 and raw.isalpha():
                ph = self._letter_names(raw)
            else:
                ph = self._part(raw)
        if len(raw) >= 2 and raw.isascii():
            up = raw.upper()
            all_upper = all(c.isupper() for c in raw if c.isalpha())
            mixed = any(c.islower() for c in raw) and any(c.isupper() for c in raw)
            if (up in self.spell_force
                    or (up in self.spell and (all_upper or low not in self.lex))):
                ph = self._letter_names(up)
        if raw.isupper() and len(raw) >= 2 and self._is_letter_names(ph):
            ph = self._letter_names(raw)
        if poss:
            stem = raw.lower()
            ph = ph + (["ɪ", "z"] if stem.endswith(("s", "x", "z", "ch", "sh")) else ["z"])
        return _strip_marks_tokens(ph)

    def _is_letter_names(self, ph: list[str]) -> bool:
        seqs = [[arpabet_to_ipa(x)[0] for x in s.split()] for s in LETTER_ARPABET.values()]
        memo: dict[int, bool] = {}

        def go(i: int) -> bool:
            if i == len(ph):
                return True
            if i in memo:
                return memo[i]
            ok = False
            for s in seqs:
                if ph[i:i + len(s)] == s and go(i + len(s)):
                    ok = True
                    break
            memo[i] = ok
            return ok
        return go(0)

    def word_ids(self, w: str) -> list[int]:
        out = []
        for p in self.word_phones(w):
            name = "en_" + p
            if name not in self.name2id:
                raise ValueError(f"English phone not in IDS v3: {p!r} from {w!r}")
            out.append(id_of(name))
        return out

    def words_in_text(self, text: str):
        return [m.group(0) for m in WORD_RE.finditer(text)]
