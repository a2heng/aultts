#!/usr/bin/env python3
"""M2 Python frontend adapter.

Pipeline (mirrors the Rust frontend):
  text normalization -> M2 model (base pinyin / segmentation / POS / English
  heads) -> pinyin gate -> runtime pronunciation gate -> post rules
  (neutral tone, erhua, tone sandhi) -> IDS v3 tokens.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "rust/crates/frontend/data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aultts.frontend_model.model import build_model  # noqa: E402
from aultts.frontend_model.postprocess_rules import PostRules  # noqa: E402
from aultts.english import EnglishFrontend, WORD_RE, _strip_marks_tokens  # noqa: E402
from aultts.frontend_common import (G2pwRuntimeGate, PinyinGate, TextFeatures,  # noqa: E402
                                    zh_syl_phones)
from aultts.ids import (PUNCT_CHAR_ID, id_of, is_punct, is_valid_token,  # noqa: E402
                        syllable_starts)
from aultts.tn import normalize_text, _is_cjk  # noqa: E402

EN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def _default_fe_ckpt() -> Path:
    return REPO_ROOT / "weights/frontend.pt"


def _default_fe_meta() -> Path:
    return REPO_ROOT / "weights/frontend_meta.json"


def is_cjk_char(ch: str) -> bool:
    return _is_cjk(ch)


def single_letter_is_spelled(chars: str, i: int, e: int) -> bool:
    """中英混排/中文语境里的单个拉丁字母按字母名读（A级→A/ei/，不是冠词 a /ə/）；
    纯英文里的冠词 "A cat" / "a book" 仍按英文词读。"""
    if e != i + 1:
        return False
    c = chars[i]
    if not (c.isascii() and c.isalpha()):
        return False
    prev = next((chars[k] for k in range(i - 1, -1, -1) if not chars[k].isspace()), None)
    nxt = next((chars[k] for k in range(e, len(chars)) if not chars[k].isspace()), None)
    prev_cjk = prev is not None and is_cjk_char(prev)
    next_cjk = nxt is not None and is_cjk_char(nxt)
    has_cjk = any(is_cjk_char(x) for x in chars)
    if prev == "、" or nxt == "、":
        return True
    if has_cjk and ((prev in "、，,；;：:／/") if prev is not None else False
                    or (nxt in "、，,；;：:／/") if nxt is not None else False):
        return True
    if prev_cjk or next_cjk:
        if c.isupper():
            return True
        if next_cjk:
            return True
        next_lower = nxt is not None and nxt.islower()
        if prev_cjk and not next_lower:
            return True
    if c.isupper():
        article = (c == "A" and nxt is not None and nxt.islower()
                   and not (prev is not None and prev.isalnum()))
        return not article
    return False


def char_type(ch: str) -> int:
    if "\u4e00" <= ch <= "\u9fff":
        return 1
    if ch.isascii() and ch.isalpha():
        return 2
    return 3


def labels_to_spans(labels: list[int]) -> list[tuple[int, int]]:
    n = len(labels)
    spans = []
    cur = None
    for k, lab in enumerate(labels):
        if lab == 0:  # S
            if cur is not None:
                spans.append((cur, k))
                cur = None
            spans.append((k, k + 1))
        elif lab == 1:  # B
            if cur is not None:
                spans.append((cur, k))
            cur = k
        elif lab == 2:  # M
            if cur is None:
                cur = k
        else:  # E
            if cur is None:
                cur = k
            spans.append((cur, k + 1))
            cur = None
    if cur is not None:
        spans.append((cur, n))
    out = []
    pos = 0
    for s, e in sorted(spans):
        if e <= pos:
            continue
        if s > pos:
            for q in range(pos, s):
                out.append((q, q + 1))
        s = max(s, pos)
        if e > s:
            out.append((s, e))
            pos = e
    for q in range(pos, n):
        out.append((q, q + 1))
    return out


class M2:
    def __init__(self, ckpt: str | Path, meta_path: str | Path | None = None,
                 device: str = "cuda", max_chars: int = 256,
                 use_rules: bool = True):
        ckpt = Path(ckpt)
        self.meta_path = Path(meta_path) if meta_path is not None else _default_fe_meta()
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        cfg = dict(ck.get("model_kwargs") or {})
        self.model = build_model(self.meta, **cfg).to(device)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.device = device
        self.max_len = self.model.max_len
        self.max_chars = min(int(max_chars), self.max_len)
        self.char2id = self.meta["char2id"]
        self.py2id = self.meta["py2id"]
        self.id2py = {i: p for p, i in self.py2id.items()}
        self.pos_tags = self.meta["pos_tags"]
        self.en_pos_tags = self.meta["en_pos_tags"]
        self.en_phone_names = self.meta["en_phone_names"]
        self.en_phone2id = {p: i + 1 for i, p in enumerate(self.en_phone_names)}
        self.use_rules = use_rules
        self.rules = PostRules(DATA_ROOT)
        self.pinyin_gate = PinyinGate(DATA_ROOT / "zh_standard_char_readings.tsv", self.py2id)
        self.g2pw_gate = G2pwRuntimeGate(DATA_ROOT / "zh_g2pw_gate.tsv", self.py2id)
        self.en = EnglishFrontend()

    def _split_chunks(self, text: str) -> list[tuple[int, int]]:
        n = len(text)
        if n <= self.max_chars:
            return [(0, n)]
        chunks = []
        start = 0
        while start < n:
            end = min(n, start + self.max_chars)
            if end < n:
                best = -1
                lo = start + max(1, self.max_chars // 3)
                for i in range(end, lo, -1):
                    if text[i - 1] in "。！？!?，,；;：:、 ":
                        best = i
                        break
                if best < 0:
                    best = end
                while (best < n and best > start
                       and text[best - 1].isascii() and text[best - 1].isalpha()
                       and text[best].isascii() and text[best].isalpha()):
                    best -= 1
                if best <= start:
                    best = end
                end = best
            chunks.append((start, end))
            start = end
        return chunks

    @torch.no_grad()
    def _predict_norm(self, norm: str):
        n = len(norm)
        seg_abs = [0] * n
        py_abs = [None] * n
        pos_abs = [None] * n
        en_map = {}
        for cs, ce in self._split_chunks(norm):
            chunk = norm[cs:ce]
            L = len(chunk)
            ids = [self.char2id.get(c, 1) for c in chunk]
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            typ = torch.tensor([[char_type(c) for c in chunk]], dtype=torch.long, device=self.device)
            mask = torch.ones(1, L, dtype=torch.bool, device=self.device)
            lengths = torch.tensor([L], dtype=torch.long, device=self.device)
            en_spans = [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(chunk)]
            maxW = max(1, len(en_spans))
            maxLw = max(1, max((e - s for s, e, _ in en_spans), default=1))
            word_idx = torch.zeros(1, maxW, maxLw, dtype=torch.long, device=self.device)
            word_mask = torch.zeros(1, maxW, maxLw, dtype=torch.bool, device=self.device)
            for wi, (s, e, _) in enumerate(en_spans):
                word_idx[0, wi, :e - s] = torch.arange(s, e, device=self.device)
                word_mask[0, wi, :e - s] = True
            out = self.model(x, typ, mask, lengths, word_idx, word_mask)
            seg = out["seg"][0, :L].argmax(-1).cpu().tolist()
            py_logits = out["pinyin"][0, :L]
            py = []
            for k in range(L):
                allowed = self.pinyin_gate.get(chunk[k])
                if allowed:
                    idx = torch.tensor(allowed, dtype=torch.long, device=self.device)
                    vals = py_logits[k, idx]
                    py.append(int(allowed[int(vals.argmax().item())]))
                else:
                    py.append(int(py_logits[k].argmax().item()))
            pos = out["pos"][0, :L].argmax(-1).cpu().tolist()
            for k in range(L):
                seg_abs[cs + k] = seg[k] if k < len(seg) else 0
                py_abs[cs + k] = py[k]
                pos_abs[cs + k] = pos[k]
            if en_spans:
                spell = out["en_spell"][0].argmax(-1).cpu().tolist()
                g2p = out["en_g2p"][0].argmax(-1).cpu().tolist()
                K = self.model.g2p_upsample
                for wi, (s, e, w) in enumerate(en_spans):
                    if self.en.is_known_word(w):
                        continue
                    if wi < len(spell) and spell[wi] == 1:
                        names = EnglishFrontend.spell_word_phones(w)
                    else:
                        row = g2p[wi] if wi < len(g2p) else []
                        ids_ph = []
                        prev = -1
                        nframes = min((e - s) * K, len(row))
                        for t in range(nframes):
                            k = int(row[t])
                            if k != prev and k != 0:
                                ids_ph.append(k)
                            prev = k
                        names = [self.en_phone_names[k - 1] for k in ids_ph
                                 if 1 <= k <= len(self.en_phone_names)]
                        if not names:
                            names = EnglishFrontend.spell_word_phones(w)
                    en_map[(cs + s, cs + e)] = names
        return seg_abs, py_abs, pos_abs, en_map

    def analyze(self, text: str) -> TextFeatures:
        lang = "zh" if any(is_cjk_char(c) for c in text) else "en"
        norm = normalize_text(text, lang)
        seg_abs, py_abs, pos_abs, en_map = self._predict_norm(norm)
        gate_starts = [lab in (0, 1) for lab in seg_abs]
        gate_ends = [lab in (0, 3) for lab in seg_abs]
        gate_hits = self.g2pw_gate.matched_spans(norm, gate_starts, gate_ends)
        py_abs = self.g2pw_gate.apply(norm, py_abs, gate_starts, gate_ends)
        protected_abs: set[int] = set()
        if gate_hits:
            for a, b in gate_hits:
                protected_abs.update(range(a, b))
        tokens: list[int] = []
        wids: list[int] = []
        all_words: list[str] = []
        all_tags: list[str] = []
        all_readings: list[str] = []
        all_word_phones: list[list[str]] = []
        word_counter = 0
        i, n = 0, len(norm)
        while i < n:
            c = norm[i]
            if is_cjk_char(c):
                j = i
                buf = []
                positions = []
                while j < n:
                    if is_cjk_char(norm[j]):
                        buf.append(norm[j]); positions.append(j); j += 1
                    elif norm[j].isspace() and j + 1 < n and is_cjk_char(norm[j + 1]):
                        j += 1
                    else:
                        break
                run_text = "".join(buf)
                labels = [seg_abs[p] for p in positions]
                spans = labels_to_spans(labels)
                words = [run_text[s:e] for s, e in spans]
                base_py = []
                for pos_abs_i in positions:
                    val = self.id2py.get(py_abs[pos_abs_i]) if py_abs[pos_abs_i] is not None else None
                    base_py.append(val or "e5")
                tags = []
                for wi, (s, e) in enumerate(spans):
                    endpos = positions[e - 1]
                    tid = pos_abs[endpos]
                    tag = self.pos_tags[tid] if tid is not None and 0 <= tid < len(self.pos_tags) else "n"
                    tags.append(tag)
                # 单字动词 + 介词“在”合成一个韵律词（站在/立在/坐在/放在…），
                # 避免在“在”前产生新的 word_start 造成不自然停顿。
                if spans:
                    m_spans, m_words, m_tags = [], [], []
                    verb_tags = {"v", "vd", "vn"}
                    for (s, e), w, t in zip(spans, words, tags):
                        if (m_words and len(m_words[-1]) == 1
                                and m_tags[-1] in verb_tags
                                and w == "在" and t == "p"):
                            ps, _ = m_spans[-1]
                            m_spans[-1] = (ps, e)
                            m_words[-1] = m_words[-1] + w
                        else:
                            m_spans.append((s, e))
                            m_words.append(w)
                            m_tags.append(t)
                    spans, words, tags = m_spans, m_words, m_tags
                char_tags = []
                for w, t in zip(words, tags):
                    char_tags.extend([t] * len(w))
                if self.use_rules:
                    run_protected = {k for k, p in enumerate(positions)
                                     if p in protected_abs}
                    aligned = self.rules.postprocess(
                        run_text, base_py, char_tags, protected=run_protected)
                else:
                    aligned = list(base_py)
                char_word = [0] * len(run_text)
                for wi, (s, e) in enumerate(spans):
                    for k in range(s, e):
                        char_word[k] = word_counter + wi
                word_py = [[] for _ in words]
                word_ph = [[] for _ in words]
                for k in range(len(run_text)):
                    syl = aligned[k]
                    if syl is None:
                        continue
                    phs = zh_syl_phones(syl)
                    wid = char_word[k]
                    wi = wid - word_counter
                    if 0 <= wi < len(words):
                        word_py[wi].append(syl)
                        word_ph[wi].extend(phs)
                    for ph in phs:
                        pid = id_of(ph)
                        tokens.append(pid)
                        wids.append(wid)
                all_words += words
                all_tags += tags
                all_readings += [" ".join(x) for x in word_py]
                all_word_phones += word_ph
                word_counter += len(words)
                i = j
                continue
            if c in PUNCT_CHAR_ID or (c in ".…"):
                if c in ".…":
                    j = i
                    while j < n and norm[j] in ".…":
                        j += 1
                    run = norm[i:j]
                    pid = 10 if (len(run) >= 2 or "…" in run) else 1
                    tokens.append(pid); wids.append(-1)
                    i = j
                elif c in "-—–－":
                    j = i
                    while j < n and norm[j] in "-—–－":
                        j += 1
                    tokens.append(2); wids.append(-1)
                    i = j
                else:
                    tokens.append(PUNCT_CHAR_ID[c]); wids.append(-1)
                    i += 1
                continue
            if c.isascii() and c.isalpha():
                m = WORD_RE.match(norm, i)
                if m:
                    w = m.group(0)
                    if single_letter_is_spelled(norm, i, m.end()):
                        names = _strip_marks_tokens(self.en._letter_names(w))
                    else:
                        known = self.en.lookup_known(w)
                        if known is not None:
                            names = known
                        else:
                            names = en_map.get((i, m.end()))
                            if names is None:
                                names = self.en.word_phones(w)
                    ids = [id_of("en_" + p) for p in names]
                    if ids:
                        tokens.extend(ids)
                        wids.extend([word_counter] * len(ids))
                        all_words.append(w)
                        all_tags.append("EN")
                        all_word_phones.append(["en_" + p for p in names])
                        all_readings.append(" ".join(names))
                        word_counter += 1
                    i = m.end()
                    continue
            if c.isspace():
                i += 1
                continue
            i += 1
        if not tokens:
            return TextFeatures(text, norm, [], [], [], [], [], [], [], [], [], [])
        for p in tokens:
            if not is_valid_token(p):
                raise ValueError(f"invalid IDS v3 token {p} in {text!r} -> {norm!r}")
        wstarts = [False] * len(tokens)
        seen_w = set()
        for k, wid in enumerate(wids):
            if wid >= 0 and wid not in seen_w:
                wstarts[k] = True
                seen_w.add(wid)
        starts = syllable_starts(tokens, wstarts, wids)
        syl_ids = [-1] * len(tokens)
        cur = -1
        for k, p in enumerate(tokens):
            if is_punct(p):
                syl_ids[k] = -1
                continue
            if starts[k]:
                cur += 1
            syl_ids[k] = cur
        tail = [0] * len(tokens)
        for k, p in enumerate(tokens):
            if not is_punct(p) and k + 1 < len(tokens) and is_punct(tokens[k + 1]):
                tail[k] = int(tokens[k + 1])
        return TextFeatures(text=str(text), normalized=norm, tokens=tokens,
                            word_id=wids, word_start=wstarts,
                            syl_id=syl_ids, syl_start=starts, tail_punct=tail,
                            words=all_words, pos=all_tags,
                            readings=all_readings, word_phones=all_word_phones)


FrontendM2 = M2


def add_frontend_args(ap, default_backend: str = "m2"):
    ap.add_argument("--frontend", choices=("m2",), default="m2",
                    help="唯一 M2 前端模型")
    ap.add_argument("--fe-ckpt", type=Path, default=_default_fe_ckpt())
    ap.add_argument("--fe-meta", type=Path, default=_default_fe_meta())


def make_frontend(device: str = "cuda", fe_ckpt: str | Path | None = None,
                  fe_meta: str | Path | None = None):
    ckpt = Path(fe_ckpt) if fe_ckpt else _default_fe_ckpt()
    meta_path = Path(fe_meta) if fe_meta else _default_fe_meta()
    return M2(ckpt, meta_path=meta_path, device=device)


def frontend_from_args(args, art: str | Path | None = None, device: str | None = None):
    dev = device if device is not None else getattr(args, "device", "cuda")
    return make_frontend(device=dev,
                         fe_ckpt=getattr(args, "fe_ckpt", None),
                         fe_meta=getattr(args, "fe_meta", None))
