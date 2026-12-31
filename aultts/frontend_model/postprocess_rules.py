#!/usr/bin/env python3
"""Post-model pinyin rules: neutral tone, erhua, and tone sandhi."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "rust/crates/frontend/data"

# 句子/词末语气词或必读轻声虚词的封闭规则表（非词典词条，普适语法规则）
SENTENCE_FINAL_PARTICLES = {
    "吗": "ma5", "呢": "ne5", "吧": "ba5", "啊": "a5", "呀": "ya5",
    "哇": "wa5", "啦": "la5", "嘛": "ma5", "呗": "bei5", "喽": "lou5",
}
# 仅在 POS=u（结构/动态助词）时应用，避免误伤 得到/地方/了解/着急/经过 等实词
POS_U_NEUTRAL = {
    "的": "de5", "地": "de5", "得": "de5", "着": "zhe5",
    "了": "le5", "过": "guo5",
}
# 独立成词/复数后缀的“们”始终轻声
ALWAYS_NEUTRAL_SINGLE = {"们": "men5", "么": "me5"}
ERHUA_KEEP = {"儿子", "孤儿", "婴儿", "幼儿", "女儿", "患儿", "胎儿", "男儿"}
_SANDHI_DIGITS = set("零一二三四五六七八九十百千万亿")


def _tone_of(s: str | None) -> int:
    if not s:
        return 5
    return int(s[-1]) if s[-1].isdigit() else 5


def _strip_tone(s: str) -> str:
    return s[:-1] if s and s[-1].isdigit() else s


def _base_syllable(s: str) -> str:
    """音节去掉声调、儿化后缀，用于在词典多读音中选择最接近当前本调。"""
    x = _strip_tone(s or "")
    return x.rstrip("ɻr")


class PostRules:
    def __init__(self, data_dir: str | Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.neutral_dict: dict[str, list[list[str]]] = {}
        self.erhua_dict: dict[str, list[list[str]]] = {}
        self._load_neutral(self.data_dir / "zh_neutral_tone.tsv")
        self._load_erhua(self.data_dir / "zh_erhua.tsv")
        self.max_neutral_len = max((len(k) for k in self.neutral_dict), default=1)
        self.max_erhua_len = max((len(k) for k in self.erhua_dict), default=1)
        # 从权威 594 词表归纳重叠式 AA 安全字集（用于规则泛化：AA 第二字轻声）
        self.aa_chars = {w[0] for w in self.neutral_dict if len(w) == 2 and w[0] == w[1]}

    @staticmethod
    def _read_dict(path: Path) -> list[tuple[str, list[str]]]:
        rows: list[tuple[str, list[str]]] = []
        if not path.exists():
            return rows
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            rows.append((cols[0], cols[1].split()))
        return rows

    def _load_neutral(self, path: Path):
        for word, syls in self._read_dict(path):
            if len(syls) == len(word):
                self.neutral_dict.setdefault(word, []).append(syls)

    def _load_erhua(self, path: Path):
        for word, syls in self._read_dict(path):
            if len(syls) == len(word) - 1:
                self.erhua_dict.setdefault(word, []).append(syls)

    def _pick_variant(self, candidates: list[list[str]], cur: list[str | None]) -> list[str]:
        """多音/多词条同字时选与当前本调 base 音节最一致的一条。"""
        best = candidates[0]
        best_score = -1
        cur_bases = [_base_syllable(x or "") for x in cur]
        for cand in candidates:
            score = sum(1 for a, b in zip(cur_bases, cand) if a == _base_syllable(b))
            if score > best_score:
                best, best_score = cand, score
        return list(best)

    # ---------------- 五声/轻声 ----------------
    def apply_neutral(self, chars: list[str], syllables: list[str],
                      pos_tags: list[str] | None = None,
                      protected: set[int] | None = None) -> list[str]:
        out = list(syllables)
        n = len(chars)
        i = 0
        # 1) 权威 594 必读轻声词典：最长匹配（同一词多词条时按本调选最接近读音）
        while i < n:
            hit = None
            max_l = min(self.max_neutral_len, n - i)
            for L in range(max_l, 1, -1):
                w = "".join(chars[i:i + L])
                if w in self.neutral_dict:
                    hit = (L, w)
                    break
            if hit:
                L, w = hit
                out[i:i + L] = self._pick_variant(self.neutral_dict[w], out[i:i + L])
                i += L
                continue
            i += 1
        # 2) 普适轻声规则
        for i, ch in enumerate(chars):
            nxt = chars[i + 1] if i + 1 < n else ""
            at_end = (not nxt) or not ("\u4e00" <= nxt <= "\u9fff")
            if ch in SENTENCE_FINAL_PARTICLES and at_end:
                out[i] = SENTENCE_FINAL_PARTICLES[ch]
            elif ch in ALWAYS_NEUTRAL_SINGLE:
                out[i] = ALWAYS_NEUTRAL_SINGLE[ch]
            elif (ch in POS_U_NEUTRAL and pos_tags and i < len(pos_tags)
                  and pos_tags[i] == "u"
                  and not (protected and i in protected)):
                # 显式运行时 G2PW gate 命中的字不按模型 POS 强行轻声（如 头着地
                # 的 着/地：gate 已给 zhao2/di4，不能被 POS=u 改成 zhe5/de5）
                out[i] = POS_U_NEUTRAL[ch]
            elif (ch == "地" and not (protected and i in protected)
                  and ((i >= 2 and chars[i - 1] == chars[i - 2])
                       or (i >= 4 and chars[i - 4:i - 2] == chars[i - 2:i]))):
                # 重叠式状语标记：AA地/AABB地/ABAB地（静静地/高高兴兴地/一个个地/三三两两地）
                out[i] = "de5"
            elif (ch in self.aa_chars and i + 1 < n and chars[i + 1] == ch
                  and out[i + 1] and _tone_of(out[i + 1]) != 5):
                # 叠音词/重叠式：第二音节读轻声（以权威词表中 AA 字集为边界）
                prev = out[i + 1]
                out[i + 1] = _strip_tone(prev) + "5"
        return out

    # ---------------- 儿化 ----------------
    def apply_erhua(self, chars: list[str], syllables: list[str]) -> list[str | None]:
        out: list[str | None] = list(syllables)
        n = len(chars)
        i = 0
        while i < n:
            hit = None
            max_l = min(self.max_erhua_len, n - i)
            for L in range(max_l, 1, -1):
                w = "".join(chars[i:i + L])
                if w in self.erhua_dict:
                    hit = (L, w)
                    break
            if hit:
                L, w = hit
                er_pos = w.index("儿")
                base_positions = [i + k for k in range(L) if k != er_pos]
                cur = [out[p] for p in base_positions]
                cand = self._pick_variant(self.erhua_dict[w], cur)
                for p, syl in zip(base_positions, cand):
                    out[p] = syl  # 词典读音已带 ɻ（IDS zh_ɻ）
                out[i + er_pos] = None
                i += L
                continue
            i += 1
        # 词典外通用规则：句末/非汉字前“X儿”且不是独立“儿”词（儿子/女儿…）时并入前字；
        # 例外：常用量词/程度后缀“点儿”后接汉字（买点儿东西/快点儿走）同样读儿化。
        for i, ch in enumerate(chars):
            if ch != "儿" or i == 0 or out[i] is None:
                continue
            prev_ch = chars[i - 1]
            if not ("\u4e00" <= prev_ch <= "\u9fff"):
                continue
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt and "\u4e00" <= nxt <= "\u9fff" and prev_ch != "点":
                continue
            w2 = prev_ch + ch
            if w2 in ERHUA_KEEP:
                continue
            prev = out[i - 1]
            if not prev or prev.endswith("ɻ"):
                continue
            tn = prev[-1] if prev[-1].isdigit() else "5"
            base = prev[:-1] if prev[-1].isdigit() else prev
            out[i - 1] = base + "ɻ" + tn
            out[i] = None
        return out

    # ---------------- 表面变调 ----------------
    def apply_tone_sandhi(self, chars: list[str], syls: list[str | None],
                          base_syls: list[str] | None = None) -> list[str | None]:
        """一/不 + 3+3 上声连续变调（理论/顺序见调用处与 `m2/docs/SANDHI_RULES.md`）。

        第 1 层“一/不”常规变调的触发看**下一音节本调**（base_syls，轻声化/儿化前
        的规范本调），避免先把下一字变成 5（如 个→ge5）就把去声前 1→2 的触发
        抹掉；第 2 层结构轻声（A一A→yi5、A不A→bu5；排除 一A一A/不A不A）在常规
        变调结果之后再覆盖。3+3 连读在轻声/变调后的表面声调上处理（轻声音节不再
        触发 3→2）。
        """
        out = list(syls)
        base = list(syls if base_syls is None else base_syls)
        n = len(chars)

        def citation_tone(idx: int | None, ns: str | None) -> int:
            if idx is not None and idx < len(base):
                bt = _tone_of(base[idx])
                if 1 <= bt <= 4:
                    return bt
            nt = _tone_of(ns)
            # 量词“个”本调去声；模型偶发直接预测 ge5 时，前面的“一/不”
            # 仍按去声触发（一个 yí ge）。
            if nt == 5 and idx is not None and 0 <= idx < len(chars) and chars[idx] == "个":
                return 4
            return nt

        def next_syl(idx: int) -> str | None:
            j = idx
            while j < n and out[j] is None:
                j += 1
            return out[j] if j < n else None

        def next_seq(idx: int, k: int) -> tuple[int, str | None]:
            # 返回当前 idx 之后、跳过 None 的第 k 个音节及其字符下标
            j = idx + 1
            seen = 0
            while j < n:
                if chars[j] == "儿" and out[j] is None and j > 0:
                    pass
                if out[j] is not None:
                    seen += 1
                    if seen == k:
                        return j, out[j]
                j += 1
            return -1, None

        for i, ch in enumerate(chars):
            if ch != "一" or out[i] is None:
                continue
            cur_tone = _tone_of(out[i])
            if cur_tone == 5:
                continue
            prev = chars[i - 1] if i > 0 else ""
            ni, ns = next_seq(i, 1)
            nxt = chars[ni] if ni >= 0 else ""
            n2i, _ = next_seq(i, 2)
            nn = chars[n2i] if n2i >= 0 else ""
            if i > 0 and prev in ("第", "初"):
                out[i] = "yi1"
                continue
            # 第 1 层：常规 1/4 变调按下一音节本调；第 2 层结构轻声（A一A→yi5）
            # 在常规结果之后覆盖。排除数量/逐次重复 一A一A（一个一个/一天一天/
            # 一步一步），它不触发结构轻声，保留第 1 层常规结果。
            is_a_yi_a = (bool(prev) and prev == nxt and prev not in _SANDHI_DIGITS
                          and not (i >= 2 and chars[i - 2] == "一"))
            if (prev in _SANDHI_DIGITS or nxt in _SANDHI_DIGITS
                    or (nxt == "十" and nn in _SANDHI_DIGITS)):
                out[i] = "yi1"
                continue
            if not nxt:
                out[i] = "yi1"
                continue
            nt = citation_tone(ni, ns)
            regular = "yi2" if nt == 4 else ("yi4" if nt in (1, 2, 3) else "yi1")
            out[i] = "yi5" if is_a_yi_a else regular
        for i, ch in enumerate(chars):
            if ch != "不" or out[i] is None:
                continue
            if _tone_of(out[i]) == 5:
                continue
            prev = chars[i - 1] if i > 0 else ""
            ni, ns = next_seq(i, 1)
            nxt = chars[ni] if ni >= 0 else ""
            # 第 1 层常规变调按下一音节本调；第 2 层 A不A（好不好/是不是）
            # 结构轻声 bu5 覆盖常规结果，排除 不A不A 重复。
            is_a_bu_a = (bool(prev) and prev == nxt and prev not in _SANDHI_DIGITS
                          and not (i >= 2 and chars[i - 2] == "不"))
            nt = citation_tone(ni, ns)
            regular = "bu2" if nt == 4 else "bu4"
            out[i] = "bu5" if is_a_bu_a else regular
        # 3+3 上声连读：连续 3 声只变前面的，最后一个保持 3 声
        i = 0
        while i < n:
            if out[i] and _tone_of(out[i]) == 3:
                j = i
                while True:
                    ni, ns = next_seq(j, 1)
                    if ni >= 0 and _tone_of(ns) == 3:
                        j = ni
                    else:
                        break
                k = i
                while k != j:
                    out[k] = _strip_tone(out[k]) + "2"
                    ki, _ = next_seq(k, 1)
                    k = ki
                i = j + 1
            else:
                i += 1
        return out

    def postprocess(self, text: str, syllables: list[str],
                    pos_tags: list[str] | None = None,
                    protected: set[int] | None = None) -> list[str | None]:
        chars = list(text)
        if len(chars) != len(syllables):
            raise ValueError(f"chars={len(chars)} != syllables={len(syllables)}")
        base_syls = list(syllables)  # 保留轻声/儿化前本调供一/不常规变调触发
        out: list[str | None] = self.apply_neutral(
            chars, syllables, pos_tags, protected=protected)
        out = self.apply_erhua(chars, out)
        out = self.apply_tone_sandhi(chars, out, base_syls)
        return out
