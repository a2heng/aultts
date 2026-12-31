#!/usr/bin/env python3
"""Pure-Python text normalization (TN).

Covers traditional->simplified conversion, literal/brand/chemical tables,
quotes/brackets, formulas, number/date/time/unit/phone/postcode rules for
Chinese and English.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TN_TABLES = ROOT / "rust/crates/textnorm/src/tables"

DIGITS = "零一二三四五六七八九"
EN_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
EN_TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen"]
EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _load_map(name: str) -> list[tuple[str, str]]:
    out = []
    p = TN_TABLES / name
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            a, b = line.split("\t", 1)
            out.append((a, b))
    return out


@lru_cache(maxsize=1)
def _setup():
    t2s = {}
    for a, b in _load_map("t2s.tsv"):
        if a and b:
            t2s[a[0]] = b[0]
    special = sorted(_load_map("special.tsv"), key=lambda x: -len(x[0]))
    model = sorted(_load_map("model.tsv"), key=lambda x: -len(x[0]))
    chem = dict(_load_map("chem.tsv"))
    return t2s, special, model, chem


def _replace_token(s: str, k: str, v: str) -> str:
    if not k:
        return s
    key_ascii = (k[0].isascii() and k[0].isalnum()) or (k[-1].isascii() and k[-1].isalnum())
    if not key_ascii:
        return s.replace(k, v)
    out = []
    i, n = 0, len(s)
    while i < n:
        if s.startswith(k, i):
            prev_ok = i == 0 or not (s[i - 1].isascii() and s[i - 1].isalnum())
            j = i + len(k)
            next_ok = j >= n or not (s[j].isascii() and s[j].isalnum())
            if prev_ok and next_ok:
                out.append(v)
                i = j
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _special_replacement(v: str) -> str:
    out = ""
    if v and v[0].isascii() and v[0].isalnum():
        out += " "
    out += v
    if v and v[-1].isascii() and v[-1].isalnum():
        out += " "
    return out


def canonical_quotes(s: str) -> str:
    OPEN = "“「『‘《〈【（(［[{"
    CLOSE = "”」』’》〉】）)]}"
    out, prev, open_dq = [], " ", False
    for i, c in enumerate(s):
        nxt = s[i + 1] if i + 1 < len(s) else " "
        if c in OPEN:
            out.append("(")
        elif c in CLOSE:
            out.append(")")
        elif c == '"':
            out.append(")" if open_dq else "(")
            open_dq = not open_dq
        elif c == "'":
            if prev.isalnum() and nxt.isalnum():
                out.append(c)
            else:
                out.append(")" if open_dq else "(")
                open_dq = not open_dq
        else:
            out.append(c)
        prev = c
    return "".join(out)


def letter_formula(s: str) -> str:
    is_tok = lambda c: c.isascii() and (c.isalnum() or c in "=+*/×÷-")
    out, i, n = [], 0, len(s)
    while i < n:
        if not is_tok(s[i]):
            out.append(s[i]); i += 1; continue
        j = i
        while j < n and is_tok(s[j]):
            j += 1
        run = s[i:j]
        if "=" in run and any(c.isascii() and c.isalpha() for c in run):
            mp = {"=": "等于", "+": "加", "*": "乘", "×": "乘", "/": "除以", "-": "减"}
            out.append("".join(mp.get(c, c) for c in run))
        else:
            out.append(run)
        i = j
    return "".join(out)


def at_rules(s: str) -> str:
    """`@`/`＠` -> 英文 "at"（放在 # 规则之前，中英统一读 at）。"""
    return s.replace("@", " at ").replace("＠", " at ")


def hash_rules(s: str, lang: str) -> str:
    en = lang == "en"
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i] != "#":
            out.append(s[i]); i += 1; continue
        if i > 0 and s[i - 1].isascii() and s[i - 1].isalpha():
            out.append(" sharp")
        elif i + 1 < n and s[i + 1].isascii() and s[i + 1].isdigit():
            i += 1
            digits = []
            while i < n and s[i].isascii() and s[i].isdigit():
                digits.append(s[i]); i += 1
            if en:
                out.append("number ")
            out.append("".join(digits))
            if not en and (i >= n or s[i] != "号"):
                out.append("号")
            continue
        else:
            out.append("sharp " if en else "井号")
        i += 1
    return "".join(out)


def zh_cardinal(n: int) -> str:
    if n == 0:
        return "零"
    units = ["", "十", "百", "千"]
    big = ["", "万", "亿", "万亿"]
    s = str(n)
    groups = []
    end = len(s)
    while end > 0:
        start = max(0, end - 4)
        groups.append(s[start:end])
        end = start
    out = ""
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi].rjust(4, "0")
        seg, zero = "", False
        for i, ch in enumerate(g):
            v = int(ch)
            if v == 0:
                zero = True
                continue
            if zero and (seg or out):
                seg += "零"
            zero = False
            seg += DIGITS[v] + units[3 - i]
        if seg:
            out += seg + big[gi]
    if out.startswith("一十"):
        out = "十" + out[2:]
    return out

def zh_digits(s: str, tel: bool = False) -> str:
    tab = "零幺二三四五六七八九" if tel else DIGITS
    return "".join(tab[int(c)] if c.isdigit() else c for c in s)


def zh_number_token(tok: str) -> str:
    if "." in tok:
        ip, fp = tok.split(".", 1)
        return zh_cardinal(int(ip or "0")) + "点" + "".join(DIGITS[int(c)] for c in fp)
    if len(tok) > 1 and tok.startswith("0"):
        return zh_digits(tok)
    return zh_cardinal(int(tok))


def _read_chem_tokens(s: str, chem: dict[str, str]) -> str:
    def is_tok(c):
        return (c.isascii() and c.isalnum()) or ("\u2080" <= c <= "\u2089")
    out, i, n = [], 0, len(s)
    while i < n:
        if not is_tok(s[i]):
            out.append(s[i]); i += 1; continue
        j = i
        while j < n and is_tok(s[j]):
            j += 1
        tok = s[i:j]
        if tok in chem:
            out.append(" " + chem[tok] + " ")
        else:
            has_num = any(c.isdigit() or "\u2080" <= c <= "\u2089" for c in tok)
            has_upper = any(c.isascii() and c.isupper() for c in tok)
            double_lower = any(tok[k].isascii() and tok[k].islower() and tok[k + 1].isascii()
                               and tok[k + 1].islower() for k in range(len(tok) - 1))
            if has_num and has_upper and not double_lower:
                parts = []
                for c in tok:
                    if c.isdigit() or "\u2080" <= c <= "\u2089":
                        d = int(c) if c.isdigit() else ord(c) - 0x2080
                        parts.append(DIGITS[d])
                    else:
                        parts.append(c.upper())
                out.append(" " + " ".join(parts) + " ")
            else:
                out.append(tok)
        i = j
    return "".join(out)


def normalize_zh(text: str) -> str:
    t2s, special, model, chem = _setup()
    s = text.strip().replace("\u00a0", " ").replace("‘", "'").replace("’", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = "".join(t2s.get(c, c) for c in s)
    for k, v in special:
        if k in s:
            s = _replace_token(s, k, _special_replacement(v))
    for k, v in model:
        if k in s:
            s = _replace_token(s, k, v)
    s = _read_chem_tokens(s, chem)

    # 电话 / 邮编
    s = re.sub(r"(?<!\d)((?:400|800)[- ]?\d{3}[- ]?\d{4})(?!\d)",
               lambda m: zh_digits(re.sub(r"\D", "", m.group(1)), True), s)
    s = re.sub(r"(邮编|邮政编码)\s*(\d{6})(?!\d)",
               lambda m: m.group(1) + zh_digits(m.group(2), True), s)
    s = re.sub(r"(?<!\d)(1\d{10})(?!\d)", lambda m: zh_digits(m.group(1), True), s)


    # 温度区间 + 温度
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*[-－~～至]\s*(\d+(?:\.\d+)?)\s*(?:℃|°\s*C|˚\s*C)",
               lambda m: ("负" if m.group(1).startswith("-") else "") + zh_number_token(m.group(1).lstrip("-"))
               + "至" + zh_number_token(m.group(2)) + "摄氏度", s)
    def celsius(m):
        return ("负" if m.group(1).startswith("-") else "") + zh_number_token(m.group(1).lstrip("-")) + "摄氏度"
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*(?:℃|°\s*C|˚\s*C)", celsius, s)

    # 区间
    def range4(m):
        return zh_cardinal(int(m.group(1))) + "至" + zh_cardinal(int(m.group(2))) + m.group(3)
    s = re.sub(r"(?<!\d)(\d{4})\s*[-－至]\s*(\d{4})(年?)(?!\d)", range4, s)
    s = re.sub(r"(\d+)万\s*[-－~～]\s*(\d+)万",
               lambda m: zh_cardinal(int(m.group(1))) + "万至" + zh_cardinal(int(m.group(2))) + "万", s)
    s = re.sub(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*[-－~～]\s*(\d{1,3}(?:\.\d+)?)(?![\d.])",
               lambda m: zh_number_token(m.group(1)) + "至" + zh_number_token(m.group(2)), s)

    # 版本号
    s = re.sub(r"(版本|v|V)\s*(\d{4})\.(\d+)",
               lambda m: m.group(1) + zh_digits(m.group(2)) + "点" + zh_digits(m.group(3)), s)

    # 年份 / 日期
    s = re.sub(r"(?<!\d)(\d{4})(?=年)", lambda m: zh_digits(m.group(1)), s)
    s = re.sub(r"(?<!\d)(\d{1,2})([月])", lambda m: zh_cardinal(int(m.group(1))) + "月", s)
    s = re.sub(r"(?<!\d)(\d{1,2})([日号])",
               lambda m: (zh_cardinal(int(m.group(1))) + m.group(2)) if 1 <= int(m.group(1)) <= 31 else m.group(0), s)
    s = re.sub(r"第(\d+)", lambda m: "第" + zh_cardinal(int(m.group(1))), s)

    # 时间 12:30
    def times(m):
        h, mi = int(m.group(1)), int(m.group(2))
        return zh_cardinal(h) + "点" + (("零" + DIGITS[mi] + "分") if 0 < mi < 10 else (zh_cardinal(mi) + "分" if mi else "整"))
    s = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", times, s)

    # 百分数
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%",
               lambda m: "百分之" + zh_number_token(m.group(1)), s)

    # 千分位 / 单位
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)\s*MB(?![A-Za-z])", "兆", s)
    s = re.sub(r"(?<=\d)\s*KM(?![A-Za-z])", "千米", s)
    s = re.sub(r"\s+%", "%", s)
    s = re.sub(r"(?<=\d)\s*[－]\s*(?=\d)", "至", s)

    # 负号 + 一般数字
    def neg_num(m):
        return ("负" if m.group(1) else "") + zh_number_token(m.group(2))
    s = re.sub(r"(?<![0-9A-Za-z.])(-?)(\d+(?:\.\d+)?)(?![0-9A-Za-z]|\.\d)", neg_num, s)

    # 数字风格
    s = re.sub(r"两(?=[百千万亿])", "二", s)
    s = re.sub(r"(?<!万)(?<!亿)([一二三四五六七八九]千[一二三四五六七八九])百(?![十零一二三四五六七八九])",
               r"\1", s)
    s = s.replace("～", "至").replace("~", "至")
    return " ".join(s.split())


def en_int_words(n: int) -> str:
    if n == 0:
        return "zero"
    scale = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]
    parts = []
    for base, name in scale:
        if n >= base:
            q, n = divmod(n, base)
            parts.append(en_int_words(q) + " " + name)
    if n >= 100:
        q, n = divmod(n, 100)
        parts.append(EN_DIGITS[q] + " hundred")
        if n:
            parts.append("and")
    if n >= 20:
        q, n = divmod(n, 10)
        parts.append(EN_TENS[q] + (("-" + EN_DIGITS[n]) if n else ""))
    elif n >= 10:
        parts.append(EN_TEENS[n - 10])
    elif n > 0:
        parts.append(EN_DIGITS[n])
    return " ".join(parts)


def en_number_token(tok: str, year: bool = False) -> str:
    if year and len(tok) == 4 and tok.isdigit():
        a, b = int(tok[:2]), int(tok[2:])
        if 20 <= a <= 29:
            return en_int_words(a) + " " + (en_int_words(b) if b else "hundred")
    if "." in tok:
        ip, fp = tok.split(".", 1)
        return en_int_words(int(ip or "0")) + " point " + " ".join(EN_DIGITS[int(c)] for c in fp)
    return en_int_words(int(tok))


def normalize_en(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    s = (s.replace("÷", " divided by ").replace("×", " times ")
         .replace("=", " equals ").replace("‰", " per mille "))
    # 千分位
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # 电话/号码逐位
    s = re.sub(r"(?<!\d)(1\d{10}|0\d{2,3}[- ]?\d{7,8}|400[- ]?\d{3}[- ]?\d{4})(?!\d)",
               lambda m: " ".join(EN_DIGITS[int(c)] for c in re.sub(r"\D", "", m.group(1))), s)
    s = re.sub(r"(?<![\w])-(?=\d)", "minus ", s)
    # 温度 / 百分比 / 货币
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*(?:℃|°\s*C|˚\s*C)",
               lambda m: ("minus " if m.group(1).startswith("-") else "")
               + en_number_token(m.group(1).lstrip("-")) + " degrees celsius", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: en_number_token(m.group(1)) + " percent", s)
    s = re.sub(r"\$\s*(\d+(?:\.\d+)?)",
               lambda m: en_number_token(m.group(1)) + ((" dollar" if float(m.group(1)) == 1 else " dollars")), s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*元",
               lambda m: en_number_token(m.group(1)) + (" yuan" if float(m.group(1)) == 1 else " yuan"), s)
    # 时间
    s = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)",
               lambda m: en_number_token(m.group(1)) + " " + (
                   "o'clock" if int(m.group(2)) == 0 else en_number_token(m.group(2))), s)
    # 年份/日期
    s = re.sub(r"(?<!\d)(\d{4})(?=年)", lambda m: en_number_token(m.group(1), year=True), s)
    s = re.sub(r"(\d+)\s*年", lambda m: en_number_token(m.group(1), year=True) + " year", s)
    s = re.sub(r"(\d+)\s*月", lambda m: en_number_token(m.group(1)) + " month", s)
    # 一般数字
    s = re.sub(r"(?<![0-9A-Za-z.])(-?)(\d+(?:\.\d+)?)(?![0-9A-Za-z]|\.\d)",
               lambda m: ("minus " if m.group(1) else "") + en_number_token(m.group(2)), s)
    # 单位
    unit_map = {
        "gb": ("gigabyte", "gigabytes"), "mb": ("megabyte", "megabytes"),
        "kb": ("kilobyte", "kilobytes"), "tb": ("terabyte", "terabytes"),
        "khz": ("kilohertz", "kilohertz"), "mhz": ("megahertz", "megahertz"),
        "ghz": ("gigahertz", "gigahertz"), "mbps": ("megabit per second", "megabits per second"),
        "kbps": ("kilobit per second", "kilobits per second"), "bps": ("bit per second", "bits per second"),
        "px": ("pixel", "pixels"), "fps": ("frame per second", "frames per second"),
        "mol": ("mole", "moles"), "kcal": ("kilocalorie", "kilocalories"),
    }
    def unit_repl(m):
        prev, u = m.group(1), m.group(2).lower()
        sing, plur = unit_map.get(u, ("", ""))
        if not sing:
            return m.group(0)
        one = prev.lower() in {"one", "a", "an"}
        return prev + " " + (sing if one else plur)
    s = re.sub(r"(?i)\b([A-Za-z0-9-]+)\s+(GB|MB|KB|TB|kHz|MHz|GHz|Mbps|kbps|bps|px|fps|mol|kcal)\b",
               unit_repl, s)
    s = s.replace("‰", " per mille").replace("÷", " divided by ")
    s = " ".join(s.split())
    for p in [".", ",", ";", ":", "!", "?"]:
        s = s.replace(" " + p, p)
    return s


def normalize_text(text: str, lang: str | None = None) -> str:
    if lang is None:
        lang = "zh" if any(_is_cjk(c) for c in text) else "en"
    s = text.replace("\n", " ").replace("\r", " ")
    s = hash_rules(at_rules(letter_formula(canonical_quotes(s))), lang)
    return normalize_zh(s) if lang != "en" else normalize_en(s)


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F)
