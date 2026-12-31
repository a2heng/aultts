//! Model-post rules for the single M2 frontend.
//!
//! Order (matches `aultts/frontend_model/postprocess_rules.py`):
//!   1) authoritative neutral-tone dictionary (594 entries) + closed rules
//!   2) authoritative erhua dictionary (200 entries) + generic word-final 儿
//!      (and common suffix `点儿` before CJK), (IDS v3 `zh_ɻ`, never Latin r) — 儿 merged into previous syllable
//!   3) surface tone sandhi (一/不 + 3+3 runs)
//!
//! Input syllables are per-character base (citation) pinyin. Output has one
//! entry per character; merged erhua 儿 positions are None. All dictionaries
//! and their rules headers live in `data/zh_neutral_tone.tsv` and
//! `data/zh_erhua.tsv` (tracked runtime copies of the two authoritative
//! dictionaries; no old reading dictionaries are loaded).

use std::collections::{HashMap, HashSet};

const NEUTRAL_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/zh_neutral_tone.tsv"));
const ERHUA_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/zh_erhua.tsv"));
const PHONE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/zh_pinyin_phone_map.tsv"));
const STD_CHAR_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/zh_standard_char_readings.tsv"));

const SENTENCE_FINAL_PARTICLES: &[(&str, &str)] = &[
    ("吗", "ma5"), ("呢", "ne5"), ("吧", "ba5"), ("啊", "a5"), ("呀", "ya5"),
    ("哇", "wa5"), ("啦", "la5"), ("嘛", "ma5"), ("呗", "bei5"), ("喽", "lou5"),
];
const POS_U_NEUTRAL: &[(&str, &str)] = &[
    ("的", "de5"), ("地", "de5"), ("得", "de5"), ("着", "zhe5"),
    ("了", "le5"), ("过", "guo5"),
];
const ALWAYS_NEUTRAL_SINGLE: &[(&str, &str)] = &[
    ("们", "men5"), ("么", "me5"),
];
const ERHUA_KEEP: [&str; 8] = [
    "儿子", "孤儿", "婴儿", "幼儿", "女儿", "患儿", "胎儿", "男儿",
];
const SANDHI_DIGITS: &str = "零一二三四五六七八九十百千万亿";
const FLAT: [&str; 7] = ["zhi", "chi", "shi", "ri", "zi", "ci", "si"];

fn is_cjk_basic(c: char) -> bool { ('\u{4e00}'..='\u{9fff}').contains(&c) }

fn norm_reading(s: &str) -> String {
    s.trim().to_lowercase().replace("u:", "v")
}

fn tone_of(s: Option<&String>) -> u8 {
    match s {
        Some(x) => match x.chars().last() {
            Some(c) if c.is_ascii_digit() => c.to_digit(10).unwrap_or(5) as u8,
            _ => 5,
        },
        None => 5,
    }
}

fn strip_tone(s: &str) -> String {
    let mut cs: Vec<char> = s.chars().collect();
    if cs.last().map(|c| c.is_ascii_digit()).unwrap_or(false) { cs.pop(); }
    cs.into_iter().collect()
}

fn base_syllable(s: &str) -> String {
    let stripped = strip_tone(s);
    stripped.trim_end_matches(|c| c == 'ɻ' || c == 'r').to_string()
}

fn read_dict(src: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for line in src.lines() {
        if line.is_empty() || line.starts_with('#') { continue; }
        let Some((w, rd)) = line.split_once('\t') else { continue; };
        let syls: Vec<String> = rd.split_whitespace().map(norm_reading).collect();
        if !w.trim().is_empty() && !syls.is_empty() {
            out.push((w.trim().to_string(), syls));
        }
    }
    out
}

/// Inference-time normative pinyin gate.
///
/// Restricts each CJK character's pinyin argmax to the allowed base readings
/// in `zh_standard_char_readings.tsv` (plus derived tone5 whose base tone
/// 1-4 reading is allowed). Characters absent from the table keep the
/// unrestricted model argmax. Mirrored by Python `aultts/frontend_common.py::PinyinGate`.
pub struct PinyinGate {
    allowed: HashMap<char, Vec<usize>>,
}

impl PinyinGate {
    pub fn load(py_names: &[String]) -> Self {
        let mut pyidx: HashMap<&str, usize> = HashMap::new();
        for (i, p) in py_names.iter().enumerate() {
            pyidx.insert(p.as_str(), i);
        }
        let mut allowed: HashMap<char, Vec<usize>> = HashMap::new();
        for line in STD_CHAR_TSV.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let Some((ch_s, rs)) = line.split_once('\t') else { continue; };
            let Some(ch) = ch_s.trim().chars().next() else { continue; };
            let mut idxs: Vec<usize> = Vec::new();
            for p in rs.split_whitespace() {
                if let Some(&id) = pyidx.get(p) { idxs.push(id); }
                if let Some(last) = p.chars().last() {
                    if ('1'..='4').contains(&last) {
                        let derived = format!("{}5", &p[..p.len() - 1]);
                        if let Some(&id) = pyidx.get(derived.as_str()) { idxs.push(id); }
                    }
                }
            }
            if !idxs.is_empty() {
                idxs.sort_unstable();
                idxs.dedup();
                allowed.insert(ch, idxs);
            }
        }
        Self { allowed }
    }

    pub fn pick(&self, ch: char, logits: &[f32]) -> Option<usize> {
        let idxs = self.allowed.get(&ch)?;
        let mut best = *idxs.first()?;
        let mut bv = logits[best];
        for &i in idxs.iter().skip(1) {
            let v = logits[i];
            if v > bv { bv = v; best = i; }
        }
        Some(best)
    }
}

pub struct PostRules {
    neutral: HashMap<String, Vec<Vec<String>>>,
    erhua: HashMap<String, Vec<Vec<String>>>,
    max_neutral_len: usize,
    max_erhua_len: usize,
    aa_chars: HashSet<char>,
    phone: HashMap<String, Vec<String>>,
}

impl PostRules {
    pub fn load() -> Self {
        let mut neutral: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        let mut max_neutral_len = 1usize;
        for (w, syls) in read_dict(NEUTRAL_TSV) {
            if w.chars().count() == syls.len() {
                max_neutral_len = max_neutral_len.max(w.chars().count());
                neutral.entry(w).or_default().push(syls);
            }
        }
        let mut erhua: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        let mut max_erhua_len = 1usize;
        for (w, syls) in read_dict(ERHUA_TSV) {
            let wc = w.chars().count();
            if wc >= 2 && syls.len() == wc - 1 {
                max_erhua_len = max_erhua_len.max(wc);
                erhua.entry(w).or_default().push(syls);
            }
        }
        let mut aa_chars = HashSet::new();
        for w in neutral.keys() {
            let cs: Vec<char> = w.chars().collect();
            if cs.len() == 2 && cs[0] == cs[1] { aa_chars.insert(cs[0]); }
        }
        let mut phone: HashMap<String, Vec<String>> = HashMap::new();
        for line in PHONE_TSV.lines() {
            if line.is_empty() || line.starts_with('#') { continue; }
            if let Some((k, v)) = line.split_once('\t') {
                phone.insert(k.to_string(), v.split_whitespace().map(str::to_string).collect());
            }
        }
        Self { neutral, erhua, max_neutral_len, max_erhua_len, aa_chars, phone }
    }

    fn pick_variant(cands: &[Vec<String>], cur: &[Option<String>]) -> Vec<String> {
        let cur_bases: Vec<String> = cur.iter()
            .map(|x| base_syllable(x.as_deref().unwrap_or(""))).collect();
        let mut best = cands[0].clone();
        let mut best_score: isize = -1;
        for cand in cands {
            let score = cur_bases.iter().zip(cand.iter())
                .filter(|(a, b)| **a == base_syllable(b)).count() as isize;
            if score > best_score {
                best = cand.clone();
                best_score = score;
            }
        }
        best
    }

    // ---------------- neutral tone (轻声) ----------------
    fn apply_neutral(&self, chars: &[char], syllables: &[String],
                     pos_tags: &[String], protected: &[bool]) -> Vec<String> {
        let mut out: Vec<String> = syllables.to_vec();
        let n = chars.len();
        let mut i = 0usize;
        while i < n {
            let max_l = self.max_neutral_len.min(n - i);
            let mut hit: Option<(usize, Vec<String>)> = None;
            if max_l >= 2 {
                for l in (2..=max_l).rev() {
                    let w: String = chars[i..i + l].iter().collect();
                    if let Some(cands) = self.neutral.get(&w) {
                        let cur: Vec<Option<String>> = out[i..i + l].iter()
                            .map(|s| Some(s.clone())).collect();
                        hit = Some((l, Self::pick_variant(cands, &cur)));
                        break;
                    }
                }
            }
            if let Some((l, pick)) = hit {
                out[i..i + l].clone_from_slice(&pick);
                i += l;
                continue;
            }
            i += 1;
        }
        for i in 0..n {
            let ch = chars[i];
            let nxt = chars.get(i + 1).copied().unwrap_or('\0');
            let at_end = !is_cjk_basic(nxt);
            let pos_is_u = !pos_tags.is_empty() && i < pos_tags.len() && pos_tags[i] == "u";
            if let Some((_, r)) = SENTENCE_FINAL_PARTICLES.iter().find(|(c, _)| *c == ch.to_string()) {
                if at_end { out[i] = r.to_string(); continue; }
            }
            if let Some((_, r)) = ALWAYS_NEUTRAL_SINGLE.iter().find(|(c, _)| *c == ch.to_string()) {
                out[i] = r.to_string();
                continue;
            }
            if let Some((_, r)) = POS_U_NEUTRAL.iter().find(|(c, _)| *c == ch.to_string()) {
                // 显式运行时 G2PW gate 命中的字不按模型 POS 强行轻声
                // （如 头着地的 着/地，gate 已给 zhao2/di4）。
                if pos_is_u && !protected.get(i).copied().unwrap_or(false) {
                    out[i] = r.to_string(); continue;
                }
            }
            let not_protected = !protected.get(i).copied().unwrap_or(false);
            let redup_de = ch == '地' && not_protected && (
                (i >= 2 && chars[i - 1] == chars[i - 2])
                || (i >= 4 && chars[i - 4..i - 2] == chars[i - 2..i])
            );
            if redup_de {
                // 重叠式状语标记：AA地/AABB地/ABAB地
                out[i] = "de5".to_string();
                continue;
            }
            let aa = self.aa_chars.contains(&ch)
                && i + 1 < n && chars[i + 1] == ch
                && !out[i + 1].is_empty() && tone_of(Some(&out[i + 1])) != 5;
            if aa {
                out[i + 1] = format!("{}5", strip_tone(&out[i + 1]));
            }
        }
        out
    }

    // ---------------- erhua (儿化) ----------------
    fn apply_erhua(&self, chars: &[char], syllables: &[String]) -> Vec<Option<String>> {
        let mut out: Vec<Option<String>> = syllables.iter().map(|s| Some(s.clone())).collect();
        let n = chars.len();
        let mut i = 0usize;
        while i < n {
            let max_l = self.max_erhua_len.min(n - i);
            let mut hit: Option<(usize, String)> = None;
            if max_l >= 2 {
                for l in (2..=max_l).rev() {
                    let w: String = chars[i..i + l].iter().collect();
                    if self.erhua.contains_key(&w) { hit = Some((l, w)); break; }
                }
            }
            if let Some((l, w)) = hit {
                let Some(er_pos) = w.chars().position(|c| c == '儿') else { i += 1; continue; };
                let base_positions: Vec<usize> = (0..l).filter(|&k| k != er_pos)
                    .map(|k| i + k).collect();
                let cur: Vec<Option<String>> = base_positions.iter()
                    .map(|&p| out[p].clone()).collect();
                let cands = self.erhua.get(&w).unwrap();
                let pick = Self::pick_variant(cands, &cur);
                for (p, syl) in base_positions.into_iter().zip(pick.into_iter()) {
                    out[p] = Some(syl);
                }
                out[i + er_pos] = None;
                i += l;
                continue;
            }
            i += 1;
        }
        for i in 0..n {
            if chars[i] != '儿' || i == 0 || out[i].is_none() { continue; }
            let prev_ch = chars[i - 1];
            if !is_cjk_basic(prev_ch) { continue; }
            if let Some(&nxt) = chars.get(i + 1) {
                // 常用量词/程度后缀“点儿”后接汉字也读儿化（买点儿东西/快点儿走）
                if is_cjk_basic(nxt) && prev_ch != '点' { continue; }
            }
            let w2: String = [prev_ch, '儿'].iter().collect();
            if ERHUA_KEEP.contains(&w2.as_str()) { continue; }
            let Some(prev) = out[i - 1].clone() else { continue; };
            if prev.is_empty() || prev.ends_with('ɻ') { continue; }
            let last = prev.chars().last().unwrap();
            let tn = if last.is_ascii_digit() { last } else { '5' };
            let base = if last.is_ascii_digit() { strip_tone(&prev) } else { prev.clone() };
            out[i - 1] = Some(format!("{base}ɻ{tn}"));
            out[i] = None;
        }
        out
    }

    // ---------------- surface tone sandhi (一/不/3+3) ----------------
    fn next_idx_syl(out: &[Option<String>], idx: usize, k: usize)
        -> (Option<usize>, Option<String>) {
        let mut seen = 0usize;
        for j in idx + 1..out.len() {
            if let Some(s) = &out[j] {
                seen += 1;
                if seen == k { return (Some(j), Some(s.clone())); }
            }
        }
        (None, None)
    }

    fn apply_tone_sandhi(&self, chars: &[char], syls: Vec<Option<String>>,
                         base_syls: &[Option<String>]) -> Vec<Option<String>> {
        let mut out = syls;
        let n = chars.len();
        let citation_tone = |idx: Option<usize>, ns: Option<&String>| -> u8 {
            if let Some(j) = idx {
                if j < base_syls.len() {
                    let bt = tone_of(base_syls[j].as_ref());
                    if (1..=4).contains(&bt) { return bt; }
                }
            }
            let nt = tone_of(ns);
            if nt == 5 {
                if let Some(j) = idx {
                    if j < chars.len() && chars[j] == '个' { return 4; }
                }
            }
            nt
        };
        // 第 1 层常规一/不 1↔4 变调按下一音节本调（base_syls，轻声/儿化前），
        // 第 2 层结构轻声（A一A→yi5 / A不A→bu5）在常规结果后覆盖。
        for i in 0..n {
            if chars[i] != '一' { continue; }
            let Some(cur) = out[i].clone() else { continue; };
            if tone_of(Some(&cur)) == 5 { continue; }
            let prev = if i > 0 { chars[i - 1] } else { '\0' };
            let (ni, ns) = Self::next_idx_syl(&out, i, 1);
            let nxt = ni.map(|j| chars[j]).unwrap_or('\0');
            let (n2i, _) = Self::next_idx_syl(&out, i, 2);
            let nn = n2i.map(|j| chars[j]).unwrap_or('\0');
            if i > 0 && (prev == '第' || prev == '初') {
                out[i] = Some("yi1".into()); continue;
            }
            let is_a_yi_a = prev != '\0' && prev == nxt && !SANDHI_DIGITS.contains(prev)
                && !(i >= 2 && chars[i - 2] == '一');
            if SANDHI_DIGITS.contains(prev) || SANDHI_DIGITS.contains(nxt)
                || (nxt == '十' && SANDHI_DIGITS.contains(nn)) {
                out[i] = Some("yi1".into()); continue;
            }
            if nxt == '\0' { out[i] = Some("yi1".into()); continue; }
            let nt = citation_tone(ni, ns.as_ref());
            let regular = match nt { 4 => "yi2", 1 | 2 | 3 => "yi4", _ => "yi1" };
            out[i] = Some(if is_a_yi_a { "yi5" } else { regular }.into());
        }
        for i in 0..n {
            if chars[i] != '不' { continue; }
            let Some(cur) = out[i].clone() else { continue; };
            if tone_of(Some(&cur)) == 5 { continue; }
            let prev = if i > 0 { chars[i - 1] } else { '\0' };
            let (ni, ns) = Self::next_idx_syl(&out, i, 1);
            let nxt = ni.map(|j| chars[j]).unwrap_or('\0');
            let is_a_bu_a = prev != '\0' && prev == nxt && !SANDHI_DIGITS.contains(prev)
                && !(i >= 2 && chars[i - 2] == '不');
            let nt = citation_tone(ni, ns.as_ref());
            let regular = if nt == 4 { "bu2" } else { "bu4" };
            out[i] = Some(if is_a_bu_a { "bu5" } else { regular }.into());
        }
        let mut i = 0usize;
        while i < n {
            let is3 = out[i].as_ref().map(|s| tone_of(Some(s)) == 3).unwrap_or(false);
            if !is3 { i += 1; continue; }
            let mut j = i;
            loop {
                let (ni, ns) = Self::next_idx_syl(&out, j, 1);
                match ni {
                    Some(ni) if tone_of(ns.as_ref()) == 3 => { j = ni; }
                    _ => break,
                }
            }
            let mut k = i;
            while k != j {
                let cur = out[k].clone().unwrap_or_default();
                out[k] = Some(format!("{}2", strip_tone(&cur)));
                let (ki, _) = Self::next_idx_syl(&out, k, 1);
                match ki { Some(ni) => k = ni, None => break }
            }
            i = j + 1;
        }
        out
    }

    pub fn postprocess(&self, chars: &[char], syllables: &[String],
                       pos_tags: &[String], protected: &[bool]) -> Vec<Option<String>> {
        let base_syls: Vec<Option<String>> = syllables.iter().cloned().map(Some).collect();
        let neutral = self.apply_neutral(chars, syllables, pos_tags, protected);
        let erhua = self.apply_erhua(chars, &neutral);
        self.apply_tone_sandhi(chars, erhua, &base_syls)
    }

    // ---------------- pinyin syllable -> IDS v3 phone names ----------------
    pub fn syl_phones(&self, syl: &str) -> Vec<String> {
        let s = syl.replace("u:", "v");
        let last = s.chars().last();
        let tone = match last {
            Some(c) if c.is_ascii_digit() => c,
            _ => '5',
        };
        let base = match last {
            Some(c) if c.is_ascii_digit() => s[..s.len() - 1].to_string(),
            _ => s.clone(),
        };
        let lookup_base = if let Some(b) = base.strip_suffix('ɻ') {
            format!("{b}r")
        } else { base.clone() };
        let mut ph: Vec<String>;
        let b2 = base.strip_suffix('ɻ').or_else(|| base.strip_suffix('r'));
        if base.chars().count() > 1 && b2.is_some() && base != "er" {
            let b2 = b2.unwrap();
            let mut b = b2.to_string();
            if b.ends_with("ng") {
                b.truncate(b.len() - 2);
            } else if b.ends_with('n') {
                b.truncate(b.len() - 1);
            } else if b.ends_with('i') && FLAT.contains(&b.as_str()) {
                b.truncate(b.len() - 1);
                b.push('e');
            } else if (b.ends_with('i') || b.ends_with('v')) && b != "ei" && b != "ui" {
                b.push('e');
            }
            if let Some(v) = self.phone.get(&b) {
                ph = v.clone();
                ph.push("ɻ".to_string());
            } else {
                ph = self.phone.get(&lookup_base).cloned().unwrap_or_default();
            }
        } else {
            ph = self.phone.get(&base).cloned().unwrap_or_default();
            if ph.is_empty() && matches!(base.as_str(), "m" | "n" | "ng" | "hm" | "hng") {
                ph = vec![base.clone()];
            }
        }
        if ph.is_empty() {
            return vec![format!("<{base}>{tone}")];
        }
        let is_erhua = ph.len() >= 2 && ph[ph.len() - 1] == "ɻ";
        let idx = if is_erhua { ph.len() - 2 } else { ph.len() - 1 };
        ph[idx].push(tone);
        ph.into_iter().map(|p| format!("zh_{p}")).collect()
    }
}
