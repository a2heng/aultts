//! Pure-Rust Chinese/English text normalization.
//!
//! Structure:
//!   literal/format rules -> FST core (tagger -> reorder -> verbalizer)
//!   -> language-specific number/unit post-processing.

mod asset;
mod fst;
mod reorder;

pub use asset::{shared_dir, AssetSource, DirSource, MappedBytes, SharedSource};

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use fancy_regex::{Captures, Regex};
use fst::Rule;

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
const TEL: [char; 10] = ['零', '幺', '二', '三', '四', '五', '六', '七', '八', '九'];

const T2S: &str = include_str!("tables/t2s.tsv");
const SPECIAL: &str = include_str!("tables/special.tsv");
const MODEL: &str = include_str!("tables/model.tsv");
const CHEM: &str = include_str!("tables/chem.tsv");

fn parse_map(s: &str) -> Vec<(String, String)> {
    s.lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

/// Special-table replacement padding.
///
/// Old code did `format!(" {v} ")` unconditionally, so a pure-CJK replacement
/// like `360公司 -> 三六零公司` became ` 三六零公司 `; run_segments treats a
/// space between two CJK chunks as a short pause, producing false breaks.
/// Only pad a side that starts/ends with an ASCII alphanumeric token.

/// 只在**词边界**替换，避免短键命中长单词的内部。
///
/// 2026-12-03 踩过：model.tsv 里有 `APP → A P P`，直接用 `s.replace` 会把
/// `Apple` / `APPLE` 切成 `A P Ple` / `A P PLE`（TN 输出的空格还会被
/// run_segments 当成词边界，最后念成三个字母）。
fn replace_token(s: &str, k: &str, v: &str) -> String {
    if k.is_empty() {
        return s.to_string();
    }
    let key_ascii = k.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        || k.chars().last().is_some_and(|c| c.is_ascii_alphanumeric());
    if !key_ascii {
        return s.replace(k, v);
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0usize;
    while i < chars.len() {
        let (byte, _) = chars[i];
        if s[byte..].starts_with(k) {
            let end = byte + k.len();
            let prev_ok = byte == 0
                || !s[..byte].chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric());
            let next_ok = end >= s.len()
                || !s[end..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
            if prev_ok && next_ok {
                out.push_str(v);
                i += k.chars().count();
                continue;
            }
        }
        out.push(chars[i].1);
        i += 1;
    }
    out
}

fn special_replacement(v: &str) -> String {
    let mut out = String::new();
    if v.chars().next().is_some_and(|c| c.is_ascii_alphanumeric()) {
        out.push(' ');
    }
    out.push_str(v);
    if v.chars().last().is_some_and(|c| c.is_ascii_alphanumeric()) {
        out.push(' ');
    }
    out
}

/// 引号/括号统一成半角括号：IDS 里只需要“开/闭”两个身份（2026-12-14）。
fn canonical_quotes(s: &str) -> String {
    const OPEN: &[char] = &['“', '「', '『', '‘', '《', '〈', '【', '（', '('];
    const CLOSE: &[char] = &['”', '」', '』', '’', '》', '〉', '】', '）', ')'];
    let mut out = String::with_capacity(s.len());
    let mut prev = ' ';
    let mut open = false;
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let next = chars.get(i + 1).copied().unwrap_or(' ');
        if OPEN.contains(&c) {
            out.push('(');
        } else if CLOSE.contains(&c) {
            out.push(')');
        } else if c == '"' {
            // 直双引号按状态切换：第一个开，第二个闭，依此类推。
            out.push(if open { ')' } else { '(' });
            open = !open;
        } else if c == '\'' {
            // 词内撇号（don't / it's）保持原样，其余当单引号切换。
            if prev.is_alphanumeric() && next.is_alphanumeric() {
                out.push(c);
            } else {
                out.push(if open { ')' } else { '(' });
                open = !open;
            }
        } else {
            out.push(c);
        }
        prev = c;
    }
    out
}

/// 字母公式：紧凑片段里有 `=` 且含字母时，把运算符读出来（`A=B+C` → `A等于B加C`）。
/// 没有 `=` 的 `a/b`、`C#` 不受影响。
fn letter_formula(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let is_tok = |c: char| c.is_ascii_alphanumeric() || "=+*/×÷-".contains(c);
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < cs.len() {
        if !is_tok(cs[i]) {
            out.push(cs[i]);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < cs.len() && is_tok(cs[j]) {
            j += 1;
        }
        let run: String = cs[i..j].iter().collect();
        if run.contains('=') && run.chars().any(|c| c.is_ascii_alphabetic()) {
            for c in run.chars() {
                match c {
                    '=' => out.push_str("等于"),
                    '+' => out.push_str("加"),
                    '*' | '×' => out.push_str("乘"),
                    '/' => out.push_str("除以"),
                    '-' => out.push_str("减"),
                    _ => out.push(c),
                }
            }
        } else {
            out.push_str(&run);
        }
        i = j;
    }
    out
}

/// `@`/`＠` → 英文 "at"（中英统一，放在 # 规则之前）。
fn at_rules(s: &str) -> String {
    s.replace(['@', '＠'], " at ")
}

/// `#` 的读法，按优先级（语言相关）：
/// 1. 字母后：`C#`/`F#` → sharp（中英一样）；
/// 2. 数字前：中文 `#12` → `12号`；英文 → `number 12`；
/// 3. 其余：中文读“井号”，英文读 sharp。
fn hash_rules(s: &str, lang: &str) -> String {
    let en = lang == "en";
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < cs.len() {
        if cs[i] != '#' {
            out.push(cs[i]);
            i += 1;
            continue;
        }
        if i > 0 && cs[i - 1].is_ascii_alphabetic() {
            out.push_str(" sharp");
            i += 1;
        } else if i + 1 < cs.len() && cs[i + 1].is_ascii_digit() {
            i += 1;
            let mut digits = String::new();
            while i < cs.len() && cs[i].is_ascii_digit() {
                digits.push(cs[i]);
                i += 1;
            }
            if en {
                out.push_str("number ");
            }
            out.push_str(&digits);
            if !en && (i >= cs.len() || cs[i] != '号') {
                out.push('号');
            }
        } else {
            if en {
                out.push_str("sharp ");
            } else {
                out.push_str("井号");
            }
            i += 1;
        }
    }
    out
}

pub fn read_digits(s: &str, tel: bool) -> String {
    let table = if tel { &TEL } else { &DIGITS };
    s.chars()
        .map(|c| {
            if let Some(d) = c.to_digit(10) {
                table[d as usize]
            } else {
                c
            }
        })
        .collect()
}

pub fn cardinal(n: u64) -> String {
    if n == 0 {
        return "零".to_string();
    }
    let units = ["", "十", "百", "千"];
    let big = ["", "万", "亿", "万亿"];
    let s = n.to_string();
    let mut groups: Vec<&str> = Vec::new();
    let mut end = s.len();
    while end > 0 {
        let start = end.saturating_sub(4);
        groups.push(&s[start..end]);
        end = start;
    }
    let mut out = String::new();
    for gi in (0..groups.len()).rev() {
        let g = format!("{:0>4}", groups[gi]);
        let mut seg = String::new();
        let mut zero = false;
        for (i, ch) in g.chars().enumerate() {
            let v = ch.to_digit(10).unwrap_or(0) as usize;
            if v == 0 {
                zero = true;
                continue;
            }
            if zero && !seg.is_empty() {
                seg.push('零');
            }
            zero = false;
            seg.push(DIGITS[v]);
            seg.push_str(units[3 - i]);
        }
        if !seg.is_empty() {
            out.push_str(&seg);
            out.push_str(big[gi]);
        }
    }
    if let Some(stripped) = out.strip_prefix("一十") {
        format!("十{stripped}")
    } else {
        out
    }
}

fn is_chem_token(tok: &str) -> bool {
    let has_num = tok
        .chars()
        .any(|c| c.is_ascii_digit() || ('\u{2080}'..='\u{2089}').contains(&c));
    if !has_num {
        return false;
    }
    if !tok.chars().any(|c| c.is_ascii_uppercase()) {
        return false;
    }
    // 连续两个小写 -> 更像英文单词
    let chars: Vec<char> = tok.chars().collect();
    for w in chars.windows(2) {
        if w[0].is_ascii_lowercase() && w[1].is_ascii_lowercase() {
            return false;
        }
    }
    true
}

fn read_chem(tok: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for c in tok.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push(DIGITS[d as usize].to_string());
        } else if ('\u{2080}'..='\u{2089}').contains(&c) {
            let d = (c as u32 - 0x2080) as usize;
            out.push(DIGITS[d].to_string());
        } else {
            out.push(c.to_ascii_uppercase().to_string());
        }
    }
    out.join(" ")
}

const EN_DIGITS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];

fn digits_en(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| EN_DIGITS[c.to_digit(10).unwrap() as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn unit_words(u: &str) -> Option<(&'static str, &'static str)> {
    Some(match u.to_ascii_uppercase().as_str() {
        "GB" => ("gigabyte", "gigabytes"),
        "MB" => ("megabyte", "megabytes"),
        "KB" => ("kilobyte", "kilobytes"),
        "TB" => ("terabyte", "terabytes"),
        "KHZ" => ("kilohertz", "kilohertz"),
        "MHZ" => ("megahertz", "megahertz"),
        "GHZ" => ("gigahertz", "gigahertz"),
        "MBPS" => ("megabit per second", "megabits per second"),
        "KBPS" => ("kilobit per second", "kilobits per second"),
        "BPS" => ("bit per second", "bits per second"),
        "PX" => ("pixel", "pixels"),
        "FPS" => ("frame per second", "frames per second"),
        "MOL" => ("mole", "moles"),
        "KCAL" => ("kilocalorie", "kilocalories"),
        _ => return None,
    })
}

struct EnRules {
    re_phone: Regex,
    re_minus: Regex,
    re_unit: Regex,
}

impl EnRules {
    fn new() -> Result<Self, String> {
        let mk = |p: &str| Regex::new(p).map_err(|e| format!("regex {p}: {e}"));
        Ok(Self {
            re_phone: mk(r"(?<!\d)(1\d{10}|0\d{2,3}[- ]?\d{7,8}|400[- ]?\d{3}[- ]?\d{4})(?!\d)")?,
            re_minus: mk(r"(?<![\w])-(?=\d)")?,
            re_unit: mk(r"(?i)\b([A-Za-z0-9-]+)\s+(GB|MB|KB|TB|kHz|MHz|GHz|Mbps|kbps|bps|px|fps|mol|kcal)\b")?,
        })
    }
}

struct Rules {
    re_400: Regex,
    re_postcode: Regex,
    re_celsius: Regex,
    re_range4: Regex,
    re_range_wan: Regex,
    re_range_small: Regex,
    re_version: Regex,
    re_year: Regex,
    re_day: Regex,
    re_thousands: Regex,
    re_mb: Regex,
    re_km: Regex,
    re_pct_space: Regex,
    re_fw_hyphen: Regex,
    re_liang: Regex,
    re_short: Regex,
}

impl Rules {
    fn new() -> Result<Self, String> {
        let mk = |p: &str| Regex::new(p).map_err(|e| format!("regex {p}: {e}"));
        Ok(Self {
            re_400: mk(r"(?<!\d)((?:400|800)[- ]?\d{3}[- ]?\d{4})(?!\d)")?,
            re_postcode: mk(r"(邮编|邮政编码)\s*(\d{6})(?!\d)")?,
            re_celsius: mk(r"(-?\d+(?:\.\d+)?)\s*(?:℃|°\s*C|˚\s*C)")?,
            re_range4: mk(r"(?<!\d)(\d{4})\s*[-－至]\s*(\d{4})(年?)(?!\d)")?,
            re_range_wan: mk(r"(\d+)万\s*[-－~～]\s*(\d+)万")?,
            re_range_small: mk(
                r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*[-－~～]\s*(\d{1,3}(?:\.\d+)?)(?![\d.])",
            )?,
            re_version: mk(r"(版本|v|V)\s*(\d{4})\.(\d+)")?,
            re_year: mk(r"(?<!\d)(\d{4})(?=年)")?,
            re_day: mk(r"(?<!\d)(\d{1,2})([日号])")?,
            re_thousands: mk(r"(?<=\d),(?=\d{3}(?!\d))")?,
            re_mb: mk(r"(?<=\d)\s*MB(?![A-Za-z])")?,
            re_km: mk(r"(?<=\d)\s*KM(?![A-Za-z])")?,
            re_pct_space: mk(r"\s+%")?,
            re_fw_hyphen: mk(r"(?<=\d)\s*[－]\s*(?=\d)")?,
            re_liang: mk(r"两(?=[百千万亿])")?,
            re_short: mk(
                r"(?<!万)(?<!亿)([一二三四五六七八九]千[一二三四五六七八九])百(?![十零一二三四五六七八九])",
            )?,
        })
    }
}

pub struct TextNormalizer {
    tagger: Rule,
    verbalizer: Rule,
    en: Mutex<Option<(Rule, Rule)>>,
    en_rules: EnRules,
    source: SharedSource,
    t2s: HashMap<char, char>,
    special: Vec<(String, String)>,
    model: Vec<(String, String)>,
    chem: HashMap<String, String>,
    rules: Rules,
}

impl TextNormalizer {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::load_source(shared_dir(dir))
    }

    pub fn load_source(source: SharedSource) -> Result<Self, String> {
        let tagger = Rule::from_bytes(&source.read("zh_tagger.fst")?)?;
        let verbalizer = Rule::from_bytes(&source.read("zh_verbalizer.fst")?)?;
        // 英文 FST 11 MB：中文书场景用不到，懒加载（见 ensure_en）


        let mut t2s = HashMap::new();
        for (a, b) in parse_map(T2S) {
            if let (Some(c), Some(d)) = (a.chars().next(), b.chars().next()) {
                t2s.insert(c, d);
            }
        }
        let mut special = parse_map(SPECIAL);
        special.sort_by_key(|(k, _)| std::cmp::Reverse(k.chars().count()));
        let mut model = parse_map(MODEL);
        model.sort_by_key(|(k, _)| std::cmp::Reverse(k.chars().count()));
        let chem: HashMap<String, String> = parse_map(CHEM).into_iter().collect();

        Ok(Self {
            tagger,
            verbalizer,
            en: Mutex::new(None),
            en_rules: EnRules::new()?,
            source,
            t2s,
            special,
            model,
            chem,
            rules: Rules::new()?,
        })
    }

    pub fn tagger_states(&self) -> usize {
        self.tagger.num_states()
    }

    pub fn normalize(&self, text: &str, lang: &str) -> String {
        let text = hash_rules(&at_rules(&letter_formula(&canonical_quotes(text))), lang);
        match lang {
            "en" => self.normalize_en(&text),
            _ => self.normalize_zh(&text),
        }
    }

    fn ensure_en(&self) {
        let mut g = self.en.lock().unwrap();
        if g.is_none() {
            if let (Ok(tb), Ok(vb)) = (
                self.source.read("en_tagger.fst"),
                self.source.read("en_verbalizer.fst"),
            ) {
                if let (Ok(t), Ok(v)) = (Rule::from_bytes(&tb), Rule::from_bytes(&vb)) {
                    *g = Some((t, v));
                }
            }
        }
    }

    pub fn en_stats(&self) -> Option<((u32, u32, usize, usize, f32, f32), (u32, u32, usize, usize, f32, f32))> {
        self.ensure_en();
        let g = self.en.lock().unwrap();
        let (t, v) = g.as_ref()?;
        Some((t.label_stats(), v.label_stats()))
    }

    pub fn verbalize_raw(&self, tagged: &str, lang: &str) -> Option<String> {
        if lang == "en" {
            self.ensure_en();
            let g = self.en.lock().unwrap();
            return g.as_ref()?.1.apply(tagged);
        }
        self.verbalizer.apply(tagged)
    }

    pub fn debug_tag(&self, text: &str, lang: &str) -> Option<(String, String)> {
        if lang == "en" {
            self.ensure_en();
            let g = self.en.lock().unwrap();
            let (t, _) = g.as_ref()?;
            let tagged = t.apply(text)?;
            let reordered = reorder::reorder(&tagged, lang);
            return Some((tagged, reordered));
        }
        let tagger = &self.tagger;
        let tagged = tagger.apply(text)?;
        let reordered = reorder::reorder(&tagged, lang);
        Some((tagged, reordered))
    }

    fn normalize_en(&self, text: &str) -> String {
        let src = text.trim();
        if src.is_empty() {
            return String::new();
        }
        // 符号先变英文词，避免 FST 只读一半（÷ -> divided，少了 by）
        let src = src
            .replace('÷', " divided by ")
            .replace('×', " times ")
            .replace('=', " equals ")
            .replace('‰', " per mille ");
        // 电话：FST 会当基数读成 billion，先逐位转英文词
        let src = self
            .en_rules
            .re_phone
            .replace_all(&src, |c: &Captures| digits_en(&c[1]))
            .into_owned();
        // 负号：FST 只留 "-five"
        let src = self
            .en_rules
            .re_minus
            .replace_all(&src, "minus ")
            .into_owned();
        let src = src.as_str();
        self.ensure_en();
        let g = self.en.lock().unwrap();
        if let Some((tagger, verbalizer)) = g.as_ref() {
            if let Some(tagged) = tagger.apply(src) {
                let tagged = reorder::reorder(&tagged, "en");
                if let Some(spoken) = verbalizer.apply(&tagged) {
                    return self.en_post(&spoken);
                }
                return self.en_post(&tagged);
            }
        }
        src.to_string()
    }

    fn chemistry(&self, s: &str) -> String {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let is_tok = c.is_ascii_alphanumeric() || ('\u{2080}'..='\u{2089}').contains(&c);
            if !is_tok {
                out.push(c);
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() {
                let d = chars[i];
                if d.is_ascii_alphanumeric() || ('\u{2080}'..='\u{2089}').contains(&d) {
                    i += 1;
                } else {
                    break;
                }
            }
            let tok: String = chars[start..i].iter().collect();
            if let Some(v) = self.chem.get(&tok) {
                out.push(' ');
                out.push_str(v);
                out.push(' ');
            } else if is_chem_token(&tok) {
                out.push(' ');
                out.push_str(&read_chem(&tok));
                out.push(' ');
            } else {
                out.push_str(&tok);
            }
        }
        out
    }

    fn en_post(&self, s: &str) -> String {
        let mut out = self
            .en_rules
            .re_unit
            .replace_all(s, |c: &Captures| {
                let prev = &c[1];
                let unit = &c[2];
                let (sing, plur) = unit_words(unit).unwrap_or(("", ""));
                if sing.is_empty() {
                    return format!("{} {}", prev, unit);
                }
                let one = matches!(prev.to_ascii_lowercase().as_str(), "one" | "a" | "an");
                format!("{} {}", prev, if one { sing } else { plur })
            })
            .into_owned();
        out = out.replace('‰', " per mille").replace('÷', " divided by ");
        out = out.split_whitespace().collect::<Vec<_>>().join(" ");
        for p in [".", ",", ";", ":", "!", "?"] {
            out = out.replace(&format!(" {p}"), p);
        }
        out
    }

    fn normalize_zh(&self, text: &str) -> String {
        let s0 = text
            .trim()
            .replace('\u{00a0}', " ")
            .replace('\u{2018}', "'")
            .replace('\u{2019}', "'")
            .replace('\u{201c}', "\"")
            .replace('\u{201d}', "\"");
        let mut s: String = s0
            .chars()
            .map(|c| *self.t2s.get(&c).unwrap_or(&c))
            .collect();

        // special / model（长键优先）
        for (k, v) in &self.special {
            if s.contains(k.as_str()) {
                s = replace_token(&s, k, &special_replacement(v));
            }
        }
        for (k, v) in &self.model {
            if s.contains(k.as_str()) {
                s = replace_token(&s, k, v);
            }
        }
        s = self.chemistry(&s);

        // 400/800、邮编
        s = self
            .rules
            .re_400
            .replace_all(&s, |c: &Captures| {
                let digits: String = c[1].chars().filter(|x| x.is_ascii_digit()).collect();
                read_digits(&digits, true)
            })
            .into_owned();
        s = self
            .rules
            .re_postcode
            .replace_all(&s, |c: &Captures| {
                format!("{}{}", &c[1], read_digits(&c[2], true))
            })
            .into_owned();

        // 温度
        s = self
            .rules
            .re_celsius
            .replace_all(&s, |c: &Captures| format!("{}摄氏度", &c[1]))
            .into_owned();

        // 区间（在年份之前）
        s = self
            .rules
            .re_range4
            .replace_all(&s, |c: &Captures| {
                let a: u64 = c[1].parse().unwrap_or(0);
                let b: u64 = c[2].parse().unwrap_or(0);
                format!("{}至{}{}", cardinal(a), cardinal(b), c.get(3).map_or("", |m| m.as_str()))
            })
            .into_owned();
        s = self
            .rules
            .re_range_wan
            .replace_all(&s, |c: &Captures| format!("{}万至{}万", &c[1], &c[2]))
            .into_owned();
        s = self
            .rules
            .re_range_small
            .replace_all(&s, |c: &Captures| format!("{}至{}", &c[1], &c[2]))
            .into_owned();

        // 版本号
        s = self
            .rules
            .re_version
            .replace_all(&s, |c: &Captures| {
                format!("{}{}点{}", &c[1], read_digits(&c[2], false), read_digits(&c[3], false))
            })
            .into_owned();

        // 四位年份逐位
        s = self
            .rules
            .re_year
            .replace_all(&s, |c: &Captures| read_digits(&c[1], false))
            .into_owned();

        // 日
        s = self
            .rules
            .re_day
            .replace_all(&s, |c: &Captures| {
                let n: u64 = c[1].parse().unwrap_or(0);
                if (1..=31).contains(&n) {
                    format!("{}{}", cardinal(n), &c[2])
                } else {
                    c[0].to_string()
                }
            })
            .into_owned();

        // 千分位 / 单位 / %
        s = self.rules.re_thousands.replace_all(&s, "").into_owned();
        s = self.rules.re_mb.replace_all(&s, "兆").into_owned();
        s = self.rules.re_km.replace_all(&s, "千米").into_owned();
        s = self.rules.re_pct_space.replace_all(&s, "%").into_owned();
        s = self.rules.re_fw_hyphen.replace_all(&s, "至").into_owned();

        // FST 核心：没有阿拉伯数字就不用跑
        if s.chars().any(|c| c.is_ascii_digit()) {
            if let Some(tagged) = self.tagger.apply(&s) {
                let tagged = reorder::reorder(&tagged, "zh");
                if let Some(spoken) = self.verbalizer.apply(&tagged) {
                    s = spoken;
                } else {
                    s = tagged;
                }
            }
        }

        // 数字风格
        s = self.rules.re_liang.replace_all(&s, "二").into_owned();
        s = self.rules.re_short.replace_all(&s, "$1").into_owned();
        s = s.replace(['～', '~'], "至");
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

#[cfg(test)]
mod isolated_tests {
    #[test]
    fn reorder_smoke() {
        let r = crate::reorder::reorder("2024年", "zh");
        println!("reorder(2024年, zh) = {r:?}");
    }

    #[test]
    fn fst_smoke() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../weights/zh_tagger.fst");
        let data = std::fs::read(p).expect("read fst");
        let r = crate::fst::Rule::from_bytes(&data).expect("fst");
        println!("states = {}", r.num_states());
        println!("stats = {:?}", r.label_stats());
        println!("apply(2024年) = {:?}", r.apply("2024年"));
    }
}
