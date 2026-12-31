//! M2 Python-equivalent pure-Rust frontend inference.
//!
//! Order: text normalization -> frontend model (base pinyin / BMES / POS /
//! English heads) -> pinyin and pronunciation gates -> post rules
//! (neutral tone, erhua, tone sandhi) -> IDS v3 tokens.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{OnceLock};

use textnorm::{SharedSource, TextNormalizer};

use crate::simd::axpy_fn;

// ---------------------------------------------------------------- data tables

use crate::postprocess::{PinyinGate, PostRules};

const EN_LEX_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/en_phone_lexicon_ipa.tsv"));
const EN_OVERRIDES_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/en_overrides.tsv"));
const EN_SPELL_TXT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/en_spell.txt"));

fn is_cjk_basic(c: char) -> bool { ('\u{4e00}'..='\u{9fff}').contains(&c) }
fn char_type(c: char) -> usize {
    if is_cjk_basic(c) { 1 } else if c.is_ascii_alphabetic() { 2 } else { 3 }
}

// -------------------------------------------------------------- English tables

const ARPABET_IPA: [(&str, &str); 41] = [
    ("AA", "ɑ"), ("AE", "æ"), ("AH", "ʌ"), ("AO", "ɔ"), ("AW", "aʊ"), ("AY", "aɪ"),
    ("EH", "ɛ"), ("ER", "ɜ"), ("EY", "eɪ"), ("IH", "ɪ"), ("IY", "i"), ("OW", "oʊ"),
    ("OY", "ɔɪ"), ("UH", "ʊ"), ("UW", "u"), ("AX", "ə"), ("AXR", "ɚ"),
    ("B", "b"), ("CH", "tʃ"), ("D", "d"), ("DH", "ð"), ("F", "f"), ("G", "ɡ"),
    ("HH", "h"), ("JH", "dʒ"), ("K", "k"), ("L", "l"), ("M", "m"), ("N", "n"),
    ("NG", "ŋ"), ("P", "p"), ("R", "ɹ"), ("S", "s"), ("SH", "ʃ"), ("T", "t"),
    ("TH", "θ"), ("V", "v"), ("W", "w"), ("Y", "j"), ("Z", "z"), ("ZH", "ʒ"),
];

const LETTER_ARPABET: [(&str, &str); 26] = [
    ("A", "EY"), ("B", "B IY"), ("C", "S IY"), ("D", "D IY"), ("E", "IY"),
    ("F", "EH F"), ("G", "JH IY"), ("H", "EY CH"), ("I", "AY"), ("J", "JH EY"),
    ("K", "K EY"), ("L", "EH L"), ("M", "EH M"), ("N", "EH N"), ("O", "OW"),
    ("P", "P IY"), ("Q", "K Y UW"), ("R", "AA R"), ("S", "EH S"), ("T", "T IY"),
    ("U", "Y UW"), ("V", "V IY"), ("W", "D AH B AH L Y UW"), ("X", "EH K S"),
    ("Y", "W AY"), ("Z", "Z IY"),
];

const COMPOUND: [(&str, &[&str]); 19] = [
    ("openai", &["open", "AI"]), ("chatgpt", &["chat", "GPT"]),
    ("github", &["git", "Hub"]), ("tiktok", &["tik", "Tok"]),
    ("linkedin", &["Linked", "In"]), ("javascript", &["Java", "Script"]),
    ("typescript", &["Type", "Script"]), ("macbook", &["mac", "Book"]),
    ("macos", &["mac", "OS"]), ("ios", &["i", "OS"]),
    ("iphone", &["i", "Phone"]), ("ipad", &["i", "Pad"]),
    ("ebay", &["e", "Bay"]), ("paypal", &["Pay", "Pal"]),
    ("wordpress", &["Word", "Press"]), ("postgresql", &["Postgres", "QL"]),
    ("graphql", &["Graph", "QL"]), ("devops", &["Dev", "Ops"]),
    ("openai", &["open", "AI"]),
];

fn strip_marks(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for t in tokens {
        let mut s = String::new();
        for c in t.chars() {
            let c = match c { 'ɝ' => 'ɜ', 'ɒ' => 'ɔ', 'g' => 'ɡ', x => x };
            if matches!(c, 'ˈ' | 'ˌ' | 'ː') { continue; }
            s.push(c);
        }
        if !s.is_empty() { out.push(s); }
    }
    out
}

fn arpabet_to_ipa(tok: &str) -> String {
    let base: String = tok.chars().take_while(|c| !c.is_ascii_digit()).collect::<String>()
        .to_uppercase();
    for (k, v) in ARPABET_IPA {
        if k == base { return v.to_string(); }
    }
    tok.to_lowercase()
}

fn letter_names(word: &str) -> Vec<String> {
    let mut out = Vec::new();
    for c in word.chars().map(|c| c.to_ascii_uppercase()) {
        if let Some((_, p)) = LETTER_ARPABET.iter().find(|(k, _)| k.chars().next() == Some(c)) {
            for tok in p.split_whitespace() {
                out.push(arpabet_to_ipa(tok));
            }
        }
    }
    out
}

struct EnglishTables {
    lex: HashMap<String, Vec<String>>,
    overrides: HashMap<String, Vec<String>>,
    spell: HashSet<String>,
    spell_force: HashSet<String>,
}

impl EnglishTables {
    fn load() -> Self {
        let mut lex = HashMap::new();
        for line in EN_LEX_TSV.lines() {
            if line.is_empty() || line.starts_with('#') || !line.contains('\t') { continue; }
            let (w, ph) = line.split_once('\t').unwrap();
            let toks: Vec<String> = ph.split_whitespace().map(str::to_string).collect();
            lex.insert(w.to_lowercase(), strip_marks(&toks));
        }
        let mut overrides = HashMap::new();
        for line in EN_OVERRIDES_TSV.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || !line.contains('\t') { continue; }
            let (w, ph) = line.split_once('\t').unwrap();
            let toks: Vec<String> = ph.split_whitespace().map(str::to_string).collect();
            let all_arp = toks.iter().all(|x| {
                let b: String = x.chars().take_while(|c| !c.is_ascii_digit()).collect::<String>().to_uppercase();
                ARPABET_IPA.iter().any(|(k, _)| *k == b)
            });
            let ipa = if all_arp {
                toks.iter().map(|x| arpabet_to_ipa(x)).collect()
            } else {
                strip_marks(&toks)
            };
            overrides.insert(w.to_lowercase(), ipa);
        }
        let mut spell = HashSet::new();
        let mut spell_force = HashSet::new();
        for line in EN_SPELL_TXT.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            if let Some(x) = line.strip_prefix('!') {
                spell_force.insert(x.trim().to_uppercase());
            } else {
                spell.insert(line.to_uppercase());
            }
        }
        Self { lex, overrides, spell, spell_force }
    }

    fn spell_word_phones(&self, w: &str) -> Vec<String> {
        let mut raw = w.trim_matches(|c| c == '\'' || c == '’').to_string();
        let mut poss = false;
        let mut low = raw.to_lowercase();
        if low.ends_with("'s") || low.ends_with("’s") {
            raw = raw[..raw.len() - 2].to_string();
            low = raw.to_lowercase();
            poss = true;
        }
        if raw.is_empty() || !raw.chars().all(|c| c.is_ascii_alphabetic()) { return Vec::new(); }
        let mut ph = letter_names(&raw);
        if poss {
            let low_last = low.as_str();
            if low_last.ends_with('s') || low_last.ends_with('x') || low_last.ends_with('z')
                || low_last.ends_with("ch") || low_last.ends_with("sh") {
                ph.push("ɪ".into()); ph.push("z".into());
            } else {
                ph.push("z".into());
            }
        }
        strip_marks(&ph)
    }

    fn split_camel(w: &str) -> Vec<String> {
        let cs: Vec<char> = w.chars().collect();
        if cs.is_empty() { return vec![w.to_string()]; }
        let mut out = Vec::new();
        let mut start = 0usize;
        for i in 1..cs.len() {
            let prev = cs[i - 1];
            let cur = cs[i];
            if cur.is_uppercase() && (prev.is_lowercase() || prev.is_ascii_digit()) {
                out.push(cs[start..i].iter().collect::<String>()); start = i;
            } else if prev.is_uppercase() && cur.is_uppercase()
                && i + 1 < cs.len() && cs[i + 1].is_lowercase() {
                out.push(cs[start..i].iter().collect::<String>()); start = i;
            }
        }
        out.push(cs[start..].iter().collect::<String>());
        out.into_iter().filter(|p| !p.is_empty()).collect()
    }

    fn part(&self, p: &str) -> Vec<String> {
        if p.chars().count() == 1 && p.chars().all(|c| c.is_ascii_alphabetic()) {
            return letter_names(p);
        }
        let low = p.to_lowercase();
        if low == "mc" { return vec!["m".into(), "ʌ".into(), "k".into()]; }
        if low == "git" { return vec!["ɡ".into(), "ɪ".into(), "t".into()]; }
        if self.spell_force.contains(&p.to_uppercase()) {
            return letter_names(p);
        }
        if let Some(v) = self.lex.get(&low) { return v.clone(); }
        if let Some(v) = self.overrides.get(&low) { return v.clone(); }
        if p.chars().count() >= 2 && p.chars().count() <= 6
            && p.chars().all(|c| c.is_ascii_uppercase()) {
            return letter_names(p);
        }
        letter_names(&low)
    }

    fn is_known_part(&self, p: &str) -> bool {
        let n = p.chars().count();
        if n == 1 && p.chars().all(|c| c.is_ascii_alphabetic()) {
            return true;
        }
        let low = p.to_lowercase();
        if low == "mc" || low == "git" {
            return true;
        }
        if self.spell_force.contains(&p.to_uppercase()) {
            return true;
        }
        if self.lex.contains_key(&low) || self.overrides.contains_key(&low) {
            return true;
        }
        if p.chars().all(|c| c.is_ascii_uppercase()) && n >= 2 && n <= 6 {
            return true;
        }
        false
    }

    fn is_known_word(&self, w: &str) -> bool {
        let raw0 = w.trim_matches(|c| c == '\'' || c == '’');
        let stem = raw0.strip_suffix("'s")
            .or_else(|| raw0.strip_suffix("’s"))
            .unwrap_or(raw0);
        if stem.is_empty() || !stem.is_ascii() || !stem.chars().any(|c| c.is_ascii_alphabetic()) {
            return false;
        }
        let low = stem.to_lowercase();
        if COMPOUND.iter().any(|(k, _)| *k == low)
            || self.overrides.contains_key(&low) || self.lex.contains_key(&low) {
            return true;
        }
        let up = stem.to_uppercase();
        let all_upper = stem.chars().filter(|c| c.is_ascii_alphabetic())
            .all(|c| c.is_ascii_uppercase());
        let mixed = stem.chars().any(|c| c.is_ascii_lowercase())
            && stem.chars().any(|c| c.is_ascii_uppercase());
        if self.spell_force.contains(&up) {
            return true;
        }
        if self.spell.contains(&up) && (all_upper || !self.lex.contains_key(&low)) {
            return true;
        }
        if all_upper && stem.chars().all(|c| c.is_ascii_alphabetic())
            && stem.chars().count() >= 2 && stem.chars().count() <= 6 {
            return true;
        }
        let parts = Self::split_camel(stem);
        if parts.len() > 1 {
            return parts.iter().all(|p| self.is_known_part(p));
        }
        false
    }

    fn lookup_known(&self, w: &str) -> Option<Vec<String>> {
        if self.is_known_word(w) { Some(self.word_phones(w)) } else { None }
    }

    fn word_phones(&self, w: &str) -> Vec<String> {
        let mut raw = w.trim_matches(|c| c == '\'' || c == '’').to_string();
        let mut poss = false;
        let mut low = raw.to_lowercase();
        if low.ends_with("'s") || low.ends_with("’s") {
            raw = raw[..raw.len() - 2].to_string();
            low = raw.to_lowercase();
            poss = true;
        }
        let mut ph: Vec<String>;
        if let Some((_, parts)) = COMPOUND.iter().find(|(k, _)| *k == low) {
            ph = Vec::new();
            for p in *parts { ph.extend(self.part(p)); }
        } else if let Some(v) = self.overrides.get(&low) {
            ph = v.clone();
        } else if let Some(v) = self.lex.get(&low) {
            ph = v.clone();
        } else {
            let parts = Self::split_camel(&raw);
            if parts.len() > 1 {
                ph = Vec::new();
                for p in &parts { ph.extend(self.part(p)); }
            } else if raw.chars().count() >= 2 && raw.chars().count() <= 6
                && raw.chars().all(|c| c.is_ascii_uppercase()) {
                ph = letter_names(&raw);
            } else {
                ph = self.part(&raw);
            }
        }
        if raw.chars().count() >= 2 && raw.is_ascii() {
            let up = raw.to_uppercase();
            let all_upper = raw.chars().filter(|c| c.is_ascii_alphabetic())
                .all(|c| c.is_ascii_uppercase());
            if self.spell_force.contains(&up)
                || (self.spell.contains(&up) && (all_upper || !self.lex.contains_key(&low))) {
                ph = letter_names(&up);
            }
        }
        if poss {
            if low.ends_with('s') || low.ends_with('x') || low.ends_with('z')
                || low.ends_with("ch") || low.ends_with("sh") {
                ph.push("ɪ".into()); ph.push("z".into());
            } else {
                ph.push("z".into());
            }
        }
        strip_marks(&ph)
    }
}

// ------------------------------------------------------------ model (m2)

#[derive(Debug)]
enum TensorData {
    F32(Vec<f32>),
    Q8 { rows: usize, q: Vec<i8>, scales: Vec<f32> },
}

enum DenseW {
    F32(Vec<f32>), // [inp][out]
    Q8 { qt: Vec<i8>, scales: Vec<f32> }, // fallback W8A32: TRANSPOSED q [inp][out], scale per out col
    /// W8A8 fast path (AVX512-VNNI / NEON dotprod): q is [out_pad][inp]
    /// row-major original i8 weights (torch [out][inp] layout), padded rows zero.
    Q8A8 { q: Vec<i8>, scales: Vec<f32>, out_pad: usize },
}

struct Dense {
    inp: usize,
    out: usize,
    w: DenseW,
    b: Vec<f32>, // empty => no bias
}

#[cfg(target_arch = "x86_64")]
fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let sums = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(sums)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_dot4_avx2(xp: *const f32, stride: usize, qp: *const i8, n: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= n {
        let qv = _mm_loadu_si128(qp.add(i) as *const __m128i);
        let wlo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qv));
        let whi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qv, 8)));
        let p0 = xp.add(i);
        a0 = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(p0), a0);
        a0 = _mm256_fmadd_ps(whi, _mm256_loadu_ps(p0.add(8)), a0);
        let p1 = xp.add(stride + i);
        a1 = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(p1), a1);
        a1 = _mm256_fmadd_ps(whi, _mm256_loadu_ps(p1.add(8)), a1);
        let p2 = xp.add(stride * 2 + i);
        a2 = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(p2), a2);
        a2 = _mm256_fmadd_ps(whi, _mm256_loadu_ps(p2.add(8)), a2);
        let p3 = xp.add(stride * 3 + i);
        a3 = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(p3), a3);
        a3 = _mm256_fmadd_ps(whi, _mm256_loadu_ps(p3.add(8)), a3);
        i += 16;
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    while i < n {
        let qv = *qp.add(i) as f32;
        out[0] += qv * *xp.add(i);
        out[1] += qv * *xp.add(stride + i);
        out[2] += qv * *xp.add(stride * 2 + i);
        out[3] += qv * *xp.add(stride * 3 + i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q8_dot4_avx512(xp: *const f32, stride: usize, qp: *const i8, n: usize, out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
    let mut i = 0usize;
    while i + 16 <= n {
        let qv = _mm_loadu_si128(qp.add(i) as *const __m128i);
        let w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qv));
        a0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(i)), a0);
        a1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(stride + i)), a1);
        a2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(stride * 2 + i)), a2);
        a3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(stride * 3 + i)), a3);
        i += 16;
    }
    out[0] = _mm512_reduce_add_ps(a0); out[1] = _mm512_reduce_add_ps(a1);
    out[2] = _mm512_reduce_add_ps(a2); out[3] = _mm512_reduce_add_ps(a3);
    while i < n {
        let qv = *qp.add(i) as f32;
        out[0] += qv * *xp.add(i);
        out[1] += qv * *xp.add(stride + i);
        out[2] += qv * *xp.add(stride * 2 + i);
        out[3] += qv * *xp.add(stride * 3 + i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8_dot4_neon(xp: *const f32, stride: usize, qp: *const i8, n: usize, out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    let (mut a0l, mut a0h) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let (mut a1l, mut a1h) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let (mut a2l, mut a2h) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let (mut a3l, mut a3h) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0usize;
    while i + 8 <= n {
        let q8 = vld1_s8(qp.add(i));
        let q16 = vmovl_s8(q8);
        let wlo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        let whi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
        let p0 = xp.add(i);
        a0l = vfmaq_f32(a0l, wlo, vld1q_f32(p0));
        a0h = vfmaq_f32(a0h, whi, vld1q_f32(p0.add(4)));
        let p1 = xp.add(stride + i);
        a1l = vfmaq_f32(a1l, wlo, vld1q_f32(p1));
        a1h = vfmaq_f32(a1h, whi, vld1q_f32(p1.add(4)));
        let p2 = xp.add(stride * 2 + i);
        a2l = vfmaq_f32(a2l, wlo, vld1q_f32(p2));
        a2h = vfmaq_f32(a2h, whi, vld1q_f32(p2.add(4)));
        let p3 = xp.add(stride * 3 + i);
        a3l = vfmaq_f32(a3l, wlo, vld1q_f32(p3));
        a3h = vfmaq_f32(a3h, whi, vld1q_f32(p3.add(4)));
        i += 8;
    }
    out[0] = vaddvq_f32(vaddq_f32(a0l, a0h));
    out[1] = vaddvq_f32(vaddq_f32(a1l, a1h));
    out[2] = vaddvq_f32(vaddq_f32(a2l, a2h));
    out[3] = vaddvq_f32(vaddq_f32(a3l, a3h));
    while i < n {
        let qv = *qp.add(i) as f32;
        out[0] += qv * *xp.add(i);
        out[1] += qv * *xp.add(stride + i);
        out[2] += qv * *xp.add(stride * 2 + i);
        out[3] += qv * *xp.add(stride * 3 + i);
        i += 1;
    }
}

fn q8_dot4_scalar(xp: *const f32, stride: usize, qp: *const i8, n: usize, out: &mut [f32; 4]) {
    let (mut s0, mut s1, mut s2, mut s3) = (0f32, 0f32, 0f32, 0f32);
    unsafe {
        for i in 0..n {
            let qv = *qp.add(i) as f32;
            s0 += qv * *xp.add(i);
            s1 += qv * *xp.add(stride + i);
            s2 += qv * *xp.add(stride * 2 + i);
            s3 += qv * *xp.add(stride * 3 + i);
        }
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

fn q8_kernel_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("M2_Q8_BACKEND").unwrap_or_default().to_lowercase();
        if env == "scalar" { return 1; }
        if env == "avx2" { return 2; }
        if env == "avx512" { return 3; }
        if env == "neon" { return 4; }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") { return 3; }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") { return 2; }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") { return 4; }
        }
        1
    })
}

fn q8a8_mode() -> u8 {
    // 0 = disabled (use old W8A32 kernels), 1 = AVX512-VNNI, 2 = NEON dotprod,
    // 9 = scalar W8A8 (debug / parity comparison).
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("M2_W8A8").unwrap_or_default().to_lowercase();
        if env == "0" || env == "off" || env == "false" {
            return 0;
        }
        if env == "scalar" {
            return 9;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                return 1;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                return 2;
            }
        }
        0
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q8a8_prepare_avx512(x: *const f32, t: usize, inp: usize)
    -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    use std::arch::x86_64::*;
    let mut xq = vec![0i8; t * inp];
    let mut xs = vec![1f32; t];
    let mut cx = vec![0i32; t];
    let sign = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
    let zero = _mm512_setzero_ps();
    for r in 0..t {
        let row = x.add(r * inp);
        let mut mxv = zero;
        let mut c = 0usize;
        while c + 16 <= inp {
            let v = _mm512_loadu_ps(row.add(c));
            let a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), sign));
            mxv = _mm512_max_ps(mxv, a);
            c += 16;
        }
        let mut mx = _mm512_reduce_max_ps(mxv);
        while c < inp {
            let a = (*row.add(c)).abs();
            if a > mx { mx = a; }
            c += 1;
        }
        let (scale, inv) = if mx > 0.0 { (mx / 127.0, 127.0 / mx) } else { (1.0, 0.0) };
        xs[r] = scale;
        if inv == 0.0 { continue; }
        let vinv = _mm512_set1_ps(inv);
        let dst = xq.as_mut_ptr().add(r * inp);
        let mut sumv = _mm512_setzero_si512();
        c = 0;
        while c + 16 <= inp {
            let v = _mm512_loadu_ps(row.add(c));
            let mut q = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
            q = _mm512_max_epi32(q, _mm512_set1_epi32(-127));
            q = _mm512_min_epi32(q, _mm512_set1_epi32(127));
            sumv = _mm512_add_epi32(sumv, q);
            let b = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(dst.add(c) as *mut __m128i, b);
            c += 16;
        }
        let mut sum = _mm512_reduce_add_epi32(sumv);
        while c < inp {
            let v = (*row.add(c) * inv).round().clamp(-127.0, 127.0) as i32;
            *dst.add(c) = v as i8;
            sum += v;
            c += 1;
        }
        cx[r] = sum;
    }
    (xq, xs, cx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8a8_prepare_avx2(x: *const f32, t: usize, inp: usize)
    -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    use std::arch::x86_64::*;
    let mut xq = vec![0i8; t * inp];
    let mut xs = vec![1f32; t];
    let mut cx = vec![0i32; t];
    let sign = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
    for r in 0..t {
        let row = x.add(r * inp);
        let mut mxv = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= inp {
            let v = _mm256_loadu_ps(row.add(c));
            let a = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), sign));
            mxv = _mm256_max_ps(mxv, a);
            c += 8;
        }
        let mut mx = hsum256(mxv);
        while c < inp {
            let a = (*row.add(c)).abs();
            if a > mx { mx = a; }
            c += 1;
        }
        let (scale, inv) = if mx > 0.0 { (mx / 127.0, 127.0 / mx) } else { (1.0, 0.0) };
        xs[r] = scale;
        if inv == 0.0 { continue; }
        let vinv = _mm256_set1_ps(inv);
        let dst = xq.as_mut_ptr().add(r * inp);
        let mut sumv = _mm256_setzero_si256();
        c = 0;
        while c + 8 <= inp {
            let v = _mm256_loadu_ps(row.add(c));
            let mut q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
            q = _mm256_max_epi32(q, _mm256_set1_epi32(-127));
            q = _mm256_min_epi32(q, _mm256_set1_epi32(127));
            sumv = _mm256_add_epi32(sumv, q);
            let lo = _mm256_castsi256_si128(q);
            let hi = _mm256_extracti128_si256(q, 1);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(dst.add(c) as *mut __m128i, p8);
            c += 8;
        }
        let lo = _mm256_castsi256_si128(sumv);
        let hi = _mm256_extracti128_si256(sumv, 1);
        let s128 = _mm_add_epi32(lo, hi);
        let mut sum = _mm_cvtsi128_si32(_mm_add_epi32(s128, _mm_srli_si128(s128, 8)))
            + _mm_cvtsi128_si32(_mm_srli_si128(s128, 4));
        while c < inp {
            let v = (*row.add(c) * inv).round().clamp(-127.0, 127.0) as i32;
            *dst.add(c) = v as i8;
            sum += v;
            c += 1;
        }
        cx[r] = sum;
    }
    (xq, xs, cx)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8a8_prepare_neon(x: *const f32, t: usize, inp: usize)
    -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    use std::arch::aarch64::*;
    let mut xq = vec![0i8; t * inp];
    let mut xs = vec![1f32; t];
    let mut cx = vec![0i32; t];
    for r in 0..t {
        let row = x.add(r * inp);
        let mut mxv = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= inp {
            let a0 = vabsq_f32(vld1q_f32(row.add(c)));
            let a1 = vabsq_f32(vld1q_f32(row.add(c + 4)));
            mxv = vmaxq_f32(mxv, vmaxq_f32(a0, a1));
            c += 8;
        }
        let mut mx = vmaxvq_f32(mxv);
        while c < inp {
            let a = (*row.add(c)).abs();
            if a > mx { mx = a; }
            c += 1;
        }
        let (scale, inv) = if mx > 0.0 { (mx / 127.0, 127.0 / mx) } else { (1.0, 0.0) };
        xs[r] = scale;
        if inv == 0.0 { continue; }
        let vinv = vdupq_n_f32(inv);
        let dst = xq.as_mut_ptr().add(r * inp);
        let mut sumv = vdupq_n_s32(0);
        c = 0;
        while c + 8 <= inp {
            let v0 = vmulq_f32(vld1q_f32(row.add(c)), vinv);
            let v1 = vmulq_f32(vld1q_f32(row.add(c + 4)), vinv);
            let q0 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(v0), vdupq_n_s32(127)), vdupq_n_s32(-127));
            let q1 = vmaxq_s32(vminq_s32(vcvtnq_s32_f32(v1), vdupq_n_s32(127)), vdupq_n_s32(-127));
            sumv = vaddq_s32(sumv, vaddq_s32(q0, q1));
            let p16 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let p8 = vmovn_s16(p16);
            vst1_s8(dst.add(c), p8);
            c += 8;
        }
        let mut sum = vaddvq_s32(sumv);
        while c < inp {
            let v = (*row.add(c) * inv).round().clamp(-127.0, 127.0) as i32;
            *dst.add(c) = v as i8;
            sum += v;
            c += 1;
        }
        cx[r] = sum;
    }
    (xq, xs, cx)
}

/// Per-row activation quantization: x [t][inp] f32 -> xq [t][inp] i8,
/// xs[t] = max_abs/127, cx[t] = sum_i xq (for the u8/i8 VNNI offset trick).
fn q8a8_prepare(x: &[f32], t: usize, inp: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    match q8_kernel_mode() {
        #[cfg(target_arch = "x86_64")]
        3 => unsafe { q8a8_prepare_avx512(x.as_ptr(), t, inp) },
        #[cfg(target_arch = "x86_64")]
        2 => unsafe { q8a8_prepare_avx2(x.as_ptr(), t, inp) },
        #[cfg(target_arch = "aarch64")]
        4 => unsafe { q8a8_prepare_neon(x.as_ptr(), t, inp) },
        _ => q8a8_prepare_scalar(x, t, inp),
    }
}

fn q8a8_prepare_scalar(x: &[f32], t: usize, inp: usize) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
    let mut xq = vec![0i8; t * inp];
    let mut xs = vec![1f32; t];
    let mut cx = vec![0i32; t];
    for r in 0..t {
        let row = &x[r * inp..(r + 1) * inp];
        let mut mx = 0f32;
        for &v in row {
            let a = v.abs();
            if a > mx { mx = a; }
        }
        let (scale, inv) = if mx > 0.0 { (mx / 127.0, 127.0 / mx) } else { (1.0, 0.0) };
        xs[r] = scale;
        let out = &mut xq[r * inp..(r + 1) * inp];
        let mut sum = 0i32;
        if inv != 0.0 {
            for i in 0..inp {
                let q = (row[i] * inv).round().clamp(-127.0, 127.0) as i32;
                out[i] = q as i8;
                sum += q;
            }
        }
        cx[r] = sum;
    }
    (xq, xs, cx)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn q8a8_rows_avx512(
    xq: *const i8, xs: *const f32, cx: *const i32,
    q: *const i8, scales: *const f32, bias: *const f32,
    t: usize, inp: usize, co0: usize, rows: usize,
    y: *mut f32, y_stride: usize,
) {
    use std::arch::x86_64::*;
    let flip = _mm512_set1_epi8(-128i8);
    let mut r = 0usize;
    while r + 4 <= rows {
        let co = co0 + r;
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            // 4 output rows × 4 frames; each vpdpbusd does 64 int8 MACs.
            let mut acc = [[_mm512_setzero_si512(); 4]; 4];
            let mut ci = 0usize;
            while ci + 64 <= inp {
                let mut wv = [_mm512_setzero_si512(); 4];
                for j in 0..4 {
                    let p = q.add((co + j) * inp + ci) as *const __m512i;
                    wv[j] = _mm512_xor_si512(_mm512_loadu_si512(p), flip);
                }
                let mut xv = [_mm512_setzero_si512(); 4];
                for f in 0..4 {
                    let p = xq.add((t0 + f) * inp + ci) as *const __m512i;
                    xv[f] = _mm512_loadu_si512(p);
                }
                for j in 0..4 {
                    for f in 0..4 {
                        acc[j][f] = _mm512_dpbusd_epi32(acc[j][f], wv[j], xv[f]);
                    }
                }
                ci += 64;
            }
            let sc = _mm_loadu_ps(scales.add(co));
            let bv = _mm_loadu_ps(bias.add(co));
            for f in 0..4 {
                let corr = 128 * *cx.add(t0 + f);
                let mut dots = [0i32; 4];
                for j in 0..4 {
                    let mut d = _mm512_reduce_add_epi32(acc[j][f]) - corr;
                    if ci < inp {
                        for k in ci..inp {
                            d += (*q.add((co + j) * inp + k) as i32)
                                * (*xq.add((t0 + f) * inp + k) as i32);
                        }
                    }
                    dots[j] = d;
                }
                let dv = _mm_cvtepi32_ps(_mm_loadu_si128(dots.as_ptr() as *const __m128i));
                let sf = _mm_set1_ps(*xs.add(t0 + f));
                let res = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dv, sc), sf), bv);
                _mm_storeu_ps(y.add((t0 + f) * y_stride + co), res);
            }
            t0 += 4;
        }
        while t0 < t {
            let mut acc = [_mm512_setzero_si512(); 4];
            let mut ci = 0usize;
            while ci + 64 <= inp {
                let xv = _mm512_loadu_si512(xq.add(t0 * inp + ci) as *const __m512i);
                for j in 0..4 {
                    let wv = _mm512_xor_si512(
                        _mm512_loadu_si512(q.add((co + j) * inp + ci) as *const __m512i), flip);
                    acc[j] = _mm512_dpbusd_epi32(acc[j], wv, xv);
                }
                ci += 64;
            }
            let corr = 128 * *cx.add(t0);
            let mut dots = [0i32; 4];
            for j in 0..4 {
                let mut d = _mm512_reduce_add_epi32(acc[j]) - corr;
                if ci < inp {
                    for k in ci..inp {
                        d += (*q.add((co + j) * inp + k) as i32)
                            * (*xq.add(t0 * inp + k) as i32);
                    }
                }
                dots[j] = d;
            }
            let sc = _mm_loadu_ps(scales.add(co));
            let bv = _mm_loadu_ps(bias.add(co));
            let dv = _mm_cvtepi32_ps(_mm_loadu_si128(dots.as_ptr() as *const __m128i));
            let sf = _mm_set1_ps(*xs.add(t0));
            let res = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dv, sc), sf), bv);
            _mm_storeu_ps(y.add(t0 * y_stride + co), res);
            t0 += 1;
        }
        r += 4;
    }
    while r < rows {
        let co = co0 + r;
        for ti in 0..t {
            let mut d = *bias.add(co);
            let sc = *scales.add(co) * *xs.add(ti);
            let mut acc = 0i32;
            for k in 0..inp {
                acc += (*q.add(co * inp + k) as i32) * (*xq.add(ti * inp + k) as i32);
            }
            d += sc * acc as f32;
            *y.add(ti * y_stride + co) = d;
        }
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q8a8_rows_neon(
    xq: *const i8, xs: *const f32,
    q: *const i8, scales: *const f32, bias: *const f32,
    t: usize, inp: usize, co0: usize, rows: usize,
    y: *mut f32, y_stride: usize,
) {
    use std::arch::aarch64::*;
    let mut r = 0usize;
    while r + 4 <= rows {
        let co = co0 + r;
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            let mut ci = 0usize;
            while ci + 16 <= inp {
                let mut xv = [vdupq_n_s8(0); 4];
                for f in 0..4 {
                    xv[f] = vld1q_s8(xq.add((t0 + f) * inp + ci));
                }
                for j in 0..4 {
                    let wv = vld1q_s8(q.add((co + j) * inp + ci));
                    for f in 0..4 {
                        acc[j][f] = vdotq_s32(acc[j][f], wv, xv[f]);
                    }
                }
                ci += 16;
            }
            for f in 0..4 {
                let sf = *xs.add(t0 + f);
                for j in 0..4 {
                    let mut d = vaddvq_s32(acc[j][f]);
                    if ci < inp {
                        for k in ci..inp {
                            d += (*q.add((co + j) * inp + k) as i32)
                                * (*xq.add((t0 + f) * inp + k) as i32);
                        }
                    }
                    *y.add((t0 + f) * y_stride + co + j) =
                        *bias.add(co + j) + *scales.add(co + j) * sf * d as f32;
                }
            }
            t0 += 4;
        }
        while t0 < t {
            let mut acc = [vdupq_n_s32(0); 4];
            let mut ci = 0usize;
            while ci + 16 <= inp {
                let xv = vld1q_s8(xq.add(t0 * inp + ci));
                for j in 0..4 {
                    let wv = vld1q_s8(q.add((co + j) * inp + ci));
                    acc[j] = vdotq_s32(acc[j], wv, xv);
                }
                ci += 16;
            }
            let sf = *xs.add(t0);
            for j in 0..4 {
                let mut d = vaddvq_s32(acc[j]);
                if ci < inp {
                    for k in ci..inp {
                        d += (*q.add((co + j) * inp + k) as i32)
                            * (*xq.add(t0 * inp + k) as i32);
                    }
                }
                *y.add(t0 * y_stride + co + j) =
                    *bias.add(co + j) + *scales.add(co + j) * sf * d as f32;
            }
            t0 += 1;
        }
        r += 4;
    }
    while r < rows {
        let co = co0 + r;
        for ti in 0..t {
            let mut acc = 0i32;
            for k in 0..inp {
                acc += (*q.add(co * inp + k) as i32) * (*xq.add(ti * inp + k) as i32);
            }
            *y.add(ti * y_stride + co) =
                *bias.add(co) + *scales.add(co) * *xs.add(ti) * acc as f32;
        }
        r += 1;
    }
}

unsafe fn q8a8_rows_scalar(
    xq: *const i8, xs: *const f32,
    q: *const i8, scales: *const f32, bias: *const f32,
    t: usize, inp: usize, co0: usize, rows: usize,
    y: *mut f32, y_stride: usize,
) {
    for r in 0..rows {
        let co = co0 + r;
        for ti in 0..t {
            let mut acc = 0i32;
            for k in 0..inp {
                acc += (*q.add(co * inp + k) as i32) * (*xq.add(ti * inp + k) as i32);
            }
            *y.add(ti * y_stride + co) =
                *bias.add(co) + *scales.add(co) * *xs.add(ti) * acc as f32;
        }
    }
}

#[derive(Clone, Copy)]
struct A8Ptrs {
    xq: *const i8, xs: *const f32, cx: *const i32,
    q: *const i8, scales: *const f32, bias: *const f32,
    y: *mut f32,
}
unsafe impl Sync for A8Ptrs {}
unsafe impl Send for A8Ptrs {}

unsafe fn q8a8_run(p: A8Ptrs, t: usize, inp: usize, c0: usize, cn: usize, out_pad: usize) {
    q8a8_dispatch(p.xq, p.xs, p.cx, p.q, p.scales, p.bias, t, inp, c0, cn, p.y, out_pad);
}

unsafe fn q8a8_dispatch(
    xq: *const i8, xs: *const f32, cx: *const i32,
    q: *const i8, scales: *const f32, bias: *const f32,
    t: usize, inp: usize, co0: usize, rows: usize,
    y: *mut f32, y_stride: usize,
) {
    match q8a8_mode() {
        #[cfg(target_arch = "x86_64")]
        1 => q8a8_rows_avx512(xq, xs, cx, q, scales, bias, t, inp, co0, rows, y, y_stride),
        #[cfg(target_arch = "aarch64")]
        2 => q8a8_rows_neon(xq, xs, q, scales, bias, t, inp, co0, rows, y, y_stride),
        _ => q8a8_rows_scalar(xq, xs, q, scales, bias, t, inp, co0, rows, y, y_stride),
    }
}

fn q8_dot4(xp: *const f32, stride: usize, qp: *const i8, n: usize, out: &mut [f32; 4]) {
    match q8_kernel_mode() {
        #[cfg(target_arch = "x86_64")]
        2 => unsafe { q8_dot4_avx2(xp, stride, qp, n, out) },
        #[cfg(target_arch = "x86_64")]
        3 => unsafe { q8_dot4_avx512(xp, stride, qp, n, out) },
        #[cfg(target_arch = "aarch64")]
        4 => unsafe { q8_dot4_neon(xp, stride, qp, n, out) },
        _ => q8_dot4_scalar(xp, stride, qp, n, out),
    }
}

unsafe fn q8_tail_scalar(
    xp: *const f32, inp: usize, rn: usize, qt: *const i8, out: usize,
    o0: usize, cnt: usize, scales: *const f32, bias: *const f32,
    dst: *mut f32, dst_stride: usize,
) {
    for jj in 0..cnt {
        let o = o0 + jj;
        let sc = *scales.add(o);
        let bv = if bias.is_null() { 0.0 } else { *bias.add(o) };
        for r in 0..rn {
            let xr = xp.add(r * inp);
            let mut acc = 0f32;
            for i in 0..inp {
                acc += *xr.add(i) * (*qt.add(i * out + o) as f32);
            }
            *dst.add(r * dst_stride + jj) = acc * sc + bv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q8_tile16_avx512<const RN: usize>(
    xp: *const f32, inp: usize, qt: *const i8, out: usize, o0: usize,
    scales: *const f32, bias: *const f32, dst: *mut f32, dst_stride: usize,
) {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_ps(); RN];
    let mut i = 0usize;
    while i < inp {
        let qv = _mm_loadu_si128(qt.add(i * out + o0) as *const __m128i);
        let w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(qv));
        for r in 0..RN {
            let xv = _mm512_set1_ps(*xp.add(r * inp + i));
            acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
        }
        i += 1;
    }
    let sc = _mm512_loadu_ps(scales.add(o0));
    let bv = if bias.is_null() { _mm512_setzero_ps() } else { _mm512_loadu_ps(bias.add(o0)) };
    for r in 0..RN {
        let v = _mm512_add_ps(_mm512_mul_ps(acc[r], sc), bv);
        _mm512_storeu_ps(dst.add(r * dst_stride), v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q8_block_avx512(
    xp: *const f32, inp: usize, rn: usize, qt: *const i8, out: usize,
    c0: usize, cn: usize, scales: *const f32, bias: *const f32,
    dst: *mut f32, dst_stride: usize,
) {
    let mut j = 0usize;
    while j + 16 <= cn {
        let o0 = c0 + j;
        match rn {
            1 => q8_tile16_avx512::<1>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            2 => q8_tile16_avx512::<2>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            3 => q8_tile16_avx512::<3>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            4 => q8_tile16_avx512::<4>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            5 => q8_tile16_avx512::<5>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            6 => q8_tile16_avx512::<6>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            7 => q8_tile16_avx512::<7>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            _ => q8_tile16_avx512::<8>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
        }
        j += 16;
    }
    if j < cn {
        q8_tail_scalar(xp, inp, rn, qt, out, c0 + j, cn - j, scales, bias, dst.add(j), dst_stride);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_tile16_avx2<const RN: usize>(
    xp: *const f32, inp: usize, qt: *const i8, out: usize, o0: usize,
    scales: *const f32, bias: *const f32, dst: *mut f32, dst_stride: usize,
) {
    use std::arch::x86_64::*;
    let mut lo = [_mm256_setzero_ps(); RN];
    let mut hi = [_mm256_setzero_ps(); RN];
    let mut i = 0usize;
    while i < inp {
        let qv = _mm_loadu_si128(qt.add(i * out + o0) as *const __m128i);
        let wlo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qv));
        let whi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qv, 8)));
        for r in 0..RN {
            let xv = _mm256_set1_ps(*xp.add(r * inp + i));
            lo[r] = _mm256_fmadd_ps(xv, wlo, lo[r]);
            hi[r] = _mm256_fmadd_ps(xv, whi, hi[r]);
        }
        i += 1;
    }
    let sclo = _mm256_loadu_ps(scales.add(o0));
    let schi = _mm256_loadu_ps(scales.add(o0 + 8));
    let (blo, bhi) = if bias.is_null() {
        (_mm256_setzero_ps(), _mm256_setzero_ps())
    } else {
        (_mm256_loadu_ps(bias.add(o0)), _mm256_loadu_ps(bias.add(o0 + 8)))
    };
    for r in 0..RN {
        let vlo = _mm256_add_ps(_mm256_mul_ps(lo[r], sclo), blo);
        let vhi = _mm256_add_ps(_mm256_mul_ps(hi[r], schi), bhi);
        _mm256_storeu_ps(dst.add(r * dst_stride), vlo);
        _mm256_storeu_ps(dst.add(r * dst_stride + 8), vhi);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_block_avx2(
    xp: *const f32, inp: usize, rn: usize, qt: *const i8, out: usize,
    c0: usize, cn: usize, scales: *const f32, bias: *const f32,
    dst: *mut f32, dst_stride: usize,
) {
    let mut j = 0usize;
    while j + 16 <= cn {
        let o0 = c0 + j;
        match rn {
            1 => q8_tile16_avx2::<1>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            2 => q8_tile16_avx2::<2>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            3 => q8_tile16_avx2::<3>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            _ => q8_tile16_avx2::<4>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
        }
        j += 16;
    }
    if j < cn {
        q8_tail_scalar(xp, inp, rn, qt, out, c0 + j, cn - j, scales, bias, dst.add(j), dst_stride);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8_tile8_neon<const RN: usize>(
    xp: *const f32, inp: usize, qt: *const i8, out: usize, o0: usize,
    scales: *const f32, bias: *const f32, dst: *mut f32, dst_stride: usize,
) {
    use std::arch::aarch64::*;
    let mut lo = [vdupq_n_f32(0.0); RN];
    let mut hi = [vdupq_n_f32(0.0); RN];
    let mut i = 0usize;
    while i < inp {
        let q8 = vld1_s8(qt.add(i * out + o0));
        let q16 = vmovl_s8(q8);
        let wlo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        let whi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
        for r in 0..RN {
            let xv = vdupq_n_f32(*xp.add(r * inp + i));
            lo[r] = vfmaq_f32(lo[r], xv, wlo);
            hi[r] = vfmaq_f32(hi[r], xv, whi);
        }
        i += 1;
    }
    let sclo = vld1q_f32(scales.add(o0));
    let schi = vld1q_f32(scales.add(o0 + 4));
    let (blo, bhi) = if bias.is_null() {
        (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
    } else {
        (vld1q_f32(bias.add(o0)), vld1q_f32(bias.add(o0 + 4)))
    };
    for r in 0..RN {
        let vlo = vaddq_f32(vmulq_f32(lo[r], sclo), blo);
        let vhi = vaddq_f32(vmulq_f32(hi[r], schi), bhi);
        vst1q_f32(dst.add(r * dst_stride), vlo);
        vst1q_f32(dst.add(r * dst_stride + 4), vhi);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn q8_block_neon(
    xp: *const f32, inp: usize, rn: usize, qt: *const i8, out: usize,
    c0: usize, cn: usize, scales: *const f32, bias: *const f32,
    dst: *mut f32, dst_stride: usize,
) {
    let mut j = 0usize;
    while j + 8 <= cn {
        let o0 = c0 + j;
        match rn {
            1 => q8_tile8_neon::<1>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            2 => q8_tile8_neon::<2>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            3 => q8_tile8_neon::<3>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            4 => q8_tile8_neon::<4>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            5 => q8_tile8_neon::<5>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            6 => q8_tile8_neon::<6>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            7 => q8_tile8_neon::<7>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
            _ => q8_tile8_neon::<8>(xp, inp, qt, out, o0, scales, bias, dst.add(j), dst_stride),
        }
        j += 8;
    }
    if j < cn {
        q8_tail_scalar(xp, inp, rn, qt, out, c0 + j, cn - j, scales, bias, dst.add(j), dst_stride);
    }
}

unsafe fn q8_block_dispatch(
    xp: *const f32, inp: usize, rn: usize, qt: *const i8, out: usize,
    c0: usize, cn: usize, scales: *const f32, bias: *const f32,
    dst: *mut f32, dst_stride: usize,
) {
    match q8_kernel_mode() {
        #[cfg(target_arch = "x86_64")]
        2 => q8_block_avx2(xp, inp, rn, qt, out, c0, cn, scales, bias, dst, dst_stride),
        #[cfg(target_arch = "x86_64")]
        3 => q8_block_avx512(xp, inp, rn, qt, out, c0, cn, scales, bias, dst, dst_stride),
        #[cfg(target_arch = "aarch64")]
        4 => q8_block_neon(xp, inp, rn, qt, out, c0, cn, scales, bias, dst, dst_stride),
        _ => q8_tail_scalar(xp, inp, rn, qt, out, c0, cn, scales, bias, dst, dst_stride),
    }
}

// Optional stage profiler (M2_PROF_STAGE=1): microseconds cumulative, printed
// at the end of tokenize; zero cost when disabled.
const PROF_N: usize = 12;
static PROF: [std::sync::atomic::AtomicU64; PROF_N] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PROF_N];

#[inline]
fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("M2_PROF_STAGE").is_ok())
}

#[inline]
fn prof_t0() -> Option<crate::time::Instant> {
    if prof_on() { Some(crate::time::Instant::now()) } else { None }
}

#[inline]
fn prof_add(slot: usize, t0: Option<crate::time::Instant>) {
    if let Some(t) = t0 {
        PROF[slot].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn prof_snap() -> [u64; PROF_N] {
    let mut a = [0u64; PROF_N];
    for i in 0..PROF_N {
        a[i] = PROF[i].load(std::sync::atomic::Ordering::Relaxed);
    }
    a
}

#[derive(Clone, Copy)]
struct A32Ptrs { x: *const f32, w: *const f32, b: *const f32, y: *mut f32 }
unsafe impl Sync for A32Ptrs {}
unsafe impl Send for A32Ptrs {}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn f32_rows_avx512(p: A32Ptrs, t: usize, inp: usize, out: usize,
                          c0: usize, cn: usize, y_stride: usize) {
    use std::arch::x86_64::*;
    let cend = c0 + cn;
    macro_rules! bias512 {
        ($c:expr) => {
            if p.b.is_null() { _mm512_setzero_ps() } else { _mm512_loadu_ps(p.b.add($c)) }
        };
    }
    let mut c = c0;
    while c + 32 <= cend {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut a0 = [_mm512_setzero_ps(); 4];
            let mut a1 = [_mm512_setzero_ps(); 4];
            for i in 0..inp {
                let w0 = _mm512_loadu_ps(p.w.add(i * out + c));
                let w1 = _mm512_loadu_ps(p.w.add(i * out + c + 16));
                for r in 0..4 {
                    let xv = _mm512_set1_ps(*p.x.add((t0 + r) * inp + i));
                    a0[r] = _mm512_fmadd_ps(xv, w0, a0[r]);
                    a1[r] = _mm512_fmadd_ps(xv, w1, a1[r]);
                }
            }
            let b0 = bias512!(c);
            let b1 = bias512!(c + 16);
            for r in 0..4 {
                _mm512_storeu_ps(p.y.add((t0 + r) * y_stride + c), _mm512_add_ps(a0[r], b0));
                _mm512_storeu_ps(p.y.add((t0 + r) * y_stride + c + 16), _mm512_add_ps(a1[r], b1));
            }
            t0 += 4;
        }
        while t0 < t {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for i in 0..inp {
                let w0 = _mm512_loadu_ps(p.w.add(i * out + c));
                let w1 = _mm512_loadu_ps(p.w.add(i * out + c + 16));
                let xv = _mm512_set1_ps(*p.x.add(t0 * inp + i));
                a0 = _mm512_fmadd_ps(xv, w0, a0);
                a1 = _mm512_fmadd_ps(xv, w1, a1);
            }
            _mm512_storeu_ps(p.y.add(t0 * y_stride + c), _mm512_add_ps(a0, bias512!(c)));
            _mm512_storeu_ps(p.y.add(t0 * y_stride + c + 16), _mm512_add_ps(a1, bias512!(c + 16)));
            t0 += 1;
        }
        c += 32;
    }
    while c + 16 <= cend {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut a = [_mm512_setzero_ps(); 4];
            for i in 0..inp {
                let w0 = _mm512_loadu_ps(p.w.add(i * out + c));
                for r in 0..4 {
                    let xv = _mm512_set1_ps(*p.x.add((t0 + r) * inp + i));
                    a[r] = _mm512_fmadd_ps(xv, w0, a[r]);
                }
            }
            let b0 = bias512!(c);
            for r in 0..4 {
                _mm512_storeu_ps(p.y.add((t0 + r) * y_stride + c), _mm512_add_ps(a[r], b0));
            }
            t0 += 4;
        }
        while t0 < t {
            let mut a = _mm512_setzero_ps();
            for i in 0..inp {
                let w0 = _mm512_loadu_ps(p.w.add(i * out + c));
                let xv = _mm512_set1_ps(*p.x.add(t0 * inp + i));
                a = _mm512_fmadd_ps(xv, w0, a);
            }
            _mm512_storeu_ps(p.y.add(t0 * y_stride + c), _mm512_add_ps(a, bias512!(c)));
            t0 += 1;
        }
        c += 16;
    }
    while c < cend {
        let bv = if p.b.is_null() { 0f32 } else { *p.b.add(c) };
        for ti in 0..t {
            let mut acc = bv;
            for i in 0..inp {
                acc += *p.x.add(ti * inp + i) * *p.w.add(i * out + c);
            }
            *p.y.add(ti * y_stride + c) = acc;
        }
        c += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_rows_avx2(p: A32Ptrs, t: usize, inp: usize, out: usize,
                        c0: usize, cn: usize, y_stride: usize) {
    use std::arch::x86_64::*;
    let cend = c0 + cn;
    macro_rules! bias256 {
        ($c:expr) => {
            if p.b.is_null() { _mm256_setzero_ps() } else { _mm256_loadu_ps(p.b.add($c)) }
        };
    }
    let mut c = c0;
    while c + 16 <= cend {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut a0 = [_mm256_setzero_ps(); 4];
            let mut a1 = [_mm256_setzero_ps(); 4];
            for i in 0..inp {
                let w0 = _mm256_loadu_ps(p.w.add(i * out + c));
                let w1 = _mm256_loadu_ps(p.w.add(i * out + c + 8));
                for r in 0..4 {
                    let xv = _mm256_set1_ps(*p.x.add((t0 + r) * inp + i));
                    a0[r] = _mm256_fmadd_ps(xv, w0, a0[r]);
                    a1[r] = _mm256_fmadd_ps(xv, w1, a1[r]);
                }
            }
            let b0 = bias256!(c);
            let b1 = bias256!(c + 8);
            for r in 0..4 {
                _mm256_storeu_ps(p.y.add((t0 + r) * y_stride + c), _mm256_add_ps(a0[r], b0));
                _mm256_storeu_ps(p.y.add((t0 + r) * y_stride + c + 8), _mm256_add_ps(a1[r], b1));
            }
            t0 += 4;
        }
        while t0 < t {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            for i in 0..inp {
                let w0 = _mm256_loadu_ps(p.w.add(i * out + c));
                let w1 = _mm256_loadu_ps(p.w.add(i * out + c + 8));
                let xv = _mm256_set1_ps(*p.x.add(t0 * inp + i));
                a0 = _mm256_fmadd_ps(xv, w0, a0);
                a1 = _mm256_fmadd_ps(xv, w1, a1);
            }
            _mm256_storeu_ps(p.y.add(t0 * y_stride + c), _mm256_add_ps(a0, bias256!(c)));
            _mm256_storeu_ps(p.y.add(t0 * y_stride + c + 8), _mm256_add_ps(a1, bias256!(c + 8)));
            t0 += 1;
        }
        c += 16;
    }
    while c + 8 <= cend {
        for ti in 0..t {
            let mut a = _mm256_setzero_ps();
            for i in 0..inp {
                let w0 = _mm256_loadu_ps(p.w.add(i * out + c));
                let xv = _mm256_set1_ps(*p.x.add(ti * inp + i));
                a = _mm256_fmadd_ps(xv, w0, a);
            }
            _mm256_storeu_ps(p.y.add(ti * y_stride + c), _mm256_add_ps(a, bias256!(c)));
        }
        c += 8;
    }
    while c < cend {
        let bv = if p.b.is_null() { 0f32 } else { *p.b.add(c) };
        for ti in 0..t {
            let mut acc = bv;
            for i in 0..inp {
                acc += *p.x.add(ti * inp + i) * *p.w.add(i * out + c);
            }
            *p.y.add(ti * y_stride + c) = acc;
        }
        c += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn f32_rows_neon(p: A32Ptrs, t: usize, inp: usize, out: usize,
                        c0: usize, cn: usize, y_stride: usize) {
    use std::arch::aarch64::*;
    let cend = c0 + cn;
    macro_rules! bias128 {
        ($c:expr) => {
            if p.b.is_null() { vdupq_n_f32(0.0) } else { vld1q_f32(p.b.add($c)) }
        };
    }
    let mut c = c0;
    while c + 16 <= cend {
        let mut t0 = 0usize;
        while t0 + 4 <= t {
            let mut a = [[vdupq_n_f32(0.0); 4]; 4]; // [col vec][frame]
            for i in 0..inp {
                let w = [
                    vld1q_f32(p.w.add(i * out + c)),
                    vld1q_f32(p.w.add(i * out + c + 4)),
                    vld1q_f32(p.w.add(i * out + c + 8)),
                    vld1q_f32(p.w.add(i * out + c + 12)),
                ];
                for r in 0..4 {
                    let xv = vdupq_n_f32(*p.x.add((t0 + r) * inp + i));
                    for cv in 0..4 {
                        a[cv][r] = vfmaq_f32(a[cv][r], xv, w[cv]);
                    }
                }
            }
            for cv in 0..4 {
                let bv = bias128!(c + cv * 4);
                for r in 0..4 {
                    vst1q_f32(p.y.add((t0 + r) * y_stride + c + cv * 4), vaddq_f32(a[cv][r], bv));
                }
            }
            t0 += 4;
        }
        while t0 < t {
            let mut a = [vdupq_n_f32(0.0); 4];
            for i in 0..inp {
                let xv = vdupq_n_f32(*p.x.add(t0 * inp + i));
                for cv in 0..4 {
                    let w = vld1q_f32(p.w.add(i * out + c + cv * 4));
                    a[cv] = vfmaq_f32(a[cv], xv, w);
                }
            }
            for cv in 0..4 {
                vst1q_f32(p.y.add(t0 * y_stride + c + cv * 4),
                          vaddq_f32(a[cv], bias128!(c + cv * 4)));
            }
            t0 += 1;
        }
        c += 16;
    }
    while c + 4 <= cend {
        for ti in 0..t {
            let mut a = vdupq_n_f32(0.0);
            for i in 0..inp {
                let w = vld1q_f32(p.w.add(i * out + c));
                a = vfmaq_f32(a, vdupq_n_f32(*p.x.add(ti * inp + i)), w);
            }
            vst1q_f32(p.y.add(ti * y_stride + c), vaddq_f32(a, bias128!(c)));
        }
        c += 4;
    }
    while c < cend {
        let bv = if p.b.is_null() { 0f32 } else { *p.b.add(c) };
        for ti in 0..t {
            let mut acc = bv;
            for i in 0..inp {
                acc += *p.x.add(ti * inp + i) * *p.w.add(i * out + c);
            }
            *p.y.add(ti * y_stride + c) = acc;
        }
        c += 1;
    }
}

unsafe fn f32_rows_scalar(p: A32Ptrs, t: usize, inp: usize, out: usize,
                          c0: usize, cn: usize, y_stride: usize) {
    for c in c0..c0 + cn {
        let bv = if p.b.is_null() { 0f32 } else { *p.b.add(c) };
        for ti in 0..t {
            let mut acc = bv;
            for i in 0..inp {
                acc += *p.x.add(ti * inp + i) * *p.w.add(i * out + c);
            }
            *p.y.add(ti * y_stride + c) = acc;
        }
    }
}

unsafe fn f32_dispatch(p: A32Ptrs, t: usize, inp: usize, out: usize,
                       c0: usize, cn: usize, y_stride: usize) {
    match q8_kernel_mode() {
        #[cfg(target_arch = "x86_64")]
        3 => f32_rows_avx512(p, t, inp, out, c0, cn, y_stride),
        #[cfg(target_arch = "x86_64")]
        2 => f32_rows_avx2(p, t, inp, out, c0, cn, y_stride),
        #[cfg(target_arch = "aarch64")]
        4 => f32_rows_neon(p, t, inp, out, c0, cn, y_stride),
        _ => f32_rows_scalar(p, t, inp, out, c0, cn, y_stride),
    }
}

impl Dense {
    fn new(raw: TensorData, b: Option<Vec<f32>>, out: usize, inp: usize) -> Self {
        let w = match raw {
            TensorData::F32(mut raw) => {
                assert_eq!(raw.len(), out * inp);
                // torch [out][in] -> [in][out]
                let mut w = vec![0f32; inp * out];
                for o in 0..out {
                    for i in 0..inp {
                        w[i * out + o] = raw[o * inp + i];
                    }
                }
                raw.clear();
                DenseW::F32(w)
            }
            TensorData::Q8 { rows, q, scales } => {
                assert_eq!(rows, out, "q8 rows");
                assert_eq!(q.len(), out * inp, "q8 numel");
                assert_eq!(scales.len(), out, "q8 scales");
                if q8a8_mode() != 0 && inp % 16 == 0 {
                    // W8A8 fast path keeps torch [out][inp] row-major layout;
                    // pad rows to a multiple of 4 so 4x4 tiles never need tails.
                    let out_pad = (out + 3) & !3;
                    if out_pad == out {
                        DenseW::Q8A8 { q, scales, out_pad }
                    } else {
                        let mut qp = vec![0i8; out_pad * inp];
                        qp[..out * inp].copy_from_slice(&q);
                        let mut sc = vec![1f32; out_pad];
                        sc[..out].copy_from_slice(&scales);
                        DenseW::Q8A8 { q: qp, scales: sc, out_pad }
                    }
                } else {
                    // Export stores [out][inp]; transpose once at load so the
                    // fallback W8A32 kernels read 16 contiguous output weights.
                    let mut qt = vec![0i8; inp * out];
                    for o in 0..out {
                        let src = &q[o * inp..(o + 1) * inp];
                        for i in 0..inp {
                            qt[i * out + o] = src[i];
                        }
                    }
                    let _ = rows;
                    DenseW::Q8 { qt, scales }
                }
            }
        };
        let mut b = b.unwrap_or_default();
        if let DenseW::Q8A8 { out_pad, .. } = &w {
            if b.is_empty() {
                b = vec![0f32; *out_pad];
            } else if b.len() < *out_pad {
                b.resize(*out_pad, 0.0);
            }
        }
        Self { inp, out, w, b }
    }

    fn forward_f32_f32(&self, x: &[f32], t: usize, w: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; t * self.out];
        let inp = self.inp;
        let out = self.out;
        let macs = t * inp * out;
        if macs < 150_000 {
            let axpy = axpy_fn();
            for r in 0..t {
                let dst = &mut y[r * out..(r + 1) * out];
                if self.b.len() == out {
                    dst.copy_from_slice(&self.b);
                }
                let src = &x[r * inp..(r + 1) * inp];
                for i in 0..inp {
                    let a = src[i];
                    if a != 0.0 {
                        axpy(a, &w[i * out..(i + 1) * out], dst);
                    }
                }
            }
            return y;
        }
        // 完整前端（FP32）纯 SIMD：按输出列分块，每块对全部时间帧做
        // 4 帧 × 多列向量外积累加（权重每行只读一次，4 帧复用）。
        let mode = q8_kernel_mode();
        let tile_w = match mode {
            3 => 32usize,          // AVX512
            4 => 16usize,          // NEON
            _ if mode == 2 => 16usize, // AVX2
            _ => 4usize,
        };
        let nt = rayon::current_num_threads().max(1);
        let groups = (out + tile_w - 1) / tile_w;
        let tile_groups = if nt <= 1 { groups } else { groups.div_ceil(nt * 3).max(1) };
        let col_tile = (tile_groups * tile_w).max(tile_w);
        let bptr: *const f32 = if self.b.len() == out { self.b.as_ptr() } else { std::ptr::null() };
        let ptrs = A32Ptrs { x: x.as_ptr(), w: w.as_ptr(), b: bptr, y: y.as_mut_ptr() };
        let td = prof_t0();
        if nt > 1 && col_tile < out {
            use rayon::prelude::*;
            let ranges: Vec<(usize, usize)> = (0..out).step_by(col_tile)
                .map(|c0| (c0, col_tile.min(out - c0))).collect();
            ranges.par_iter().for_each(move |&(c0, cn)| unsafe {
                let p = ptrs;
                f32_dispatch(p, t, inp, out, c0, cn, out);
            });
        } else {
            unsafe { f32_dispatch(ptrs, t, inp, out, 0, out, out); }
        }
        prof_add(2, td);
        y
    }

    fn forward_q8(&self, x: &[f32], t: usize, qt: &[i8], scales: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; t * self.out];
        let inp = self.inp;
        let out = self.out;
        let macs = t * inp * out;
        // AVX512 / NEON have enough registers to reuse a 16/8-wide weight
        // tile across 8 time rows at once (halves weight traffic vs 4 rows).
        let max_rblk = if q8_kernel_mode() >= 3 { 8 } else { 4 };
        let rblk = if t <= max_rblk { t.max(1) } else { max_rblk };
        let oc = 128usize.min(out.max(1));
        let mut blocks: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut r0 = 0usize;
        while r0 < t {
            let rn = rblk.min(t - r0);
            let mut c0 = 0usize;
            while c0 < out {
                let cn = oc.min(out - c0);
                blocks.push((r0, rn, c0, cn));
                c0 += cn;
            }
            r0 += rn;
        }
        let bias: &[f32] = if self.b.len() == out { &self.b } else { &[] };
        let compute = |r0: usize, rn: usize, c0: usize, cn: usize| -> (usize, usize, usize, Vec<f32>) {
            let mut dst = vec![0f32; rn * cn];
            unsafe {
                q8_block_dispatch(
                    x.as_ptr().add(r0 * inp), inp, rn, qt.as_ptr(), out,
                    c0, cn, scales.as_ptr(),
                    if bias.is_empty() { std::ptr::null() } else { bias.as_ptr() },
                    dst.as_mut_ptr(), cn,
                );
            }
            (r0, c0, rn, dst)
        };
        let results: Vec<(usize, usize, usize, Vec<f32>)> = if blocks.len() > 1 && macs >= 150_000 {
            use rayon::prelude::*;
            blocks.par_iter().map(|&(r0, rn, c0, cn)| compute(r0, rn, c0, cn)).collect()
        } else {
            blocks.iter().map(|&(r0, rn, c0, cn)| compute(r0, rn, c0, cn)).collect()
        };
        for (r0, c0, rn, dst) in results {
            let cn = dst.len() / rn.max(1);
            for r in 0..rn {
                y[(r0 + r) * out + c0..(r0 + r) * out + c0 + cn]
                    .copy_from_slice(&dst[r * cn..(r + 1) * cn]);
            }
        }
        y
    }

    fn forward_q8a8(&self, x: &[f32], t: usize, q: &[i8], scales: &[f32], out_pad: usize) -> Vec<f32> {
        let inp = self.inp;
        let out = self.out;
        let tp = prof_t0();
        let (xq, xs, cx) = q8a8_prepare(x, t, inp);
        prof_add(0, tp);
        let mut yp = vec![0f32; t * out_pad];
        let td = prof_t0();
        let macs = t * inp * out_pad;
        let nt = rayon::current_num_threads().max(1);
        let groups = out_pad / 4;
        let tile_groups = if nt <= 1 { groups } else { groups.div_ceil(nt * 3).max(1) };
        let col_tile = (tile_groups * 4).max(4);
        let ptrs = A8Ptrs {
            xq: xq.as_ptr(), xs: xs.as_ptr(), cx: cx.as_ptr(),
            q: q.as_ptr(), scales: scales.as_ptr(), bias: self.b.as_ptr(),
            y: yp.as_mut_ptr(),
        };
        if nt > 1 && macs >= 150_000 && col_tile < out_pad {
            use rayon::prelude::*;
            let ranges: Vec<(usize, usize)> = (0..out_pad).step_by(col_tile)
                .map(|c0| (c0, col_tile.min(out_pad - c0))).collect();
            ranges.par_iter().for_each(move |&(c0, cn)| unsafe {
                q8a8_run(ptrs, t, inp, c0, cn, out_pad);
            });
        } else {
            let mut c0 = 0usize;
            while c0 < out_pad {
                let cn = col_tile.min(out_pad - c0);
                unsafe {
                    q8a8_dispatch(ptrs.xq, ptrs.xs, ptrs.cx, ptrs.q, ptrs.scales, ptrs.bias,
                                  t, inp, c0, cn, ptrs.y, out_pad);
                }
                c0 += cn;
            }
        }
        prof_add(1, td);
        if out_pad == out {
            yp
        } else {
            let mut y = vec![0f32; t * out];
            for r in 0..t {
                y[r * out..(r + 1) * out].copy_from_slice(&yp[r * out_pad..r * out_pad + out]);
            }
            y
        }
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        match &self.w {
            DenseW::F32(w) => self.forward_f32_f32(x, t, w),
            DenseW::Q8 { qt, scales } => self.forward_q8(x, t, qt, scales),
            DenseW::Q8A8 { q, scales, out_pad } => self.forward_q8a8(x, t, q, scales, *out_pad),
        }
    }

    fn one(&self, x: &[f32]) -> Vec<f32> { self.forward(x, 1) }
}

struct GdnW {
    // q/k/v/a/b/g projections share the same input x; concatenated into a
    // single Dense (q|k|v|a|b|g) so x is read once and one matmul dispatch
    // covers all 6 projections (big win for Q8/SIMD and parallel overhead).
    in_proj: Dense, o_proj: Dense,
    q_conv: Vec<f32>, k_conv: Vec<f32>, v_conv: Vec<f32>,
    a_log: Vec<f32>, dt_bias: Vec<f32>, o_norm: Vec<f32>,
}

struct FfnW { w12: Dense, w3: Dense }

struct AttnW {
    norm1: Vec<f32>, qkv: Dense, out: Dense, norm2: Vec<f32>, ffn: FfnW,
    window: Option<usize>,
}

struct GdnBlockW {
    norm1: Vec<f32>, fwd: GdnW, bwd: GdnW, proj: Dense, norm2: Vec<f32>, ffn: FfnW,
}

enum BlockW { Gdn(GdnBlockW), Attn(AttnW) }

// M2 model-post runtime G2PW gate: `word<TAB>reading<TAB>note`.
// Applied to per-char base pinyin AFTER PinyinGate and BEFORE PostRules.
// Longest word match wins; ties ordered by word text (same as Python).
// APK user dictionary may additionally use simple regex patterns in `word`.
fn norm_gate_py(s: &str) -> String {
    s.trim().to_lowercase().replace("u:", "v")
}

const G2PW_GATE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"), "/data/zh_g2pw_gate.tsv"));

fn parse_gate_tsv(src: &str, source: &str, strict: bool)
    -> Vec<(Vec<char>, Vec<String>, bool)> {
    let mut out = Vec::new();
    for (lineno, raw) in src.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let cols: Vec<&str> = raw.trim_end_matches('\n').split('\t').collect();
        if cols.len() < 2 {
            if strict { panic!("{source}:{}: need word<TAB>reading", lineno + 1); }
            continue;
        }
        let word: Vec<char> = cols[0].trim().chars().collect();
        let syls: Vec<String> = cols[1].split_whitespace().map(norm_gate_py).collect();
        if word.is_empty() || word.len() != syls.len() {
            if strict {
                panic!("{source}:{}: word/reading length mismatch: {} {:?}",
                       lineno + 1, cols[0].trim(), cols[1]);
            }
            continue;
        }
        let boundary = cols.get(3).map(|s| {
            let t = s.trim().to_ascii_lowercase();
            t == "w" || t == "word" || t == "boundary" || t == "1"
        }).unwrap_or(false);
        out.push((word, syls, boundary));
    }
    out
}

// Same metacharacter set as APK UserDictCodec.isRegex. Plain CJK keys stay exact.
fn is_gate_regex(word: &str) -> bool {
    word.chars().any(|c| matches!(c,
        '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'))
}

fn is_gate_syllable(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 2 || !(b'1'..=b'5').contains(&b[b.len() - 1]) {
        return false;
    }
    b[..b.len() - 1].iter().all(|c| c.is_ascii_lowercase())
}

fn is_gate_keep_token(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| matches!(c, '.' | '*' | '+' | '?' | '{' | '}' | '0'..='9'))
        && s.chars().any(|c| matches!(c, '.' | '*' | '+' | '?' | '{' | '}'))
}

fn gate_quantifier_end(chars: &[char], start: usize) -> Option<usize> {
    if chars.get(start) != Some(&'{') { return None; }
    let mut j = start + 1;
    let mut digits = 0usize;
    while j < chars.len() && chars[j].is_ascii_digit() { j += 1; digits += 1; }
    if digits == 0 { return None; }
    if j < chars.len() && chars[j] == ',' {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() { j += 1; }
    }
    if j < chars.len() && chars[j] == '}' { Some(j + 1) } else { None }
}

/// Split a simple top-level regex (no `|`, groups, anchors) into atoms.
/// Each atom consumes one right-side alignment token (literal / class / dot,
/// with optional quantifier/lazy suffix).
fn parse_gate_simple_atoms(pat: &str) -> Option<Vec<String>> {
    let cs: Vec<char> = pat.chars().collect();
    let n = cs.len();
    let mut i = 0usize;
    let mut atoms = Vec::new();
    while i < n {
        let start = i;
        match cs[i] {
            '\\' => {
                if i + 1 >= n { return None; }
                i += 2;
            }
            '[' => {
                i += 1;
                if i < n && cs[i] == '^' { i += 1; }
                if i < n && cs[i] == ']' { i += 1; }
                let mut closed = false;
                while i < n {
                    if cs[i] == '\\' {
                        if i + 1 >= n { return None; }
                        i += 2;
                        continue;
                    }
                    if cs[i] == ']' { i += 1; closed = true; break; }
                    i += 1;
                }
                if !closed { return None; }
            }
            '.' => { i += 1; }
            '(' | ')' | '|' | '^' | '$' | '*' | '+' | '?' | '{' | '}' => return None,
            _ => { i += 1; }
        }
        if i < n {
            match cs[i] {
                '*' | '+' | '?' => {
                    i += 1;
                    if i < n && cs[i] == '?' { i += 1; }
                }
                '{' => {
                    let end = gate_quantifier_end(&cs, i)?;
                    i = end;
                    if i < n && cs[i] == '?' { i += 1; }
                }
                _ => {}
            }
        }
        atoms.push(cs[start..i].iter().collect());
    }
    if atoms.is_empty() { None } else { Some(atoms) }
}

enum UserRegexSpec {
    Full { key: String, pat: String, syls: Vec<String> },
    Partial { key: String, atoms: Vec<String>, toks: Vec<GateTok> },
}

impl UserRegexSpec {
    fn key(&self) -> &str {
        match self {
            UserRegexSpec::Full { key, .. } | UserRegexSpec::Partial { key, .. } => key,
        }
    }
}

#[derive(Clone)]
enum GateTok {
    Py(String),
    Keep,
}

/// Parse the user gate TSV into exact entries and regex-pattern entries.
/// Exact entries require one syllable per character; full regex entries require
/// matched chars == syllable count. Reading tokens may also use synced
/// punctuation placeholders (`.`, `.*?`, `*`, ...) for simple top-level regex
/// patterns: those keep the model's original pinyin for the matched slot.
fn parse_user_gate_tsv(src: &str)
    -> (Vec<(Vec<char>, Vec<String>)>, Vec<UserRegexSpec>) {
    let mut exact = Vec::new();
    let mut regex: Vec<UserRegexSpec> = Vec::new();
    for raw in src.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let cols: Vec<&str> = raw.trim_end_matches('\n').split('\t').collect();
        if cols.len() < 2 { continue; }
        let key = cols[0].trim();
        let toks: Vec<String> = cols[1].split_whitespace().map(norm_gate_py).collect();
        if key.is_empty() || toks.is_empty() { continue; }
        if is_gate_regex(key) {
            let spec = if toks.iter().all(|t| is_gate_syllable(t)) {
                UserRegexSpec::Full { key: key.to_string(), pat: key.to_string(), syls: toks }
            } else {
                if !toks.iter().all(|t| is_gate_syllable(t) || is_gate_keep_token(t)) {
                    continue;
                }
                let Some(atoms) = parse_gate_simple_atoms(key) else { continue; };
                if atoms.len() != toks.len() { continue; }
                let gtoks = toks.iter().map(|t| if is_gate_syllable(t) {
                    GateTok::Py(t.clone())
                } else {
                    GateTok::Keep
                }).collect();
                UserRegexSpec::Partial { key: key.to_string(), atoms, toks: gtoks }
            };
            if let Some(slot) = regex.iter_mut().find(|s| s.key() == key) {
                *slot = spec;
            } else {
                regex.push(spec);
            }
        } else {
            let word: Vec<char> = key.chars().collect();
            if toks.len() != word.len() || !toks.iter().all(|t| is_gate_syllable(t)) { continue; }
            if let Some(slot) = exact.iter_mut().find(|(w, _): &&mut (Vec<char>, Vec<String>)| *w == word) {
                slot.1 = toks;
            } else {
                exact.push((word, toks));
            }
        }
    }
    (exact, regex)
}

struct UserRegexEntry {
    re: regex::Regex,
    kind: RegexKind,
}

enum RegexKind {
    Full(Vec<String>),
    Partial(Vec<GateTok>),
}

#[derive(Clone)]
struct GateWord {
    word: Vec<char>,
    syls: Vec<String>,
    boundary: bool,
    is_user: bool,
}

struct G2pwRuntimeGate {
    base: Vec<GateWord>,
    entries: Vec<GateWord>,
    regex: Vec<UserRegexEntry>,
    // indices into `entries` by first char (relative order = global longest-first)
    by_first: HashMap<char, Vec<usize>>,
}

impl G2pwRuntimeGate {
    fn load() -> Self {
        let base = parse_gate_tsv(G2PW_GATE_TSV, "zh_g2pw_gate.tsv", true)
            .into_iter()
            .map(|(word, syls, boundary)| GateWord { word, syls, boundary, is_user: false })
            .collect();
        let mut g = Self { base, entries: Vec::new(), regex: Vec::new(),
                           by_first: HashMap::new() };
        g.reload_user(None);
        g
    }

    fn rebuild_index(&mut self) {
        let mut idx: HashMap<char, Vec<usize>> = HashMap::new();
        for (i, e) in self.entries.iter().enumerate() {
            if let Some(c) = e.word.first() {
                idx.entry(*c).or_default().push(i);
            }
        }
        self.by_first = idx;
    }

    /// Replace runtime user supplement from optional `word<TAB>reading` TSV.
    /// Plain words override embedded entries with the same word; keys containing
    /// regex metacharacters are compiled as patterns (invalid ones are ignored).
    fn reload_user(&mut self, path: Option<&Path>) {
        let mut merged = self.base.clone();
        let mut regex_entries: Vec<UserRegexEntry> = Vec::new();
        if let Some(p) = path {
            if let Ok(src) = std::fs::read_to_string(p) {
                let (exact, regex) = parse_user_gate_tsv(&src);
                for (word, syls) in exact {
                    if let Some(e) = merged.iter_mut().find(|e| e.word == word) {
                        e.syls = syls;
                        e.is_user = true;
                    } else {
                        merged.push(GateWord { word, syls, boundary: false, is_user: true });
                    }
                }
                for spec in regex {
                    let entry = match spec {
                        UserRegexSpec::Full { pat, syls, .. } => {
                            regex::Regex::new(&pat).ok()
                                .map(|re| UserRegexEntry { re, kind: RegexKind::Full(syls) })
                        }
                        UserRegexSpec::Partial { atoms, toks, .. } => {
                            let slot_pat = format!("^{}",
                                atoms.iter().map(|a| format!("({})", a)).collect::<String>());
                            regex::Regex::new(&slot_pat).ok()
                                .map(|re| UserRegexEntry { re, kind: RegexKind::Partial(toks) })
                        }
                    };
                    if let Some(e) = entry {
                        regex_entries.push(e);
                    }
                }
            }
        }
        merged.sort_by(|a, b| b.word.len().cmp(&a.word.len()).then(a.word.cmp(&b.word)));
        self.entries = merged;
        self.regex = regex_entries;
        self.rebuild_index();
    }

    fn boundary_ok(i: usize, j: usize, starts: Option<&[bool]>, ends: Option<&[bool]>) -> bool {
        let (st, en) = match (starts, ends) {
            (Some(st), Some(en)) => (st, en),
            _ => return true,
        };
        if !(i < st.len() && j > 0 && j <= en.len() && j > i && st[i] && en[j - 1]) {
            return false;
        }
        // Word-boundary alignment: allow a sequence of complete segmentation words
        // (gate dictionary phrases may be split into single-char words by M2).
        true
    }

    fn exact_hit(&self, chars: &[char], i: usize,
                 starts: Option<&[bool]>, ends: Option<&[bool]>)
        -> Option<(usize, &Vec<String>, bool)> {
        if let Some(idxs) = self.by_first.get(&chars[i]) {
            for &idx in idxs {
                let e = &self.entries[idx];
                let wlen = e.word.len();
                if i + wlen <= chars.len() && chars[i..i + wlen] == e.word[..] {
                    if e.boundary && !Self::boundary_ok(i, i + wlen, starts, ends) {
                        continue;
                    }
                    return Some((wlen, &e.syls, e.is_user));
                }
            }
        }
        None
    }

    fn regex_hit(&self, text: &str, byte_off: &[usize], i: usize)
        -> Option<(usize, &UserRegexEntry)> {
        let start_byte = byte_off[i];
        let slice = &text[start_byte..];
        let mut best: Option<(usize, &UserRegexEntry)> = None;
        for e in &self.regex {
            let mlen = match &e.kind {
                RegexKind::Full(syls) => {
                    let Some(m) = e.re.find_at(text, start_byte) else { continue; };
                    if m.start() != start_byte { continue; }
                    let n = text[m.start()..m.end()].chars().count();
                    if n == 0 || n != syls.len() { continue; }
                    n
                }
                RegexKind::Partial(toks) => {
                    let Some(caps) = e.re.captures(slice) else { continue; };
                    let Some(m) = caps.get(0) else { continue; };
                    if m.start() != 0 || caps.len() - 1 != toks.len() { continue; }
                    let n = slice[m.start()..m.end()].chars().count();
                    if n == 0 { continue; }
                    n
                }
            };
            if best.map(|(n, _)| mlen > n).unwrap_or(true) {
                best = Some((mlen, e));
            }
        }
        best
    }

    fn text_and_offsets(chars: &[char]) -> (String, Vec<usize>) {
        let mut text = String::new();
        let mut off = Vec::with_capacity(chars.len() + 1);
        for &c in chars {
            off.push(text.len());
            text.push(c);
        }
        off.push(text.len());
        (text, off)
    }

    /// Choose the longest valid hit at position `i`; on equal length,
    /// user exact > user regex > embedded exact.
    fn best_hit(&self, chars: &[char], text: &str, byte_off: &[usize], i: usize,
                starts: Option<&[bool]>, ends: Option<&[bool]>)
        -> Option<GateHit<'_>> {
        let exact = self.exact_hit(chars, i, starts, ends);
        let regex = if self.regex.is_empty() { None } else {
            self.regex_hit(text, byte_off, i)
        };
        match (exact, regex) {
            (Some((elen, esyl, euser)), Some((rlen, rentry))) => {
                if rlen > elen {
                    Some(GateHit { len: rlen, kind: regex_kind(rentry) })
                } else if rlen < elen || euser {
                    Some(GateHit { len: elen, kind: GateHitKind::Syls(esyl) })
                } else {
                    Some(GateHit { len: rlen, kind: regex_kind(rentry) })
                }
            }
            (Some((elen, esyl, _)), None) => {
                Some(GateHit { len: elen, kind: GateHitKind::Syls(esyl) })
            }
            (None, Some((rlen, rentry))) => {
                Some(GateHit { len: rlen, kind: regex_kind(rentry) })
            }
            (None, None) => None,
        }
    }

    /// Longest-match spans scanned exactly like `apply` (same skip rule).
    fn matched_spans(&self, chars: &[char],
                     starts: Option<&[bool]>, ends: Option<&[bool]>)
        -> Vec<(usize, usize)> {
        let mut hits = Vec::new();
        if (self.entries.is_empty() && self.regex.is_empty()) || chars.is_empty() {
            return hits;
        }
        let (text, off) = if self.regex.is_empty() {
            (String::new(), Vec::new())
        } else {
            Self::text_and_offsets(chars)
        };
        let n = chars.len();
        let mut i = 0usize;
        while i < n {
            if let Some(hit) = self.best_hit(chars, &text, &off, i, starts, ends) {
                match hit.kind {
                    GateHitKind::Partial(entry) => {
                        // Only explicit pinyin slots are protected from later
                        // post rules; wildcard/Keep slots keep normal processing.
                        if let RegexKind::Partial(toks) = &entry.kind {
                            let slice = &text[off[i]..];
                            if let Some(caps) = entry.re.captures(slice) {
                                let mut cpos = 0usize;
                                for (gi, tok) in toks.iter().enumerate() {
                                    let n_chars = caps.get(gi + 1).map(|m|
                                        slice[m.start()..m.end()].chars().count()).unwrap_or(0);
                                    if matches!(tok, GateTok::Py(_)) && n_chars == 1 {
                                        hits.push((i + cpos, i + cpos + 1));
                                    }
                                    cpos += n_chars;
                                }
                            }
                        }
                    }
                    _ => hits.push((i, i + hit.len)),
                }
                i += hit.len;
            } else {
                i += 1;
            }
        }
        hits
    }

    fn apply(&self, chars: &[char], py: &mut [Option<String>],
             starts: Option<&[bool]>, ends: Option<&[bool]>) {
        if (self.entries.is_empty() && self.regex.is_empty()) || chars.is_empty() {
            return;
        }
        let (text, off) = if self.regex.is_empty() {
            (String::new(), Vec::new())
        } else {
            Self::text_and_offsets(chars)
        };
        let n = chars.len();
        let mut i = 0usize;
        while i < n {
            let Some(hit) = self.best_hit(chars, &text, &off, i, starts, ends) else {
                i += 1;
                continue;
            };
            match hit.kind {
                GateHitKind::Syls(syls) => {
                    for (k, syl) in syls.iter().enumerate().take(hit.len) {
                        if i + k < py.len() { py[i + k] = Some(syl.clone()); }
                    }
                }
                GateHitKind::Partial(entry) => {
                    if let RegexKind::Partial(toks) = &entry.kind {
                        let start_byte = off[i];
                        let slice = &text[start_byte..];
                        if let Some(caps) = entry.re.captures(slice) {
                            let mut cpos = 0usize;
                            for (gi, tok) in toks.iter().enumerate() {
                                let n_chars = caps.get(gi + 1).map(|m|
                                    slice[m.start()..m.end()].chars().count()).unwrap_or(0);
                                if let GateTok::Py(syl) = tok {
                                    if n_chars == 1 && i + cpos < py.len() {
                                        py[i + cpos] = Some(syl.clone());
                                    }
                                }
                                cpos += n_chars;
                            }
                        }
                    }
                }
            }
            i += hit.len;
        }
    }
}

enum GateHitKind<'a> {
    Syls(&'a [String]),
    Partial(&'a UserRegexEntry),
}

struct GateHit<'a> {
    len: usize,
    kind: GateHitKind<'a>,
}

fn regex_kind(entry: &UserRegexEntry) -> GateHitKind<'_> {
    match &entry.kind {
        RegexKind::Full(syls) => GateHitKind::Syls(syls.as_slice()),
        RegexKind::Partial(_) => GateHitKind::Partial(entry),
    }
}

struct M2Model {
    d: usize, max_len: usize, heads: usize, gdn_heads: usize, head_dim: usize,
    head_v_dim: usize, window: usize, g2p_upsample: usize,
    vocab: Vec<String>, char2id: HashMap<char, usize>,
    py_names: Vec<String>, pos_tags: Vec<String>, en_pos_tags: Vec<String>,
    en_phone_names: Vec<String>,
    tok_emb: Vec<f32>, type_emb: Vec<f32>, pos_emb: Vec<f32>,
    blocks: Vec<BlockW>,
    norm: Vec<f32>,
    seg_head: Dense, pos_head: Dense, py_head: Dense,
    en_spell_head: Dense, en_g2p_head: Dense,
    g2p_subpos: Vec<f32>,
}

fn rd_u32(b: &[u8], o: &mut usize) -> usize {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()) as usize;
    *o += 4; v
}
fn rd_f32_arr(b: &[u8], o: &mut usize, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let p = *o + i * 4;
        v.push(f32::from_le_bytes(b[p..p + 4].try_into().unwrap()));
    }
    *o += n * 4;
    v
}
fn rd_i8_vec(b: &[u8], o: &mut usize, n: usize) -> Vec<i8> {
    let v: Vec<i8> = b[*o..*o + n].iter().map(|&x| x as i8).collect();
    *o += n;
    v
}
fn rd_str(b: &[u8], o: &mut usize) -> String {
    let n = rd_u32(b, o);
    let s = String::from_utf8(b[*o..*o + n].to_vec()).unwrap();
    *o += n; s
}

fn reorder_conv_w(w: Vec<f32>, ch: usize) -> Vec<f32> {
    // torch conv weight [ch][1][4] -> [tap][ch] so channel lanes are contiguous.
    let mut out = vec![0f32; ch * 4];
    for c in 0..ch {
        for j in 0..4usize {
            out[j * ch + c] = w[c * 4 + j];
        }
    }
    out
}

fn cat_tensor_data(parts: Vec<TensorData>) -> TensorData {
    if parts.is_empty() {
        panic!("cat_tensor_data empty");
    }
    if matches!(parts[0], TensorData::F32(_)) {
        let mut out = Vec::new();
        for p in parts {
            match p {
                TensorData::F32(v) => out.extend_from_slice(&v),
                TensorData::Q8 { .. } => panic!("mixed tensor kinds in concat"),
            }
        }
        TensorData::F32(out)
    } else {
        let mut rows = 0usize;
        let mut q = Vec::new();
        let mut scales = Vec::new();
        for p in parts {
            match p {
                TensorData::Q8 { rows: r, q: qq, scales: ss } => {
                    rows += r;
                    q.extend_from_slice(&qq);
                    scales.extend_from_slice(&ss);
                }
                TensorData::F32(_) => panic!("mixed tensor kinds in concat"),
            }
        }
        TensorData::Q8 { rows, q, scales }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vexp512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
    let ki = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634)));
    let kf = _mm512_cvtepi32_ps(ki);
    let mut r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6), r);
    let mut p = _mm512_set1_ps(1.0 / 720.0);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    let bits = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    _mm512_mul_ps(p, _mm512_castsi512_ps(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn conv_silu_avx512(x: *const f32, stride: usize, offset: usize, w: *const f32,
                           t: usize, ch: usize, y: *mut f32) {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();
    for ti in 0..t {
        let srcs = [ti as isize - 3, ti as isize - 2, ti as isize - 1, ti as isize];
        let mut c = 0usize;
        while c + 16 <= ch {
            let mut acc = zero;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    let xv = _mm512_loadu_ps(x.add(srcs[j] as usize * stride + offset + c));
                    let wv = _mm512_loadu_ps(w.add(j * ch + c));
                    acc = _mm512_fmadd_ps(xv, wv, acc);
                }
            }
            let e = vexp512(_mm512_sub_ps(zero, acc));
            _mm512_storeu_ps(y.add(ti * ch + c), _mm512_div_ps(acc, _mm512_add_ps(one, e)));
            c += 16;
        }
        while c < ch {
            let mut s = 0f32;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    s += *x.add(srcs[j] as usize * stride + offset + c) * *w.add(j * ch + c);
                }
            }
            *y.add(ti * ch + c) = s / (1.0 + M2Model::fast_exp(-s));
            c += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vexp256(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let ki = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)));
    let kf = _mm256_cvtepi32_ps(ki);
    let mut r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145751953125), x);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428606765330187e-6), r);
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_silu_avx2(x: *const f32, stride: usize, offset: usize, w: *const f32,
                         t: usize, ch: usize, y: *mut f32) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    for ti in 0..t {
        let srcs = [ti as isize - 3, ti as isize - 2, ti as isize - 1, ti as isize];
        let mut c = 0usize;
        while c + 8 <= ch {
            let mut acc = zero;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    let xv = _mm256_loadu_ps(x.add(srcs[j] as usize * stride + offset + c));
                    let wv = _mm256_loadu_ps(w.add(j * ch + c));
                    acc = _mm256_fmadd_ps(xv, wv, acc);
                }
            }
            let e = vexp256(_mm256_sub_ps(zero, acc));
            _mm256_storeu_ps(y.add(ti * ch + c), _mm256_div_ps(acc, _mm256_add_ps(one, e)));
            c += 8;
        }
        while c < ch {
            let mut s = 0f32;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    s += *x.add(srcs[j] as usize * stride + offset + c) * *w.add(j * ch + c);
                }
            }
            *y.add(ti * ch + c) = s / (1.0 + M2Model::fast_exp(-s));
            c += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vexp128(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
    let kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634)));
    let ki = vcvtq_s32_f32(kf);
    let mut r = vfmaq_f32(x, kf, vdupq_n_f32(-0.693145751953125));
    r = vfmaq_f32(r, kf, vdupq_n_f32(-1.428606765330187e-6));
    let mut p = vdupq_n_f32(1.0 / 720.0);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    vmulq_f32(p, vreinterpretq_f32_s32(bits))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn conv_silu_neon(x: *const f32, stride: usize, offset: usize, w: *const f32,
                         t: usize, ch: usize, y: *mut f32) {
    use std::arch::aarch64::*;
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    for ti in 0..t {
        let srcs = [ti as isize - 3, ti as isize - 2, ti as isize - 1, ti as isize];
        let mut c = 0usize;
        while c + 4 <= ch {
            let mut acc = zero;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    let xv = vld1q_f32(x.add(srcs[j] as usize * stride + offset + c));
                    let wv = vld1q_f32(w.add(j * ch + c));
                    acc = vfmaq_f32(acc, xv, wv);
                }
            }
            let e = vexp128(vsubq_f32(zero, acc));
            vst1q_f32(y.add(ti * ch + c), vdivq_f32(acc, vaddq_f32(one, e)));
            c += 4;
        }
        while c < ch {
            let mut s = 0f32;
            for j in 0..4usize {
                if srcs[j] >= 0 {
                    s += *x.add(srcs[j] as usize * stride + offset + c) * *w.add(j * ch + c);
                }
            }
            *y.add(ti * ch + c) = s / (1.0 + M2Model::fast_exp(-s));
            c += 1;
        }
    }
}

unsafe fn gdn_scan_scalar(
    q: *const f32, k: *const f32, v: *const f32, proj: *const f32,
    a_log: *const f32, dt_bias: *const f32, o_norm: *const f32,
    t: usize, h: usize, kd: usize, vd: usize, proj_stride: usize,
    off_a: usize, off_b: usize, off_g: usize,
    state: *mut f32, out: *mut f32,
) {
    let key_dim = h * kd;
    let val_dim = h * vd;
    for ti in 0..t {
        for hi in 0..h {
            let a = *proj.add(ti * proj_stride + off_a + hi) + *dt_bias.add(hi);
            let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
            let glog = -(*a_log.add(hi)).exp() * sp;
            let decay = glog.exp();
            let beta = 1.0 / (1.0 + (-*proj.add(ti * proj_stride + off_b + hi)).exp());
            let st = state.add(hi * kd * vd);
            for i in 0..kd * vd { *st.add(i) *= decay; }
            let koff = ti * key_dim + hi * kd;
            let qoff = koff;
            let voff = ti * val_dim + hi * vd;
            let mut vnew = [0f32; 64];
            let vnp = vnew.as_mut_ptr();
            for vi in 0..vd {
                let mut dot = 0f32;
                for ki in 0..kd {
                    dot += *st.add(ki * vd + vi) * *k.add(koff + ki);
                }
                *vnp.add(vi) = beta * (*v.add(voff + vi) - dot);
            }
            for ki in 0..kd {
                let kk = *k.add(koff + ki);
                for vi in 0..vd {
                    *st.add(ki * vd + vi) += kk * *vnp.add(vi);
                }
            }
            for vi in 0..vd {
                let mut acc = 0f32;
                for ki in 0..kd {
                    acc += *st.add(ki * vd + vi) * *q.add(qoff + ki);
                }
                *out.add(ti * val_dim + hi * vd + vi) = acc;
            }
        }
    }
    for ti in 0..t {
        for hi in 0..h {
            let off = ti * val_dim + hi * vd;
            let goff = ti * proj_stride + off_g + hi * vd;
            let mut ss = 0f32;
            for vi in 0..vd { let vv = *out.add(off + vi); ss += vv * vv; }
            let inv = 1.0 / (ss / vd as f32 + 1e-5).sqrt();
            for vi in 0..vd {
                let gv = *proj.add(goff + vi);
                let gated = gv / (1.0 + M2Model::fast_exp(-gv));
                let vv = *out.add(off + vi);
                *out.add(off + vi) = vv * inv * *o_norm.add(vi) * gated;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gdn_scan_avx512(
    q: *const f32, k: *const f32, v: *const f32, proj: *const f32,
    a_log: *const f32, dt_bias: *const f32, o_norm: *const f32,
    t: usize, h: usize, proj_stride: usize,
    off_a: usize, off_b: usize, off_g: usize,
    state: *mut f32, out: *mut f32,
) {
    use std::arch::x86_64::*;
    const KD: usize = 32;
    const VD: usize = 64;
    let key_dim = h * KD;
    let val_dim = h * VD;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    for ti in 0..t {
        for hi in 0..h {
            let a = *proj.add(ti * proj_stride + off_a + hi) + *dt_bias.add(hi);
            let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
            let decay = (-(*a_log.add(hi)).exp() * sp).exp();
            let beta = 1.0 / (1.0 + (-*proj.add(ti * proj_stride + off_b + hi)).exp());
            let s = state.add(hi * KD * VD);
            let krow = k.add(ti * key_dim + hi * KD);
            let qrow = q.add(ti * key_dim + hi * KD);
            let vrow = v.add(ti * val_dim + hi * VD);
            let dv = _mm512_set1_ps(decay);
            let mut dacc = [zero; 4];
            for ki in 0..KD {
                let kv = _mm512_set1_ps(*krow.add(ki));
                for c in 0..4 {
                    let row = s.add(ki * VD + c * 16);
                    let sv = _mm512_mul_ps(_mm512_loadu_ps(row), dv);
                    _mm512_storeu_ps(row, sv);
                    dacc[c] = _mm512_fmadd_ps(kv, sv, dacc[c]);
                }
            }
            let bv = _mm512_set1_ps(beta);
            let mut vnew = [zero; 4];
            for c in 0..4 {
                let vv = _mm512_loadu_ps(vrow.add(c * 16));
                vnew[c] = _mm512_mul_ps(bv, _mm512_sub_ps(vv, dacc[c]));
            }
            let mut qacc = [zero; 4];
            for ki in 0..KD {
                let kk = _mm512_set1_ps(*krow.add(ki));
                let qq = _mm512_set1_ps(*qrow.add(ki));
                for c in 0..4 {
                    let row = s.add(ki * VD + c * 16);
                    let upd = _mm512_fmadd_ps(kk, vnew[c], _mm512_loadu_ps(row));
                    _mm512_storeu_ps(row, upd);
                    qacc[c] = _mm512_fmadd_ps(qq, upd, qacc[c]);
                }
            }
            let o = out.add(ti * val_dim + hi * VD);
            for c in 0..4 { _mm512_storeu_ps(o.add(c * 16), qacc[c]); }
            let mut ss = zero;
            for c in 0..4 { ss = _mm512_fmadd_ps(qacc[c], qacc[c], ss); }
            let inv = 1.0 / (_mm512_reduce_add_ps(ss) / VD as f32 + 1e-5).sqrt();
            let invv = _mm512_set1_ps(inv);
            let goff = ti * proj_stride + off_g + hi * VD;
            for c in 0..4 {
                let gv = _mm512_loadu_ps(proj.add(goff + c * 16));
                let e = vexp512(_mm512_sub_ps(zero, gv));
                let gate = _mm512_div_ps(gv, _mm512_add_ps(one, e));
                let norm = _mm512_loadu_ps(o_norm.add(c * 16));
                let res = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(qacc[c], invv), norm), gate);
                _mm512_storeu_ps(o.add(c * 16), res);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gdn_scan_neon(
    q: *const f32, k: *const f32, v: *const f32, proj: *const f32,
    a_log: *const f32, dt_bias: *const f32, o_norm: *const f32,
    t: usize, h: usize, proj_stride: usize,
    off_a: usize, off_b: usize, off_g: usize,
    state: *mut f32, out: *mut f32,
) {
    use std::arch::aarch64::*;
    const KD: usize = 32;
    const VD: usize = 64;
    let key_dim = h * KD;
    let val_dim = h * VD;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    for ti in 0..t {
        for hi in 0..h {
            let a = *proj.add(ti * proj_stride + off_a + hi) + *dt_bias.add(hi);
            let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
            let decay = (-(*a_log.add(hi)).exp() * sp).exp();
            let beta = 1.0 / (1.0 + (-*proj.add(ti * proj_stride + off_b + hi)).exp());
            let s = state.add(hi * KD * VD);
            let krow = k.add(ti * key_dim + hi * KD);
            let qrow = q.add(ti * key_dim + hi * KD);
            let vrow = v.add(ti * val_dim + hi * VD);
            let dv = vdupq_n_f32(decay);
            let mut i = 0usize;
            while i + 16 <= KD * VD {
                let r0 = vmulq_f32(vld1q_f32(s.add(i)), dv);
                let r1 = vmulq_f32(vld1q_f32(s.add(i + 4)), dv);
                let r2 = vmulq_f32(vld1q_f32(s.add(i + 8)), dv);
                let r3 = vmulq_f32(vld1q_f32(s.add(i + 12)), dv);
                vst1q_f32(s.add(i), r0);
                vst1q_f32(s.add(i + 4), r1);
                vst1q_f32(s.add(i + 8), r2);
                vst1q_f32(s.add(i + 12), r3);
                i += 16;
            }
            let mut vnew = [0f32; VD];
            for cb in 0..4 {
                let col = cb * 16;
                let mut acc = [zero; 4];
                for ki in 0..KD {
                    let kv = vdupq_n_f32(*krow.add(ki));
                    let off = ki * VD + col;
                    acc[0] = vfmaq_f32(acc[0], kv, vld1q_f32(s.add(off)));
                    acc[1] = vfmaq_f32(acc[1], kv, vld1q_f32(s.add(off + 4)));
                    acc[2] = vfmaq_f32(acc[2], kv, vld1q_f32(s.add(off + 8)));
                    acc[3] = vfmaq_f32(acc[3], kv, vld1q_f32(s.add(off + 12)));
                }
                let bv = vdupq_n_f32(beta);
                for z in 0..4 {
                    let vv = vld1q_f32(vrow.add(col + z * 4));
                    vst1q_f32(vnew.as_mut_ptr().add(col + z * 4),
                              vmulq_f32(bv, vsubq_f32(vv, acc[z])));
                }
            }
            let o = out.add(ti * val_dim + hi * VD);
            for cb in 0..4 {
                let col = cb * 16;
                let mut qacc = [zero; 4];
                for ki in 0..KD {
                    let kk = vdupq_n_f32(*krow.add(ki));
                    let qq = vdupq_n_f32(*qrow.add(ki));
                    let off = ki * VD + col;
                    for z in 0..4 {
                        let vn = vld1q_f32(vnew.as_ptr().add(col + z * 4));
                        let upd = vfmaq_f32(vld1q_f32(s.add(off + z * 4)), kk, vn);
                        vst1q_f32(s.add(off + z * 4), upd);
                        qacc[z] = vfmaq_f32(qacc[z], qq, upd);
                    }
                }
                for z in 0..4 { vst1q_f32(o.add(col + z * 4), qacc[z]); }
            }
            let mut ss = zero;
            for z in 0..16 {
                let vv = vld1q_f32(o.add(z * 4));
                ss = vfmaq_f32(ss, vv, vv);
            }
            let inv = 1.0 / (vaddvq_f32(ss) / VD as f32 + 1e-5).sqrt();
            let invv = vdupq_n_f32(inv);
            let goff = ti * proj_stride + off_g + hi * VD;
            for z in 0..16 {
                let gv = vld1q_f32(proj.add(goff + z * 4));
                let e = vexp128(vsubq_f32(zero, gv));
                let gate = vdivq_f32(gv, vaddq_f32(one, e));
                let norm = vld1q_f32(o_norm.add(z * 4));
                let cur = vld1q_f32(o.add(z * 4));
                let res = vmulq_f32(vmulq_f32(vmulq_f32(cur, invv), norm), gate);
                vst1q_f32(o.add(z * 4), res);
            }
        }
    }
}

impl M2Model {
    fn from_bytes(b: &[u8], label: &str) -> Result<Self, String> {
        if b.len() < 8 || &b[..4] != b"M2\0\0" {
            return Err(format!("bad frontend.bin header: {label}"));
        }
        let mut o = 4usize;
        let ver = rd_u32(&b, &mut o);
        if ver != 1 && ver != 2 { return Err(format!("unsupported frontend.bin version {ver}")); }
        let d = rd_u32(&b, &mut o);
        let max_len = rd_u32(&b, &mut o);
        let heads = rd_u32(&b, &mut o);
        let gdn_heads = rd_u32(&b, &mut o);
        let head_dim = rd_u32(&b, &mut o);
        let window = rd_u32(&b, &mut o);
        let expand_v = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4;
        let g2p_upsample = rd_u32(&b, &mut o);
        let npat = rd_u32(&b, &mut o);
        let mut pattern = Vec::with_capacity(npat);
        for _ in 0..npat {
            pattern.push(match b[o] { 0 => "gdn", 1 => "swa", 2 => "global", _ => "gdn" });
            o += 1;
        }
        let read_list = |b: &[u8], o: &mut usize| -> Vec<String> {
            let n = rd_u32(b, o);
            (0..n).map(|_| rd_str(b, o)).collect()
        };
        let vocab = read_list(&b, &mut o);
        let py_names = read_list(&b, &mut o);
        let pos_tags = read_list(&b, &mut o);
        let en_pos_tags = read_list(&b, &mut o);
        let en_phone_names = read_list(&b, &mut o);
        let nt = rd_u32(&b, &mut o);
        let mut tensors: HashMap<String, TensorData> = HashMap::with_capacity(nt);
        for _ in 0..nt {
            let name = rd_str(&b, &mut o);
            let nd = rd_u32(&b, &mut o);
            let mut dims = Vec::with_capacity(nd);
            let mut numel = 1usize;
            for _ in 0..nd {
                let d = rd_u32(&b, &mut o);
                dims.push(d);
                numel *= d;
            }
            let kind = if ver >= 2 { b[o] } else { 0 };
            if ver >= 2 { o += 1; }
            let data = if kind == 1 {
                let rows = *dims.first().unwrap_or(&1);
                let scales = rd_f32_arr(&b, &mut o, rows);
                let q = rd_i8_vec(&b, &mut o, numel);
                TensorData::Q8 { rows, q, scales }
            } else {
                TensorData::F32(rd_f32_arr(&b, &mut o, numel))
            };
            tensors.insert(name, data);
        }
        let mut char2id = HashMap::new();
        for (i, s) in vocab.iter().enumerate() {
            let cs: Vec<char> = s.chars().collect();
            if cs.len() == 1 { char2id.insert(cs[0], i); }
        }
        let take_any = |tensors: &mut HashMap<String, TensorData>, name: &str| -> TensorData {
            tensors.remove(name).unwrap_or_else(|| panic!("missing tensor {name}"))
        };
        let take = |tensors: &mut HashMap<String, TensorData>, name: &str, n: usize| -> Vec<f32> {
            match take_any(tensors, name) {
                TensorData::F32(v) => { assert_eq!(v.len(), n, "tensor {name} size"); v }
                TensorData::Q8 { .. } => panic!("tensor {name} expected FP32, got Q8"),
            }
        };
        let take_dense = |tensors: &mut HashMap<String, TensorData>, name: &str| -> TensorData {
            take_any(tensors, name)
        };
        let head_v_dim = (head_dim as f32 * expand_v) as usize;
        let key_dim = gdn_heads * head_dim;
        let value_dim = gdn_heads * head_v_dim;
        let tok_emb = take(&mut tensors, "tok_emb.weight", vocab.len() * d);
        let type_emb = take(&mut tensors, "type_emb.weight", 4 * d);
        let pos_emb = take(&mut tensors, "pos_emb.weight", max_len * d);
        let g2p_subpos = take(&mut tensors, "g2p_subpos", g2p_upsample * d);

        let make_gdn = |t: &mut HashMap<String, TensorData>, pre: &str| -> GdnW {
            let mut parts = Vec::with_capacity(6);
            for nm in ["q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj"] {
                parts.push(take_dense(t, &format!("{pre}.{nm}.weight")));
            }
            let total_out = key_dim * 2 + value_dim * 2 + 2 * gdn_heads;
            let in_proj = Dense::new(cat_tensor_data(parts), None, total_out, d);
            let o_proj = Dense::new(take_dense(t, &format!("{pre}.o_proj.weight")), None, d, value_dim);
            let q_conv = reorder_conv_w(
                take(t, &format!("{pre}.q_conv1d.weight"), key_dim * 4), key_dim);
            let k_conv = reorder_conv_w(
                take(t, &format!("{pre}.k_conv1d.weight"), key_dim * 4), key_dim);
            let v_conv = reorder_conv_w(
                take(t, &format!("{pre}.v_conv1d.weight"), value_dim * 4), value_dim);
            let a_log = take(t, &format!("{pre}.A_log"), gdn_heads);
            let dt_bias = take(t, &format!("{pre}.dt_bias"), gdn_heads);
            let o_norm = take(t, &format!("{pre}.o_norm.weight"), head_v_dim);
            GdnW { in_proj, o_proj,
                   q_conv, k_conv, v_conv, a_log, dt_bias, o_norm }
        };
        let make_ffn = |t: &mut HashMap<String, TensorData>, pre: &str| -> FfnW {
            let w12 = Dense::new(
                take_dense(t, &format!("{pre}.ffn.w12.weight")),
                Some(take(t, &format!("{pre}.ffn.w12.bias"), d * 4)),
                d * 4, d);
            let w3 = Dense::new(
                take_dense(t, &format!("{pre}.ffn.w3.weight")),
                Some(take(t, &format!("{pre}.ffn.w3.bias"), d)),
                d, d * 2);
            FfnW { w12, w3 }
        };
        let mut blocks = Vec::with_capacity(pattern.len());
        for (i, kind) in pattern.iter().enumerate() {
            let pre = format!("blocks.{i}");
            if *kind == "gdn" {
                let norm1 = take(&mut tensors, &format!("{pre}.norm1.weight"), d);
                let fwd = make_gdn(&mut tensors, &format!("{pre}.fwd"));
                let bwd = make_gdn(&mut tensors, &format!("{pre}.bwd"));
                let proj_raw = take_dense(&mut tensors, &format!("{pre}.proj.weight"));
                let proj_b = take(&mut tensors, &format!("{pre}.proj.bias"), d);
                let proj = Dense::new(proj_raw, Some(proj_b), d, d * 2);
                let norm2 = take(&mut tensors, &format!("{pre}.norm2.weight"), d);
                let ffn = make_ffn(&mut tensors, &pre);
                blocks.push(BlockW::Gdn(GdnBlockW { norm1, fwd, bwd, proj, norm2, ffn }));
            } else {
                let norm1 = take(&mut tensors, &format!("{pre}.norm1.weight"), d);
                let qkv = Dense::new(
                    take_dense(&mut tensors, &format!("{pre}.qkv.weight")),
                    Some(take(&mut tensors, &format!("{pre}.qkv.bias"), 3 * d)),
                    3 * d, d);
                let out = Dense::new(
                    take_dense(&mut tensors, &format!("{pre}.out.weight")),
                    Some(take(&mut tensors, &format!("{pre}.out.bias"), d)),
                    d, d);
                let norm2 = take(&mut tensors, &format!("{pre}.norm2.weight"), d);
                let ffn = make_ffn(&mut tensors, &pre);
                blocks.push(BlockW::Attn(AttnW {
                    norm1, qkv, out, norm2, ffn,
                    window: if *kind == "swa" { Some(window) } else { None },
                }));
            }
        }
        let norm = take(&mut tensors, "norm.weight", d);
        let seg_head = Dense::new(
            take_dense(&mut tensors, "seg_head.weight"),
            Some(take(&mut tensors, "seg_head.bias", 4)), 4, d);
        let npos = pos_tags.len();
        let pos_head = Dense::new(
            take_dense(&mut tensors, "pos_head.weight"),
            Some(take(&mut tensors, "pos_head.bias", npos)), npos, d);
        let npy = py_names.len();
        let py_head = Dense::new(
            take_dense(&mut tensors, "py_head.weight"),
            Some(take(&mut tensors, "py_head.bias", npy)), npy, d);
        let en_spell_head = Dense::new(
            take_dense(&mut tensors, "en_spell_head.weight"),
            Some(take(&mut tensors, "en_spell_head.bias", 2)), 2, d);
        let nph = en_phone_names.len() + 1;
        let en_g2p_head = Dense::new(
            take_dense(&mut tensors, "en_g2p_head.weight"),
            Some(take(&mut tensors, "en_g2p_head.bias", nph)), nph, d);
        Ok(Self { d, max_len, heads, gdn_heads, head_dim, head_v_dim, window,
                  g2p_upsample, vocab, char2id, py_names, pos_tags, en_pos_tags,
                  en_phone_names, tok_emb, type_emb, pos_emb, blocks, norm,
                  seg_head, pos_head, py_head, en_spell_head, en_g2p_head, g2p_subpos })
    }

    fn rmsnorm(x: &mut [f32], w: &[f32], t: usize, d: usize, eps: f32) {
        let tp = prof_t0();
        for r in 0..t {
            let s = &mut x[r * d..(r + 1) * d];
            let mut ss = 0f32;
            for v in s.iter() { ss += *v * *v; }
            let inv = 1.0 / (ss / d as f32 + eps).sqrt();
            for i in 0..d { s[i] = s[i] * inv * w[i]; }
        }
        prof_add(7, tp);
    }

    // Fast accurate exp(x) for f32 (range reduction + degree-6 Taylor,
    // relative error ~1e-7); replaces libm expf in SiLU/sigmoid-heavy loops.
    #[inline]
    fn fast_exp(x: f32) -> f32 {
        let x = x.clamp(-87.0, 88.0);
        const LOG2E: f32 = 1.4426950408889634;
        const LN2_HI: f32 = 0.693145751953125;
        const LN2_LO: f32 = 1.428606765330187e-6;
        let k = (x * LOG2E).round();
        let r = x - k * LN2_HI - k * LN2_LO;
        let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0
            + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
        let ki = k as i32;
        let scale = f32::from_bits(((ki + 127) as u32) << 23);
        p * scale
    }

    #[inline]
    fn silu(x: f32) -> f32 { x / (1.0 + Self::fast_exp(-x)) }

    fn conv_silu(x: &[f32], stride: usize, offset: usize, w: &[f32], t: usize, ch: usize) -> Vec<f32> {
        // causal conv k=4 over a strided projection output row [t][stride];
        // w is reordered [tap=4][ch] so channel lanes are contiguous (SIMD).
        let tp = prof_t0();
        let mut y = vec![0f32; t * ch];
        match q8_kernel_mode() {
            #[cfg(target_arch = "x86_64")]
            3 => unsafe {
                conv_silu_avx512(x.as_ptr(), stride, offset, w.as_ptr(), t, ch, y.as_mut_ptr());
            },
            #[cfg(target_arch = "x86_64")]
            2 => unsafe {
                conv_silu_avx2(x.as_ptr(), stride, offset, w.as_ptr(), t, ch, y.as_mut_ptr());
            },
            #[cfg(target_arch = "aarch64")]
            4 => unsafe {
                conv_silu_neon(x.as_ptr(), stride, offset, w.as_ptr(), t, ch, y.as_mut_ptr());
            },
            _ => {
                for ti in 0..t {
                    let srcs = [ti as isize - 3, ti as isize - 2, ti as isize - 1, ti as isize];
                    for c in 0..ch {
                        let mut s = 0f32;
                        for j in 0..4usize {
                            if srcs[j] >= 0 {
                                s += x[srcs[j] as usize * stride + offset + c] * w[j * ch + c];
                            }
                        }
                        y[ti * ch + c] = Self::silu(s);
                    }
                }
            }
        }
        prof_add(3, tp);
        y
    }

    fn gdn_forward(&self, x: &[f32], t: usize, g: &GdnW) -> Vec<f32> {
        let d = self.d;
        let h = self.gdn_heads;
        let kd = self.head_dim;
        let vd = self.head_v_dim;
        let key_dim = h * kd;
        let val_dim = h * vd;
        let off_q = 0usize;
        let off_k = key_dim;
        let off_v = 2 * key_dim;
        let off_a = off_v + val_dim;
        let off_b = off_a + h;
        let off_g = off_b + h;
        let proj_stride = off_g + val_dim;
        let proj = g.in_proj.forward(x, t);
        let mut q = Self::conv_silu(&proj, proj_stride, off_q, &g.q_conv, t, key_dim);
        let mut k = Self::conv_silu(&proj, proj_stride, off_k, &g.k_conv, t, key_dim);
        let mut v = Self::conv_silu(&proj, proj_stride, off_v, &g.v_conv, t, val_dim);
        let tg = prof_t0();
        let scale = 1.0 / (kd as f32).sqrt();
        // L2 norm per head on q,k and scale q
        for ti in 0..t {
            for hi in 0..h {
                for (arr, is_q) in [(&mut q, true), (&mut k, false)] {
                    let off = ti * key_dim + hi * kd;
                    let mut ss = 0f32;
                    for j in 0..kd { ss += arr[off + j] * arr[off + j]; }
                    let inv = 1.0 / (ss + 1e-6).sqrt();
                    let mult = if is_q { inv * scale } else { inv };
                    for j in 0..kd { arr[off + j] *= mult; }
                }
            }
        }
        let mut state = vec![0f32; h * kd * vd];
        let mut out = vec![0f32; t * val_dim];
        let fast_scan = kd == 32 && vd == 64;
        let mut done = false;
        #[cfg(target_arch = "x86_64")]
        if fast_scan && q8_kernel_mode() == 3 {
            unsafe {
                gdn_scan_avx512(q.as_ptr(), k.as_ptr(), v.as_ptr(), proj.as_ptr(),
                    g.a_log.as_ptr(), g.dt_bias.as_ptr(), g.o_norm.as_ptr(),
                    t, h, proj_stride, off_a, off_b, off_g,
                    state.as_mut_ptr(), out.as_mut_ptr());
            }
            done = true;
        }
        #[cfg(target_arch = "aarch64")]
        if fast_scan && q8_kernel_mode() == 4 {
            unsafe {
                gdn_scan_neon(q.as_ptr(), k.as_ptr(), v.as_ptr(), proj.as_ptr(),
                    g.a_log.as_ptr(), g.dt_bias.as_ptr(), g.o_norm.as_ptr(),
                    t, h, proj_stride, off_a, off_b, off_g,
                    state.as_mut_ptr(), out.as_mut_ptr());
            }
            done = true;
        }
        if !done {
            unsafe {
                gdn_scan_scalar(q.as_ptr(), k.as_ptr(), v.as_ptr(), proj.as_ptr(),
                    g.a_log.as_ptr(), g.dt_bias.as_ptr(), g.o_norm.as_ptr(),
                    t, h, kd, vd, proj_stride, off_a, off_b, off_g,
                    state.as_mut_ptr(), out.as_mut_ptr());
            }
        }
        prof_add(4, tg);
        g.o_proj.forward(&out, t)
    }

    fn attention_forward(&self, x: &[f32], t: usize, a: &AttnW) -> Vec<f32> {
        let d = self.d;
        let heads = self.heads;
        let dh = d / heads;
        let mut h = x.to_vec();
        Self::rmsnorm(&mut h, &a.norm1, t, d, 1e-5);
        let qkv = a.qkv.forward(&h, t);
        let ta = prof_t0();
        let scale = 1.0 / (dh as f32).sqrt();
        let nt = rayon::current_num_threads().max(1);
        // Heads are independent; parallelize one head per rayon task when
        // there is enough work. Keep the serial path for small t / nt=1
        // so fork/join overhead never hurts 1-thread inference.
        let par = nt > 1 && heads > 1 && t >= 8;
        let head_out = |hi: usize| -> Vec<f32> {
            let mut oh = vec![0f32; t * dh];
            let mut scores = vec![0f32; t];
            for qi in 0..t {
                let qoff = qi * 3 * d + hi * dh;
                let (k0, k1) = match a.window {
                    Some(w) => (qi.saturating_sub(w), (qi + w + 1).min(t)),
                    None => (0, t),
                };
                let span = k1 - k0;
                let mut maxs = f32::NEG_INFINITY;
                for k in 0..span {
                    let kj = k0 + k;
                    let koff = kj * 3 * d + d + hi * dh;
                    let mut s = 0f32;
                    for z in 0..dh { s += qkv[qoff + z] * qkv[koff + z]; }
                    s *= scale;
                    scores[k] = s;
                    if s > maxs { maxs = s; }
                }
                let mut sum = 0f32;
                for k in 0..span {
                    let e = (scores[k] - maxs).exp();
                    scores[k] = e; sum += e;
                }
                if sum <= 0.0 { continue; }
                let inv = 1.0 / sum;
                let row = &mut oh[qi * dh..(qi + 1) * dh];
                for k in 0..span {
                    let p = scores[k] * inv;
                    let voff = (k0 + k) * 3 * d + 2 * d + hi * dh;
                    for z in 0..dh { row[z] += p * qkv[voff + z]; }
                }
            }
            oh
        };
        let parts: Vec<(usize, Vec<f32>)> = if par {
            use rayon::prelude::*;
            (0..heads).into_par_iter().map(|hi| (hi, head_out(hi))).collect()
        } else {
            (0..heads).map(|hi| (hi, head_out(hi))).collect()
        };
        let mut ao = vec![0f32; t * d];
        for (hi, oh) in parts {
            for qi in 0..t {
                let dst = &mut ao[qi * d + hi * dh..qi * d + (hi + 1) * dh];
                dst.copy_from_slice(&oh[qi * dh..(qi + 1) * dh]);
            }
        }
        prof_add(6, ta);
        let o = a.out.forward(&ao, t);
        let mut x2 = vec![0f32; t * d];
        for i in 0..t * d { x2[i] = x[i] + o[i]; }
        let mut hn = x2.clone();
        Self::rmsnorm(&mut hn, &a.norm2, t, d, 1e-5);
        let f = Self::ffn_forward(&a.ffn, &hn, t, d);
        for i in 0..t * d { x2[i] += f[i]; }
        x2
    }

    fn ffn_forward(ffn: &FfnW, x: &[f32], t: usize, d: usize) -> Vec<f32> {
        let hidden = d * 2;
        let w12 = ffn.w12.forward(x, t);
        let tm = prof_t0();
        let mut mid = vec![0f32; t * hidden];
        for ti in 0..t {
            let row = &w12[ti * hidden * 2..(ti + 1) * hidden * 2];
            for i in 0..hidden {
                let a = row[i];
                let b = row[hidden + i];
                mid[ti * hidden + i] = Self::silu(a) * b;
            }
        }
        prof_add(5, tm);
        ffn.w3.forward(&mid, t)
    }

    fn gdn_block_forward(&self, x: &[f32], t: usize, blk: &GdnBlockW) -> Vec<f32> {
        let d = self.d;
        let mut hn = x.to_vec();
        Self::rmsnorm(&mut hn, &blk.norm1, t, d, 1e-5);
        let mut hrev = vec![0f32; t * d];
        for ti in 0..t {
            hrev[ti * d..(ti + 1) * d].copy_from_slice(&hn[(t - 1 - ti) * d..(t - ti) * d]);
        }
        // Forward/backward GDN directions are independent; run in parallel
        // when a multi-thread pool is active (1 thread stays serial).
        let par = rayon::current_num_threads() > 1 && t >= 8;
        let (yf, ybr) = if par {
            rayon::join(|| self.gdn_forward(&hn, t, &blk.fwd),
                        || self.gdn_forward(&hrev, t, &blk.bwd))
        } else {
            (self.gdn_forward(&hn, t, &blk.fwd),
             self.gdn_forward(&hrev, t, &blk.bwd))
        };
        let mut yb = vec![0f32; t * d];
        for ti in 0..t {
            yb[ti * d..(ti + 1) * d].copy_from_slice(&ybr[(t - 1 - ti) * d..(t - ti) * d]);
        }
        let mut ycat = vec![0f32; t * d * 2];
        for ti in 0..t {
            ycat[ti * 2 * d..ti * 2 * d + d].copy_from_slice(&yf[ti * d..(ti + 1) * d]);
            ycat[ti * 2 * d + d..(ti + 1) * 2 * d].copy_from_slice(&yb[ti * d..(ti + 1) * d]);
        }
        let proj = blk.proj.forward(&ycat, t);
        let mut x2 = vec![0f32; t * d];
        for i in 0..t * d { x2[i] = x[i] + proj[i]; }
        let mut hn2 = x2.clone();
        Self::rmsnorm(&mut hn2, &blk.norm2, t, d, 1e-5);
        let f = Self::ffn_forward(&blk.ffn, &hn2, t, d);
        for i in 0..t * d { x2[i] += f[i]; }
        x2
    }

    /// Run model on one chunk (chars.len() <= max_len). Returns final hidden states,
    /// seg log-softmax, pinyin argmax ids, POS argmax ids.
    fn forward_chunk(&self, chars: &[char], gate: &PinyinGate)
        -> (Vec<f32>, Vec<[f32; 4]>, Vec<usize>, Vec<usize>) {
        let tc = prof_t0();
        let t = chars.len();
        let d = self.d;
        assert!(t <= self.max_len, "chunk {t} > max_len {}", self.max_len);
        let mut h = vec![0f32; t * d];
        for (ti, c) in chars.iter().enumerate() {
            let id = *self.char2id.get(c).unwrap_or(&1);
            let tid = char_type(*c);
            let off = ti * d;
            for k in 0..d {
                h[off + k] = self.tok_emb[id * d + k]
                    + self.type_emb[tid * d + k]
                    + self.pos_emb[ti * d + k];
            }
        }
        for blk in &self.blocks {
            h = match blk {
                BlockW::Gdn(b) => self.gdn_block_forward(&h, t, b),
                BlockW::Attn(a) => self.attention_forward(&h, t, a),
            };
        }
        Self::rmsnorm(&mut h, &self.norm, t, d, 1e-5);
        let seg = self.seg_head.forward(&h, t);
        let py = self.py_head.forward(&h, t);
        let pos = self.pos_head.forward(&h, t);
        let mut seg_lp = Vec::with_capacity(t);
        let mut py_ids = Vec::with_capacity(t);
        let mut pos_ids = Vec::with_capacity(t);
        let npy = self.py_names.len();
        let npos = self.pos_tags.len();
        for ti in 0..t {
            let s = &seg[ti * 4..(ti + 1) * 4];
            let m = s[0].max(s[1]).max(s[2]).max(s[3]);
            let mut e = [0f32; 4];
            let mut sum = 0f32;
            for k in 0..4 { e[k] = (s[k] - m).exp(); sum += e[k]; }
            let ln = sum.ln();
            seg_lp.push([s[0] - m - ln, s[1] - m - ln, s[2] - m - ln, s[3] - m - ln]);
            let pr = &py[ti * npy..(ti + 1) * npy];
            py_ids.push(gate.pick(chars[ti], pr).unwrap_or_else(|| argmax_f32(pr)));
            let po = &pos[ti * npos..(ti + 1) * npos];
            pos_ids.push(argmax_f32(po));
        }
        prof_add(8, tc);
        (h, seg_lp, py_ids, pos_ids)
    }

    fn en_word_phones(&self, h: &[f32], t: usize, s: usize, e: usize,
                      word: &str, en: &EnglishTables) -> Vec<String> {
        let d = self.d;
        let mut pooled = vec![0f32; d];
        for c in s..e {
            for k in 0..d { pooled[k] += h[c * d + k]; }
        }
        let cnt = (e - s).max(1) as f32;
        for v in pooled.iter_mut() { *v /= cnt; }
        let spell_logits = self.en_spell_head.one(&pooled);
        if argmax_f32(&spell_logits) == 1 {
            return en.spell_word_phones(word);
        }
        let k_up = self.g2p_upsample.max(1);
        let mut names: Vec<String> = Vec::new();
        let mut prev = -1i32;
        for c in s..e.min(t) {
            for ki in 0..k_up {
                let mut inp = vec![0f32; d];
                for j in 0..d {
                    inp[j] = h[c * d + j] + self.g2p_subpos[ki * d + j];
                }
                let lg = self.en_g2p_head.one(&inp);
                let id = argmax_f32(&lg) as i32;
                if id != prev && id != 0 {
                    let idx = (id - 1) as usize;
                    if idx < self.en_phone_names.len() {
                        names.push(self.en_phone_names[idx].clone());
                    }
                }
                prev = id;
            }
        }
        if names.is_empty() {
            return en.spell_word_phones(word);
        }
        names
    }
}

/// Single M2 model container (v1 FP32 / v2 Q8; GDN linear + SWA).
struct M2Weights(M2Model);

impl M2Weights {
    fn from_bytes(b: &[u8], label: &str) -> Result<Self, String> {
        Ok(M2Weights(M2Model::from_bytes(b, label)?))
    }

    fn max_len(&self) -> usize { self.0.max_len }
    fn py_names(&self) -> &[String] { &self.0.py_names }
    fn pos_tags(&self) -> &[String] { &self.0.pos_tags }

    fn forward_chunk(&self, chars: &[char], gate: &PinyinGate)
        -> (Vec<f32>, Vec<[f32; 4]>, Vec<usize>, Vec<usize>) {
        self.0.forward_chunk(chars, gate)
    }

    fn en_word_phones(&self, h: &[f32], t: usize, s: usize, e: usize,
                      word: &str, en: &EnglishTables) -> Vec<String> {
        self.0.en_word_phones(h, t, s, e, word, en)
    }
}

fn argmax_f32(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] { best = i; }
    }
    best
}

fn labels_to_spans(labels: &[usize]) -> Vec<(usize, usize)> {
    let n = labels.len();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<usize> = None;
    for (k, &lab) in labels.iter().enumerate() {
        match lab {
            0 => {
                if let Some(c) = cur.take() { spans.push((c, k)); }
                spans.push((k, k + 1));
            }
            1 => {
                if let Some(c) = cur.replace(k) { spans.push((c, k)); }
            }
            2 => { if cur.is_none() { cur = Some(k); } }
            _ => {
                let c = cur.take().unwrap_or(k);
                spans.push((c, k + 1));
            }
        }
    }
    if let Some(c) = cur { spans.push((c, n)); }
    let mut sorted = spans;
    sorted.sort_by_key(|x| x.0);
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    for (s, e) in sorted {
        if e <= pos { continue; }
        if s > pos {
            for q in pos..s { out.push((q, q + 1)); }
        }
        let s = s.max(pos);
        if e > s { out.push((s, e)); pos = e; }
    }
    for q in pos..n { out.push((q, q + 1)); }
    out
}

// ------------------------------------------------------------------ tokens

const PUNCT_CHAR_ID: &[(char, u16)] = &[
    ('。', 1), ('.', 1), ('．', 1), ('，', 2), (',', 2), ('､', 2),
    ('—', 2), ('–', 2), ('-', 2), ('－', 2), ('、', 3),
    ('（', 4), ('(', 4), ('［', 4), ('[', 4), ('{', 4), ('「', 4), ('『', 4),
    ('“', 4), ('‘', 4), ('《', 4), ('〈', 4), ('【', 4),
    ('）', 5), (')', 5), ('］', 5), (']', 5), ('}', 5), ('」', 5), ('』', 5),
    ('”', 5), ('’', 5), ('》', 5), ('〉', 5), ('】', 5),
    ('：', 6), (':', 6), ('？', 7), ('?', 7), ('！', 8), ('!', 8),
    ('；', 9), (';', 9), ('…', 10),
];

fn punct_id(c: char) -> Option<u16> {
    PUNCT_CHAR_ID.iter().find(|(x, _)| *x == c).map(|(_, id)| *id)
}

struct IdsTable {
    names: Vec<String>,
    name2id: HashMap<String, u16>,
}

impl IdsTable {
    fn from_text(raw: &str) -> Result<Self, String> {
        let mut names = vec![String::new(); 309];
        let mut name2id = HashMap::new();
        for line in raw.lines() {
            if line.trim().is_empty() { continue; }
            let mut it = line.splitn(2, '\t');
            let id: usize = it.next().unwrap().parse().unwrap_or(0);
            let name = it.next().unwrap_or("").to_string();
            if id < names.len() {
                names[id] = name.clone();
                name2id.insert(name, id as u16);
            }
        }
        Ok(Self { names, name2id })
    }
    fn id_of(&self, name: &str) -> Option<u16> {
        if let Some(v) = self.name2id.get(name) { return Some(*v); }
        let rest = name.strip_prefix("en_")?;
        let mut r = String::new();
        for ch in rest.chars() {
            let c = match ch { 'ɝ' => 'ɜ', 'ɒ' => 'ɔ', 'g' => 'ɡ', x => x };
            if matches!(c, 'ˈ' | 'ˌ' | 'ː') { continue; }
            r.push(c);
        }
        if r.is_empty() { return None; }
        self.name2id.get(&format!("en_{r}")).copied()
    }
    fn is_final(&self, tok: u16) -> bool {
        let nm = self.names.get(tok as usize).map(String::as_str).unwrap_or("");
        if nm.starts_with("zh_") {
            nm.chars().last().map(|c| c.is_ascii_digit()).unwrap_or(false)
        } else if let Some(rest) = nm.strip_prefix("en_") {
            const EN_VOWELS: [&str; 21] = [
                "aɪ", "aʊ", "eɪ", "i", "o", "oʊ", "u", "æ", "ɐ", "ɑ", "ɔ", "ɔɪ",
                "ə", "ɚ", "ɛ", "ɜ", "ɪ", "ɪə", "ʊ", "ʌ", "ᵻ",
            ];
            EN_VOWELS.contains(&rest)
        } else { false }
    }
}

fn syllable_starts(tokens: &[u16], wids: &[i32], ids: &IdsTable) -> Vec<bool> {
    let n = tokens.len();
    let mut out = vec![false; n];
    let mut prev_final = true;
    let mut seen_vowel = false;
    let mut onset: Option<usize> = None;
    let mut en_run_first: Option<usize> = None;
    let mut prev_wid: Option<i32> = None;
    for j in 0..n {
        let tok = tokens[j];
        let nm = ids.names.get(tok as usize).map(String::as_str).unwrap_or("");
        if (1..=10).contains(&tok) || nm.starts_with("P_") || nm == "PAD" {
            prev_final = true; seen_vowel = false; onset = None;
            en_run_first = None; prev_wid = None;
            continue;
        }
        let wid = wids.get(j).copied().unwrap_or(-1);
        let word_change = prev_wid.is_none() || prev_wid != Some(wid);
        prev_wid = Some(wid);
        if word_change {
            seen_vowel = false; onset = None; en_run_first = None;
        }
        if nm.starts_with("zh_") {
            if ids.is_final(tok) {
                if prev_final { out[j] = true; }
                prev_final = true;
            } else {
                out[j] = prev_final;
                prev_final = false;
            }
            continue;
        }
        if nm.starts_with("en_") {
            if word_change || en_run_first.is_none() {
                en_run_first = Some(j);
                seen_vowel = false;
                onset = None;
                out[j] = true;
            }
            if ids.is_final(tok) {
                if seen_vowel {
                    out[onset.unwrap_or(j)] = true;
                }
                seen_vowel = true;
                onset = None;
            } else if seen_vowel && onset.is_none() {
                onset = Some(j);
            }
            continue;
        }
        out[j] = prev_final;
        prev_final = false;
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct M2TokenStream {
    pub tokens: Vec<u16>,
    pub word_start: Vec<bool>,
    pub syl_start: Vec<bool>,
    pub tail_punct: Vec<u8>,
    pub words: Vec<String>,
    pub pos: Vec<String>,
    pub readings: Vec<String>,
    /// 该词是否由前端的“单字动词+在”韵律词拼接而来（UI 反色标记用）
    pub merged: Vec<bool>,
}

pub struct M2 {
    pub tn: TextNormalizer,
    model: M2Weights,              // light frontend weights: frontend.bin
    /// full frontend weights: frontend_full.bin (loaded lazily on demand).
    full_ref: Option<(SharedSource, String)>,
    model_full: OnceLock<Option<M2Weights>>,
    front_light: bool,
    post: PostRules,
    gate: PinyinGate,
    g2pw_gate: G2pwRuntimeGate,
    en: EnglishTables,
    ids: IdsTable,
    max_chars: usize,
}

/// 单个拉丁字母在中英混排/中文语境里按字母名读（A级→A/ei/，不是冠词 a /ə/）；
/// 纯英文里的冠词 "A cat" / "a book" 仍按英文词读。
fn single_letter_is_spelled(chars: &[char], i: usize, e: usize) -> bool {
    if e != i + 1 { return false; }
    let c = chars[i];
    if !c.is_ascii_alphabetic() { return false; }
    let prev = (0..i).rev().map(|k| chars[k]).find(|x| !x.is_whitespace());
    let next = (e..chars.len()).map(|k| chars[k]).find(|x| !x.is_whitespace());
    let prev_cjk = prev.map(crate::is_cjk).unwrap_or(false);
    let next_cjk = next.map(crate::is_cjk).unwrap_or(false);
    let has_cjk = chars.iter().any(|&x| crate::is_cjk(x));
    let zh_sep = |ch: Option<char>| ch.map(|x| x == '、').unwrap_or(false);
    let list_sep = |ch: Option<char>| ch.map(|x| "、，,；;：:／/".contains(x)).unwrap_or(false);
    if zh_sep(prev) || zh_sep(next) { return true; }
    if has_cjk && (list_sep(prev) || list_sep(next)) { return true; }
    if prev_cjk || next_cjk {
        if c.is_ascii_uppercase() { return true; }
        // 小写字母：紧邻中文时按字母名（a级），但 "a book" 这种后接小写英文词仍按冠词
        if next_cjk { return true; }
        let next_lower = next.map(|x| x.is_ascii_lowercase()).unwrap_or(false);
        if prev_cjk && !next_lower { return true; }
    }
    if c.is_ascii_uppercase() {
        // 英文冠词 "A cat"：句首（前面没有字母数字）且后接小写英文词 → 仍按词读
        let article = c == 'A'
            && next.map(|x| x.is_ascii_lowercase()).unwrap_or(false)
            && !prev.map(|x| x.is_ascii_alphanumeric()).unwrap_or(false);
        return !article;
    }
    false
}

fn find_word_spans(chars: &[char]) -> Vec<(usize, usize)> {    // same regex as Python WORD_RE: [A-Za-z]+(?:['’][A-Za-z]+)?
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !chars[i].is_ascii_alphabetic() { i += 1; continue; }
        let start = i;
        while i < n && chars[i].is_ascii_alphabetic() { i += 1; }
        if i < n && (chars[i] == '\'' || chars[i] == '’')
            && i + 1 < n && chars[i + 1].is_ascii_alphabetic() {
            i += 1;
            while i < n && chars[i].is_ascii_alphabetic() { i += 1; }
        }
        out.push((start, i));
    }
    out
}

impl M2 {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_named(dir, "frontend.bin", Some("frontend_full.bin"))
    }

    pub fn load_named(dir: &Path, model_file: &str, full_file: Option<&str>) -> Result<Self, String> {
        Self::load_source(crate::shared_dir(dir), model_file, full_file)
    }

    /// 从统一资产源加载（Android 直接读 APK assets，不落盘）。
    pub fn load_source(source: SharedSource, model_file: &str, full_file: Option<&str>)
        -> Result<Self, String> {
        let tn = textnorm::TextNormalizer::load_source(source.clone())?;
        let model = M2Weights::from_bytes(&source.read(model_file)?, model_file)?;
        let full_ref = full_file
            .filter(|name| source.exists(name))
            .map(|name| (source.clone(), name.to_string()));
        let ids = IdsTable::from_text(&source.read_string("ids_v3.tsv")?)?;
        let post = PostRules::load();
        let gate = PinyinGate::load(model.py_names());
        let g2pw_gate = G2pwRuntimeGate::load();
        let en = EnglishTables::load();
        let max_chars = model.max_len().min(256);
        let want_full = std::env::var("TTS_FRONT_LIGHT")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false")).unwrap_or(false);
        let front_light = !(want_full && full_ref.is_some());
        Ok(Self { tn, model, full_ref, model_full: OnceLock::new(), front_light,
                  post, gate, g2pw_gate, en, ids, max_chars })
    }

    /// 切换前端：true=轻模型（Q8 量化 + SIMD），false=完整模型（FP32 + SIMD）。
    /// Keep light frontend when frontend_full.bin is absent.
    pub fn set_front_light(&mut self, on: bool) {
        self.front_light = if on { true } else { self.full_ref.is_none() };
    }

    pub fn is_front_light(&self) -> bool {
        self.front_light || self.full_ref.is_none()
    }

    fn full_model(&self) -> Option<&M2Weights> {
        let (source, name) = self.full_ref.as_ref()?;
        self.model_full.get_or_init(|| {
            match source.read(name)
                .and_then(|b| M2Weights::from_bytes(b.as_slice(), name)) {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!("[m2] full model load failed ({name}): {e}");
                    None
                }
            }
        }).as_ref()
    }

    /// 预加载完整前端权重（若当前选择完整模式）；轻量模型已在构造时加载。
    pub fn preload(&self) {
        if !self.front_light {
            let _ = self.full_model();
        }
    }

    #[inline]
    fn active_model(&self) -> &M2Weights {
        if !self.front_light {
            if let Some(m) = self.full_model() { return m; }
        }
        &self.model
    }

    pub fn normalize(&self, text: &str, lang: &str) -> String {
        let text = text.replace(['\n', '\r'], " ");
        let text = crate::rules::fold_fullwidth(&text);
        let text = crate::rules::drop_letter_dash_digit(&text);
        let text = crate::rules::collapse_digit_spaces(&text);
        let text = crate::rules::normalize_math_ops(&text);
        let text = crate::rules::dash_fallback(&text);
        self.tn.normalize(&text, lang)
    }

    fn split_chunks(&self, chars: &[char]) -> Vec<(usize, usize)> {
        let n = chars.len();
        if n <= self.max_chars { return vec![(0, n)]; }
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < n {
            let mut end = (start + self.max_chars).min(n);
            if end < n {
                let mut best: isize = -1;
                let lo = start + (self.max_chars / 3).max(1);
                let mut i = end;
                while i > lo {
                    let c = chars[i - 1];
                    if "。！？!?，,；;：:、 ".contains(c) { best = i as isize; break; }
                    i -= 1;
                }
                if best < 0 { best = end as isize; }
                let mut b = best as usize;
                while b < n && b > start
                    && chars[b - 1].is_ascii_alphabetic()
                    && chars[b].is_ascii_alphabetic() { b -= 1; }
                if b <= start { b = end; }
                end = b;
            }
            chunks.push((start, end));
            start = end;
        }
        chunks
    }

    fn predict_norm(&self, norm_chars: &[char]) -> (Vec<usize>, Vec<Option<String>>,
        Vec<Option<String>>, HashMap<(usize, usize), Vec<String>>) {
        let n = norm_chars.len();
        let mut seg_abs = vec![0usize; n];
        let mut py_abs: Vec<Option<String>> = vec![None; n];
        let mut pos_abs: Vec<Option<String>> = vec![None; n];
        let mut en_map: HashMap<(usize, usize), Vec<String>> = HashMap::new();
        // 纯英文且所有词都在英文词典/IPA 表里时，模型输出的 seg/py/pos
        // 和 en_spell/en_g2p 全部不会被用到 → 直接跳过整段模型前向（零掉点）。
        if !norm_chars.iter().any(|c| crate::is_cjk(*c)) {
            let mut all_known = true;
            for (s, e) in find_word_spans(norm_chars) {
                let w: String = norm_chars[s..e].iter().collect();
                if !self.en.is_known_word(&w) {
                    all_known = false;
                    break;
                }
            }
            if all_known {
                return (seg_abs, py_abs, pos_abs, en_map);
            }
        }
        let model = self.active_model();
        for (cs, ce) in self.split_chunks(norm_chars) {
            let chunk = &norm_chars[cs..ce];
            let l = chunk.len();
            let (h, seg_lp, py_ids, pos_ids) = model.forward_chunk(chunk, &self.gate);
            let seg: Vec<usize> = seg_lp.iter().map(|v| argmax_f32(v)).collect();
            let py_names = model.py_names();
            let pos_tags = model.pos_tags();
            for k in 0..l {
                seg_abs[cs + k] = seg[k];
                py_abs[cs + k] = py_names.get(py_ids[k]).cloned();
                pos_abs[cs + k] = pos_tags.get(pos_ids[k]).cloned();
            }
            let en_spans = find_word_spans(chunk);
            for (s, e) in en_spans {
                let w: String = chunk[s..e].iter().collect();
                if self.en.is_known_word(&w) {
                    continue; // dictionary IPA is authoritative for known words
                }
                let names = model.en_word_phones(&h, l, s, e, &w, &self.en);
                en_map.insert((cs + s, cs + e), names);
            }
        }
        (seg_abs, py_abs, pos_abs, en_map)
    }

    pub fn tokenize(&self, text: &str) -> M2TokenStream {
        self.tokenize_with_gate(text, true)
    }

    fn tokenize_with_gate(&self, text: &str, apply_g2pw: bool) -> M2TokenStream {
        let prof = std::env::var("M2_PROFILE").is_ok();
        let t_norm = crate::time::Instant::now();
        let lang = if text.chars().any(crate::is_cjk) { "zh" } else { "en" };
        let norm = self.normalize(text, lang);
        let t_norm = t_norm.elapsed().as_secs_f64() * 1000.0;
        let norm_chars: Vec<char> = norm.chars().collect();
        let stage0 = if prof_on() { Some(prof_snap()) } else { None };
        let t_pred = crate::time::Instant::now();
        let (seg_abs, mut py_abs, pos_abs, en_map) = self.predict_norm(&norm_chars);
        let gate_starts: Vec<bool> = seg_abs.iter().map(|&x| x == 0 || x == 1).collect();
        let gate_ends: Vec<bool> = seg_abs.iter().map(|&x| x == 0 || x == 3).collect();
        let gate_hits = if apply_g2pw {
            self.g2pw_gate.apply(&norm_chars, &mut py_abs,
                                 Some(&gate_starts), Some(&gate_ends));
            self.g2pw_gate.matched_spans(&norm_chars,
                                         Some(&gate_starts), Some(&gate_ends))
        } else {
            Vec::new()
        };
        let t_pred = t_pred.elapsed().as_secs_f64() * 1000.0;
        let t_post = crate::time::Instant::now();
        let mut tokens: Vec<u16> = Vec::new();
        let mut wids: Vec<i32> = Vec::new();
        let mut all_words: Vec<String> = Vec::new();
        let mut all_tags: Vec<String> = Vec::new();
        let mut all_readings: Vec<String> = Vec::new();
        let mut all_merged: Vec<bool> = Vec::new();
        let mut word_counter: i32 = 0;
        let mut i = 0usize;
        let n = norm_chars.len();
        while i < n {
            let c = norm_chars[i];
            if crate::is_cjk(c) {
                let mut j = i;
                let mut buf: Vec<char> = Vec::new();
                let mut positions: Vec<usize> = Vec::new();
                while j < n {
                    if crate::is_cjk(norm_chars[j]) {
                        buf.push(norm_chars[j]); positions.push(j); j += 1;
                    } else if norm_chars[j].is_whitespace() && j + 1 < n
                        && crate::is_cjk(norm_chars[j + 1]) {
                        j += 1;
                    } else { break; }
                }
                let run_chars = buf;
                let labels: Vec<usize> = positions.iter().map(|&p| seg_abs[p]).collect();
                let spans = labels_to_spans(&labels);
                let words: Vec<String> = spans.iter()
                    .map(|&(s, e)| run_chars[s..e].iter().collect()).collect();
                let mut base_py: Vec<String> = positions.iter().map(|&p| {
                    py_abs[p].clone().unwrap_or_else(|| "e5".to_string())
                }).collect();
                // Minimal mode: model readings are authoritative; the lexicon is
                // used only for segmentation DP, never to override pinyin.
                let mut tags: Vec<String> = Vec::new();
                for &(s, e) in &spans {
                    let endpos = positions[e - 1];
                    let tag = pos_abs[endpos].clone().unwrap_or_else(|| "n".to_string());
                    tags.push(tag);
                }
                // 单字动词 + 介词“在”合成一个韵律词（站在/立在/坐在/放在…）；
                // 避免在“在”前产生 word_start 造成不自然停顿。
                let (spans, words, tags, merged_flags) = {
                    let mut ms: Vec<(usize, usize)> = Vec::new();
                    let mut mw: Vec<String> = Vec::new();
                    let mut mt: Vec<String> = Vec::new();
                    let mut mm: Vec<bool> = Vec::new();
                    for ((&(s, e), w), t) in spans.iter().zip(words.iter()).zip(tags.iter()) {
                        let merge = match (mw.last(), mt.last()) {
                            (Some(pw), Some(pt)) => pw.chars().count() == 1
                                && matches!(pt.as_str(), "v" | "vd" | "vn")
                                && w == "在" && t == "p",
                            _ => false,
                        };
                        if merge {
                            let idx = ms.len() - 1;
                            let ps = ms[idx].0;
                            ms[idx] = (ps, e);
                            mw[idx].push_str(w);
                            mm[idx] = true;
                        } else {
                            ms.push((s, e));
                            mw.push(w.clone());
                            mt.push(t.clone());
                            mm.push(false);
                        }
                    }
                    (ms, mw, mt, mm)
                };
                // rules expect per-char POS tags (word-level output keeps `tags`)
                let mut char_tags: Vec<String> = Vec::new();
                for (w, t) in words.iter().zip(tags.iter()) {
                    for _ in 0..w.chars().count() {
                        char_tags.push(t.clone());
                    }
                }
                // Model-post rules: authoritative neutral-tone dict/rules ->
                // authoritative erhua dict/rules (ɻ) -> 一/不/3+3 sandhi.
                let run_protected: Vec<bool> = positions.iter()
                    .map(|&p| gate_hits.iter().any(|&(a, b)| p >= a && p < b))
                    .collect();
                let aligned = self.post.postprocess(
                    &run_chars, &base_py, &char_tags, &run_protected);
                let mut char_word = vec![0usize; run_chars.len()];
                for (wi, &(s, e)) in spans.iter().enumerate() {
                    for k in s..e { char_word[k] = word_counter as usize + wi; }
                }
                let mut word_py: Vec<Vec<String>> = vec![Vec::new(); words.len()];
                let mut word_ph: Vec<Vec<String>> = vec![Vec::new(); words.len()];
                for k in 0..run_chars.len() {
                    let Some(syl) = &aligned[k] else { continue };
                    let phs = self.post.syl_phones(syl);
                    let wid = char_word[k] as i32;
                    let wi = (wid - word_counter) as usize;
                    let mut ids_for_syl = Vec::new();
                    for ph in &phs {
                        let pid = self.ids.id_of(ph);
                        if let Some(pid) = pid {
                            tokens.push(pid);
                            wids.push(wid);
                            ids_for_syl.push(pid);
                        }
                    }
                    if wi < words.len() {
                        word_py[wi].push(syl.clone());
                        word_ph[wi].extend(phs.clone());
                    }
                    let _ = ids_for_syl;
                }
                for wi in 0..words.len() {
                    let _ = &word_ph[wi];
                    all_words.push(words[wi].clone());
                    all_tags.push(tags[wi].clone());
                    all_readings.push(word_py[wi].join(" "));
                    all_merged.push(merged_flags.get(wi).copied().unwrap_or(false));
                    // word_ph not stored in stream; keep readings only
                }
                word_counter += words.len() as i32;
                i = j;
                continue;
            }
            if punct_id(c).is_some() || c == '…' || c == '.' {
                if c == '.' || c == '…' {
                    let mut j = i;
                    while j < n && (norm_chars[j] == '.' || norm_chars[j] == '…') { j += 1; }
                    let run_len = j - i;
                    let pid = if run_len >= 2 || c == '…' { 10 } else { 1 };
                    tokens.push(pid); wids.push(-1); i = j;
                } else if "-—–－".contains(c) {
                    let mut j = i;
                    while j < n && "-—–－".contains(norm_chars[j]) { j += 1; }
                    tokens.push(2); wids.push(-1); i = j;
                } else {
                    tokens.push(punct_id(c).unwrap()); wids.push(-1); i += 1;
                }
                continue;
            }
            if c.is_ascii_alphabetic() {
                if let Some((s, e)) = find_word_spans(&norm_chars[i..]).into_iter().next()
                    .filter(|&(s, _)| s == 0) {
                    let w: String = norm_chars[i..i + e].iter().collect();
                    let names = if single_letter_is_spelled(&norm_chars, i, i + e) {
                        strip_marks(&letter_names(&w))
                    } else if let Some(known) = self.en.lookup_known(&w) {
                        known
                    } else {
                        en_map.get(&(i, i + e)).cloned()
                            .unwrap_or_else(|| self.en.word_phones(&w))
                    };
                    let mut any = false;
                    for p in &names {
                        if let Some(pid) = self.ids.id_of(&format!("en_{p}")) {
                            tokens.push(pid);
                            wids.push(word_counter);
                            any = true;
                        }
                    }
                    if any {
                        all_words.push(w.clone());
                        all_tags.push("EN".into());
                        all_readings.push(names.join(" "));
                        all_merged.push(false);
                        word_counter += 1;
                    }
                    let _ = s;
                    i += e;
                    continue;
                }
            }
            if c.is_whitespace() { i += 1; continue; }
            i += 1;
        }
        if tokens.is_empty() {
            return M2TokenStream::default();
        }
        let t_post = t_post.elapsed().as_secs_f64() * 1000.0;
        if prof {
            eprintln!("[m2] norm={t_norm:.2}ms model={t_pred:.2}ms rules={t_post:.2}ms total={:.2}ms",
                      t_norm + t_pred + t_post);
        }
        if let Some(a) = stage0 {
            let b = prof_snap();
            let d = |i: usize| (b[i].saturating_sub(a[i]) as f64) / 1e6;
            eprintln!("[m2-stage] chunk={:.2} prep={:.2} q8={:.2} f32={:.2} conv={:.2} gdn={:.2} ffnmid={:.2} attn={:.2} norm={:.2}",
                      d(8), d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7));
        }
        let mut word_start = vec![false; tokens.len()];
        let mut seen_w: HashSet<i32> = HashSet::new();
        for (k, &wid) in wids.iter().enumerate() {
            if wid >= 0 && seen_w.insert(wid) {
                word_start[k] = true;
            }
        }
        let syl_start = syllable_starts(&tokens, &wids, &self.ids);
        let mut tail_punct = vec![0u8; tokens.len()];
        for k in 0..tokens.len() {
            if !(1..=10).contains(&tokens[k]) && k + 1 < tokens.len()
                && (1..=10).contains(&tokens[k + 1]) {
                tail_punct[k] = tokens[k + 1] as u8;
            }
        }
        M2TokenStream { tokens, word_start, syl_start, tail_punct,
                        words: all_words, pos: all_tags, readings: all_readings,
                        merged: all_merged }
    }

    /// Model/gate predicted base reading for a short user input word (APK autofill).
    pub fn reading_hint(&self, text: &str) -> String {
        let ts = self.tokenize(text);
        ts.readings.iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Replace runtime user G2PW supplement (APK user dictionary).
    pub fn set_user_gate_file(&mut self, path: Option<&Path>) {
        self.g2pw_gate.reload_user(path);
    }

    pub fn describe(&self, text: &str) -> String {
        let lang = if text.chars().any(crate::is_cjk) { "zh" } else { "en" };
        let norm = self.normalize(text, lang);
        let chars: Vec<char> = norm.chars().collect();
        let (seg_abs, _, _, _) = self.predict_norm(&chars);
        let gate_starts: Vec<bool> = seg_abs.iter().map(|&x| x == 0 || x == 1).collect();
        let gate_ends: Vec<bool> = seg_abs.iter().map(|&x| x == 0 || x == 3).collect();
        let hits = self.g2pw_gate.matched_spans(
            &chars, Some(&gate_starts), Some(&gate_ends));
        let gated = self.tokenize_with_gate(text, true);
        let raw = self.tokenize_with_gate(text, false);
        let rev = "\x1b[7m";
        let reset = "\x1b[0m";
        let fmt_unit = |word_text: &str, gated: &str, raw: Option<&str>, merged: bool| -> String {
            let mut s = String::new();
            if merged {
                s.push_str(rev); s.push_str(word_text); s.push_str(reset);
            } else {
                s.push_str(word_text);
            }
            let g = gated.trim();
            if !g.is_empty() { s.push(' '); s.push_str(g); }
            if let Some(r) = raw {
                let r = r.trim();
                if !r.is_empty() {
                    s.push(' '); s.push_str(rev); s.push_str(r); s.push_str(reset);
                }
            }
            s
        };
        // 每个词的字符区间（用于把跨模型词的 gate 词归成一个显示块）
        let mut wspans: Vec<Option<(usize, usize)>> = Vec::with_capacity(gated.words.len());
        let mut cur = 0usize;
        for w in &gated.words {
            let wcs: Vec<char> = w.chars().collect();
            let sp = if wcs.is_empty() { None } else {
                chars.get(cur..).and_then(|hay|
                    hay.windows(wcs.len()).position(|x| x == wcs.as_slice()))
                    .map(|rel| (cur + rel, cur + rel + wcs.len()))
            };
            if let Some((_, e)) = sp { cur = e; }
            wspans.push(sp);
        }
        let mut parts: Vec<String> = Vec::new();
        let mut i = 0usize;
        while i < gated.words.len() {
            let hit = wspans[i].and_then(|(ws, we)| {
                hits.iter().copied().find(|&(a, b)| a < we && ws < b)
            });
            if let Some((ha, hb)) = hit {
                let mut j = i;
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                let mut gread: Vec<&str> = Vec::new();
                let mut rread: Vec<&str> = Vec::new();
                let mut merged = false;
                while j < gated.words.len() {
                    let ov = wspans[j].map(|(ws, we)| ws < hb && we > ha).unwrap_or(false);
                    if !ov { break; }
                    if let Some((ws, we)) = wspans[j] {
                        lo = lo.min(ws); hi = hi.max(we);
                    }
                    let gr = gated.readings.get(j).map(|s| s.trim()).unwrap_or("");
                    if !gr.is_empty() { gread.push(gr); }
                    let rr = raw.readings.get(j).map(|s| s.trim()).unwrap_or(gr);
                    if !rr.is_empty() { rread.push(rr); }
                    merged |= gated.merged.get(j).copied().unwrap_or(false);
                    j += 1;
                }
                if j == i { i += 1; continue; }
                let unit_word: String = if hi > lo {
                    chars[lo..hi].iter().collect()
                } else {
                    gated.words[i..j].join("")
                };
                parts.push(fmt_unit(&unit_word, &gread.join(" "),
                                   Some(&rread.join(" ")), merged));
                i = j;
            } else {
                let w = &gated.words[i];
                let r = gated.readings.get(i).map(String::as_str).unwrap_or("");
                let merged = gated.merged.get(i).copied().unwrap_or(false);
                parts.push(fmt_unit(w, r, None, merged));
                i += 1;
            }
        }
        format!("词/读音: {}", parts.join("/"))
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    fn apply_with_gate(g: &G2pwRuntimeGate, text: &str) -> Vec<Option<String>> {
        let chars: Vec<char> = text.chars().collect();
        let mut py = vec![None; chars.len()];
        g.apply(&chars, &mut py, None, None);
        py
    }

    #[test]
    fn boundary_gate_aligns_segmentation_word_edges() {
        // S S S: all single-char words; multi-char gate spans may cover a
        // sequence of complete words (dictionary phrase split by M2), but a
        // span must still start/end on word edges.
        let st = [true, true, true];
        let en = [true, true, true];
        assert!(G2pwRuntimeGate::boundary_ok(0, 1, Some(&st), Some(&en)));
        assert!(G2pwRuntimeGate::boundary_ok(0, 2, Some(&st), Some(&en)));
        assert!(G2pwRuntimeGate::boundary_ok(0, 3, Some(&st), Some(&en)));
        assert!(G2pwRuntimeGate::boundary_ok(1, 3, Some(&st), Some(&en)));
        // B E, B E: each 2-char word is complete, sequence of both is allowed,
        // partial overlaps that start/end mid-word fail.
        let st = [true, false, true, false];
        let en = [false, true, false, true];
        assert!(G2pwRuntimeGate::boundary_ok(0, 2, Some(&st), Some(&en)));
        assert!(G2pwRuntimeGate::boundary_ok(2, 4, Some(&st), Some(&en)));
        assert!(G2pwRuntimeGate::boundary_ok(0, 4, Some(&st), Some(&en)));
        assert!(!G2pwRuntimeGate::boundary_ok(1, 3, Some(&st), Some(&en)));
        // B M E: whole 3-char word passes; prefix/suffix fail.
        let st = [true, false, false];
        let en = [false, false, true];
        assert!(G2pwRuntimeGate::boundary_ok(0, 3, Some(&st), Some(&en)));
        assert!(!G2pwRuntimeGate::boundary_ok(0, 2, Some(&st), Some(&en)));
        assert!(!G2pwRuntimeGate::boundary_ok(1, 3, Some(&st), Some(&en)));
    }

    #[test]
    fn user_gate_supports_basic_regex_and_priority() {
        let dir = std::env::temp_dir().join(format!("v6_gate_regex_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("user_g2pw_gate.tsv");
        // exact > regex at equal length; regex adds batch matches; invalid/mismatch ignored.
        std::fs::write(
            &p,
            concat!(
                "[甲乙丙]丁\tjia3 ding1\n",
                "甲乙\tjia3 yi3\n",
                "[甲丙]乙\tjia3 yi2\n",
                "[甲乙][丙丁]\tma3\n",
                "(甲\tbroken\n",
                "帐记\tzhang4 ji4\n",
            ),
        )
        .unwrap();
        let mut g = G2pwRuntimeGate::load();
        g.reload_user(Some(&p));

        let a = apply_with_gate(&g, "乙丁");
        assert_eq!(a[0].as_deref(), Some("jia3"));
        assert_eq!(a[1].as_deref(), Some("ding1"));

        let b = apply_with_gate(&g, "甲乙");
        assert_eq!(b[0].as_deref(), Some("jia3"));
        assert_eq!(b[1].as_deref(), Some("yi3")); // user exact beats regex tie

        let c = apply_with_gate(&g, "丙乙");
        assert_eq!(c[0].as_deref(), Some("jia3"));
        assert_eq!(c[1].as_deref(), Some("yi2")); // regex

        let d = apply_with_gate(&g, "甲丁");
        let spans = g.matched_spans(&"甲丁".chars().collect::<Vec<_>>(), None, None);
        assert_eq!(spans, vec![(0, 2)]);
        assert_eq!(d[0].as_deref(), Some("jia3"));
        assert_eq!(d[1].as_deref(), Some("ding1"));

        // pattern [甲乙][丙丁] has 1 syllable but matches 2 chars -> must not override.
        let e = apply_with_gate(&g, "甲丙");
        assert_eq!(e[0], None);
        assert_eq!(e[1], None);

        // plain exact user entry still works
        let h = apply_with_gate(&g, "帐记");
        assert_eq!(h[0].as_deref(), Some("zhang4"));
        assert_eq!(h[1].as_deref(), Some("ji4"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn user_gate_regex_supports_sentence_internal_wildcards() {
        let dir = std::env::temp_dir().join(format!("v6_gate_regex_partial_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("user_g2pw_gate.tsv");
        std::fs::write(
            &p,
            concat!(
                "一行.字\tyi1 hang2 . zi4\n",
                "头.*?尾\ttou2 .*? wei3\n",
                "帐户|账户\tzhang4 hu4\n",
            ),
        ).unwrap();
        let mut g = G2pwRuntimeGate::load();
        g.reload_user(Some(&p));

        // Sentence-internal fixed-length wildcard: only 一/行/字 are overridden;
        // `.` sync token keeps the model's reading for the arbitrary middle char.
        let chars: Vec<char> = "句一行X字尾".chars().collect();
        let mut py: Vec<Option<String>> = chars.iter().map(|_| Some("base".into())).collect();
        g.apply(&chars, &mut py, None, None);
        assert_eq!(py[0].as_deref(), Some("base"));
        assert_eq!(py[1].as_deref(), Some("yi1"));
        assert_eq!(py[2].as_deref(), Some("hang2"));
        assert_eq!(py[3].as_deref(), Some("base"));
        assert_eq!(py[4].as_deref(), Some("zi4"));
        assert_eq!(py[5].as_deref(), Some("base"));
        let spans = g.matched_spans(&chars, None, None);
        assert_eq!(spans, vec![(1, 2), (2, 3), (4, 5)]);

        // Variable-length lazy wildcard stays inside the sentence and keeps
        // the entire middle span's model pinyin.
        let chars: Vec<char> = "前头甲乙丙尾后".chars().collect();
        let mut py: Vec<Option<String>> = chars.iter().map(|_| Some("base".into())).collect();
        g.apply(&chars, &mut py, None, None);
        assert_eq!(py[0].as_deref(), Some("base"));
        assert_eq!(py[1].as_deref(), Some("tou2"));
        for k in 2..5 { assert_eq!(py[k].as_deref(), Some("base")); }
        assert_eq!(py[5].as_deref(), Some("wei3"));
        assert_eq!(py[6].as_deref(), Some("base"));

        // Full-reading regex still works for sentence-internal alternatives.
        let chars: Vec<char> = "是帐户".chars().collect();
        let mut py: Vec<Option<String>> = chars.iter().map(|_| Some("base".into())).collect();
        g.apply(&chars, &mut py, None, None);
        assert_eq!(py[0].as_deref(), Some("base"));
        assert_eq!(py[1].as_deref(), Some("zhang4"));
        assert_eq!(py[2].as_deref(), Some("hu4"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
