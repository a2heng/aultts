//! Text normalization helpers used by the M2 frontend.

pub fn drop_letter_dash_digit(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if (c == '-' || c == '\u{ff0d}')
            && i > 0
            && cs[i - 1].is_ascii_alphabetic()
            && i + 1 < cs.len()
            && cs[i + 1].is_ascii_digit()
        {
            out.push(' ');
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

pub fn collapse_digit_spaces(text: &str) -> String {
    const UNITS: &str = "万亿千百十元块角分个位次年月日号点时秒度米克斤吨倍人台件张页章节只条块%";
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c == ' ' || c == '\u{3000}' {
            let prev = out.chars().last();
            let next = cs.get(i + 1).copied();
            let join = match (prev, next) {
                (Some(p), Some(n)) => {
                    (p.is_ascii_digit() && (n.is_ascii_digit() || UNITS.contains(n)))
                        || (UNITS.contains(p) && n.is_ascii_digit())
                }
                _ => false,
            };
            if join {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

pub fn fold_fullwidth(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let x = match c {
            '\u{ff10}'..='\u{ff19}' => char::from_u32(c as u32 - 0xff10 + '0' as u32),
            '\u{ff21}'..='\u{ff3a}' => char::from_u32(c as u32 - 0xff21 + 'A' as u32),
            '\u{ff41}'..='\u{ff5a}' => char::from_u32(c as u32 - 0xff41 + 'a' as u32),
            '\u{3000}' => Some(' '),
            '\u{ff0e}' => Some('.'),
            '\u{ff0d}' => Some('-'),
            '\u{ff05}' => Some('%'),
            '\u{ff0b}' => Some('+'),
            '\u{ff1d}' => Some('='),
            '\u{ff0f}' => Some('/'),
            '\u{ff3c}' => Some('\\'),
            _ => None,
        };
        out.push(x.unwrap_or(c));
    }
    out
}

pub fn normalize_math_ops(text: &str) -> String {
    let t = text.trim();
    if t.is_empty() {
        return text.to_string();
    }
    let ops = ['+', '=', '×', '*', '÷', '<', '>', '≠', '≤', '≥', '±'];
    if !t.chars().any(|c| ops.contains(&c)) {
        return text.to_string();
    }
    let shape_ok = t.chars().all(|c| {
        c.is_alphanumeric()
            || c.is_whitespace()
            || matches!(c, '+' | '=' | '×' | '*' | '÷' | '<' | '>' | '≠' | '≤' | '≥' | '±'
                            | '(' | ')' | '.' | '_')
    });
    if !shape_ok {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let rep: Option<&str> = match c {
            '＋' | '+' => Some("加"),
            '×' | '*' => Some("乘"),
            '÷' => Some("除以"),
            '＝' | '=' => Some("等于"),
            '<' => Some("小于"),
            '>' => Some("大于"),
            '≠' => Some("不等于"),
            '≤' => Some("小于等于"),
            '≥' => Some("大于等于"),
            '±' => Some("正负"),
            _ => None,
        };
        match rep {
            Some(r) => out.push_str(r),
            None => out.push(c),
        }
    }
    out.chars().map(|c| c.to_ascii_uppercase()).collect()
}

pub fn dash_fallback(text: &str) -> String {
    const UNITS: &str = "个天年月日号元块米克斤吨次页人台件张章节分秒度倍层楼万\u{8}亿千百条只条件位%℃";
    let t = text.trim();
    if t.is_empty() {
        return text.to_string();
    }
    let parts: Vec<&str> = t.split(['-', '－']).collect();
    let is_date = (parts.len() == 3
        && parts[0].len() == 4
        && parts[0].chars().all(|c| c.is_ascii_digit())
        && parts[1].len() <= 2
        && parts[2].len() <= 2
        && parts[1].chars().all(|c| c.is_ascii_digit())
        && parts[2].chars().all(|c| c.is_ascii_digit()))
        || (parts.len() == 2
            && parts[0].len() == 4
            && parts[0].chars().all(|c| c.is_ascii_digit())
            && parts[1].len() <= 2);
    if is_date {
        return text.to_string();
    }
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if (c == '-' || c == '\u{ff0d}')
            && i > 0
            && i + 1 < cs.len()
            && cs[i - 1].is_ascii_digit()
            && cs[i + 1].is_ascii_digit()
        {
            let mut j = i + 1;
            while j < cs.len() && cs[j].is_ascii_digit() {
                j += 1;
            }
            let mut k = j;
            while k < cs.len() && cs[k].is_whitespace() {
                k += 1;
            }
            let unit = cs.get(k).map(|&x| UNITS.contains(x)).unwrap_or(false);
            if !unit {
                out.push('杠');
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}
