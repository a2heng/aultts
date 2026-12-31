//! 移植 wetext 的 `TokenParser.reorder`。
//!
//! 作用：tagger 输出的字段顺序不一定符合 verbalizer 的期望，
//! 例如英文日期 `date { month day year }` 要重排成 `day month year`。
//! 中文也有 `date/fraction/measure/money/time` 五张顺序表。

use std::collections::HashMap;

const ZH_TN: &[(&str, &[&str])] = &[
    ("date", &["year", "month", "day"]),
    ("fraction", &["denominator", "numerator"]),
    ("measure", &["denominator", "numerator", "value"]),
    ("money", &["value", "currency"]),
    ("time", &["noon", "hour", "minute", "second"]),
];

const EN_TN: &[(&str, &[&str])] = &[
    ("date", &["preserve_order", "text", "day", "month", "year"]),
    (
        "money",
        &["integer_part", "fractional_part", "quantity", "currency_maj"],
    ),
];

struct Token {
    name: String,
    order: Vec<String>,
    members: HashMap<String, String>,
}

impl Token {
    fn serialize(&self, orders: &[(&str, &[&str])]) -> String {
        let mut order = self.order.clone();
        if let Some((_, canonical)) = orders.iter().find(|(n, _)| *n == self.name) {
            let preserve = self
                .members
                .get("preserve_order")
                .map(|v| v == "true")
                .unwrap_or(false);
            if !preserve {
                let mut o: Vec<String> = canonical.iter().map(|s| s.to_string()).collect();
                for k in &self.order {
                    if !canonical.contains(&k.as_str()) {
                        o.push(k.clone());
                    }
                }
                order = o;
            }
        }
        let mut out = format!("{} {{", self.name);
        for k in order {
            if let Some(v) = self.members.get(&k) {
                let esc = v.replace('\\', "\\\\").replace('"', "\\\"");
                out.push_str(&format!(" {}: \"{}\"", k, esc));
            }
        }
        out.push_str(" }");
        out
    }
}

fn parse(input: &str) -> Vec<Token> {
    let b = input.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        let name = input[start..i].to_string();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b'{' {
            break;
        }
        i += 1;

        let mut t = Token {
            name,
            order: Vec::new(),
            members: HashMap::new(),
        };
        loop {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= b.len() {
                break;
            }
            if b[i] == b'}' {
                i += 1;
                break;
            }
            let ks = i;
            while i < b.len() && b[i] != b':' {
                i += 1;
            }
            let key = input[ks..i].trim().to_string();
            if i < b.len() {
                i += 1;
            }
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < b.len() && b[i] == b'"' {
                i += 1;
                let mut val: Vec<u8> = Vec::new();
                while i < b.len() {
                    match b[i] {
                        b'\\' if i + 1 < b.len() => {
                            val.push(b[i + 1]);
                            i += 2;
                        }
                        b'"' => {
                            i += 1;
                            break;
                        }
                        c => {
                            val.push(c);
                            i += 1;
                        }
                    }
                }
                t.order.push(key.clone());
                t.members
                    .insert(key, String::from_utf8_lossy(&val).to_string());
            } else {
                while i < b.len() && b[i] != b'}' && b[i] != b' ' {
                    i += 1;
                }
            }
        }
        tokens.push(t);
    }
    tokens
}

pub fn reorder(input: &str, lang: &str) -> String {
    let orders = match lang {
        "en" => EN_TN,
        _ => ZH_TN,
    };
    let tokens = parse(input);
    if tokens.is_empty() {
        return input.to_string();
    }
    tokens
        .iter()
        .map(|t| t.serialize(orders))
        .collect::<Vec<_>>()
        .join(" ")
}
