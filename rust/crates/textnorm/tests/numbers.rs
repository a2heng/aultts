//! 数字 → 口语 的回归测试：`numbers_zh.tsv` 里每一类的句子都必须被完整读出来。
//!
//! 只断言「不残留阿拉伯数字」这一条语义不变量（不锁死具体读法），
//! 这样 TN 改口径时不会因为措辞变化误报，但漏读数字一定会被抓到。
//! 想看实际读法：`cargo test -p textnorm -- --nocapture`。

use std::path::Path;

use textnorm::TextNormalizer;

#[test]
fn number_cases_are_all_spoken() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../weights");
    let tn = TextNormalizer::load(&dir).expect("load text normalizer");
    let corpus = include_str!("numbers_zh.tsv");
    let mut n = 0usize;
    for (i, line) in corpus.lines().enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (cat, text) = line
            .split_once('\t')
            .unwrap_or_else(|| panic!("第 {} 行缺 tab：{line}", i + 1));
        let out = tn.normalize(text, "zh");
        let left: String = out.chars().filter(|c| c.is_ascii_digit()).collect();
        assert!(
            left.is_empty(),
            "[{cat}] 还有数字没读出来：{left}\n  输入 {text}\n  输出 {out}"
        );
        println!("[{cat}] {out}");
        n += 1;
    }
    assert!(n >= 20, "用例太少：{n}（numbers_zh.tsv 被删了？）");
}
