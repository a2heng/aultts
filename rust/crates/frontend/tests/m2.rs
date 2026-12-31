//! Regression test for the unique M2 GDN+SWA frontend export.

use std::path::PathBuf;

use frontend::m2::M2;

#[test]
fn m2_weights_load_and_tokenize() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../weights");
    let fe = M2::load(&dir).expect("load M2 weights (frontend.bin + frontend_full.bin)");
    let ts = fe.tokenize("今天天气不错，我们出去走走吧。");
    assert!(!ts.tokens.is_empty());
    assert_eq!(ts.tokens.len(), ts.word_start.len());
    assert_eq!(ts.tokens.len(), ts.syl_start.len());
    assert_eq!(ts.tokens.len(), ts.tail_punct.len());
    assert!(ts.tokens.iter().all(|&t| (1..=308).contains(&t)));
}
