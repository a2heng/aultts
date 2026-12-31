//! Token stream from M2 frontend (shared with APK runtime).

use crate::v6::IdsV3;
use frontend::m2::M2;

#[derive(Clone, Debug)]
pub struct TokenStream {
    pub tokens: Vec<u16>,
    pub word_start: Vec<bool>,
    pub syl_start: Vec<bool>,
    pub tail_punct: Vec<u8>,
}

pub fn tokenize(fe: &M2, ids: &IdsV3, text: &str) -> TokenStream {
    let ts = fe.tokenize(text);
    // Keep IdsV3 referenced so callers still tie token mapping to the model's IDS table.
    debug_assert!(ts.tokens.iter().all(|&t| (t as usize) < ids.names.len()));
    TokenStream {
        tokens: ts.tokens,
        word_start: ts.word_start,
        syl_start: ts.syl_start,
        tail_punct: ts.tail_punct,
    }
}
