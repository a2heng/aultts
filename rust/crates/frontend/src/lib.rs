//! Single M2 frontend: pure-Rust text normalization -> IDS v3 token stream.

pub use textnorm::{shared_dir, AssetSource, DirSource, MappedBytes, SharedSource};

pub mod m2;
pub mod postprocess;
pub mod rules;
pub mod simd;
pub mod time;

pub fn is_cjk(c: char) -> bool {
    let o = c as u32;
    (0x3400..=0x4DBF).contains(&o)
        || (0x4E00..=0x9FFF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x20000..=0x2FA1F).contains(&o)
}
