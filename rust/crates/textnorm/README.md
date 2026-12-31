# textnorm

Pure-Rust Chinese/English text normalization for the aultts frontend.

Pipeline: literal/format rules -> FST trie/verbalizer -> language-specific
number, date, unit, phone and postcode normalization.

## Assets

The four FST files (`zh_tagger.fst`, `zh_verbalizer.fst`, `en_tagger.fst`,
`en_verbalizer.fst`) in `../../../weights/` come from WeTextProcessing
(wenet-e2e, Apache-2.0), obtained via `wetext` and converted to OpenFST
format with `kaldifst`.

`src/tables/t2s.tsv` is generated from OpenCC `TSCharacters` (Apache-2.0).
`special.tsv`, `model.tsv` and `chem.tsv` are small curated literal tables.

Dependencies: `rustfst` (Apache-2.0), `fancy-regex` (MIT), `rustc-hash`
(MIT/Apache-2.0).

## CLI

```bash
cargo run --release -p textnorm --bin textnorm -- --dir ../weights --lang zh
```
