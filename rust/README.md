# aultts Rust workspace

Pure-Rust inference stack used by the Android app and the command-line tools.

## Crates

- `crates/textnorm` — Chinese/English text normalization (FST-based).
- `crates/frontend` — M2 frontend model inference, pinyin gate, post rules, IDS v3 tokens.
- `crates/backend` — V6 acoustic backend and waveform post-processing.
- `crates/capi` — JNI library consumed by the Android app.

## Build / run

```bash
cd rust
cargo build --release -p frontend --bin aultts-frontend -p backend --bin aultts-backend
./target/release/aultts-frontend --dir ../weights --describe '买点儿东西。'
./target/release/aultts-backend '今天天气不错，我们出去走走吧。' --weights ../weights --light --out out.wav
```

Assets live in `../weights/` (`frontend.bin`, `frontend_full.bin`,
`backend_<voice>.bin`, `backend_<voice>_light.bin`, `ids_v3.tsv`, and the four
text-normalization FSTs). Runtime tables shared with the Python frontend live
in `crates/frontend/data/`.
