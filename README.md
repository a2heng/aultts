# aultts

**aultts — an ultra lightweight TTS with on-device Android, Rust, and Python inference.**

An open-source inference stack with an Android app, Rust crates, Python package,
and pre-exported model weights. The M2 frontend handles text normalization and
pronunciation; the V6 backend synthesizes the waveform for the two voices
`NV1` and `NAN1`.

## Layout

- `apk/` — Android app (system TTS service + compact UI), version `0.1.4` / `14`.
- `rust/` — Rust workspace: `textnorm`, `frontend`, `backend`, `capi`, `web`.
- `aultts/` — Python inference package.
- `web/` — browser demo powered by WebAssembly and light weights.
- `weights/` — model weights and frontend tokenizer metadata.
- `rust/crates/frontend/data/` — runtime lexical tables.

## Web

Client-side inference demo: <https://a2heng.github.io/aultts/>

The page loads a Brotli-compressed common pack (frontend + shared tables), the
WebAssembly engine, and a compressed voice pack (NV1 or NAN1 light Q8 weights),
then runs entirely in the browser; the other voice pack is fetched on demand.
GitHub Pages builds and deploys it automatically from `web/`.

## Python

```bash
pip install -r requirements.txt
python -m aultts.synth "今天天气不错，我们出去走走吧。" --speaker NV1 --out out.wav
```

Use `--speaker NAN1` for the second voice; `--device cuda` is optional (CPU works).

## Rust

```bash
cd rust
cargo build --release -p frontend --bin aultts-frontend -p backend --bin aultts-backend
./target/release/aultts-frontend --dir ../weights --describe '今天天气不错。'
./target/release/aultts-backend '今天天气不错，我们出去走走吧。' --weights ../weights --light --out out.wav
```

## Android

```bash
cd apk
ANDROID_HOME=~/Android/Sdk ANDROID_NDK_HOME=~/Android/Sdk/ndk/29.0.14206865 \
  ./gradlew assembleRelease -Pabi=arm64 -Pv6LightOnly=true -Pm2LightOnly=true
```

Add `-Pcoexist=true` for the coexist package. GitHub Actions builds arm64/armv7
main and coexist APKs on every push and uploads them as artifacts.

## License

MIT. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
