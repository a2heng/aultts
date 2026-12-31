#!/usr/bin/env python3
"""Build compressed web packs for GitHub Pages.

Container format (Brotli-compressed for .pack, gzip for the standalone WASM):
  header: b"AULTTS01" (8 bytes) + u32 entry_count (LE)
  entry : u32 name_len + name (UTF-8) + u32 data_len + data
Outputs:
  aultts_web.wasm.gz : WebAssembly engine (browser-native gzip stream)
  common.pack        : frontend + runtime tables/FSTs (Brotli)
  NV1.pack           : NV1 light (Q8) backend weights (Brotli)
  NAN1.pack          : NAN1 light (Q8) backend weights (Brotli)
"""
from __future__ import annotations

import argparse
import gzip
import struct
from pathlib import Path

import brotli


def build_container(entries: list[tuple[str, bytes]]) -> bytes:
    parts = [b"AULTTS01", struct.pack("<I", len(entries))]
    for name, data in entries:
        nb = name.encode("utf-8")
        parts.append(struct.pack("<I", len(nb)))
        parts.append(nb)
        parts.append(struct.pack("<I", len(data)))
        parts.append(data)
    return b"".join(parts)


def write_pack(path: Path, entries: list[tuple[str, bytes]]) -> None:
    raw = build_container(entries)
    packed = brotli.compress(raw, quality=11, lgwin=24)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(packed)
    print(f"{path}: {len(raw) / 1048576:.1f} MB raw -> {len(packed) / 1048576:.1f} MB brotli")


def write_wasm_gz(path: Path, wasm: bytes) -> None:
    packed = gzip.compress(wasm, compresslevel=9, mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(packed)
    print(f"{path}: {len(wasm) / 1048576:.1f} MB raw -> {len(packed) / 1048576:.1f} MB gzip")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--wasm", type=Path, default=Path("rust/target/wasm32-unknown-unknown/wasm/aultts_web.opt.wasm"))
    ap.add_argument("--out", type=Path, default=Path("_site/packs"))
    a = ap.parse_args()

    def read(name: str) -> bytes:
        return (a.weights / name).read_bytes()

    write_wasm_gz(a.out / "aultts_web.wasm.gz", a.wasm.read_bytes())
    common = [
        ("frontend.bin", read("frontend.bin")),
        ("ids_v3.tsv", read("ids_v3.tsv")),
        ("zh_tagger.fst", read("zh_tagger.fst")),
        ("zh_verbalizer.fst", read("zh_verbalizer.fst")),
        ("en_tagger.fst", read("en_tagger.fst")),
        ("en_verbalizer.fst", read("en_verbalizer.fst")),
    ]
    write_pack(a.out / "common.pack", common)
    write_pack(a.out / "NV1.pack", [("backend_NV1_light.bin", read("backend_NV1_light.bin"))])
    write_pack(a.out / "NAN1.pack", [("backend_NAN1_light.bin", read("backend_NAN1_light.bin"))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
