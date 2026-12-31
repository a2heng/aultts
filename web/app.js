"use strict";

const SR = 24000;
const PACK_MAGIC = "AULTTS01";
const VOICE_PACKS = {
  "0": { file: "NV1.pack", entry: "backend_NV1_light.bin", label: "NV1" },
  "1": { file: "NAN1.pack", entry: "backend_NAN1_light.bin", label: "NAN1" },
};
const COMMON_FILES = [
  "frontend.bin", "ids_v3.tsv", "zh_tagger.fst", "zh_verbalizer.fst",
  "en_tagger.fst", "en_verbalizer.fst",
];

const $ = (id) => document.getElementById(id);
const textEl = $("text");
const voiceEl = $("voice");
const speedEl = $("speed");
const pitchEl = $("pitch");
const volumeEl = $("volume");
const synthEl = $("synth");
const statusEl = $("status");
const statusDot = $("status-dot");
const progressEl = $("progress");
const playerEl = $("player");
const metaEl = $("meta");
const downloadEl = $("download");

let wasm = null;
let ready = false;
let initialized = false;
const loadedVoices = new Set();
const voicePromises = new Map();

function fmtSpeed(v) { return v.toFixed(2) + "×"; }
function fmtPitch(v) { return (v >= 0 ? "+" : "") + v.toFixed(2) + " 半音"; }
function fmtVolume(v) { return (v >= 0 ? "+" : "") + v + " dB"; }

speedEl.addEventListener("input", () => { $("speed-val").textContent = fmtSpeed(+speedEl.value); });
pitchEl.addEventListener("input", () => { $("pitch-val").textContent = fmtPitch(+pitchEl.value); });
volumeEl.addEventListener("input", () => { $("volume-val").textContent = fmtVolume(+volumeEl.value); });
$("speed-val").textContent = fmtSpeed(+speedEl.value);
$("pitch-val").textContent = fmtPitch(+pitchEl.value);
$("volume-val").textContent = fmtVolume(+volumeEl.value);

function setStatus(message, kind = "") {
  statusEl.textContent = message;
  statusDot.className = "dot" + (kind ? " " + kind : "");
}

function setProgress(pct) {
  progressEl.value = Math.max(0, Math.min(100, pct));
}

function decodeError(instance) {
  try {
    const ptr = instance.exports.error_ptr();
    const len = instance.exports.error_len();
    const bytes = new Uint8Array(instance.exports.memory.buffer, ptr, len);
    return new TextDecoder().decode(bytes) || "未知错误";
  } catch (_) {
    return "未知错误";
  }
}

async function fetchWithProgress(url, onChunk) {
  const res = await fetch(url, { cache: "force-cache" });
  if (!res.ok) throw new Error(`下载失败：${url} (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onChunk(buf.length, total || buf.length);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onChunk(received, total);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

async function gunzip(bytes) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("此浏览器不支持 gzip 解压（DecompressionStream）");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function parsePack(buf) {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let off = 0;
  const magic = new TextDecoder("ascii").decode(buf.subarray(0, 8));
  off = 8;
  if (magic !== PACK_MAGIC) throw new Error("权重包格式错误");
  const count = view.getUint32(off, true); off += 4;
  const entries = new Map();
  for (let i = 0; i < count; i++) {
    const nameLen = view.getUint32(off, true); off += 4;
    const name = new TextDecoder().decode(buf.subarray(off, off + nameLen)); off += nameLen;
    const dataLen = view.getUint32(off, true); off += 4;
    entries.set(name, buf.subarray(off, off + dataLen)); off += dataLen;
  }
  return entries;
}

function uploadAssetBytes(name, data) {
  const nameBytes = new TextEncoder().encode(name);
  const np = wasm.alloc(nameBytes.length);
  if (!np) throw new Error("WASM 内存分配失败");
  new Uint8Array(wasm.memory.buffer, np, nameBytes.length).set(nameBytes);
  const dp = wasm.alloc(data.length || 1);
  if (!dp) throw new Error("WASM 内存分配失败");
  if (data.length) new Uint8Array(wasm.memory.buffer, dp, data.length).set(data);
  const rc = wasm.add_asset(np, nameBytes.length, dp, data.length);
  wasm.wasm_free(np, nameBytes.length);
  wasm.wasm_free(dp, Math.max(1, data.length));
  if (rc !== 0) throw new Error(`加载资源失败：${name} (${rc})`);
}

async function fetchPack(url, label, startPct, endPct) {
  const raw = await fetchWithProgress(url, (got, tot) => {
    const frac = tot ? Math.min(1, got / tot) : 0;
    setProgress(startPct + (endPct - startPct) * frac);
    setStatus(`${label}：${(got / 1048576).toFixed(1)} / ${(tot / 1048576).toFixed(1)} MB`, "loading");
  });
  setProgress(endPct);
  const entries = parsePack(await gunzip(raw));
  return entries;
}

async function ensureVoice(voiceId) {
  if (!wasm) return;
  if (loadedVoices.has(voiceId)) return;
  if (voicePromises.has(voiceId)) return voicePromises.get(voiceId);
  const cfg = VOICE_PACKS[voiceId];
  const p = (async () => {
    const entries = await fetchPack(`packs/${cfg.file}`, `${cfg.label} 音色包`, 0, 80);
    const data = entries.get(cfg.entry);
    if (!data) throw new Error(`${cfg.file} 缺少 ${cfg.entry}`);
    uploadAssetBytes(cfg.entry, data);
    setProgress(90);
    setStatus(`正在切换到 ${cfg.label}…`, "loading");
    const rc = wasm.init();
    if (rc !== 0) throw new Error(decodeError(wasm));
    initialized = true;
    loadedVoices.add(voiceId);
    setProgress(100);
  })();
  voicePromises.set(voiceId, p);
  try {
    await p;
  } catch (err) {
    voicePromises.delete(voiceId);
    throw err;
  }
}

voiceEl.addEventListener("change", () => {
  if (voiceEl.value === "1" && ready && !loadedVoices.has("1")) {
    synthEl.disabled = true;
    ensureVoice("1")
      .then(() => { setStatus("NAN1 音色包已就绪。", "ready"); })
      .catch((err) => { setStatus("NAN1 音色包加载失败：" + (err && err.message ? err.message : String(err)), "error"); })
      .finally(() => { if (ready) synthEl.disabled = false; });
  }
});

async function boot() {
  try {
    synthEl.disabled = true;
    setStatus("正在下载公共包…", "loading");
    const common = await fetchPack("packs/common.pack", "公共包", 0, 35);
    const wasmBytes = common.get("aultts_web.wasm");
    if (!wasmBytes) throw new Error("公共包缺少 aultts_web.wasm");
    const imports = {
      __wbindgen_placeholder__: { __wbindgen_describe: () => {} },
      __wbindgen_externref_xform__: {
        __wbindgen_externref_statics_end: () => 0,
        __wbindgen_externref_table_set_null: () => {},
        __wbindgen_externref_table_grow: () => {},
      },
    };
    const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
    wasm = instance.exports;
    for (const name of COMMON_FILES) {
      const data = common.get(name);
      if (!data) throw new Error(`公共包缺少 ${name}`);
      uploadAssetBytes(name, data);
    }

    const startVoice = voiceEl.value === "1" ? "1" : "0";
    const cfg = VOICE_PACKS[startVoice];
    setStatus(`正在下载 ${cfg.label} 音色包…`, "loading");
    const voiceEntries = await fetchPack(`packs/${cfg.file}`, `${cfg.label} 音色包`, 35, 92);
    const voiceData = voiceEntries.get(cfg.entry);
    if (!voiceData) throw new Error(`${cfg.file} 缺少 ${cfg.entry}`);
    uploadAssetBytes(cfg.entry, voiceData);
    setProgress(96);
    setStatus("正在初始化前端与后端…", "loading");
    await new Promise((r) => setTimeout(r, 0));
    const rc = wasm.init();
    if (rc !== 0) throw new Error(decodeError(wasm));
    initialized = true;
    loadedVoices.add(startVoice);
    setProgress(100);
    ready = true;
    setStatus(`模型已就绪（${cfg.label} 轻量）。`, "ready");
    synthEl.disabled = false;
  } catch (err) {
    console.error(err);
    ready = false;
    initialized = false;
    setStatus("加载失败：" + (err && err.message ? err.message : String(err)), "error");
    setProgress(0);
  }
}

function floatToWav(f32) {
  const n = f32.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (offset, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, SR, true);
  view.setUint32(28, SR * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, f32[i] || 0));
    view.setInt16(off, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function synthesize() {
  if (!wasm || !ready || synthEl.disabled) return;
  const text = textEl.value.trim();
  if (!text) {
    setStatus("请输入要合成的文本。", "error");
    return;
  }
  synthEl.disabled = true;
  try {
    const voiceId = voiceEl.value === "1" ? "1" : "0";
    if (!loadedVoices.has(voiceId)) {
      await ensureVoice(voiceId);
    }
    synthEl.disabled = true;
    setStatus("正在合成…", "busy");
    metaEl.textContent = "推理中…";
    await new Promise((r) => setTimeout(r, 30));

    const textBytes = new TextEncoder().encode(text);
    const tp = wasm.alloc(textBytes.length);
    if (!tp) throw new Error("WASM 内存分配失败");
    new Uint8Array(wasm.memory.buffer, tp, textBytes.length).set(textBytes);
    const t0 = performance.now();
    const rc = wasm.synthesize(
      tp, textBytes.length, Number(voiceId),
      Number(speedEl.value), Number(pitchEl.value), Number(volumeEl.value)
    );
    wasm.wasm_free(tp, textBytes.length);
    const ms = performance.now() - t0;
    if (rc !== 0) throw new Error(decodeError(wasm));
    const len = wasm.audio_len();
    const ptr = wasm.audio_ptr();
    if (!len) throw new Error("合成结果为空");
    const audio = new Float32Array(wasm.memory.buffer, ptr, len).slice();
    const blob = floatToWav(audio);
    if (downloadEl.href) URL.revokeObjectURL(downloadEl.href);
    const url = URL.createObjectURL(blob);
    playerEl.src = url;
    downloadEl.href = url;
    downloadEl.download = `aultts-${voiceId === "1" ? "NAN1" : "NV1"}.wav`;
    downloadEl.hidden = false;
    const audioSec = len / SR;
    metaEl.textContent =
      `${audioSec.toFixed(2)} s · ${len} samples · 推理 ${(ms / 1000).toFixed(2)} s` +
      ` · ${VOICE_PACKS[voiceId].label} · ${fmtSpeed(+speedEl.value)} · ${fmtPitch(+pitchEl.value)} · ${fmtVolume(+volumeEl.value)}`;
    setStatus("合成完成。", "ready");
    playerEl.play().catch(() => {});
  } catch (err) {
    console.error(err);
    setStatus("合成失败：" + (err && err.message ? err.message : String(err)), "error");
  } finally {
    if (ready) synthEl.disabled = false;
  }
}

synthEl.addEventListener("click", synthesize);
textEl.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    synthesize();
  }
});
boot();
