"use strict";

const SR = 24000;

// Only light (Q8) weights are used on the web.
const BASE_ASSETS = [
  ["frontend.bin", "weights/frontend.bin"],
  ["ids_v3.tsv", "weights/ids_v3.tsv"],
  ["zh_tagger.fst", "weights/zh_tagger.fst"],
  ["zh_verbalizer.fst", "weights/zh_verbalizer.fst"],
  ["backend_NV1_light.bin", "weights/backend_NV1_light.bin"],
];
const NAN1_ASSET = ["backend_NAN1_light.bin", "weights/backend_NAN1_light.bin"];
const EN_ASSETS = [
  ["en_tagger.fst", "weights/en_tagger.fst"],
  ["en_verbalizer.fst", "weights/en_verbalizer.fst"],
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
let nan1Loaded = false;
let nan1Promise = null;
let enLoaded = false;
let enPromise = null;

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

async function uploadAsset(name, url, onChunk) {
  const data = await fetchWithProgress(url, onChunk);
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
  return data.length;
}

async function loadGroup(list, label, startPct, endPct) {
  const count = list.length;
  for (let i = 0; i < count; i++) {
    const [name, url] = list[i];
    await uploadAsset(name, url, (got, tot) => {
      const fileTotal = tot || got || 1;
      const frac = (i + Math.min(1, got / fileTotal)) / count;
      setProgress(startPct + (endPct - startPct) * frac);
      setStatus(`${label}：${name} ${(got / 1048576).toFixed(1)} / ${(fileTotal / 1048576).toFixed(1)} MB`, "loading");
    });
  }
  setProgress(endPct);
}

async function initEngine() {
  const rc = wasm.init();
  if (rc !== 0) throw new Error(decodeError(wasm));
}

function ensureNan1() {
  if (nan1Loaded || !wasm) return Promise.resolve();
  if (nan1Promise) return nan1Promise;
  nan1Promise = (async () => {
    synthEl.disabled = true;
    setStatus("正在按需加载 NAN1 轻量权重…", "loading");
    await loadGroup([NAN1_ASSET], "NAN1 权重", 0, 100);
    setStatus("正在切换到 NAN1…", "loading");
    await initEngine();
    nan1Loaded = true;
    setStatus("NAN1 已就绪。", "ready");
    synthEl.disabled = false;
  })().catch((err) => {
    nan1Promise = null;
    setStatus("NAN1 加载失败：" + (err && err.message ? err.message : String(err)), "error");
    throw err;
  });
  return nan1Promise;
}

function ensureEnglish() {
  if (enLoaded || !wasm) return Promise.resolve();
  if (enPromise) return enPromise;
  enPromise = (async () => {
    synthEl.disabled = true;
    setStatus("检测到英文，正在按需加载英文词典…", "loading");
    await loadGroup(EN_ASSETS, "英文词典", 0, 100);
    enLoaded = true;
    setStatus("英文词典已就绪。", "ready");
    synthEl.disabled = false;
  })().catch((err) => {
    enPromise = null;
    setStatus("英文词典加载失败：" + (err && err.message ? err.message : String(err)), "error");
    throw err;
  });
  return enPromise;
}

voiceEl.addEventListener("change", () => {
  if (voiceEl.value === "1" && ready && !nan1Loaded) {
    ensureNan1().catch(() => {});
  }
});

async function boot() {
  try {
    synthEl.disabled = true;
    setStatus("正在加载 WebAssembly 引擎…", "loading");
    const wasmBytes = await fetchWithProgress("aultts_web.wasm", (got, tot) => {
      setProgress(tot ? (got / tot) * 15 : 5);
      setStatus(`正在加载推理引擎… ${(got / 1048576).toFixed(1)} MB`, "loading");
    });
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

    await loadGroup(BASE_ASSETS, "基础模型（NV1 轻量）", 15, 95);
    setStatus("正在初始化前端与后端…", "loading");
    await new Promise((r) => setTimeout(r, 0));
    await initEngine();
    setProgress(100);
    ready = true;
    setStatus("模型已就绪，可以开始合成。", "ready");
    synthEl.disabled = false;
  } catch (err) {
    console.error(err);
    ready = false;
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
    if (voiceEl.value === "1" && !nan1Loaded) await ensureNan1();
    if (/[A-Za-z]/.test(text) && !enLoaded) await ensureEnglish();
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
      tp, textBytes.length, Number(voiceEl.value),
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
    downloadEl.download = `aultts-${voiceEl.value === "1" ? "NAN1" : "NV1"}.wav`;
    downloadEl.hidden = false;
    const audioSec = len / SR;
    metaEl.textContent =
      `${audioSec.toFixed(2)} s · ${len} samples · 推理 ${(ms / 1000).toFixed(2)} s` +
      ` · ${voiceEl.options[voiceEl.selectedIndex].text} · ${fmtSpeed(+speedEl.value)} · ${fmtPitch(+pitchEl.value)} · ${fmtVolume(+volumeEl.value)}`;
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
