//! WebAssembly bridge for browser inference.
//!
//! No wasm-bindgen: JS allocates memory with `alloc`, uploads assets with
//! `add_asset` (or a Brotli-compressed bundle with `add_pack`), calls `init`,
//! then `synthesize`. Audio is returned as an f32 buffer in linear memory via
//! `audio_ptr` / `audio_len`.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Mutex, OnceLock};

use backend::engine::Engine;
use frontend::{AssetSource, MappedBytes};

struct MemorySource;

fn files() -> &'static Mutex<HashMap<String, &'static [u8]>> {
    static FILES: OnceLock<Mutex<HashMap<String, &'static [u8]>>> = OnceLock::new();
    FILES.get_or_init(|| Mutex::new(HashMap::new()))
}

impl AssetSource for MemorySource {
    fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let g = files().lock().unwrap_or_else(|e| e.into_inner());
        g.get(name)
            .map(|b| b.to_vec())
            .ok_or_else(|| format!("missing asset: {name}"))
    }

    fn read_mapped(&self, name: &str) -> Result<MappedBytes, String> {
        let g = files().lock().unwrap_or_else(|e| e.into_inner());
        let b = *g.get(name).ok_or_else(|| format!("missing asset: {name}"))?;
        Ok(unsafe { MappedBytes::from_raw(b.as_ptr(), b.len(), None) })
    }

    fn exists(&self, name: &str) -> bool {
        files().lock().unwrap_or_else(|e| e.into_inner()).contains_key(name)
    }
}

static ENGINE: OnceLock<Mutex<Option<Engine>>> = OnceLock::new();
static AUDIO: OnceLock<Mutex<Vec<f32>>> = OnceLock::new();
static ERROR: OnceLock<Mutex<String>> = OnceLock::new();

fn engine_slot() -> &'static Mutex<Option<Engine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

fn audio_slot() -> &'static Mutex<Vec<f32>> {
    AUDIO.get_or_init(|| Mutex::new(Vec::new()))
}

fn error_slot() -> &'static Mutex<String> {
    ERROR.get_or_init(|| Mutex::new(String::new()))
}

fn set_error(msg: impl Into<String>) {
    *error_slot().lock().unwrap_or_else(|e| e.into_inner()) = msg.into();
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, 0, len.max(1));
    }
}

#[no_mangle]
pub extern "C" fn add_asset(
    name_ptr: *const u8, name_len: usize, data_ptr: *const u8, data_len: usize,
) -> i32 {
    if name_ptr.is_null() || (data_len > 0 && data_ptr.is_null()) {
        return -1;
    }
    let name_bytes = unsafe { std::slice::from_raw_parts(name_ptr, name_len) };
    let Ok(name) = std::str::from_utf8(name_bytes) else { return -2; };
    let data = if data_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data_ptr, data_len) }
    };
    let leaked: &'static [u8] = Box::leak(data.to_vec().into_boxed_slice());
    files().lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), leaked);
    0
}

fn register_asset(name: &str, data: &[u8]) {
    let leaked: &'static [u8] = Box::leak(data.to_vec().into_boxed_slice());
    files()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.to_string(), leaked);
}

/// Decode one Brotli-compressed `AULTTS01` asset bundle and register all entries.
#[no_mangle]
pub extern "C" fn add_pack(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() {
        set_error("null pack");
        return -1;
    }
    let compressed = unsafe { std::slice::from_raw_parts(ptr, len) };
    let mut raw = Vec::new();
    let mut decoder = brotli_decompressor::Decompressor::new(compressed, 4096);
    if let Err(e) = decoder.read_to_end(&mut raw) {
        set_error(format!("pack decompression failed: {e}"));
        return -2;
    }
    if raw.len() < 12 || &raw[..8] != b"AULTTS01" {
        set_error("bad pack header");
        return -3;
    }
    let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let mut off = 12usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 4 > raw.len() {
            set_error("truncated pack");
            return -3;
        }
        let name_len = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + name_len + 4 > raw.len() {
            set_error("truncated pack");
            return -3;
        }
        let Ok(name) = std::str::from_utf8(&raw[off..off + name_len]) else {
            set_error("invalid pack entry name");
            return -3;
        };
        let name = name.to_string();
        off += name_len;
        let data_len = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + data_len > raw.len() {
            set_error("truncated pack");
            return -3;
        }
        entries.push((name, off, data_len));
        off += data_len;
    }
    for (name, start, n) in entries {
        register_asset(&name, &raw[start..start + n]);
    }
    set_error("");
    0
}

#[no_mangle]
pub extern "C" fn init() -> i32 {
    match Engine::load_source(std::sync::Arc::new(MemorySource)) {
        Ok(e) => {
            *engine_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
            set_error("");
            0
        }
        Err(e) => {
            set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn error_ptr() -> *const u8 {
    error_slot().lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}

#[no_mangle]
pub extern "C" fn error_len() -> usize {
    error_slot().lock().unwrap_or_else(|e| e.into_inner()).len()
}

#[no_mangle]
pub extern "C" fn synthesize(
    text_ptr: *const u8, text_len: usize, speaker_id: i32,
    speed: f32, pitch: f32, volume_db: f32,
) -> i32 {
    if text_ptr.is_null() {
        set_error("null text");
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(text_ptr, text_len) };
    let Ok(text) = std::str::from_utf8(bytes) else {
        set_error("invalid UTF-8 text");
        return -2;
    };
    let mut guard = engine_slot().lock().unwrap_or_else(|e| e.into_inner());
    let Some(engine) = guard.as_mut() else {
        set_error("engine not initialized");
        return -3;
    };
    let mut wav = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.set_speaker_id(if speaker_id == 1 { 1 } else { 0 });
        engine.set_light(true);
        backend::threads::set_threads(1);
        engine.render(text)
    })) {
        Ok(v) => v,
        Err(_) => {
            set_error("render panicked");
            Vec::new()
        }
    };
    if wav.is_empty() {
        if error_slot().lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            set_error("empty audio (text may be unsupported)");
        }
        *audio_slot().lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
        return -4;
    }
    let speed = if speed.is_finite() { speed.clamp(0.2, 5.0) } else { 1.0 };
    let pitch = if pitch.is_finite() { pitch.clamp(-24.0, 24.0) } else { 0.0 };
    if (speed - 1.0).abs() > 1e-4 || pitch.abs() > 1e-4 {
        wav = backend::dsp::apply_speed_pitch(&wav, speed, pitch);
    }
    let volume_db = if volume_db.is_finite() { volume_db.clamp(-16.0, 16.0) } else { 0.0 };
    if volume_db != 0.0 {
        backend::dsp::apply_gain_soft_clip(&mut wav, volume_db);
    }
    *audio_slot().lock().unwrap_or_else(|e| e.into_inner()) = wav;
    set_error("");
    0
}

#[no_mangle]
pub extern "C" fn audio_ptr() -> *const f32 {
    audio_slot().lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}

#[no_mangle]
pub extern "C" fn audio_len() -> usize {
    audio_slot().lock().unwrap_or_else(|e| e.into_inner()).len()
}
