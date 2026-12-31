//! TTS 引擎的 JNI/C ABI（与 Android 的 com.a2heng.tts.Native 对齐）。
//!
//! 句柄 = Box<Mutex<backend::engine::Engine>>（唯一 V6 后端 + M2 前端）。

use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jfloatArray, jint, jlong, jstring};
use jni::JNIEnv;
use std::sync::Mutex;
use backend::engine::Engine;

#[cfg(target_os = "android")]
mod android_asset {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::Mutex;

    use jni::objects::{GlobalRef, JObject};
    use jni::sys::jobject;

    use frontend::{AssetSource, MappedBytes};

    extern "C" {
        fn AAssetManager_fromJava(env: *mut jni::sys::JNIEnv, asset_manager: jobject) -> *mut c_void;
        fn AAssetManager_open(mgr: *mut c_void, filename: *const c_char, mode: c_int) -> *mut c_void;
        fn AAsset_read(asset: *mut c_void, buf: *mut c_void, count: usize) -> c_int;
        fn AAsset_getBuffer(asset: *mut c_void) -> *const c_void;
        fn AAsset_getLength64(asset: *mut c_void) -> i64;
        fn AAsset_close(asset: *mut c_void);
    }

    /// 保持 AAsset 打开，使 AAsset_getBuffer 返回的 Stored 资产映射指针始终有效。
    struct AAssetGuard(*mut c_void);
    unsafe impl Send for AAssetGuard {}
    unsafe impl Sync for AAssetGuard {}
    impl Drop for AAssetGuard {
        fn drop(&mut self) {
            unsafe { AAsset_close(self.0) };
        }
    }

    pub struct AndroidAssetSource {
        mgr: *mut c_void,
        _keep: GlobalRef,
        // AAssetManager_open/read 用同一 manager；串行化冷加载，避免跨线程并发访问。
        lock: Mutex<()>,
    }

    // mgr 指向 Java AssetManager 的原生对象；_keep 持有全局引用保证其生命周期。
    unsafe impl Send for AndroidAssetSource {}
    unsafe impl Sync for AndroidAssetSource {}

    impl AndroidAssetSource {
        pub fn new(env: &mut jni::JNIEnv, assets: &JObject) -> Result<Self, String> {
            let _keep = env.new_global_ref(assets.as_ref())
                .map_err(|e| format!("global ref asset manager: {e}"))?;
            let raw = assets.as_raw();
            let mgr = unsafe {
                AAssetManager_fromJava(env.get_native_interface(), raw)
            };
            if mgr.is_null() {
                return Err("AAssetManager_fromJava returned null".into());
            }
            Ok(Self { mgr, _keep, lock: Mutex::new(()) })
        }
    }

    impl AssetSource for AndroidAssetSource {
        fn read_mapped(&self, name: &str) -> Result<MappedBytes, String> {
            let full = format!("weights/{name}");
            let c = CString::new(full.clone()).map_err(|_| format!("bad asset name: {full}"))?;
            // AASSET_MODE_BUFFER=1：Stored 资产可直接 getBuffer 映射；失败回退流式复制。
            {
                let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                let a = unsafe { AAssetManager_open(self.mgr, c.as_ptr(), 1) };
                if !a.is_null() {
                    let len = unsafe { AAsset_getLength64(a) };
                    let buf = unsafe { AAsset_getBuffer(a) } as *const u8;
                    if len > 0 && !buf.is_null() && (buf as usize) % 4 == 0 {
                        let guard = Box::new(AAssetGuard(a));
                        return Ok(unsafe {
                            MappedBytes::from_raw(buf, len as usize, Some(guard))
                        });
                    }
                    unsafe { AAsset_close(a) };
                }
            }
            // 非 Stored / 指针非 4 对齐 / buffer 不可用：回退普通 Vec 读取（仍单份）
            self.read(name).map(MappedBytes::from_vec)
        }

        fn read(&self, name: &str) -> Result<Vec<u8>, String> {
            let full = format!("weights/{name}");
            let c = CString::new(full.clone()).map_err(|_| format!("bad asset name: {full}"))?;
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            // AASSET_MODE_STREAMING：Stored 资产直接读映射页，Deflated 资产流式解压。
            let a = unsafe { AAssetManager_open(self.mgr, c.as_ptr(), 2) };
            if a.is_null() {
                return Err(format!("asset not found: {full}"));
            }
            let len = unsafe { AAsset_getLength64(a) };
            if len < 0 {
                unsafe { AAsset_close(a) };
                return Err(format!("asset length failed: {full}"));
            }
            let mut buf = vec![0u8; len as usize];
            let mut off = 0usize;
            while off < buf.len() {
                let n = unsafe {
                    AAsset_read(a, buf[off..].as_mut_ptr() as *mut c_void, buf.len() - off)
                };
                if n <= 0 { break; }
                off += n as usize;
            }
            unsafe { AAsset_close(a) };
            if off != buf.len() {
                return Err(format!("short read asset {full}: {off}/{}", buf.len()));
            }
            Ok(buf)
        }

        fn exists(&self, name: &str) -> bool {
            let full = format!("weights/{name}");
            let Ok(c) = CString::new(full) else { return false; };
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let a = unsafe { AAssetManager_open(self.mgr, c.as_ptr(), 2) };
            if a.is_null() { return false; }
            unsafe { AAsset_close(a) };
            true
        }
    }
}

#[cfg(target_os = "android")]
fn handle_ptr(engine: Engine) -> jlong {
    Box::into_raw(Box::new(Mutex::new(engine))) as jlong
}

unsafe fn eng<'a>(h: jlong) -> &'a Mutex<Engine> {
    &*(h as *const Mutex<Engine>)
}

/// Android 直接资产加载：权重从 APK assets 读入内存，不落盘、不每次解压到 filesDir。
#[cfg(target_os = "android")]
#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_loadAssets(
    mut env: JNIEnv, _c: JClass, assets: JObject,
) -> jlong {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let source = android_asset::AndroidAssetSource::new(&mut env, &assets)?;
        Engine::load_source(std::sync::Arc::new(source))
    }));
    match res {
        Ok(Ok(e)) => handle_ptr(e),
        Ok(Err(e)) => { eprintln!("[tts] engine loadAssets failed: {e}"); 0 }
        Err(_) => 0,
    }
}

#[cfg(not(target_os = "android"))]
#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_loadAssets(
    _env: JNIEnv, _c: JClass, _assets: JObject,
) -> jlong {
    0
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_free(_e: JNIEnv, _c: JClass, h: jlong) {
    if h != 0 { unsafe { drop(Box::from_raw(h as *mut Mutex<Engine>)); } }
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_preload(
    _e: JNIEnv, _c: JClass, h: jlong,
) {
    if h == 0 { return; }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        unsafe { eng(h) }.lock().unwrap().preload();
    }));
    if r.is_err() { eprintln!("[tts] preload failed (panic)"); }
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_synthesize(
    mut env: JNIEnv, _c: JClass, h: jlong, text: JString, _lang: JString,
) -> jfloatArray {
    let t: String = match env.get_string(&text) { Ok(s) => s.into(), Err(_) => return std::ptr::null_mut() };
    if h == 0 { return std::ptr::null_mut(); }
    let wav = unsafe { eng(h) }.lock().unwrap().render(&t);
    match env.new_float_array(wav.len() as i32) {
        Ok(arr) => { let _ = env.set_float_array_region(&arr, 0, &wav); arr.into_raw() }
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_synthesizeEx(
    mut env: JNIEnv, _c: JClass, h: jlong, text: JString, _lang: JString,
    speed: f32, pitch: f32, volume_db: f32,
) -> jfloatArray {
    let t: String = match env.get_string(&text) { Ok(s) => s.into(), Err(_) => return std::ptr::null_mut() };
    if h == 0 { return std::ptr::null_mut(); }
    let mut wav = unsafe { eng(h) }.lock().unwrap().render(&t);
    // 语速 / 音高：WSOLA 变速 + 重采样变调（时间处理只用 WSOLA）。
    let speed = if speed.is_finite() { speed.clamp(0.2, 5.0) } else { 1.0 };
    let pitch = if pitch.is_finite() { pitch.clamp(-24.0, 24.0) } else { 0.0 };
    if (speed - 1.0).abs() > 1e-4 || pitch.abs() > 1e-4 {
        wav = backend::dsp::apply_speed_pitch(&wav, speed, pitch);
    }
    // App 音量：-16..+16 dB 有符号增益；正增益峰值由 SIMD 软削波平滑压到 ±1。
    let volume_db = if volume_db.is_finite() { volume_db.clamp(-16.0, 16.0) } else { 0.0 };
    if volume_db != 0.0 {
        backend::dsp::apply_gain_soft_clip(&mut wav, volume_db);
    }
    match env.new_float_array(wav.len() as i32) {
        Ok(arr) => { let _ = env.set_float_array_region(&arr, 0, &wav); arr.into_raw() }
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_debugText(
    mut env: JNIEnv, _c: JClass, h: jlong, text: JString,
) -> jstring {
    let t: String = match env.get_string(&text) { Ok(s) => s.into(), Err(_) => return std::ptr::null_mut() };
    if h == 0 { return std::ptr::null_mut(); }
    let info = unsafe { eng(h) }.lock().unwrap().describe(&t);
    env.new_string(info).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setUserGate(
    mut env: JNIEnv, _c: JClass, h: jlong, path: JString,
) {
    let p: String = match env.get_string(&path) { Ok(s) => s.into(), Err(_) => String::new() };
    if h == 0 { return; }
    let opt = if p.is_empty() { None } else { Some(p.as_str()) };
    unsafe { eng(h) }.lock().unwrap().set_user_gate_file(opt);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_readingHint(
    mut env: JNIEnv, _c: JClass, h: jlong, text: JString,
) -> jstring {
    let t: String = match env.get_string(&text) { Ok(s) => s.into(), Err(_) => return std::ptr::null_mut() };
    if h == 0 { return std::ptr::null_mut(); }
    let info = unsafe { eng(h) }.lock().unwrap().fe.reading_hint(&t);
    env.new_string(info).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_voices(
    mut env: JNIEnv, _c: JClass, _h: jlong,
) -> jstring {
    env.new_string("").map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setVoice(
    mut env: JNIEnv, _c: JClass, h: jlong, voice: JString,
) {
    if h == 0 { return; }
    let v: String = match env.get_string(&voice) {
        Ok(s) => s.into(),
        Err(_) => return,
    };
    unsafe { eng(h) }.lock().unwrap().set_voice(&v);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setSpeaker(
    _e: JNIEnv, _c: JClass, h: jlong, id: jint,
) {
    if h == 0 { return; }
    unsafe { eng(h) }.lock().unwrap().set_speaker_id(id.max(0) as usize);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setLight(
    _e: JNIEnv, _c: JClass, h: jlong, light: jboolean,
) {
    if h == 0 { return; }
    unsafe { eng(h) }.lock().unwrap().set_light(light != 0);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setFrontLight(
    _e: JNIEnv, _c: JClass, h: jlong, light: jboolean,
) {
    if h == 0 { return; }
    unsafe { eng(h) }.lock().unwrap().set_front_light(light != 0);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setThreads(_e: JNIEnv, _c: JClass, n: jint) {
    // 0 = 自动（min(4, 逻辑核)）；1/2/4 有效，8 统一封顶到 4，可在每次合成前动态切换。
    backend::threads::set_threads(if n > 0 { n as usize } else { 0 });
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setAffinity(
    _e: JNIEnv, _c: JClass, _m: jlong,
) -> jint { 0 }

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_splitText(
    mut env: JNIEnv, _c: JClass, _h: jlong, text: JString,
) -> jstring {
    let t: String = match env.get_string(&text) { Ok(s) => s.into(), Err(_) => String::new() };
    let mut out = String::new();
    let mut cur = String::new();
    for ch in t.chars() {
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '；' | ';') {
            out.push_str(cur.trim()); out.push('\n'); cur.clear();
        }
    }
    if !cur.trim().is_empty() { out.push_str(cur.trim()); out.push('\n'); }
    env.new_string(out.trim_end()).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_setEnv(
    mut env: JNIEnv, _c: JClass, k: JString, v: JString,
) {
    // 只在引擎初始化前由 Bench 调用（单线程），之后不再改环境。
    let ks: String = match env.get_string(&k) { Ok(s) => s.into(), Err(_) => return };
    let vs: String = match env.get_string(&v) { Ok(s) => s.into(), Err(_) => return };
    std::env::set_var(ks, vs);
}

#[no_mangle]
pub extern "system" fn Java_com_a2heng_tts_Native_cancel(_e: JNIEnv, _c: JClass) {}
