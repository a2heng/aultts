//! V6 backend engine: M2 frontend + 两套彻底独立的说话人 V6 声学模型。
//!
//! 资产：`backend_NV1.bin` / `backend_NV1_light.bin` 与 `backend_NAN1.bin` / `backend_NAN1_light.bin`。
//! 单槽模型缓存：只保留当前音色 + 当前轻量/完整模式的 1 套模型；切换时先释放旧模型
//! 再加载新模型（不再 OnceLock 累积 4 套）；权重经 AssetSource::read_mapped 零拷贝借用。

use std::path::Path;
use std::sync::Mutex;

use frontend::SharedSource;

use crate::threads::with_threads_n;
use crate::tokens::{tokenize, TokenStream};
use crate::v6::{IdsV3, V6Model};

struct LoadedModel {
    voice: &'static str,
    light: bool,
    model: V6Model,
}

/// 单槽缓存：只驻留当前音色/模式 1 套权重。切换时由 Native.preload 在界面/启动
/// 路径先释放旧模型再加载新模型（加载移出合成计时），内存占用与进程重启后一致，
/// 避免 Android 上双模型映射/页缓存驻留导致切音色后持续高 RTF。
const MODEL_CACHE_SLOTS: usize = 1;

pub struct EngineV6 {
    pub fe: frontend::m2::M2,
    source: SharedSource,
    ids: IdsV3,
    has_full_nv1: bool,
    has_full_nan1: bool,
    has_light_nv1: bool,
    has_light_nan1: bool,
    use_light: bool,
    /// 当前音色名（NV1 / NAN1）；同时决定加载哪套后端模型与滤镜参数。
    voice: String,
    /// 说话人 ID（NV1=0，NAN1=1）；独立模型 n_experts=1，但 F0 校正范围按音色取。
    speaker_id: usize,
    /// 单槽缓存（Engine 外层 Mutex 串行化；Mutex 同时保证 Sync）。
    loaded: Mutex<Vec<LoadedModel>>,
}

impl EngineV6 {
    /// 桌面/CLI 入口：从目录加载资产。
    pub fn new(assets: &str) -> Result<Self, String> {
        Self::load_source(frontend::shared_dir(assets))
    }

    /// 统一入口：Android 传入 APK AssetManager 资产源，无需把权重解压到 filesDir。
    pub fn load_source(source: SharedSource) -> Result<Self, String> {
        let fe = frontend::m2::M2::load_source(
            source.clone(), "frontend.bin", Some("frontend_full.bin"))?;
        let ids = IdsV3::from_tsv_str(&source.read_string("ids_v3.tsv")?);
        let has_full_nv1 = source.exists("backend_NV1.bin");
        let has_full_nan1 = source.exists("backend_NAN1.bin");
        let has_light_nv1 = source.exists("backend_NV1_light.bin");
        let has_light_nan1 = source.exists("backend_NAN1_light.bin");
        if !(has_full_nv1 || has_light_nv1) || !(has_full_nan1 || has_light_nan1) {
            return Err("missing NV1/NAN1 backend weights (need full or light per speaker)".into());
        }
        Ok(Self {
            fe,
            source,
            ids,
            has_full_nv1,
            has_full_nan1,
            has_light_nv1,
            has_light_nan1,
            use_light: false,
            voice: "NV1".into(),
            speaker_id: 0,
            loaded: Mutex::new(Vec::with_capacity(MODEL_CACHE_SLOTS)),
        })
    }

    fn load_model(&self, name: &str) -> V6Model {
        let mapped = self.source.read_mapped(name)
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        V6Model::from_mapped(mapped, name, self.ids.clone())
    }

    fn is_nan1(&self) -> bool {
        self.speaker_id == 1 || self.voice == "NAN1"
    }

    pub fn set_speaker_id(&mut self, id: usize) {
        self.speaker_id = id;
        self.voice = if id == 1 { "NAN1" } else { "NV1" }.to_string();
    }

    /// 设置当前音色（唯一标识就是名字；空串回落到默认 NV1）。
    pub fn set_voice(&mut self, voice: &str) {
        let v = voice.trim();
        let name = if v.is_empty() { "NV1" } else { v };
        self.voice = name.to_string();
        match name {
            "NV1" => self.speaker_id = 0,
            "NAN1" => self.speaker_id = 1,
            _ => {}
        }
    }

    pub fn voice(&self) -> &str {
        &self.voice
    }

    fn available(&self, light: bool) -> bool {
        if self.is_nan1() {
            if light { self.has_light_nan1 } else { self.has_full_nan1 }
        } else {
            if light { self.has_light_nv1 } else { self.has_full_nv1 }
        }
    }

    pub fn set_light(&mut self, on: bool) -> bool {
        let has_l = self.available(true);
        let has_f = self.available(false);
        // 单模式包即使收到相反开关也固定到包内存在的模式，避免请求缺失权重。
        self.use_light = if has_l && !has_f { true } else if has_f && !has_l { false } else { on && has_l };
        self.is_light()
    }

    pub fn set_front_light(&mut self, on: bool) {
        self.fe.set_front_light(on);
    }

    pub fn set_user_gate_file(&mut self, path: Option<&str>) {
        self.fe.set_user_gate_file(path.map(Path::new));
    }

    pub fn is_front_light(&self) -> bool {
        self.fe.is_front_light()
    }

    pub fn is_light(&self) -> bool {
        let has_l = self.available(true);
        let has_f = self.available(false);
        if has_l && !has_f { return true; }
        if !has_l { return false; }
        self.use_light
    }

    pub fn tokens(&self, text: &str) -> TokenStream {
        tokenize(&self.fe, &self.ids, text)
    }

    fn ensure_loaded_locked(
        &self, cell: &mut Vec<LoadedModel>, want_voice: &'static str, want_light: bool,
    ) -> usize {
        if let Some(pos) = cell.iter().position(|l| l.voice == want_voice && l.light == want_light) {
            if pos + 1 < cell.len() {
                let item = cell.remove(pos);
                cell.push(item);
            }
            return cell.len() - 1;
        }
        // 先释放最旧槽再加载，峰值最多 MODEL_CACHE_SLOTS 套权重。
        while cell.len() >= MODEL_CACHE_SLOTS {
            cell.remove(0);
        }
        let file = match (want_voice, want_light) {
            ("NAN1", true) => "backend_NAN1_light.bin",
            ("NAN1", false) => "backend_NAN1.bin",
            (_, true) => "backend_NV1_light.bin",
            (_, false) => "backend_NV1.bin",
        };
        let t0 = std::time::Instant::now();
        let model = self.load_model(file);
        if std::env::var("TTS_PROFILE").is_ok() {
            eprintln!("[prof] model_load {file} {:.1}ms cache={}",
                      t0.elapsed().as_secs_f64() * 1000.0, cell.len() + 1);
        }
        cell.push(LoadedModel { voice: want_voice, light: want_light, model });
        cell.len() - 1
    }

    /// 在当前线程预加载当前音色/模式对应的 V6 与 M2 权重。
    /// Android 在切换开关/重启引擎后调用，避免把首次加载计入下一次合成耗时。
    pub fn preload(&self) {
        let want_voice = if self.is_nan1() { "NAN1" } else { "NV1" };
        let want_light = self.is_light();
        let mut cell = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        self.ensure_loaded_locked(&mut cell, want_voice, want_light);
        drop(cell);
        self.fe.preload();
    }

    pub fn render(&self, text: &str) -> Vec<f32> {
        let n_chars = text.chars().count();
        let ft = crate::threads::render_threads(n_chars);
        let want_voice = if self.is_nan1() { "NAN1" } else { "NV1" };
        let want_light = self.is_light();
        let mut cell = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        let idx = self.ensure_loaded_locked(&mut cell, want_voice, want_light);
        let voice = self.voice.clone();
        let speaker_id = self.speaker_id;
        let model = &cell[idx].model;
        with_threads_n(ft, || {
            let ts = self.tokens(text);
            if ts.tokens.is_empty() {
                return Vec::new();
            }
            model.synth_from_tokens_spk(
                &ts.tokens, &ts.word_start, &ts.syl_start, &ts.tail_punct, &voice,
                speaker_id,
            )
        })
    }

    /// 调试用：打印最接近解码输入的最终表面拼音（含变调/儿化），按词分组。
    pub fn describe(&self, text: &str) -> String {
        self.fe.describe(text)
    }
}
