//! 本地 TTS 引擎（优先 Pocket TTS ~100M ONNX，兼容 Kokoro-82M）与 `.limeword` 预推理词库封装。

pub mod cache;
pub mod engine;
pub mod g2p;
pub mod limeword;
pub mod pocket;
pub mod pocket_state;
pub mod pocket_tokenizer;
pub mod vocab;
pub mod voices;

use cache::{AudioCache, CacheKey};
use engine::KokoroEngine;
use lime_core::{Error, Result};
use pocket::PocketEngine;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub use engine::{
    ensure_ort_env, is_vc_runtime_error, vc_runtime_available, vc_runtime_missing_message,
    VC_REDIST_URL,
};
pub use limeword::{LimeWordMeta, LimeWordPack};
pub use pocket::{PocketEngine as LocalPocketEngine, POCKET_SAMPLE_RATE};
pub use vocab::KOKORO_SAMPLE_RATE;
pub use voices::{
    default_voice_for, preset_voices_for, TtsEngineKind, VoiceMeta, DEFAULT_VOICE_ID,
    POCKET_DEFAULT_VOICE_ID, POCKET_PRESET_VOICES, PRESET_VOICES,
};

#[derive(Debug, Clone)]
pub struct TtsConfig {
    pub dylib_path: Option<PathBuf>,
    pub pocket_dir: Option<PathBuf>,
    pub model_path: Option<PathBuf>,
    pub voices_path: Option<PathBuf>,
    pub voice_id: String,
    pub speed: f32,
    pub threads: usize,
}

enum ActiveEngine {
    Pocket(Box<PocketEngine>),
    Kokoro(KokoroEngine),
}

impl ActiveEngine {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Pocket(_) => POCKET_SAMPLE_RATE,
            Self::Kokoro(_) => KOKORO_SAMPLE_RATE,
        }
    }

    fn synthesize(&mut self, text: &str, voice_id: &str, speed: f32) -> Result<Vec<f32>> {
        match self {
            Self::Pocket(eng) => eng.synthesize(text, voice_id, speed),
            Self::Kokoro(eng) => eng.synthesize(text, voice_id, speed),
        }
    }
}

pub struct TtsService {
    config: TtsConfig,
    engine: Option<ActiveEngine>,
    pack: Option<LimeWordPack>,
    loaded_pack_paths: HashSet<PathBuf>,
    cache: AudioCache,
}

impl TtsService {
    pub fn new(config: TtsConfig) -> Self {
        Self {
            config,
            engine: None,
            pack: None,
            loaded_pack_paths: HashSet::new(),
            cache: AudioCache::new(256),
        }
    }

    pub fn update_voice(&mut self, voice_id: impl Into<String>) {
        let next = voice_id.into();
        if self.config.voice_id != next {
            self.config.voice_id = next;
        }
    }

    pub fn update_speed(&mut self, speed: f32) {
        self.config.speed = speed.clamp(0.5, 2.0);
    }

    pub fn update_pocket_dir(&mut self, pocket_dir: Option<PathBuf>) {
        if self.config.pocket_dir != pocket_dir {
            self.config.pocket_dir = pocket_dir;
            self.engine = None;
            self.cache.clear();
        }
    }

    pub fn update_paths(
        &mut self,
        dylib: Option<PathBuf>,
        model: Option<PathBuf>,
        voices: Option<PathBuf>,
    ) {
        if self.config.dylib_path != dylib
            || self.config.model_path != model
            || self.config.voices_path != voices
        {
            self.config.dylib_path = dylib;
            self.config.model_path = model;
            self.config.voices_path = voices;
            self.engine = None;
            self.cache.clear();
        }
    }

    /// 增量加载一批 `.limeword` 预推理词库文件（已加载过的路径自动跳过）。
    pub fn ensure_limeword_packs(&mut self, paths: &[PathBuf]) {
        for p in paths {
            if self.loaded_pack_paths.contains(p) || !p.is_file() {
                continue;
            }
            if let Ok(loaded) = LimeWordPack::load_from_path(p) {
                if let Some(existing) = self.pack.as_mut() {
                    existing.merge_from(loaded);
                } else {
                    self.pack = Some(loaded);
                }
                self.loaded_pack_paths.insert(p.clone());
            }
        }
    }

    pub fn pack_word_count(&self) -> usize {
        self.pack.as_ref().map(|p| p.len()).unwrap_or(0)
    }

    pub fn unload(&mut self) {
        self.engine = None;
    }

    fn ensure_engine(&mut self, missing_msg: &str) -> Result<&mut ActiveEngine> {
        let Some(dylib) = self.config.dylib_path.as_ref() else {
            return Err(Error::Tts(missing_msg.into()));
        };

        if self.engine.is_none() {
            if let Some(pocket_dir) = self.config.pocket_dir.as_ref() {
                let eng = PocketEngine::load(dylib, pocket_dir, self.config.threads)?;
                self.engine = Some(ActiveEngine::Pocket(Box::new(eng)));
            } else if let (Some(model), Some(voices)) = (
                self.config.model_path.as_ref(),
                self.config.voices_path.as_ref(),
            ) {
                let eng = KokoroEngine::load(dylib, model, voices, self.config.threads)?;
                self.engine = Some(ActiveEngine::Kokoro(eng));
            } else {
                return Err(Error::Tts(missing_msg.into()));
            }
        }

        Ok(self.engine.as_mut().expect("engine initialized"))
    }

    /// 直接调用本地推理引擎合成单词/短语（跳过内存缓存与 `.limeword` 词库，供预推理导出使用）。
    pub fn synthesize_uncached(&mut self, raw_text: &str) -> Result<(Vec<f32>, u32)> {
        let voice = self.config.voice_id.clone();
        let speed = self.config.speed;
        let eng = self.ensure_engine("缺少本地带读引擎 (ONNX Runtime / Pocket TTS)")?;
        let sr = eng.sample_rate();
        let pcm = eng.synthesize(raw_text, &voice, speed)?;
        Ok((pcm, sr))
    }

    /// 合成或查表获取单词 PCM：
    /// 1. 内存 LRU 缓存
    /// 2. `.limeword` 预推理词库（零推理延迟）
    /// 3. 本地 ONNX 引擎实时推理（Pocket TTS 优先，兼容 Kokoro-82M）
    pub fn speak_samples(&mut self, raw_text: &str) -> Result<(Arc<Vec<f32>>, u32)> {
        let norm = g2p::normalize_word(raw_text);
        let key_text = if norm.is_empty() {
            raw_text.trim().to_ascii_lowercase()
        } else {
            norm
        };
        let key = CacheKey {
            text: key_text.clone(),
            voice: self.config.voice_id.clone(),
            speed_milli: (self.config.speed * 1000.0).round() as u32,
        };
        if let Some(hit) = self.cache.get(&key) {
            let sr = self
                .engine
                .as_ref()
                .map(ActiveEngine::sample_rate)
                .unwrap_or(POCKET_SAMPLE_RATE);
            return Ok((hit, sr));
        }

        if let Some(pack) = &self.pack {
            if let Some((samples, sr)) = pack.get_f32(&key_text) {
                let pcm = Arc::new(samples);
                self.cache.insert(key, pcm.clone());
                return Ok((pcm, sr));
            }
        }

        let voice = self.config.voice_id.clone();
        let speed = self.config.speed;
        let eng = self.ensure_engine("离线词库未收录该词，请下载本地带读引擎")?;
        let sr = eng.sample_rate();
        let pcm = Arc::new(eng.synthesize(&key_text, &voice, speed)?);
        self.cache.insert(key, pcm.clone());
        Ok((pcm, sr))
    }

    /// 合成完整英文句子 PCM（保留标点与大小写，直走本地 ONNX 推理与内存缓存）。
    pub fn speak_sentence_samples(&mut self, raw_sentence: &str) -> Result<(Arc<Vec<f32>>, u32)> {
        let normalized: String = raw_sentence
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !g2p::is_speakable_text(&normalized) {
            return Err(Error::Tts("句子中不包含可朗读的英文内容".into()));
        }
        let key = CacheKey {
            text: format!("__sent__:{normalized}"),
            voice: self.config.voice_id.clone(),
            speed_milli: (self.config.speed * 1000.0).round() as u32,
        };
        if let Some(hit) = self.cache.get(&key) {
            let sr = self
                .engine
                .as_ref()
                .map(ActiveEngine::sample_rate)
                .unwrap_or(POCKET_SAMPLE_RATE);
            return Ok((hit, sr));
        }

        let voice = self.config.voice_id.clone();
        let speed = self.config.speed;
        let eng = self.ensure_engine("长段文本带读需要下载本地带读引擎")?;
        let sr = eng.sample_rate();
        let pcm = Arc::new(eng.synthesize(&normalized, &voice, speed)?);
        self.cache.insert(key, pcm.clone());
        Ok((pcm, sr))
    }
}

pub type SharedTts = Arc<Mutex<TtsService>>;
