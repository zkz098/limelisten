//! Phonon 31M 本地纯 Rust TTS 推理引擎（基于 Gradium `ptts` / `xn`）。
//!
//! 特点：
//! - 纯 Rust CPU 推理，无需 ONNX Runtime 动态库与 Windows VC++ 运行库。
//! - Q8_0 GGUF 权重约 64.5 MB，24 kHz 单声道输出，支持多预设英文音色。
//! - 缓存当前音色的已预热 KV `Session`，避免重复编码音色提示。

use crate::engine::trim_silence;
use crate::voices::PHONON_DEFAULT_VOICE_ID;
use lime_core::{Error, Result};
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant, Session, SpeechOptions, Synth};
use signalsmith_stretch::Stretch;
use std::path::Path;

pub const PHONON_SAMPLE_RATE: u32 = 24_000;

pub struct PhononEngine {
    synth: Synth,
    sample_rate: u32,
    cached_session: Option<(String, Session)>,
    stretch: Stretch,
}

impl PhononEngine {
    /// 从本地目录加载 Phonon 31M 模型包（含 `config.json`、`tokenizer.json`、GGUF/safetensors 权重及音色文件）。
    pub fn load(bundle_dir: &Path) -> Result<Self> {
        let checkpoint = Checkpoint::resolve(
            bundle_dir,
            ResolveOptions {
                quant: Quant::Q80,
                weights: None,
            },
        )
        .map_err(|e| Error::Tts(format!("加载 Phonon 31M 模型目录失败: {e}")))?;

        let mut synth = checkpoint
            .builder(Lang::En)
            .device(DeviceKind::Cpu)
            .build()
            .map_err(|e| Error::Tts(format!("初始化 Phonon 31M 引擎失败: {e}")))?;
        checkpoint.register_voices(&mut synth);

        let sample_rate = synth.sample_rate();
        let stretch = Stretch::preset_default(1, sample_rate);
        Ok(Self {
            synth,
            sample_rate,
            cached_session: None,
            stretch,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn synthesize(&mut self, text: &str, voice_id: &str, speed: f32) -> Result<Vec<f32>> {
        let cleaned = normalize_whitespace(text);
        if cleaned.is_empty() {
            return Err(Error::Tts("输入文本为空".into()));
        }

        let resolved_voice = self.resolve_voice(voice_id);
        self.ensure_session(resolved_voice.as_deref())?;

        let raw_pcm = {
            let (_, session) = self
                .cached_session
                .as_ref()
                .ok_or_else(|| Error::Tts("Phonon 31M 会话未初始化".into()))?;
            session
                .say(&cleaned)
                .map_err(|e| Error::Tts(format!("Phonon 31M 推理失败: {e}")))?
        };

        let trimmed = trim_silence(&raw_pcm, self.sample_rate);
        let speed = speed.clamp(0.5, 2.0);
        if (speed - 1.0).abs() > 0.02 {
            let stretched = stretch_mono_pcm_with(&mut self.stretch, &trimmed, speed);
            Ok(trim_silence(&stretched, self.sample_rate))
        } else {
            Ok(trimmed)
        }
    }

    fn resolve_voice(&self, requested: &str) -> Option<String> {
        let available = self.synth.voices();
        if available.is_empty() {
            return None;
        }
        if !requested.is_empty() && available.iter().any(|v| v == requested) {
            return Some(requested.to_string());
        }
        if available.iter().any(|v| v == PHONON_DEFAULT_VOICE_ID) {
            return Some(PHONON_DEFAULT_VOICE_ID.to_string());
        }
        if available.iter().any(|v| v == "default") {
            return Some("default".to_string());
        }
        available.into_iter().next()
    }

    fn ensure_session(&mut self, voice: Option<&str>) -> Result<()> {
        let cache_key = voice.unwrap_or("").to_string();
        if self
            .cached_session
            .as_ref()
            .is_some_and(|(k, _)| *k == cache_key)
        {
            return Ok(());
        }

        let mut opts = SpeechOptions::default();
        if let Some(v) = voice {
            opts = opts.voice(v);
        }
        let session = self
            .synth
            .session_default(&opts)
            .map_err(|e| Error::Tts(format!("预热 Phonon 31M 音色失败: {e}")))?;
        self.cached_session = Some((cache_key, session));
        Ok(())
    }
}

fn normalize_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 对 TTS 输出做变速不变调（前后填充足够静音以避开 signalsmith-stretch 启动瞬态）。
fn stretch_mono_pcm_with(stretch: &mut Stretch, samples: &[f32], speed: f32) -> Vec<f32> {
    let speed = speed.clamp(0.5, 2.0);
    if samples.is_empty() || (speed - 1.0).abs() <= 0.02 {
        return samples.to_vec();
    }
    stretch.reset();
    stretch.set_transpose_factor(1.0, None);
    let pad = stretch.input_latency() + stretch.output_latency() + 512;

    let mut padded = Vec::with_capacity(samples.len() + pad * 2);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(samples);
    padded.resize(padded.len() + pad, 0.0);

    let mut out = Vec::with_capacity(((padded.len() as f32) / speed) as usize + 1024);
    let mut chunk_buf = Vec::new();
    for chunk in padded.chunks(1024) {
        let out_len = ((chunk.len() as f32) / speed).round().max(1.0) as usize;
        chunk_buf.resize(out_len, 0.0);
        stretch.process(chunk, &mut chunk_buf);
        out.extend_from_slice(&chunk_buf);
    }
    let mut tail = vec![0.0f32; stretch.output_latency().max(256)];
    stretch.flush(&mut tail);
    out.extend_from_slice(&tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_whitespace_collapses_gaps() {
        assert_eq!(normalize_whitespace("  hello   world\n"), "hello world");
        assert_eq!(normalize_whitespace("   "), "");
    }

    #[test]
    fn stretch_mono_pcm_scales_duration() {
        let sr = 24_000;
        let sig: Vec<f32> = (0..sr as usize)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut stretch = Stretch::preset_default(1, sr);
        let fast = trim_silence(&stretch_mono_pcm_with(&mut stretch, &sig, 1.5), sr);
        assert!(fast.len() < sig.len());
        assert!(fast.iter().all(|s| s.is_finite()));
    }
}
