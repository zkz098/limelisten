//! Kokoro-82M ONNX 推理引擎（基于 `ort` `load-dynamic` 运行时动态加载）。

use crate::g2p;
use crate::vocab::{encode_phonemes, KOKORO_SAMPLE_RATE};
use crate::voices::{VoiceBank, STYLE_DIM};
use lime_core::{Error, Result};
use ndarray::{Array1, Array2};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use std::path::Path;
use std::sync::OnceLock;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

pub fn ensure_ort_env(dylib_path: &Path) -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        if !dylib_path.is_file() {
            return Err(format!(
                "未找到 ONNX Runtime 动态库: {}",
                dylib_path.display()
            ));
        }
        let builder =
            ort::init_from(dylib_path).map_err(|e| format!("加载 ONNX Runtime 失败: {e}"))?;
        builder
            .build()
            .map_err(|e| format!("初始化 ONNX Runtime 环境失败: {e}"))
    });
    res.as_ref().map_err(|e| Error::Tts(e.clone()))
}

pub struct KokoroEngine {
    session: Session,
    input_ids_name: String,
    voices: VoiceBank,
}

impl KokoroEngine {
    /// 加载 ONNX Runtime 动态库、Kokoro 模型与音色库。
    pub fn load(
        dylib_path: &Path,
        model_path: &Path,
        voices_path: &Path,
        threads: usize,
    ) -> Result<Self> {
        let env = ensure_ort_env(dylib_path)?;
        if !model_path.is_file() {
            return Err(Error::Tts(format!(
                "未找到 Kokoro 模型文件: {}",
                model_path.display()
            )));
        }
        let session = Session::builder(env)
            .map_err(|e| Error::Tts(format!("创建 ONNX SessionBuilder 失败: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::Tts(format!("设置 ONNX 优化等级失败: {e}")))?
            .with_intra_threads(threads.clamp(1, 4))
            .map_err(|e| Error::Tts(format!("设置 ONNX 线程数失败: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| Error::Tts(format!("加载 Kokoro 模型失败: {e}")))?;

        let input_ids_name = session
            .inputs()
            .iter()
            .find(|inp| inp.name() == "tokens" || inp.name() == "input_ids")
            .map(|inp| inp.name().to_string())
            .unwrap_or_else(|| "input_ids".to_string());

        let voices = VoiceBank::load_from_path(voices_path)?;

        Ok(Self {
            session,
            input_ids_name,
            voices,
        })
    }

    pub fn voices(&self) -> &VoiceBank {
        &self.voices
    }

    /// 合成单个英文单词或短语为 24kHz 单声道 `f32` PCM。
    pub fn synthesize(&mut self, text: &str, voice_id: &str, speed: f32) -> Result<Vec<f32>> {
        let prepared = prepare_prompt(text);
        let ipa = g2p::text_to_ipa(&prepared);
        if ipa.is_empty() {
            return Err(Error::Tts(format!("无法为文本生成音素: {text}")));
        }

        let token_ids = encode_phonemes(&ipa);
        let phoneme_len = token_ids.len().saturating_sub(2);
        let style_vec = self.voices.style_for(voice_id, phoneme_len)?;

        let input_ids_arr = Array2::from_shape_vec((1, token_ids.len()), token_ids)
            .map_err(|e| Error::Tts(format!("构建 input_ids 张量失败: {e}")))?;
        let style_arr = Array2::from_shape_vec((1, STYLE_DIM), style_vec.to_vec())
            .map_err(|e| Error::Tts(format!("构建 style 张量失败: {e}")))?;
        let speed_arr = Array1::from_vec(vec![speed.clamp(0.5, 2.0)]);

        let input_ids_tensor = TensorRef::from_array_view(input_ids_arr.view())
            .map_err(|e| Error::Tts(format!("包装 input_ids 失败: {e}")))?;
        let style_tensor = TensorRef::from_array_view(style_arr.view())
            .map_err(|e| Error::Tts(format!("包装 style 失败: {e}")))?;
        let speed_tensor = TensorRef::from_array_view(speed_arr.view())
            .map_err(|e| Error::Tts(format!("包装 speed 失败: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                self.input_ids_name.as_str() => input_ids_tensor,
                "style" => style_tensor,
                "speed" => speed_tensor,
            ])
            .map_err(|e| Error::Tts(format!("Kokoro 推理失败: {e}")))?;

        let (_shape, audio_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Tts(format!("提取音频输出失败: {e}")))?;

        Ok(trim_silence(audio_slice, KOKORO_SAMPLE_RATE))
    }
}

/// 孤立单词补充句末句号，防止 Kokoro 短词长度调节器吞音或截断尾音。
fn prepare_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with(['.', '!', '?', ',', ';', ':']) {
        trimmed.to_string()
    } else {
        format!("{trimmed}.")
    }
}

/// 裁剪首尾多余静音（保留 25ms 缓冲并做 5ms 淡入淡出避免爆音）。
fn trim_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let threshold = 0.004_f32;
    let first = samples.iter().position(|&s| s.abs() > threshold);
    let last = samples.iter().rposition(|&s| s.abs() > threshold);
    let (Some(s), Some(e)) = (first, last) else {
        return samples.to_vec();
    };
    let pad = (sample_rate as usize) / 40; // 25ms
    let start = s.saturating_sub(pad);
    let end = (e + 1 + pad).min(samples.len());
    let mut out = samples[start..end].to_vec();

    let fade = ((sample_rate as usize) / 200).min(out.len() / 2); // 5ms
    for i in 0..fade {
        let g = i as f32 / fade.max(1) as f32;
        out[i] *= g;
        let tail = out.len() - 1 - i;
        out[tail] *= g;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_adds_terminal_period() {
        assert_eq!(prepare_prompt("hello"), "hello.");
        assert_eq!(prepare_prompt("world!"), "world!");
    }

    #[test]
    fn trim_silence_preserves_signal_and_fades() {
        let mut sig = vec![0.0; 2400];
        sig.extend(vec![0.25; 2400]);
        sig.extend(vec![0.0; 2400]);
        let trimmed = trim_silence(&sig, 24_000);
        assert!(trimmed.len() < sig.len());
        assert!(trimmed.len() >= 2400);
        assert!(trimmed[0].abs() < 0.01);
    }
}
