//! 内置 Parakeet-TDT 转写引擎（基于 `parakeet-rs` + 静态链接 ONNX Runtime CPU）。
//!
//! 推荐模型（可在软件「系统设置 → 模型与测速」一键下载）：
//! - `istupakov/parakeet-tdt-0.6b-v2-onnx`（英文专精 INT8，约 616 MB）
//! - `istupakov/parakeet-tdt-0.6b-v3-onnx`（25 语种 INT8，约 629 MB）
//!
//! 模型目录需包含：
//! - `encoder-model.int8.onnx`（或 FP32 `encoder-model.onnx`）
//! - `decoder_joint-model.int8.onnx`（或 FP32 `decoder_joint-model.onnx`）
//! - `vocab.txt`

use lime_core::{Error, Result, Word};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Parakeet-TDT 转写管线指纹。
pub fn parakeet_pipeline_fingerprint(model_dir: Option<&Path>) -> String {
    crate::pipeline_fingerprint(model_dir, crate::DEFAULT_LANGUAGE)
}

/// 在 `[search_start, search_end)` 范围内按 50 ms 窗口找能量最低的切点（避开句中音节）。
fn find_quietest_split(
    samples: &[f32],
    search_start: usize,
    search_end: usize,
    sr: usize,
) -> usize {
    let win = (sr / 20).max(1); // 50 ms
    if search_end <= search_start + win {
        return search_end;
    }
    let mut best_pos = search_end;
    let mut best_energy = f64::INFINITY;
    let mut pos = search_start;
    while pos + win <= search_end {
        let energy: f64 = samples[pos..pos + win]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + win / 2;
        }
        pos += win;
    }
    best_pos
}

/// 把长音频切成不超过 `max_chunk_secs` 的片段，返回 `(offset_ms, slice)` 列表。
pub fn split_audio_chunks(
    samples: &[f32],
    sample_rate: u32,
    max_chunk_secs: usize,
) -> Vec<(u64, &[f32])> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let sr = sample_rate as usize;
    let max_samples = max_chunk_secs.max(1).saturating_mul(sr);
    let search_tail = sr.saturating_mul(5).min(max_samples / 2);

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let remaining = samples.len() - start;
        let end = if remaining <= max_samples {
            samples.len()
        } else {
            let hard_end = start + max_samples;
            let search_start = hard_end.saturating_sub(search_tail);
            find_quietest_split(samples, search_start, hard_end, sr)
        };
        let end = end.max(start + 1).min(samples.len());
        let offset_ms = (start as u64).saturating_mul(1000) / sample_rate as u64;
        chunks.push((offset_ms, &samples[start..end]));
        start = end;
    }
    chunks
}

fn is_trailing_punct(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| matches!(c, '.' | ',' | '?' | '!' | ';' | ':'))
}

/// 将 `parakeet-rs` 的 `(start_sec, end_sec, text)` 词序列转换为 `lime_core::Word`。
/// 独立出现的尾部标点 token 会直接吸附到前一个词上，避免句中多余空格或跨块孤立标点。
pub fn tokens_to_words(tokens: &[(f32, f32, &str)], offset_ms: u64) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::with_capacity(tokens.len());
    for &(start, end, text) in tokens {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let s_ms = if start.is_finite() && start > 0.0 {
            (start * 1000.0).round() as u64
        } else {
            0
        };
        let e_ms = if end.is_finite() && end > 0.0 {
            (end * 1000.0).round() as u64
        } else {
            s_ms
        };
        let start_ms = offset_ms.saturating_add(s_ms);
        let end_ms = offset_ms.saturating_add(e_ms.max(s_ms));
        if is_trailing_punct(trimmed) {
            if let Some(prev) = words.last_mut() {
                prev.text.push_str(trimmed);
                prev.end_ms = prev.end_ms.max(end_ms);
                continue;
            }
        }
        words.push(Word {
            start_ms,
            end_ms,
            text: trimmed.to_string(),
        });
    }
    words
}

/// 内置 Parakeet-TDT 转写引擎（ONNX Runtime CPU，支持 INT8 量化模型）。
pub struct ParakeetTdt {
    pub model_dir: PathBuf,
    pub threads: usize,
    pub chunk_secs: usize,
}

impl ParakeetTdt {
    pub const DEFAULT_CHUNK_SECS: usize = 45;

    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            threads: crate::default_threads(),
            chunk_secs: Self::DEFAULT_CHUNK_SECS,
        }
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn with_chunk_secs(mut self, chunk_secs: usize) -> Self {
        self.chunk_secs = chunk_secs.max(5);
        self
    }

    /// 校验 Parakeet-TDT 模型目录是否包含必需的 ONNX（INT8 或 FP32）与词表文件。
    pub fn validate_model_dir(dir: &Path) -> Result<()> {
        if !dir.is_dir() {
            return Err(Error::Asr(format!(
                "Parakeet 模型目录不存在: {}",
                dir.display()
            )));
        }
        let has_encoder = dir.join("encoder-model.int8.onnx").is_file()
            || dir.join("encoder-model.onnx").is_file();
        let has_decoder = dir.join("decoder_joint-model.int8.onnx").is_file()
            || dir.join("decoder_joint-model.onnx").is_file();
        let has_vocab = dir.join("vocab.txt").is_file();
        let mut missing = Vec::new();
        if !has_encoder {
            missing.push("encoder-model(.int8).onnx");
        }
        if !has_decoder {
            missing.push("decoder_joint-model(.int8).onnx");
        }
        if !has_vocab {
            missing.push("vocab.txt");
        }
        if !missing.is_empty() {
            return Err(Error::Asr(format!(
                "Parakeet 模型目录 {} 缺少必需文件: {}",
                dir.display(),
                missing.join(", ")
            )));
        }
        Ok(())
    }

    fn load_model(&self) -> Result<parakeet_rs::ParakeetTDT> {
        crate::check_vc_redist_x64().map_err(|m| {
            Error::Asr(format!(
                "{m}，请访问 {} 下载安装后重试。",
                crate::VC_REDIST_URL
            ))
        })?;
        Self::validate_model_dir(&self.model_dir)?;
        let env = parakeet_rs::ort::init()
            .build()
            .map_err(|e| Error::Asr(format!("初始化 ONNX Runtime 失败: {e}")))?;
        let cfg = parakeet_rs::ExecutionConfig::new()
            .with_environment(env)
            .with_execution_provider(parakeet_rs::ExecutionProvider::Cpu)
            .with_intra_threads(self.threads);
        parakeet_rs::ParakeetTDT::from_pretrained(&self.model_dir, Some(cfg))
            .map_err(|e| Error::Asr(format!("加载 Parakeet-TDT 模型失败: {e}")))
    }

    /// 对单声道 PCM 样本执行分块词级转写。
    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        sample_rate: u32,
        cancel: Arc<AtomicBool>,
        mut on_progress: impl FnMut(f32),
    ) -> Result<Vec<Word>> {
        use parakeet_rs::{TimestampMode, Transcriber};

        let mut model = self.load_model()?;
        let chunks = split_audio_chunks(samples, sample_rate, self.chunk_secs);
        let total = chunks.len().max(1) as f32;
        let mut words = Vec::new();

        for (i, (offset_ms, chunk)) in chunks.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Asr("cancelled".into()));
            }
            let result = model
                .transcribe_samples(chunk.to_vec(), sample_rate, 1, Some(TimestampMode::Words))
                .map_err(|e| Error::Asr(format!("Parakeet-TDT 转写失败 (chunk {i}): {e}")))?;
            let pairs: Vec<(f32, f32, &str)> = result
                .tokens
                .iter()
                .map(|t| (t.start, t.end, t.text.as_str()))
                .collect();
            words.extend(tokens_to_words(&pairs, offset_ms));
            on_progress((i + 1) as f32 / total);
        }

        Ok(words)
    }

    /// 读取 16 kHz WAV 并执行分块词级转写。
    pub fn transcribe_wav(
        &self,
        wav: &Path,
        cancel: Arc<AtomicBool>,
        on_progress: impl FnMut(f32),
    ) -> Result<Vec<Word>> {
        let (samples, sample_rate) = read_mono_wav(wav)?;
        self.transcribe_samples(&samples, sample_rate, cancel, on_progress)
    }
}

fn read_mono_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::Asr(format!("读取 WAV 失败 {}: {e}", path.display())))?;
    let spec = reader.spec();
    let channels = (spec.channels as usize).max(1);
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| Error::Asr(format!("解码 WAV float 样本失败: {e}")))?,
        hound::SampleFormat::Int => {
            let max_amp = ((1i64 << spec.bits_per_sample.saturating_sub(1).max(1)) - 1) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_amp))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| Error::Asr(format!("解码 WAV int 样本失败: {e}")))?
        }
    };
    let mono = if channels == 1 {
        raw
    } else {
        let inv = 1.0 / channels as f32;
        raw.chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() * inv)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_reflects_model_dir() {
        let fp = parakeet_pipeline_fingerprint(Some(Path::new("/models/parakeet-tdt-v2-int8")));
        assert_eq!(
            fp,
            "asr-pipeline/parakeet-tdt-1|lang=en|model=parakeet-tdt-v2-int8"
        );
        assert_eq!(
            parakeet_pipeline_fingerprint(None),
            "asr-pipeline/parakeet-tdt-1|lang=en|model=none"
        );
    }

    #[test]
    fn split_audio_chunks_short_and_empty() {
        assert!(split_audio_chunks(&[], 16_000, 45).is_empty());
        assert!(split_audio_chunks(&[0.0; 100], 0, 45).is_empty());

        let short = vec![0.1f32; 16_000 * 10];
        let chunks = split_audio_chunks(&short, 16_000, 45);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].0, 0);
        assert_eq!(chunks[0].1.len(), short.len());
    }

    #[test]
    fn split_audio_chunks_prefers_silence_and_covers_all() {
        let sr = 16_000usize;
        let mut samples = vec![0.5f32; sr * 100];
        for s in &mut samples[sr * 42..sr * 43] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks(&samples, sr as u32, 45);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].0, 0);
        let first_end_ms = chunks[0].1.len() as u64 * 1000 / sr as u64;
        assert!(
            (42_000..=43_000).contains(&first_end_ms),
            "expected split in silence 42-43s, got {first_end_ms}ms"
        );

        let total_len: usize = chunks.iter().map(|(_, s)| s.len()).sum();
        assert_eq!(total_len, samples.len());
        for w in chunks.windows(2) {
            assert!(w[1].0 > w[0].0);
        }
    }

    #[test]
    fn tokens_to_words_converts_clamps_filters_and_attaches_punct() {
        let tokens = [
            (0.123, 0.456, " Hello "),
            (0.456, 0.500, ","),
            (1.0, 1.05, "   "),
            (-0.2, 0.3, "world"),
            (0.3, 0.4, "!"),
        ];
        let words = tokens_to_words(&tokens, 5_000);
        assert_eq!(words.len(), 2);
        assert_eq!(
            words[0],
            Word {
                start_ms: 5_123,
                end_ms: 5_500,
                text: "Hello,".into(),
            }
        );
        assert_eq!(
            words[1],
            Word {
                start_ms: 5_000,
                end_ms: 5_400,
                text: "world!".into(),
            }
        );
    }
}
