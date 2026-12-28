//! 单遍流式音频切分、16 kHz 重采样缓存导出与 Parakeet-TDT 逐词转写。

use crate::paths;
use anyhow::{anyhow, Result};
use lime_analyze::{
    build_chapters, detect_chimes_from_envelopes, detect_structure, AnalyzeParams,
    BandEnvelopeAccumulator, Chime, EnvelopeAccumulator, Structure,
};
use lime_asr::{group_sentences, ParakeetTdt};
use lime_audio::resample::LinearResampler;
use lime_audio::AudioInfo;
use lime_core::{Chapter, Sentence, Word};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// 一次完整分析的结果（切分部分，不含 ASR）
pub struct AnalysisCore {
    pub path: PathBuf,
    pub info: AudioInfo,
    pub structure: Structure,
    pub chimes: Vec<Chime>,
    pub chapters: Vec<Chapter>,
}

/// 完整转写：16k wav → whisper 逐词 → 时间戳吸附 → 句子重组 → 归属章节
#[allow(dead_code)]
pub struct Transcript {
    pub raw_words: Vec<Word>,
    pub words: Vec<Word>,
    pub sentences: Vec<Sentence>,
    pub landmarks: Vec<(u64, u64)>,
}

/// 16 kHz 转写输入 WAV 的缓存路径（Whisper 只吃 16 kHz 单声道）。
pub fn wav_16k_path(audio: &Path) -> PathBuf {
    paths::cache_dir().join(format!("{}.16k.wav", paths::cache_key(audio)))
}

fn downsample_to_mono<'a>(buf: &'a [f32], channels: usize, mono: &'a mut Vec<f32>) -> &'a [f32] {
    if channels <= 1 {
        return buf;
    }
    mono.clear();
    mono.reserve(buf.len() / channels + 1);
    if channels == 2 {
        for frame in buf.as_chunks::<2>().0 {
            mono.push((frame[0] + frame[1]) * 0.5);
        }
    } else {
        let inv = 1.0 / channels as f32;
        for frame in buf.chunks(channels) {
            mono.push(frame.iter().sum::<f32>() * inv);
        }
    }
    mono
}

struct StreamAccumulators {
    energy: EnvelopeAccumulator,
    chime_rms: Option<EnvelopeAccumulator>,
    ding: BandEnvelopeAccumulator,
    dong: BandEnvelopeAccumulator,
    silence: ZeroSilenceTracker,
    sink: Option<(Resample16k, PathBuf)>,
}

impl StreamAccumulators {
    fn new(sr: u32, params: &AnalyzeParams, export_wav: Option<&Path>) -> Self {
        let reuse_energy =
            (params.frame_ms - 20.0).abs() < 1e-3 && (params.hop_ms - 5.0).abs() < 1e-3;
        let sink = export_wav.and_then(|p| match Resample16k::new(p, sr) {
            Ok(s) => Some((s, p.to_path_buf())),
            Err(e) => {
                eprintln!("[limelisten] 16 kHz 转写输入导出失败（转写时将重试）: {e}");
                let _ = std::fs::remove_file(p);
                None
            }
        });
        Self {
            energy: EnvelopeAccumulator::new(sr, params.frame_ms, params.hop_ms),
            chime_rms: (!reuse_energy).then(|| EnvelopeAccumulator::new(sr, 20.0, 5.0)),
            ding: BandEnvelopeAccumulator::new(sr, params.chime.ding_hz, &params.chime),
            dong: BandEnvelopeAccumulator::new(sr, params.chime.dong_hz, &params.chime),
            silence: ZeroSilenceTracker::new(sr, 500),
            sink,
        }
    }

    fn push(&mut self, samples: &[f32]) {
        self.energy.push(samples);
        if let Some(acc) = self.chime_rms.as_mut() {
            acc.push(samples);
        }
        self.ding.push(samples);
        self.dong.push(samples);
        self.silence.push(samples);
        let push_err = self.sink.as_mut().and_then(|(w, _)| w.push(samples).err());
        if let Some(e) = push_err {
            eprintln!("[limelisten] 16 kHz 转写输入导出失败（转写时将重试）: {e}");
            self.abort_sink();
        }
    }

    fn abort_sink(&mut self) {
        if let Some((_, p)) = self.sink.take() {
            let _ = std::fs::remove_file(p);
        }
    }

    fn finish_sink(&mut self) {
        if let Some((w, p)) = self.sink.take() {
            if let Err(e) = w.finish() {
                eprintln!("[limelisten] 16 kHz 转写输入导出失败（转写时将重试）: {e}");
                let _ = std::fs::remove_file(p);
            }
        }
    }

    fn build_core(
        mut self,
        path: &Path,
        info: AudioInfo,
        params: &AnalyzeParams,
        progress: &mut impl FnMut(&str),
    ) -> AnalysisCore {
        self.finish_sink();
        progress("检测静音结构…");
        let (energy_env, energy_hop_ms) = self.energy.finish();
        let mut structure = detect_structure(&energy_env, info.sample_rate, params);
        structure.has_digital_silence = self.silence.finish();

        progress("分析音频分段…");
        let chime_rms_env = self.chime_rms.map(|acc| acc.finish());
        let (rms, rms_hop): (&[f32], f32) = match chime_rms_env.as_ref() {
            Some((env, hop)) => (env, *hop),
            None => (&energy_env, energy_hop_ms),
        };
        let (ding_env, ding_ms) = self.ding.finish();
        let (dong_env, dong_ms) = self.dong.finish();
        let chimes = detect_chimes_from_envelopes(
            rms,
            rms_hop,
            &ding_env,
            ding_ms,
            &dong_env,
            dong_ms,
            &params.chime,
        );

        progress("构建章节…");
        let chapters = build_chapters(&structure, &[], &chimes, params);
        AnalysisCore {
            path: path.to_path_buf(),
            info,
            structure,
            chimes,
            chapters,
        }
    }
}

fn analyze_streaming(
    path: &Path,
    export_wav: Option<&Path>,
    mut progress: impl FnMut(&str),
) -> Result<AnalysisCore> {
    let info = lime_audio::probe(path)?;
    let params = AnalyzeParams::default();
    progress("解码音频…");

    let mut dec = lime_audio::decode::Decoder::open(path)?;
    let channels = dec.channels.max(1);
    let mut acc = StreamAccumulators::new(info.sample_rate, &params, export_wav);
    let mut mono = Vec::new();

    loop {
        match dec.next_packet() {
            Ok(Some(buf)) => {
                let samples = downsample_to_mono(buf, channels, &mut mono);
                acc.push(samples);
            }
            Ok(None) => break,
            Err(e) => {
                acc.abort_sink();
                return Err(e.into());
            }
        }
    }
    Ok(acc.build_core(path, info, &params, &mut progress))
}

/// 只做切分：供 `--analyze` / `--assert` 等诊断路径使用。
pub fn analyze(path: &Path, progress: impl FnMut(&str)) -> Result<AnalysisCore> {
    analyze_streaming(path, None, progress)
}

/// 切分并顺手把 16 kHz 转写输入写进缓存：后续「转写」无需二次解码。
pub fn analyze_and_export_wav(path: &Path, progress: impl FnMut(&str)) -> Result<AnalysisCore> {
    let wav = wav_16k_path(path);
    let export = (!wav.is_file()).then_some(wav.as_path());
    analyze_streaming(path, export, progress)
}

struct ZeroSilenceTracker {
    min_len: usize,
    pos: usize,
    run_start: Option<usize>,
    found: bool,
}

impl ZeroSilenceTracker {
    fn new(sample_rate: u32, min_ms: u64) -> Self {
        let min_len = ((min_ms as f64 / 1000.0) * sample_rate as f64) as usize;
        Self {
            min_len: min_len.max(1),
            pos: 0,
            run_start: None,
            found: false,
        }
    }

    fn push(&mut self, samples: &[f32]) {
        for &s in samples {
            if s == 0.0 {
                if self.run_start.is_none() {
                    self.run_start = Some(self.pos);
                }
            } else if let Some(start) = self.run_start.take() {
                if self.pos - start >= self.min_len {
                    self.found = true;
                }
            }
            self.pos += 1;
        }
    }

    fn finish(&mut self) -> bool {
        if let Some(start) = self.run_start.take() {
            if self.pos - start >= self.min_len {
                self.found = true;
            }
        }
        self.found
    }
}

struct Resample16k {
    writer: lime_audio::render::WavStreamWriter,
    resampler: Option<LinearResampler>,
    pending: Vec<f32>,
    out_buf: Vec<f32>,
}

impl Resample16k {
    fn new(out: &Path, src_rate: u32) -> Result<Self> {
        const TARGET: u32 = 16_000;
        Ok(Self {
            writer: lime_audio::render::WavStreamWriter::create(out, 1, TARGET)?,
            resampler: (src_rate != TARGET).then(|| LinearResampler::new(src_rate, TARGET, 1)),
            pending: Vec::new(),
            out_buf: Vec::new(),
        })
    }

    fn push(&mut self, mono: &[f32]) -> Result<()> {
        let Some(r) = self.resampler.as_mut() else {
            self.writer.write(mono)?;
            return Ok(());
        };
        self.pending.extend_from_slice(mono);
        loop {
            let want = r.max_output_frames(self.pending.len()).min(16_384);
            if want < 2 {
                break;
            }
            self.out_buf.resize(want, 0.0);
            let consumed = r.process(&self.pending, &mut self.out_buf);
            if consumed == 0 {
                break;
            }
            self.writer.write(&self.out_buf)?;
            self.pending.drain(..consumed);
        }
        Ok(())
    }

    fn finish(self) -> Result<()> {
        self.writer.finish()?;
        Ok(())
    }
}

/// 流式解码源音频 → 重采样为 16 kHz 单声道 WAV。
pub fn export_16k_wav(path: &Path, out: &Path) -> Result<()> {
    let info = lime_audio::probe(path)?;
    let mut dec = lime_audio::decode::Decoder::open(path)?;
    let channels = dec.channels;
    let mut sink = Resample16k::new(out, info.sample_rate)?;
    let mut mono: Vec<f32> = Vec::new();
    while let Some(buf) = dec.next_packet()? {
        mono.clear();
        if channels <= 1 {
            mono.extend_from_slice(buf);
        } else {
            for frame in buf.chunks(channels) {
                mono.push(frame.iter().sum::<f32>() / channels as f32);
            }
        }
        sink.push(&mono)?;
    }
    sink.finish()
}

/// 把已解码的单声道样本写成 16 kHz wav（Whisper 要求）。
pub fn dump_16k_wav(mono: &[f32], src_rate: u32, out: &Path) -> Result<()> {
    let mut sink = Resample16k::new(out, src_rate)?;
    for chunk in mono.chunks(16_384) {
        sink.push(chunk)?;
    }
    sink.finish()
}

pub fn transcribe(
    core: &AnalysisCore,
    cancel: Arc<AtomicBool>,
    mut progress: impl FnMut(&str, f32),
) -> Result<Transcript> {
    lime_asr::check_vc_redist_x64()
        .map_err(|m| anyhow!("{m}。请访问 {} 下载安装后重试。", lime_asr::VC_REDIST_URL))?;
    let model_dir = paths::default_model().ok_or_else(|| {
        anyhow!("找不到 Parakeet-TDT 模型（可在 GUI「系统设置 → 模型与测速」一键下载）")
    })?;

    let wav = wav_16k_path(&core.path);
    if !wav.is_file() {
        progress("导出 16 kHz 音频…", 0.02);
        export_16k_wav(&core.path, &wav)?;
    }

    progress("Parakeet-TDT 转写中…", 0.05);
    let engine = ParakeetTdt::new(model_dir);
    let raw_words = engine.transcribe_wav(&wav, cancel, |p| {
        progress("Parakeet-TDT 转写中…", 0.05 + p * 0.9);
    })?;

    Ok(build_transcript(core, raw_words, &mut progress))
}

fn build_transcript(
    core: &AnalysisCore,
    raw_words: Vec<Word>,
    progress: &mut impl FnMut(&str, f32),
) -> Transcript {
    // Parakeet-TDT 词级时间戳已足够精准，直接使用原始时间戳（避免 Whisper 全局仿射拟合误拉伸前导中文）。
    let landmarks = lime_analyze::snap::landmark_pairs(&raw_words, &core.structure, &core.chimes);
    let words = raw_words.clone();

    progress("重组句子…", 0.98);
    let groups = group_sentences(&words, 0.4, 12, 8_000);
    let sentences: Vec<Sentence> = groups
        .iter()
        .filter_map(|idx| {
            let first = words.get(*idx.first()?)?;
            let last = words.get(*idx.last()?)?;
            let text = idx
                .iter()
                .filter_map(|i| words.get(*i))
                .map(|w| w.text.trim())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if text.is_empty() {
                return None;
            }
            Some(Sentence {
                start_ms: first.start_ms,
                end_ms: last.end_ms,
                text,
                words: idx.iter().filter_map(|i| words.get(*i).cloned()).collect(),
                chapter: None,
            })
        })
        .collect();

    Transcript {
        raw_words,
        words,
        sentences,
        landmarks,
    }
}
