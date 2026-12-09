//! Pocket TTS (Kyutai ~100M) 本地 ONNX 推理引擎（复用 `ort` 动态加载）。

use crate::engine::{ensure_ort_env, trim_silence};
use crate::pocket_state::{
    init_state, load_voice_state_from_safetensors, BundleMeta, StateEntry, StateTensor,
};
use crate::pocket_tokenizer::PocketTokenizer;
use lime_core::{Error, Result};
use ndarray::{Array2, Array3, ArrayD, ArrayViewD, Axis};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue, SessionOutputs};
use ort::value::TensorRef;
use signalsmith_stretch::Stretch;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const POCKET_SAMPLE_RATE: u32 = 24_000;
const POCKET_TEMPERATURE: f32 = 0.7;
const POCKET_LSD_STEPS: usize = 1;
const EOS_LOGIT_THRESHOLD: f32 = -4.0;
const DECODE_CHUNK_FRAMES: usize = 15;
const MAX_FRAME_CAP: usize = 350;

pub struct PocketEngine {
    text_conditioner: Session,
    flow_lm_main: Session,
    flow_lm_flow: Session,
    mimi_decoder: Session,
    bundle: BundleMeta,
    tokenizer: PocketTokenizer,
    bundle_dir: PathBuf,
    voice_cache: HashMap<String, Arc<[(String, StateTensor)]>>,
    rng_state: u64,
}

impl PocketEngine {
    pub fn load(dylib_path: &Path, bundle_dir: &Path, threads: usize) -> Result<Self> {
        let env = ensure_ort_env(dylib_path)?;
        let bundle = BundleMeta::load_from_path(&bundle_dir.join("bundle.json"))?;
        let tokenizer = PocketTokenizer::load_from_path(&bundle_dir.join("tokenizer.json"))?;

        let text_cond_path = resolve_model_file(
            bundle_dir,
            &["text_conditioner.onnx", "text_conditioner_int8.onnx"],
        )?;
        let flow_main_path =
            resolve_model_file(bundle_dir, &["flow_lm_main_int8.onnx", "flow_lm_main.onnx"])?;
        let flow_flow_path =
            resolve_model_file(bundle_dir, &["flow_lm_flow_int8.onnx", "flow_lm_flow.onnx"])?;
        let mimi_dec_path =
            resolve_model_file(bundle_dir, &["mimi_decoder.onnx", "mimi_decoder_int8.onnx"])?;

        let text_conditioner = load_ort_session(
            env,
            &text_cond_path,
            threads.clamp(1, 6),
            "text_conditioner",
        )?;
        let flow_lm_main =
            load_ort_session(env, &flow_main_path, threads.clamp(1, 4), "flow_lm_main")?;
        let flow_lm_flow =
            load_ort_session(env, &flow_flow_path, threads.clamp(1, 4), "flow_lm_flow")?;
        let mimi_decoder =
            load_ort_session(env, &mimi_dec_path, threads.clamp(1, 6), "mimi_decoder")?;

        Ok(Self {
            text_conditioner,
            flow_lm_main,
            flow_lm_flow,
            mimi_decoder,
            bundle,
            tokenizer,
            bundle_dir: bundle_dir.to_path_buf(),
            voice_cache: HashMap::new(),
            rng_state: 0x5EED_CAFE_BABE_1234,
        })
    }

    /// 合成英文单词或长句为 24kHz 单声道 `f32` PCM。
    pub fn synthesize(&mut self, raw_text: &str, voice_id: &str, speed: f32) -> Result<Vec<f32>> {
        let base_state = self.get_or_load_voice_state(voice_id)?;
        let chunks = self.split_into_chunks(raw_text);
        if chunks.is_empty() {
            return Err(Error::Tts("文本为空，无法合成".into()));
        }

        let mut all_pcm = Vec::new();
        for chunk in chunks {
            let (prepared, word_count) = prepare_pocket_text(&chunk, &self.bundle);
            let token_ids = self.tokenizer.encode(&prepared);
            if token_ids.is_empty() {
                continue;
            }
            let frames_after_eos = self
                .bundle
                .model_recommended_frames_after_eos
                .unwrap_or(if word_count <= 4 { 5 } else { 3 });

            let latents = self.run_flow_lm_chunk(&base_state, &token_ids, frames_after_eos)?;
            if !latents.is_empty() {
                let pcm = self.decode_latents(&latents)?;
                all_pcm.extend_from_slice(&pcm);
            }
        }

        if all_pcm.is_empty() {
            return Err(Error::Tts(format!("Pocket TTS 未生成音频: {raw_text}")));
        }

        let trimmed = trim_silence(&all_pcm, self.bundle.sample_rate);
        if (speed - 1.0).abs() > 0.02 {
            let stretched = stretch_mono_pcm(&trimmed, self.bundle.sample_rate, speed);
            Ok(trim_silence(&stretched, self.bundle.sample_rate))
        } else {
            Ok(trimmed)
        }
    }

    fn get_or_load_voice_state(&mut self, voice_id: &str) -> Result<Arc<[(String, StateTensor)]>> {
        if let Some(cached) = self.voice_cache.get(voice_id) {
            return Ok(Arc::clone(cached));
        }
        let path = resolve_voice_file(&self.bundle_dir, voice_id)?;
        let state: Arc<[(String, StateTensor)]> =
            load_voice_state_from_safetensors(&path, &self.bundle.flow_lm_state_manifest)?.into();
        self.voice_cache
            .insert(voice_id.to_string(), Arc::clone(&state));
        Ok(state)
    }

    fn split_into_chunks(&self, raw: &str) -> Vec<String> {
        let cleaned = normalize_whitespace(raw);
        if cleaned.is_empty() {
            return Vec::new();
        }
        let max_tokens = self.bundle.max_token_per_chunk.max(16);
        let sentences = crate::g2p::split_text_into_sentences(&cleaned, 220);
        let mut out = Vec::new();
        for sent in sentences {
            if self.tokenizer.encode(&sent).len() <= max_tokens {
                out.push(sent);
                continue;
            }
            for sub in crate::g2p::split_text_into_sentences(&sent, 95) {
                out.push(sub);
            }
        }
        out
    }

    fn run_flow_lm_chunk(
        &mut self,
        base_state: &[(String, StateTensor)],
        token_ids: &[i64],
        frames_after_eos: usize,
    ) -> Result<Vec<Array3<f32>>> {
        let mut state = base_state.to_vec();
        let text_emb = self.encode_text_condition(token_ids)?;
        let latent_dim = self.bundle.latent_dim;
        let cond_dim = self.bundle.conditioning_dim;

        // Prefill: 喂入文本条件向量更新 KV cache
        let empty_seq = Array3::<f32>::zeros((1, 0, latent_dim));
        {
            let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
                Vec::with_capacity(state.len() + 2);
            inputs.push((
                "sequence",
                TensorRef::from_array_view(empty_seq.view())
                    .map_err(|e| Error::Tts(format!("包装 empty_seq 失败: {e}")))?
                    .into(),
            ));
            inputs.push((
                "text_embeddings",
                TensorRef::from_array_view(text_emb.view())
                    .map_err(|e| Error::Tts(format!("包装 text_embeddings 失败: {e}")))?
                    .into(),
            ));
            push_state_inputs(&state, &mut inputs)?;
            let outputs = self
                .flow_lm_main
                .run(inputs)
                .map_err(|e| Error::Tts(format!("Pocket TTS prefill 推理失败: {e}")))?;
            update_state_from_outputs(
                &mut state,
                &outputs,
                &self.bundle.flow_lm_state_manifest,
                2,
            )?;
        }

        let est_sec = (token_ids.len() as f32) / 3.0 + 2.0;
        let frame_limit =
            ((est_sec * self.bundle.frame_rate).ceil() as usize).clamp(8, MAX_FRAME_CAP);
        let empty_text = Array3::<f32>::zeros((1, 0, cond_dim));
        let mut curr = Array3::<f32>::from_elem((1, 1, latent_dim), f32::NAN);
        let mut eos_step: Option<usize> = None;
        let mut latents = Vec::with_capacity(frame_limit);

        for step in 0..frame_limit {
            let (conditioning, eos_logit) = {
                let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
                    Vec::with_capacity(state.len() + 2);
                inputs.push((
                    "sequence",
                    TensorRef::from_array_view(curr.view())
                        .map_err(|e| Error::Tts(format!("包装 sequence 失败: {e}")))?
                        .into(),
                ));
                inputs.push((
                    "text_embeddings",
                    TensorRef::from_array_view(empty_text.view())
                        .map_err(|e| Error::Tts(format!("包装 empty_text 失败: {e}")))?
                        .into(),
                ));
                push_state_inputs(&state, &mut inputs)?;
                let outputs = self
                    .flow_lm_main
                    .run(inputs)
                    .map_err(|e| Error::Tts(format!("Pocket TTS step 推理失败: {e}")))?;
                let cond = outputs[0]
                    .try_extract_array::<f32>()
                    .map_err(|e| Error::Tts(format!("提取 conditioning 失败: {e}")))?
                    .to_owned();
                let eos_arr = outputs[1]
                    .try_extract_array::<f32>()
                    .map_err(|e| Error::Tts(format!("提取 eos_logit 失败: {e}")))?;
                let eos = eos_arr.iter().next().copied().unwrap_or(-10.0);
                update_state_from_outputs(
                    &mut state,
                    &outputs,
                    &self.bundle.flow_lm_state_manifest,
                    2,
                )?;
                (cond, eos)
            };

            if eos_logit > EOS_LOGIT_THRESHOLD && eos_step.is_none() {
                eos_step = Some(step);
            }
            if let Some(es) = eos_step {
                if step >= es + frames_after_eos {
                    break;
                }
            }

            let next_latent = self.sample_flow_step(&conditioning, latent_dim)?;
            latents.push(next_latent.clone());
            curr = next_latent;
        }

        Ok(latents)
    }

    fn encode_text_condition(&mut self, token_ids: &[i64]) -> Result<ArrayD<f32>> {
        let arr = Array2::from_shape_vec((1, token_ids.len()), token_ids.to_vec())
            .map_err(|e| Error::Tts(format!("构建 token_ids 失败: {e}")))?;
        let tensor = TensorRef::from_array_view(arr.view())
            .map_err(|e| Error::Tts(format!("包装 token_ids 失败: {e}")))?;
        let outputs = self
            .text_conditioner
            .run(ort::inputs!["token_ids" => tensor])
            .map_err(|e| Error::Tts(format!("Pocket TTS text_conditioner 失败: {e}")))?;
        let emb = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| Error::Tts(format!("提取 text_embeddings 失败: {e}")))?
            .to_owned();
        if emb.ndim() == 2 {
            Ok(emb.insert_axis(Axis(0)))
        } else {
            Ok(emb)
        }
    }

    fn sample_flow_step(
        &mut self,
        conditioning: &ArrayD<f32>,
        latent_dim: usize,
    ) -> Result<Array3<f32>> {
        let std_dev = POCKET_TEMPERATURE.sqrt();
        let mut x = self.sample_normal_2d(latent_dim, std_dev);
        let dt = 1.0 / POCKET_LSD_STEPS as f32;

        for j in 0..POCKET_LSD_STEPS {
            let s_val = j as f32 * dt;
            let t_val = s_val + dt;
            let s_arr = Array2::from_elem((1, 1), s_val);
            let t_arr = Array2::from_elem((1, 1), t_val);

            let c_ref = TensorRef::from_array_view(conditioning.view())
                .map_err(|e| Error::Tts(format!("包装 flow c 失败: {e}")))?;
            let s_ref = TensorRef::from_array_view(s_arr.view())
                .map_err(|e| Error::Tts(format!("包装 flow s 失败: {e}")))?;
            let t_ref = TensorRef::from_array_view(t_arr.view())
                .map_err(|e| Error::Tts(format!("包装 flow t 失败: {e}")))?;
            let x_ref = TensorRef::from_array_view(x.view())
                .map_err(|e| Error::Tts(format!("包装 flow x 失败: {e}")))?;

            let outputs = self
                .flow_lm_flow
                .run(ort::inputs!["c" => c_ref, "s" => s_ref, "t" => t_ref, "x" => x_ref])
                .map_err(|e| Error::Tts(format!("Pocket TTS flow 推理失败: {e}")))?;
            let flow = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| Error::Tts(format!("提取 flow 输出失败: {e}")))?;
            for (dst, &df) in x.iter_mut().zip(flow.iter()) {
                *dst += df * dt;
            }
        }

        x.into_shape_with_order((1, 1, latent_dim))
            .map_err(|e| Error::Tts(format!("重塑 latent 失败: {e}")))
    }

    fn sample_normal_2d(&mut self, cols: usize, std_dev: f32) -> Array2<f32> {
        let mut vals = Vec::with_capacity(cols);
        while vals.len() < cols {
            let u1 = self.next_unit_f32().max(1e-7);
            let u2 = self.next_unit_f32();
            let mag = std_dev * (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            vals.push(mag * theta.cos());
            if vals.len() < cols {
                vals.push(mag * theta.sin());
            }
        }
        Array2::from_shape_vec((1, cols), vals).expect("exact shape")
    }

    fn next_unit_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let top24 = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
        (top24 as f32) / 16_777_216.0
    }

    fn decode_latents(&mut self, latents: &[Array3<f32>]) -> Result<Vec<f32>> {
        let mut mimi_state = init_state(&self.bundle.mimi_state_manifest)?;
        let latent_dim = self.bundle.latent_dim;
        let mut audio = Vec::with_capacity(latents.len() * 1920);

        for chunk in latents.chunks(DECODE_CHUNK_FRAMES) {
            let mut flat = Vec::with_capacity(chunk.len() * latent_dim);
            for frame in chunk {
                flat.extend(frame.iter().copied());
            }
            let latent_arr = Array3::from_shape_vec((1, chunk.len(), latent_dim), flat)
                .map_err(|e| Error::Tts(format!("拼接 mimi latent 失败: {e}")))?;

            let mut inputs: Vec<(&str, SessionInputValue<'_>)> =
                Vec::with_capacity(mimi_state.len() + 1);
            inputs.push((
                "latent",
                TensorRef::from_array_view(latent_arr.view())
                    .map_err(|e| Error::Tts(format!("包装 latent 失败: {e}")))?
                    .into(),
            ));
            push_state_inputs(&mimi_state, &mut inputs)?;

            let outputs = self
                .mimi_decoder
                .run(inputs)
                .map_err(|e| Error::Tts(format!("Pocket TTS mimi_decoder 失败: {e}")))?;
            let pcm = outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| Error::Tts(format!("提取 mimi 音频失败: {e}")))?;
            audio.extend(pcm.iter().copied());
            update_state_from_outputs(
                &mut mimi_state,
                &outputs,
                &self.bundle.mimi_state_manifest,
                1,
            )?;
        }
        Ok(audio)
    }
}

fn load_ort_session(
    env: &Environment,
    path: &Path,
    threads: usize,
    label: &str,
) -> Result<Session> {
    Session::builder(env)
        .map_err(|e| Error::Tts(format!("创建 Pocket TTS SessionBuilder 失败: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| Error::Tts(format!("设置 ONNX 优化等级失败: {e}")))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| Error::Tts(format!("设置 ONNX intra 线程失败: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| Error::Tts(format!("设置 ONNX inter 线程失败: {e}")))?
        .with_parallel_execution(false)
        .map_err(|e| Error::Tts(format!("设置 ONNX 并行模式失败: {e}")))?
        .commit_from_file(path)
        .map_err(|e| Error::Tts(format!("加载 Pocket TTS {label} 模型失败: {e}")))
}

fn resolve_model_file(dir: &Path, candidates: &[&str]) -> Result<PathBuf> {
    for name in candidates {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(Error::Tts(format!(
        "在 {} 中未找到 Pocket TTS 模型文件: {}",
        dir.display(),
        candidates.join(" / ")
    )))
}

fn resolve_voice_file(bundle_dir: &Path, voice_id: &str) -> Result<PathBuf> {
    let voices_dir = bundle_dir.join("voices");
    let direct = voices_dir.join(format!("{voice_id}.safetensors"));
    if direct.is_file() {
        return Ok(direct);
    }
    let fallback = voices_dir.join("alba.safetensors");
    if fallback.is_file() {
        return Ok(fallback);
    }
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        let mut found: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        found.sort();
        if let Some(p) = found.into_iter().next() {
            return Ok(p);
        }
    }
    Err(Error::Tts(format!(
        "未找到 Pocket TTS 音色文件: {}",
        voices_dir.display()
    )))
}

fn push_state_inputs<'a>(
    state: &'a [(String, StateTensor)],
    inputs: &mut Vec<(&'a str, SessionInputValue<'a>)>,
) -> Result<()> {
    for (name, tensor) in state {
        let val: SessionInputValue<'a> = match tensor {
            StateTensor::F32(arr) => TensorRef::from_array_view(arr.view())
                .map_err(|e| Error::Tts(format!("包装状态 {name} (f32) 失败: {e}")))?
                .into(),
            StateTensor::I64(arr) => TensorRef::from_array_view(arr.view())
                .map_err(|e| Error::Tts(format!("包装状态 {name} (i64) 失败: {e}")))?
                .into(),
            StateTensor::Bool(arr) => TensorRef::from_array_view(arr.view())
                .map_err(|e| Error::Tts(format!("包装状态 {name} (bool) 失败: {e}")))?
                .into(),
        };
        inputs.push((name.as_str(), val));
    }
    Ok(())
}

fn update_array_in_place<T: Copy>(dst: &mut ArrayD<T>, src: ArrayViewD<'_, T>) {
    if dst.shape() == src.shape() {
        if let (Some(dst_slice), Some(src_slice)) = (dst.as_slice_mut(), src.as_slice()) {
            dst_slice.copy_from_slice(src_slice);
            return;
        }
        dst.assign(&src);
        return;
    }
    *dst = src.to_owned();
}

fn update_state_from_outputs(
    state: &mut [(String, StateTensor)],
    outputs: &SessionOutputs<'_>,
    manifest: &[StateEntry],
    output_offset: usize,
) -> Result<()> {
    for (idx, entry) in manifest.iter().enumerate() {
        let out_val = &outputs[output_offset + entry.index];
        match (entry.dtype.as_str(), &mut state[idx].1) {
            ("float32", StateTensor::F32(dst)) => {
                let src = out_val.try_extract_array::<f32>().map_err(|e| {
                    Error::Tts(format!("提取输出状态 {} 失败: {e}", entry.input_name))
                })?;
                update_array_in_place(dst, src);
            }
            ("int64", StateTensor::I64(dst)) => {
                let src = out_val.try_extract_array::<i64>().map_err(|e| {
                    Error::Tts(format!("提取输出状态 {} 失败: {e}", entry.input_name))
                })?;
                update_array_in_place(dst, src);
            }
            ("bool", StateTensor::Bool(dst)) => {
                let src = out_val.try_extract_array::<bool>().map_err(|e| {
                    Error::Tts(format!("提取输出状态 {} 失败: {e}", entry.input_name))
                })?;
                update_array_in_place(dst, src);
            }
            (other, _) => return Err(Error::Tts(format!("未知或失配状态输出类型: {other}"))),
        }
    }
    Ok(())
}

fn normalize_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn prepare_pocket_text(raw: &str, bundle: &BundleMeta) -> (String, usize) {
    let mut text = normalize_whitespace(raw);
    if text.is_empty() {
        return (String::new(), 0);
    }
    if bundle.remove_semicolons {
        text = text.replace(';', ",");
    }
    let word_count = text.split_whitespace().count();
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        if first.is_ascii_lowercase() {
            text = format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
        }
    }
    if text
        .chars()
        .last()
        .is_some_and(|c| c.is_ascii_alphanumeric())
    {
        text.push('.');
    }
    if bundle.pad_with_spaces_for_short_inputs && word_count < 5 {
        text = format!("        {text}");
    }
    (text, word_count)
}

/// 对 Pocket TTS 输出做变速不变调（前后填充足够静音以避开 signalsmith-stretch 启动瞬态）。
fn stretch_mono_pcm(samples: &[f32], sample_rate: u32, speed: f32) -> Vec<f32> {
    let speed = speed.clamp(0.5, 2.0);
    if samples.is_empty() || (speed - 1.0).abs() <= 0.02 {
        return samples.to_vec();
    }
    let mut stretch = Stretch::preset_default(1, sample_rate);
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

    fn dummy_bundle() -> BundleMeta {
        BundleMeta {
            sample_rate: 24_000,
            frame_rate: 12.5,
            latent_dim: 32,
            conditioning_dim: 1024,
            max_token_per_chunk: 50,
            remove_semicolons: false,
            pad_with_spaces_for_short_inputs: false,
            model_recommended_frames_after_eos: None,
            predefined_voices: Vec::new(),
            flow_lm_state_manifest: Vec::new(),
            mimi_state_manifest: Vec::new(),
        }
    }

    #[test]
    fn prepare_pocket_text_capitalizes_and_punctuates() {
        let b = dummy_bundle();
        let (t, wc) = prepare_pocket_text("  listening   skills ", &b);
        assert_eq!(t, "Listening skills.");
        assert_eq!(wc, 2);
        let (t2, _) = prepare_pocket_text("Hello world!", &b);
        assert_eq!(t2, "Hello world!");
    }

    #[test]
    fn stretch_mono_pcm_scales_duration() {
        let sr = 24_000;
        let sig: Vec<f32> = (0..sr as usize)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let fast = trim_silence(&stretch_mono_pcm(&sig, sr, 1.5), sr);
        assert!(fast.len() < sig.len());
        assert!(fast.iter().all(|s| s.is_finite()));
    }
}
