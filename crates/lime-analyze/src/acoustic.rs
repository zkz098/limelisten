//! 纯声学特征与相似度计算（不依赖 Whisper / ASR）：
//! 提取 Log-Mel 多频带能量特征，做 CMVN 归一化与首尾静音裁剪后，
//! 通过带 Sakoe-Chiba 带宽约束的 DTW 计算两段音频的声学相似度 `[0.0, 1.0]`。

use realfft::{RealFftPlanner, RealToComplex};
use std::f32::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

const FFT_SIZE: usize = 512;
const NUM_MEL_BANDS: usize = 16;
const FRAME_MS: f32 = 25.0;
const HOP_MS: f32 = 20.0;
const SILENCE_DROP_DB: f32 = 35.0;
const MIN_ACTIVE_FRAMES: usize = 10;
const MAX_LEN_RATIO: f32 = 1.40;

/// 单段音频的归一化 Log-Mel 特征序列（帧级已做 CMVN 与 L2 单位化）。
#[derive(Debug, Clone)]
pub struct LogMelSequence {
    frames: Vec<[f32; NUM_MEL_BANDS]>,
}

impl LogMelSequence {
    pub fn num_frames(&self) -> usize {
        self.frames.len()
    }
}

fn real_fft_512_plan() -> &'static Arc<dyn RealToComplex<f32>> {
    static PLAN: OnceLock<Arc<dyn RealToComplex<f32>>> = OnceLock::new();
    PLAN.get_or_init(|| RealFftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE))
}

struct AcousticTables {
    hann: Vec<f32>,
    mel_fb: Vec<Vec<(usize, f32)>>,
}

type AcousticTableCache = Mutex<Vec<((u32, usize), Arc<AcousticTables>)>>;

fn acoustic_tables_for(sample_rate: u32, frame_len: usize) -> Arc<AcousticTables> {
    static TABLES: OnceLock<AcousticTableCache> = OnceLock::new();
    let cache = TABLES.get_or_init(|| Mutex::new(Vec::new()));
    let key = (sample_rate, frame_len);
    if let Ok(guard) = cache.lock() {
        if let Some((_, tables)) = guard.iter().find(|(k, _)| *k == key) {
            return Arc::clone(tables);
        }
    }
    let tables = Arc::new(AcousticTables {
        hann: hann_window(frame_len),
        mel_fb: build_mel_filterbank(sample_rate, FFT_SIZE, NUM_MEL_BANDS),
    });
    if let Ok(mut guard) = cache.lock() {
        if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
            return Arc::clone(existing);
        }
        if guard.len() >= 8 {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&tables)));
    }
    tables
}

/// 从单声道 PCM 样本提取裁剪静音并经过 CMVN 与 L2 归一化的 Log-Mel 特征序列。
pub fn extract_log_mel(samples: &[f32], sample_rate: u32) -> LogMelSequence {
    if samples.is_empty() || sample_rate == 0 {
        return LogMelSequence { frames: Vec::new() };
    }

    let sr = sample_rate as f32;
    let frame_len = ((FRAME_MS / 1000.0) * sr)
        .round()
        .clamp(16.0, FFT_SIZE as f32) as usize;
    let hop_len = ((HOP_MS / 1000.0) * sr).round().max(1.0) as usize;
    if samples.len() < frame_len {
        return LogMelSequence { frames: Vec::new() };
    }

    let r2c = real_fft_512_plan();
    let tables = acoustic_tables_for(sample_rate, frame_len);
    let hann = &tables.hann;
    let mel_fb = &tables.mel_fb;
    let total_frames = (samples.len() - frame_len) / hop_len + 1;

    let mut raw_feats = Vec::with_capacity(total_frames);
    let mut rms_db = Vec::with_capacity(total_frames);
    let mut frame_buf = [0.0f32; FFT_SIZE];
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut power = [0.0f32; FFT_SIZE / 2 + 1];

    for t in 0..total_frames {
        let start = t * hop_len;
        let slice = &samples[start..start + frame_len];
        let mut sum_sq = 0.0f32;
        for (i, (&s, &w)) in slice.iter().zip(hann.iter()).enumerate() {
            sum_sq += s * s;
            frame_buf[i] = s * w;
        }
        if frame_len < FFT_SIZE {
            frame_buf[frame_len..FFT_SIZE].fill(0.0);
        }

        let rms = (sum_sq / frame_len as f32).sqrt().max(1e-10);
        rms_db.push(20.0 * rms.log10());

        r2c.process_with_scratch(&mut frame_buf, &mut spectrum, &mut scratch)
            .expect("realfft 512");
        for (k, c) in spectrum.iter().enumerate() {
            power[k] = c.norm_sqr();
        }

        let mut mel_frame = [0.0f32; NUM_MEL_BANDS];
        for (b, band) in mel_fb.iter().enumerate() {
            let energy: f32 = band.iter().map(|&(bin, w)| power[bin] * w).sum();
            mel_frame[b] = (energy + 1e-6).ln();
        }
        raw_feats.push(mel_frame);
    }

    let (first, last) = trim_silence_range(&rms_db);
    if last <= first || (last - first) < MIN_ACTIVE_FRAMES {
        return LogMelSequence { frames: Vec::new() };
    }

    let mut trimmed = raw_feats[first..last].to_vec();
    apply_cmvn(&mut trimmed);
    normalize_frames_l2(&mut trimmed);

    LogMelSequence { frames: trimmed }
}

/// 计算两段 Log-Mel 特征序列的带约束 DTW 余弦相似度 `[0.0, 1.0]`。
pub fn log_mel_dtw_similarity(a: &LogMelSequence, b: &LogMelSequence) -> f32 {
    let n = a.num_frames();
    let m = b.num_frames();
    if n < MIN_ACTIVE_FRAMES || m < MIN_ACTIVE_FRAMES {
        return 0.0;
    }
    let (short, long) = if n <= m { (n, m) } else { (m, n) };
    if long as f32 > short as f32 * MAX_LEN_RATIO {
        return 0.0;
    }

    let band = (n.abs_diff(m) + 10).max(n.max(m) / 5);
    let inf = 1e18f32;
    let mut prev = vec![inf; m + 1];
    let mut curr = vec![inf; m + 1];
    prev[0] = 0.0;
    let mut prev_dirty = (0usize, 0usize);
    let mut curr_dirty = (1usize, 0usize);

    for i in 1..=n {
        if curr_dirty.0 <= curr_dirty.1 {
            curr[curr_dirty.0..=curr_dirty.1].fill(inf);
        }
        let j_center = (i * m) / n;
        let j_lo = j_center.saturating_sub(band).max(1);
        let j_hi = (j_center + band).min(m);
        let va = &a.frames[i - 1];

        for j in j_lo..=j_hi {
            let vb = &b.frames[j - 1];
            let d = cosine_distance_unit(va, vb);
            let diag = prev[j - 1] + 2.0 * d;
            let up = prev[j] + d;
            let left = curr[j - 1] + d;
            curr[j] = diag.min(up).min(left);
        }
        curr_dirty = (j_lo, j_hi);
        std::mem::swap(&mut prev, &mut curr);
        std::mem::swap(&mut prev_dirty, &mut curr_dirty);
    }

    let total_cost = prev[m];
    if !total_cost.is_finite() || total_cost >= inf * 0.5 {
        return 0.0;
    }
    let avg_dist = total_cost / (n + m) as f32;
    (1.0 - avg_dist).clamp(0.0, 1.0)
}

#[inline(always)]
fn cosine_distance_unit(a: &[f32; NUM_MEL_BANDS], b: &[f32; NUM_MEL_BANDS]) -> f32 {
    let mut dot = 0.0f32;
    for k in 0..NUM_MEL_BANDS {
        dot += a[k] * b[k];
    }
    1.0 - dot.clamp(-1.0, 1.0)
}

fn trim_silence_range(rms_db: &[f32]) -> (usize, usize) {
    let peak = rms_db.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !peak.is_finite() {
        return (0, 0);
    }
    let thresh = (peak - SILENCE_DROP_DB).max(-65.0);
    let Some(first) = rms_db.iter().position(|&v| v >= thresh) else {
        return (0, 0);
    };
    let last = rms_db
        .iter()
        .rposition(|&v| v >= thresh)
        .map(|i| i + 1)
        .unwrap_or(first);
    (first, last)
}

fn apply_cmvn(feats: &mut [[f32; NUM_MEL_BANDS]]) {
    let num_frames = feats.len();
    if num_frames == 0 {
        return;
    }
    let n = num_frames as f32;
    let mut mean = [0.0f32; NUM_MEL_BANDS];
    for f in feats.iter() {
        for (m, &v) in mean.iter_mut().zip(f.iter()) {
            *m += v;
        }
    }
    for m in &mut mean {
        *m /= n;
    }

    let mut var = [0.0f32; NUM_MEL_BANDS];
    for f in feats.iter() {
        for ((vr, &v), &m) in var.iter_mut().zip(f.iter()).zip(mean.iter()) {
            let diff = v - m;
            *vr += diff * diff;
        }
    }
    let mut inv_std = [0.0f32; NUM_MEL_BANDS];
    for (dst, &vr) in inv_std.iter_mut().zip(var.iter()) {
        *dst = (vr / n).sqrt().max(1e-6).recip();
    }

    for f in feats.iter_mut() {
        for ((v, &m), &is) in f.iter_mut().zip(mean.iter()).zip(inv_std.iter()) {
            *v = (*v - m) * is;
        }
    }
}

fn normalize_frames_l2(feats: &mut [[f32; NUM_MEL_BANDS]]) {
    for f in feats.iter_mut() {
        let norm_sq: f32 = f.iter().map(|&x| x * x).sum();
        if norm_sq < 1e-8 {
            f.fill(0.0);
        } else {
            let inv = norm_sq.sqrt().recip();
            for x in f.iter_mut() {
                *x *= inv;
            }
        }
    }
}

fn hann_window(len: usize) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f32;
    (0..len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()))
        .collect()
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    sample_rate: u32,
    fft_size: usize,
    num_bands: usize,
) -> Vec<Vec<(usize, f32)>> {
    let f_min = 80.0f32;
    let f_max = (sample_rate as f32 * 0.5).min(7600.0).max(f_min + 100.0);
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let max_bin = fft_size / 2;

    let bins: Vec<f32> = (0..=num_bands + 1)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f32) / ((num_bands + 1) as f32);
            let hz = mel_to_hz(mel);
            hz * (fft_size as f32) / (sample_rate as f32)
        })
        .collect();

    (1..=num_bands)
        .map(|m| {
            let left = bins[m - 1];
            let center = bins[m];
            let right = bins[m + 1];
            let k_start = (left.floor() as usize).clamp(0, max_bin);
            let k_end = (right.ceil() as usize).clamp(0, max_bin);
            let mut weights = Vec::new();
            for k in k_start..=k_end {
                let kf = k as f32;
                let w = if kf >= left && kf <= center && center > left {
                    (kf - left) / (center - left)
                } else if kf > center && kf <= right && right > center {
                    (right - kf) / (right - center)
                } else {
                    0.0
                };
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
            weights
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_speech_like(sr: u32, freqs: &[(f32, f32)], dur_s: f32) -> Vec<f32> {
        let n = (sr as f32 * dur_s) as usize;
        let seg_len = (n / freqs.len().max(1)).max(1);
        (0..n)
            .map(|i| {
                let (f1, f2) = freqs[(i / seg_len).min(freqs.len() - 1)];
                let t = i as f32 / sr as f32;
                let env = (2.0 * PI * 3.0 * t).sin().abs();
                env * (0.6 * (2.0 * PI * f1 * t).sin() + 0.4 * (2.0 * PI * f2 * t).sin())
            })
            .collect()
    }

    #[test]
    fn identical_and_tempo_shifted_audio_has_high_similarity() {
        let sr = 16_000;
        let freqs = [
            (220.0, 900.0),
            (440.0, 1800.0),
            (310.0, 1300.0),
            (520.0, 2400.0),
        ];
        let a = synth_speech_like(sr, &freqs, 2.0);
        // 轻微变速（约 +8% 时长）+ 音量缩放
        let b: Vec<f32> = synth_speech_like(sr, &freqs, 2.16)
            .into_iter()
            .map(|s| s * 0.5)
            .collect();
        let fa = extract_log_mel(&a, sr);
        let fb = extract_log_mel(&b, sr);
        let sim = log_mel_dtw_similarity(&fa, &fb);
        assert!(
            sim > 0.70,
            "expected high similarity for same pattern, got {sim}"
        );
    }

    #[test]
    fn different_spectral_patterns_have_low_similarity() {
        let sr = 16_000;
        let a = synth_speech_like(
            sr,
            &[
                (200.0, 500.0),
                (260.0, 700.0),
                (220.0, 600.0),
                (280.0, 800.0),
            ],
            2.0,
        );
        let b = synth_speech_like(
            sr,
            &[
                (1400.0, 3200.0),
                (900.0, 2600.0),
                (1800.0, 3600.0),
                (1100.0, 2900.0),
            ],
            2.0,
        );
        let fa = extract_log_mel(&a, sr);
        let fb = extract_log_mel(&b, sr);
        let sim = log_mel_dtw_similarity(&fa, &fb);
        assert!(
            sim < 0.55,
            "expected low similarity for different patterns, got {sim}"
        );
    }

    #[test]
    fn real_fft_512_power_matches_naive_dft() {
        let mut input = [0.0f32; FFT_SIZE];
        for (n, slot) in input.iter_mut().enumerate() {
            let t = n as f32 / FFT_SIZE as f32;
            *slot = 0.7 * (2.0 * PI * 7.0 * t).sin()
                + 0.4 * (2.0 * PI * 31.5 * t).cos()
                + 0.15 * ((n as f32 * 0.37).sin());
        }

        let r2c = real_fft_512_plan();
        let mut buf = input;
        let mut spectrum = r2c.make_output_vec();
        let mut scratch = r2c.make_scratch_vec();
        r2c.process_with_scratch(&mut buf, &mut spectrum, &mut scratch)
            .expect("realfft 512");

        let mut max_rel_err = 0.0f32;
        for (k, c) in spectrum.iter().enumerate() {
            let got = c.norm_sqr();
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &x) in input.iter().enumerate() {
                let angle =
                    -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / (FFT_SIZE as f64);
                re += (x as f64) * angle.cos();
                im += (x as f64) * angle.sin();
            }
            let expected = (re * re + im * im) as f32;
            let rel_err = (got - expected).abs() / expected.max(1.0);
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
        }
        assert!(
            max_rel_err < 1e-5,
            "real_fft_512_power max rel error {max_rel_err} exceeds 1e-5"
        );
    }
}
