//! 轻量级短音频播放器：用于单词带读等即时 PCM 播报，支持随时打断并立即播新音频。

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use lime_core::{Error, Result};
use std::sync::atomic::{
    AtomicBool,
    Ordering::{Acquire, Release},
};
use std::sync::{Arc, Mutex};

struct PlayBuffer {
    samples: Vec<f32>,
    cursor: usize,
}

pub struct OneShotPlayer {
    state: Arc<Mutex<PlayBuffer>>,
    stream_failed: Arc<AtomicBool>,
    _stream: cpal::Stream,
    device_rate: u32,
    device_channels: usize,
}

impl OneShotPlayer {
    /// 打开默认音频输出设备并建立常驻低延迟播放流。
    pub fn new() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| Error::Decode("no default output device".into()))?;
        let default_cfg = device
            .default_output_config()
            .map_err(|e| Error::Decode(format!("default_output_config: {e}")))?;
        let sample_format = default_cfg.sample_format();
        let config = default_cfg.config();
        let device_rate = config.sample_rate;
        let device_channels = config.channels as usize;

        let state = Arc::new(Mutex::new(PlayBuffer {
            samples: Vec::new(),
            cursor: 0,
        }));
        let stream_failed = Arc::new(AtomicBool::new(false));
        let stream = build_oneshot_stream(
            &device,
            config,
            sample_format,
            state.clone(),
            stream_failed.clone(),
        )?;

        stream
            .play()
            .map_err(|e| Error::Decode(format!("oneshot play: {e}")))?;

        Ok(Self {
            state,
            stream_failed,
            _stream: stream,
            device_rate,
            device_channels,
        })
    }

    pub fn is_failed(&self) -> bool {
        self.stream_failed.load(Acquire)
    }

    /// 立即播放一段单声道 PCM（自动重采样并扩展到设备声道数，打断正在播放的上一条短音频）。
    pub fn play_mono(&self, samples: &[f32], src_rate: u32) {
        if samples.is_empty() {
            return;
        }
        let resampled = if src_rate == self.device_rate {
            samples.to_vec()
        } else {
            resample_mono(samples, src_rate, self.device_rate)
        };
        let interleaved = if self.device_channels <= 1 {
            resampled
        } else {
            let mut out = Vec::with_capacity(resampled.len() * self.device_channels);
            for s in resampled {
                for _ in 0..self.device_channels {
                    out.push(s);
                }
            }
            out
        };
        if let Ok(mut buf) = self.state.lock() {
            buf.samples = interleaved;
            buf.cursor = 0;
        }
    }

    /// 立即停止当前短音频播放。
    pub fn stop(&self) {
        if let Ok(mut buf) = self.state.lock() {
            buf.samples.clear();
            buf.cursor = 0;
        }
    }
}

fn build_oneshot_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    state_cb: Arc<Mutex<PlayBuffer>>,
    stream_failed: Arc<AtomicBool>,
) -> Result<cpal::Stream> {
    match sample_format {
        cpal::SampleFormat::F32 => {
            build_typed_oneshot::<f32>(device, config, state_cb, stream_failed)
        }
        cpal::SampleFormat::I16 => {
            build_typed_oneshot::<i16>(device, config, state_cb, stream_failed)
        }
        cpal::SampleFormat::U16 => {
            build_typed_oneshot::<u16>(device, config, state_cb, stream_failed)
        }
        cpal::SampleFormat::I32 => {
            build_typed_oneshot::<i32>(device, config, state_cb, stream_failed)
        }
        _ => build_typed_oneshot::<f32>(device, config, state_cb, stream_failed),
    }
}

fn build_typed_oneshot<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    state_cb: Arc<Mutex<PlayBuffer>>,
    stream_failed: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + cpal::Sample + cpal::FromSample<f32> + Send + 'static,
{
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| {
                if let Ok(mut buf) = state_cb.try_lock() {
                    let avail = buf.samples.len().saturating_sub(buf.cursor);
                    let copy_len = avail.min(data.len());
                    for (dst, &src) in data[..copy_len]
                        .iter_mut()
                        .zip(&buf.samples[buf.cursor..buf.cursor + copy_len])
                    {
                        *dst = T::from_sample(src);
                    }
                    buf.cursor += copy_len;
                    if copy_len < data.len() {
                        data[copy_len..].fill(T::from_sample(0.0f32));
                    }
                    if buf.cursor >= buf.samples.len() && !buf.samples.is_empty() {
                        buf.samples.clear();
                        buf.cursor = 0;
                    }
                } else {
                    data.fill(T::from_sample(0.0f32));
                }
            },
            move |err| {
                stream_failed.store(true, Release);
                eprintln!("[lime-audio] oneshot stream err: {err}");
            },
            None,
        )
        .map_err(|e| Error::Decode(format!("build_output_stream: {e}")))
}

/// 4 点 Catmull-Rom 三次插值单声道重采样，减轻 24kHz -> 48kHz 上采样高频毛刺。
fn resample_mono(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.len() < 2 || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return input.to_vec();
    }
    let step = src_rate as f64 / dst_rate as f64;
    let out_len = (((input.len() - 1) as f64 / step).floor() as usize) + 1;
    let mut out = Vec::with_capacity(out_len);
    let max_idx = (input.len() - 1) as isize;
    let sample_at = |idx: isize| -> f32 { input[idx.clamp(0, max_idx) as usize] };

    for o in 0..out_len {
        let pos = o as f64 * step;
        let i = pos.floor() as isize;
        let t = (pos - i as f64) as f32;
        let y0 = sample_at(i - 1);
        let y1 = sample_at(i);
        let y2 = sample_at(i + 1);
        let y3 = sample_at(i + 2);

        let a = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        let b = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c = -0.5 * y0 + 0.5 * y2;
        let d = y1;
        out.push((((a * t + b) * t + c) * t + d).clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::resample_mono;

    #[test]
    fn cubic_resample_preserves_frequency_and_bounds() {
        let (src, dst, f0) = (24_000u32, 48_000u32, 1000.0f32);
        let x: Vec<f32> = (0..src as usize)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * f0 * i as f32 / src as f32).sin())
            .collect();
        let y = resample_mono(&x, src, dst);
        assert!(y.len() >= 47_990 && y.len() <= 48_005);
        assert!(y.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        let zc = y
            .windows(2)
            .filter(|w| (w[0] <= 0.0) != (w[1] <= 0.0))
            .count();
        let est = zc as f32 * dst as f32 / (2.0 * y.len() as f32);
        assert!((est - f0).abs() < 15.0, "est={est}, expected={f0}");
    }
}
