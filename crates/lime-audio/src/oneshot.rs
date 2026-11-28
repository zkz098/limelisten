//! 轻量级短音频播放器：用于单词带读等即时 PCM 播报，支持随时打断并立即播新音频。

use crate::resample::LinearResampler;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use lime_core::{Error, Result};
use std::sync::{Arc, Mutex};

struct PlayBuffer {
    samples: Vec<f32>,
    cursor: usize,
}

pub struct OneShotPlayer {
    state: Arc<Mutex<PlayBuffer>>,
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
        let config = default_cfg.config();
        let device_rate = config.sample_rate;
        let device_channels = config.channels as usize;

        let state = Arc::new(Mutex::new(PlayBuffer {
            samples: Vec::new(),
            cursor: 0,
        }));
        let state_cb = state.clone();

        let stream = device
            .build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    if let Ok(mut buf) = state_cb.try_lock() {
                        let avail = buf.samples.len().saturating_sub(buf.cursor);
                        let copy_len = avail.min(data.len());
                        if copy_len > 0 {
                            data[..copy_len]
                                .copy_from_slice(&buf.samples[buf.cursor..buf.cursor + copy_len]);
                            buf.cursor += copy_len;
                        }
                        if copy_len < data.len() {
                            data[copy_len..].fill(0.0);
                        }
                        if buf.cursor >= buf.samples.len() && !buf.samples.is_empty() {
                            buf.samples.clear();
                            buf.cursor = 0;
                        }
                    } else {
                        data.fill(0.0);
                    }
                },
                |err| eprintln!("[lime-audio] oneshot stream err: {err}"),
                None,
            )
            .map_err(|e| Error::Decode(format!("build_output_stream: {e}")))?;

        stream
            .play()
            .map_err(|e| Error::Decode(format!("oneshot play: {e}")))?;

        Ok(Self {
            state,
            _stream: stream,
            device_rate,
            device_channels,
        })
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

fn resample_mono(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.len() < 2 || src_rate == 0 || dst_rate == 0 {
        return input.to_vec();
    }
    let mut r = LinearResampler::new(src_rate, dst_rate, 1);
    let est = ((input.len() as u64 * dst_rate as u64) / src_rate as u64) as usize + 16;
    let mut out = vec![0.0f32; est];
    let want = r.max_output_frames(input.len()).min(out.len());
    let _ = r.process(input, &mut out[..want]);
    out.truncate(want);
    out
}
