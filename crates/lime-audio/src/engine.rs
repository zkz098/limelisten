//! 播放引擎（PLAN §7 方案 A）：解码线程 → 变速 → 分块队列 → cpal 输出回调。
//!
//! 关键设计：
//! - **播放位置以“可听位置”为准**：源帧数(src_fed) 减去“已产出但未被回调消费”的帧数，
//!   否则 UI 上的时间轴会比耳朵早 ~200 ms，题间自动暂停也会停早。
//! - **gen（代际）+ ack**：暂停/跳转/循环时把队列里听不到的数据整批丢掉，
//!   否则“跳转”要等队列播完才生效（实测会拖 200 ms 以上）。
//! - 暂停 = 丢掉队列 + 记住可听位置；恢复 = seek 回该位置（mp3 帧级精度 ~26 ms）。
//! - 设备不接受文件采样率时才走线性重采样兜底（本机 WASAPI 接受 44.1k/48k，正常不触发）。

#[path = "engine_helpers.rs"]
mod helpers;
#[path = "engine_worker.rs"]
mod worker;

use crate::source::AudioInput;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{bounded, Receiver, Sender};
use std::path::Path;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::Arc;
use worker::worker_loop;

use lime_core::{Error, Result};

/// 队列容量（块数）；每块约 `BLOCK_FRAMES` 帧。60 块 ≈ 1.3 s @48k。
const QUEUE_BLOCKS: usize = 60;

#[derive(Default)]
pub struct Shared {
    /// 可听位置（源时间轴，ms）
    pos_ms: AtomicU64,
    /// 是否正在出声
    playing: AtomicBool,
    /// 速度 ×1000
    speed_milli: AtomicU64,
    /// 队列代际：变化表示“丢弃已排队数据”
    gen: AtomicU64,
    ack_gen: AtomicU64,
    /// 已产出的输出帧 / 已被回调消费的输出帧（设备采样率）
    out_produced: AtomicU64,
    out_consumed: AtomicU64,
    /// 已喂入变速器的源帧数
    src_fed: AtomicU64,
    /// 自动暂停点（ms，0=无）
    stop_at_ms: AtomicU64,
    /// 到达自动暂停点（UI 轮询后清零）
    reached_stop: AtomicBool,
    /// A-B 循环
    loop_a_ms: AtomicU64,
    loop_b_ms: AtomicU64,
    loop_left: AtomicU64,
    /// 欠载次数（诊断用）
    underruns: AtomicU64,
    /// 时长（ms）
    duration_ms: AtomicU64,
    /// 播放到文件末尾
    eof: AtomicBool,
    finished: AtomicBool,
    /// 输出流异常（如热插拔拔掉音响/投影仪）
    stream_failed: AtomicBool,
    /// 引擎即将销毁，通知传输线程退出
    quit: AtomicBool,
}

impl Shared {
    pub fn pos_ms(&self) -> u64 {
        self.pos_ms.load(Relaxed)
    }
    pub fn playing(&self) -> bool {
        self.playing.load(Relaxed)
    }
    pub fn speed(&self) -> f32 {
        self.speed_milli.load(Relaxed) as f32 / 1000.0
    }
    pub fn duration_ms(&self) -> u64 {
        self.duration_ms.load(Relaxed)
    }
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Relaxed)
    }
    pub fn take_reached_stop(&self) -> bool {
        self.reached_stop.swap(false, Relaxed)
    }
    pub fn loop_left(&self) -> u64 {
        self.loop_left.load(Relaxed)
    }
    pub fn eof(&self) -> bool {
        self.eof.load(Relaxed)
    }
    pub fn finished(&self) -> bool {
        self.finished.load(Relaxed)
    }
    pub fn stream_failed(&self) -> bool {
        self.stream_failed.load(Acquire)
    }
}

enum Cmd {
    Play,
    Pause,
    Seek(u64),
    SetSpeed(f32),
    Loop { a_ms: u64, b_ms: u64, count: u32 },
    StopAt(u64),
    Quit,
}

pub struct Engine {
    cmd: Sender<Cmd>,
    shared: Arc<Shared>,
    _stream: cpal::Stream,
    _worker: std::thread::JoinHandle<()>,
    pub device_rate: u32,
    pub device_channels: usize,
    pub resampling: bool,
    pub src_rate: u32,
}

impl Engine {
    /// 打开文件并建立输出流。`device_sample_rate`: None = 用文件的采样率（失败则退回默认配置）。
    pub fn new(path: &Path) -> Result<Self> {
        Self::new_at(path, 0)
    }

    /// 打开文件并从指定的毫秒位置建立输出流（自动支持 `.limepack` 切片直读）。
    pub fn new_at(path: &Path, start_pos_ms: u64) -> Result<Self> {
        let input = AudioInput::from_path(path)?;
        Self::new_at_input(&input, start_pos_ms)
    }

    /// 复用已探测好的 `AudioInfo` 打开文件并建立输出流，避免重复 probe。
    pub fn new_at_with_info(
        path: &Path,
        info: crate::AudioInfo,
        start_pos_ms: u64,
    ) -> Result<Self> {
        let input = AudioInput::from_path(path)?;
        Self::new_at_input_with_info(&input, info, start_pos_ms)
    }

    /// 从已解析的 `AudioInput` 建立输出流。
    pub fn new_at_input(input: &AudioInput, start_pos_ms: u64) -> Result<Self> {
        let info = crate::probe_input(input)?;
        Self::new_at_input_with_info(input, info, start_pos_ms)
    }

    /// 从已解析的 `AudioInput` 与已知 `AudioInfo` 建立输出流，避免重复 probe。
    pub fn new_at_input_with_info(
        input: &AudioInput,
        info: crate::AudioInfo,
        start_pos_ms: u64,
    ) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| Error::Decode("no default output device".into()))?;
        let default_cfg = device
            .default_output_config()
            .map_err(|e| Error::Decode(format!("default_output_config: {e}")))?;

        // 优先用文件采样率（本机 WASAPI 支持 44.1k/48k）→ 避免重采样
        let want_rate = info.sample_rate;
        let (config, sample_format, resampling) =
            if let Some((cfg, fmt)) = pick_config(&device, want_rate) {
                (cfg, fmt, false)
            } else {
                (default_cfg.config(), default_cfg.sample_format(), true)
            };
        let device_rate = config.sample_rate;
        let device_channels = config.channels as usize;

        let shared = Arc::new(Shared::default());
        shared.speed_milli.store(1000, Relaxed);
        shared.duration_ms.store(info.duration_ms, Relaxed);
        let start_pos_ms = start_pos_ms.min(info.duration_ms);
        shared.pos_ms.store(start_pos_ms, Relaxed);

        let (tx, rx) = bounded::<(u64, Vec<f32>)>(QUEUE_BLOCKS);
        // 输出缓冲回收通道：回调消费完的 Vec 由此归还，供传输线程复用（避免每块 malloc/free）
        let (recycle_tx, recycle_rx) = bounded::<Vec<f32>>(QUEUE_BLOCKS + 4);
        let (cmd_tx, cmd_rx) = bounded::<Cmd>(32);

        let stream = build_stream(
            &device,
            config,
            sample_format,
            shared.clone(),
            rx,
            recycle_tx,
        )?;
        stream
            .play()
            .map_err(|e| Error::Decode(format!("stream play: {e}")))?;

        let sh = shared.clone();
        let worker_input = input.clone();
        let worker = std::thread::Builder::new()
            .name("lime-transport".into())
            .spawn(move || {
                if let Err(e) = worker_loop(
                    &worker_input,
                    &sh,
                    tx,
                    recycle_rx,
                    cmd_rx,
                    device_rate,
                    device_channels,
                    start_pos_ms,
                ) {
                    eprintln!("[lime-audio] transport 线程结束: {e}");
                }
            })
            .map_err(|e| Error::Io(e.to_string()))?;

        Ok(Self {
            cmd: cmd_tx,
            shared,
            _stream: stream,
            _worker: worker,
            device_rate,
            device_channels,
            resampling,
            src_rate: info.sample_rate,
        })
    }

    pub fn play(&self) {
        let _ = self.cmd.send(Cmd::Play);
    }
    pub fn pause(&self) {
        let _ = self.cmd.send(Cmd::Pause);
    }
    pub fn toggle(&self) {
        if self.shared.playing() {
            self.pause()
        } else {
            self.play()
        }
    }
    pub fn seek_ms(&self, ms: u64) {
        let _ = self.cmd.send(Cmd::Seek(ms));
    }
    pub fn set_speed(&self, speed: f32) {
        let _ = self.cmd.send(Cmd::SetSpeed(speed));
    }
    /// 单题循环：`count` = 额外重复次数（0 = 不循环）。
    pub fn set_loop(&self, a_ms: u64, b_ms: u64, count: u32) {
        let _ = self.cmd.send(Cmd::Loop { a_ms, b_ms, count });
    }
    /// 播到 `ms` 自动暂停（题间暂停）。0 = 取消。
    pub fn set_stop_at(&self, ms: u64) {
        let _ = self.cmd.send(Cmd::StopAt(ms));
    }
    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.quit.store(true, Release);
        let _ = self.cmd.send(Cmd::Quit);
    }
}

fn pick_config(
    device: &cpal::Device,
    rate: u32,
) -> Option<(cpal::StreamConfig, cpal::SampleFormat)> {
    let ranges = device.supported_output_configs().ok()?;
    let mut fallback: Option<(cpal::StreamConfig, cpal::SampleFormat)> = None;
    for r in ranges {
        if r.channels() >= 1 && rate >= r.min_sample_rate() && rate <= r.max_sample_rate() {
            let fmt = r.sample_format();
            let cfg = cpal::StreamConfig {
                channels: r.channels(),
                sample_rate: rate,
                buffer_size: cpal::BufferSize::Default,
            };
            if fmt == cpal::SampleFormat::F32 {
                return Some((cfg, fmt));
            }
            if fallback.is_none()
                && matches!(
                    fmt,
                    cpal::SampleFormat::I16 | cpal::SampleFormat::U16 | cpal::SampleFormat::I32
                )
            {
                fallback = Some((cfg, fmt));
            }
        }
    }
    fallback
}

fn build_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    shared: Arc<Shared>,
    rx: Receiver<(u64, Vec<f32>)>,
    recycle_tx: Sender<Vec<f32>>,
) -> Result<cpal::Stream> {
    match sample_format {
        cpal::SampleFormat::F32 => build_typed::<f32>(device, config, shared, rx, recycle_tx),
        cpal::SampleFormat::I16 => build_typed::<i16>(device, config, shared, rx, recycle_tx),
        cpal::SampleFormat::U16 => build_typed::<u16>(device, config, shared, rx, recycle_tx),
        cpal::SampleFormat::I32 => build_typed::<i32>(device, config, shared, rx, recycle_tx),
        _ => build_typed::<f32>(device, config, shared, rx, recycle_tx),
    }
}

/// 把回调消费完的输出缓冲归还给传输线程复用；通道满或无容量时直接丢弃。
/// 音频回调里只做非阻塞 `try_send`，不会阻塞。
#[inline]
fn recycle(tx: &Sender<Vec<f32>>, v: Vec<f32>) {
    if v.capacity() > 0 {
        let _ = tx.try_send(v);
    }
}

struct CallbackState {
    dev_ch: usize,
    cur: Vec<f32>,
    cur_pos: usize,
    local_gen: u64,
    rx: Receiver<(u64, Vec<f32>)>,
    recycle_tx: Sender<Vec<f32>>,
}

impl CallbackState {
    fn sync_generation(&mut self, sh: &Shared) {
        let gen = sh.gen.load(Acquire);
        if gen == self.local_gen {
            return;
        }
        while let Ok((_, v)) = self.rx.try_recv() {
            recycle(&self.recycle_tx, v);
        }
        recycle(&self.recycle_tx, std::mem::take(&mut self.cur));
        self.cur_pos = 0;
        self.local_gen = gen;
        sh.ack_gen.store(gen, Release);
    }

    fn pull_next_block(&mut self) -> bool {
        while let Ok((g, v)) = self.rx.try_recv() {
            if g != self.local_gen {
                recycle(&self.recycle_tx, v);
                continue;
            }
            recycle(&self.recycle_tx, std::mem::replace(&mut self.cur, v));
            self.cur_pos = 0;
            return true;
        }
        false
    }

    fn fill<T>(&mut self, data: &mut [T], sh: &Shared)
    where
        T: cpal::SizedSample + cpal::Sample + cpal::FromSample<f32>,
    {
        self.sync_generation(sh);
        let mut i = 0usize;
        while i < data.len() {
            if self.cur_pos >= self.cur.len() && !self.pull_next_block() {
                for d in &mut data[i..] {
                    *d = T::from_sample(0.0f32);
                }
                if sh.playing.load(Relaxed) {
                    sh.underruns.fetch_add(1, Relaxed);
                }
                break;
            }
            let n = (self.cur.len() - self.cur_pos).min(data.len() - i);
            for k in 0..n {
                data[i + k] = T::from_sample(self.cur[self.cur_pos + k]);
            }
            i += n;
            self.cur_pos += n;
            sh.out_consumed.fetch_add((n / self.dev_ch) as u64, Relaxed);
        }
    }
}

fn build_typed<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    shared: Arc<Shared>,
    rx: Receiver<(u64, Vec<f32>)>,
    recycle_tx: Sender<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + cpal::Sample + cpal::FromSample<f32> + Send + 'static,
{
    let mut cb_state = CallbackState {
        dev_ch: config.channels as usize,
        cur: Vec::new(),
        cur_pos: 0,
        local_gen: 0,
        rx,
        recycle_tx,
    };
    let sh = shared.clone();
    let sh_err = shared;
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| cb_state.fill(data, &sh),
            move |e| {
                sh_err.stream_failed.store(true, Release);
                eprintln!("[lime-audio] stream error: {e}");
            },
            None,
        )
        .map_err(|e| Error::Decode(format!("build_output_stream: {e}")))
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;

fn clamp_target(ms: u64, shared: &Shared) -> u64 {
    let dur = shared.duration_ms.load(Relaxed);
    if dur > 0 {
        ms.min(dur)
    } else {
        ms
    }
}
