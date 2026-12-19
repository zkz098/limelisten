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

use crate::decode::Decoder;
use crate::resample::LinearResampler;
use crate::source::AudioInput;
use crate::stretch::{Stretcher, BLOCK_FRAMES};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{bounded, Receiver, Sender};
use helpers::{
    normalize_channels, send_block_checked, step_draining_eof, update_pos_and_triggers, DrainStep,
    SendOutcome, TriggerAction,
};
use std::path::Path;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::Arc;
use std::time::Duration;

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

    /// 从已解析的 `AudioInput` 建立输出流。
    pub fn new_at_input(input: &AudioInput, start_pos_ms: u64) -> Result<Self> {
        let info = crate::probe_input(input)?;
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
    // 注意：回调参数是**交错样本**，而位置换算全用**帧**。
    // 这里不加 channel 归一化的话，立体声会把“已排队量”算成 2 倍，
    // 导致可听位置被钉在 0（实测变成 0.38 倍速）。
    let dev_ch = config.channels as usize;
    let mut cur: Vec<f32> = Vec::new();
    let mut cur_pos = 0usize;
    let mut local_gen = 0u64;
    let sh = shared.clone();
    let sh_err = shared;
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [T], _| {
                let gen = sh.gen.load(Acquire);
                if gen != local_gen {
                    // 丢弃全部已排队数据（跳转/暂停/循环时用），并把缓冲返还复用
                    while let Ok((_, v)) = rx.try_recv() {
                        recycle(&recycle_tx, v);
                    }
                    recycle(&recycle_tx, std::mem::take(&mut cur));
                    cur_pos = 0;
                    local_gen = gen;
                    sh.ack_gen.store(gen, Release);
                }
                let mut i = 0usize;
                while i < data.len() {
                    if cur_pos >= cur.len() {
                        match rx.try_recv() {
                            Ok((g, v)) => {
                                if g != local_gen {
                                    recycle(&recycle_tx, v);
                                    continue;
                                }
                                recycle(&recycle_tx, std::mem::replace(&mut cur, v));
                                cur_pos = 0;
                            }
                            Err(_) => {
                                for d in data[i..].iter_mut() {
                                    *d = T::from_sample(0.0f32);
                                }
                                // 暂停/播完后队列本来就是空的，这不是欠载；
                                // 否则 UI 上的 underrun 会一直涨，并导致无意义重绘。
                                if sh.playing.load(Relaxed) {
                                    sh.underruns.fetch_add(1, Relaxed);
                                }
                                break;
                            }
                        }
                    }
                    let n = (cur.len() - cur_pos).min(data.len() - i);
                    for k in 0..n {
                        data[i + k] = T::from_sample(cur[cur_pos + k]);
                    }
                    i += n;
                    cur_pos += n;
                    sh.out_consumed.fetch_add((n / dev_ch) as u64, Relaxed);
                }
            },
            move |e| {
                sh_err.stream_failed.store(true, Release);
                eprintln!("[lime-audio] stream error: {e}");
            },
            None,
        )
        .map_err(|e| Error::Decode(format!("build_output_stream: {e}")))?;
    Ok(stream)
}

/// 传输线程：解码 → （重采样）→ 变速 → 入队；同时负责跳转/循环/自动暂停。
///
/// 性能：所有中间缓冲（解码块 / 声道归一化 / 重采样 / 输出）都在循环外分配一次并复用；
/// 输出 Vec 由回调通过 `recycle_rx` 归还后再用，稳态下**每块不再有堆分配**。
#[allow(clippy::too_many_arguments)]
fn worker_loop(
    input: &AudioInput,
    shared: &Arc<Shared>,
    tx: Sender<(u64, Vec<f32>)>,
    recycle_rx: Receiver<Vec<f32>>,
    cmd: Receiver<Cmd>,
    device_rate: u32,
    device_channels: usize,
    start_pos_ms: u64,
) -> Result<()> {
    let mut dec = Decoder::open_input(input)?;
    let src_rate = dec.sample_rate;
    let src_ch = dec.channels;
    let rate_scale = src_rate as f64 / device_rate as f64;
    let mut stretch = Stretcher::new(device_channels, device_rate);
    let mut resampler = if src_rate != device_rate {
        Some(LinearResampler::new(src_rate, device_rate, device_channels))
    } else {
        None
    };
    let mut playing = false;
    let mut pending_seek: Option<u64> = if start_pos_ms > 0 {
        Some(start_pos_ms)
    } else {
        None
    };
    let mut resume_at: Option<u64> = None;
    let mut src_fed: u64 = if start_pos_ms > 0 {
        (start_pos_ms as f64 / 1000.0 * src_rate as f64) as u64
    } else {
        0
    };
    let mut gen = 0u64;
    // 启动/跳转后要丢弃的预热输出帧数（否则开头是拉伸器的高频垃圾）
    let mut skip_out: usize = stretch.warmup_frames();

    // 复用的工作缓冲：只在首次到达峰值时分配，稳态下每块不再 malloc/free。
    let mut src_block: Vec<f32> = Vec::new();
    let mut norm: Vec<f32> = Vec::new();
    let mut resample_pending: Vec<f32> = Vec::new();
    let mut resampled: Vec<f32> = Vec::new();
    let mut free: Vec<Vec<f32>> = Vec::new(); // 回调回收的输出缓冲池
    let mut cmd_buf: Vec<Cmd> = Vec::with_capacity(8);
    let mut draining_eof = false;

    loop {
        // 回收回调用完的输出缓冲（池化复用）
        while let Ok(v) = recycle_rx.try_recv() {
            if free.len() < QUEUE_BLOCKS + 4 {
                free.push(v);
            }
        }

        // ---- 命令 ----
        // 暂停/播完时没有数据要产出，阻塞等命令即可；此前的 `sleep(4ms)` 会在
        // 后台每秒唤醒 250 次，低功耗机器上既费电又阻止 CPU 进入深度休眠。
        cmd_buf.clear();
        if playing {
            cmd_buf.extend(cmd.try_iter());
        } else {
            match cmd.recv() {
                Ok(c) => cmd_buf.push(c),
                Err(_) => return Ok(()),
            }
            cmd_buf.extend(cmd.try_iter());
        }
        for c in cmd_buf.drain(..) {
            match c {
                Cmd::Quit => {
                    shared.playing.store(false, Relaxed);
                    return Ok(());
                }
                Cmd::Play => {
                    if let Some(ms) = resume_at.take() {
                        pending_seek = Some(ms);
                    } else if shared.eof.load(Relaxed) {
                        pending_seek = Some(0);
                    }
                    playing = true;
                    shared.playing.store(true, Relaxed);
                }
                Cmd::Pause => {
                    let audible = shared.pos_ms.load(Relaxed);
                    playing = false;
                    draining_eof = false;
                    shared.playing.store(false, Relaxed);
                    resume_at = Some(audible);
                    gen += 1;
                    shared.gen.store(gen, Release);
                }
                Cmd::Seek(ms) => {
                    pending_seek = Some(ms);
                    resume_at = None;
                    draining_eof = false;
                    if !playing {
                        // 暂停态跳转：直接定位并更新显示位置
                        shared.pos_ms.store(clamp_target(ms, shared), Relaxed);
                    }
                    gen += 1;
                    shared.gen.store(gen, Release);
                }
                Cmd::SetSpeed(s) => {
                    let old_speed = stretch.speed();
                    stretch.set_speed(s);
                    shared.speed_milli.store((s * 1000.0) as u64, Relaxed);
                    if playing && (old_speed - s).abs() > 1e-4 {
                        let audible = shared.pos_ms.load(Relaxed);
                        pending_seek = Some(audible);
                        draining_eof = false;
                        gen += 1;
                        shared.gen.store(gen, Release);
                    }
                }
                Cmd::Loop { a_ms, b_ms, count } => {
                    shared.loop_a_ms.store(a_ms, Relaxed);
                    shared.loop_b_ms.store(b_ms, Relaxed);
                    shared.loop_left.store(count as u64, Relaxed);
                }
                Cmd::StopAt(ms) => {
                    shared.stop_at_ms.store(ms, Relaxed);
                    shared.reached_stop.store(false, Relaxed);
                }
            }
        }

        if !playing {
            // 回到循环顶部阻塞等命令；跳转/循环等状态已记录，恢复播放时再生效。
            continue;
        }

        // ---- 等待队列被回调清空（跳转生效的同步点）----
        if gen != shared.ack_gen.load(Acquire) {
            if shared.stream_failed.load(Acquire) || shared.quit.load(Acquire) {
                shared.playing.store(false, Relaxed);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }

        // ---- 执行挂起的跳转 ----
        if let Some(ms) = pending_seek.take() {
            let target = clamp_target(ms, shared);
            dec.seek_ms(target)?;
            stretch.reset();
            skip_out = stretch.warmup_frames();
            resample_pending.clear();
            if let Some(r) = resampler.as_mut() {
                *r = LinearResampler::new(src_rate, device_rate, device_channels);
            }
            // 位置计数归零：以目标位置为新起点
            src_fed = (target as f64 / 1000.0 * src_rate as f64) as u64;
            shared.src_fed.store(src_fed, Relaxed);
            shared.out_produced.store(0, Relaxed);
            shared.out_consumed.store(0, Relaxed);
            shared.pos_ms.store(target, Relaxed);
            shared.eof.store(false, Relaxed);
            shared.finished.store(false, Relaxed);
            draining_eof = false;
        }

        // ---- 尾部排空等待：等回调把最后 ~1.3s 队列播完再置 EOF ----
        if draining_eof {
            match step_draining_eof(shared, src_fed, rate_scale, stretch.speed(), src_rate) {
                DrainStep::Disconnected => return Ok(()),
                DrainStep::Wait => {}
                DrainStep::Done => {
                    playing = false;
                    draining_eof = false;
                    resume_at = Some(0);
                }
                DrainStep::LoopTo(la) => {
                    pending_seek = Some(la);
                    draining_eof = false;
                    gen += 1;
                    shared.gen.store(gen, Release);
                }
                DrainStep::StopAt(stop_at) => {
                    playing = false;
                    draining_eof = false;
                    resume_at = Some(stop_at);
                    gen += 1;
                    shared.gen.store(gen, Release);
                }
            }
            continue;
        }

        // ---- 解码一块（复用 src_block）----
        src_block.clear();
        while src_block.len() < BLOCK_FRAMES * src_ch {
            match dec.next_packet()? {
                Some(buf) => src_block.extend_from_slice(buf),
                None => break,
            }
        }

        let eof = src_block.len() < BLOCK_FRAMES * src_ch;
        if src_block.is_empty() {
            // 尾部：把变速器内部缓冲吐出来，然后等待队列真正播放完毕
            let tail_frames = stretch.latency_frames().max(BLOCK_FRAMES);
            let mut out = free.pop().unwrap_or_default();
            out.clear();
            out.resize(tail_frames * device_channels, 0.0);
            stretch.flush(&mut out);
            let tail_out_frames = (out.len() / device_channels) as u64;
            match send_block_checked(&tx, shared, gen, out, None) {
                SendOutcome::Sent => {
                    let produced = shared.out_produced.load(Relaxed) + tail_out_frames;
                    shared.out_produced.store(produced, Relaxed);
                    draining_eof = true;
                }
                SendOutcome::Aborted => {}
                SendOutcome::Disconnected => {
                    shared.playing.store(false, Relaxed);
                    return Ok(());
                }
            }
            continue;
        }

        // ---- 声道数归一化（单声道 → 设备声道数）----
        let frames = src_block.len() / src_ch;
        let normalized = normalize_channels(&src_block, src_ch, device_channels, &mut norm);

        // ---- 取一个可复用的输出缓冲 ----
        let mut out = free.pop().unwrap_or_default();

        // ---- 重采样兜底（流式保留未消费尾帧，复用 resampled）----
        if let Some(r) = resampler.as_mut() {
            r.process_streaming(&mut resample_pending, normalized, &mut resampled);
            if resampled.is_empty() {
                src_fed += frames as u64;
                shared.src_fed.store(src_fed, Relaxed);
                free.push(out);
                continue;
            }
            stretch.process_into(&resampled, &mut out);
        } else {
            stretch.process_into(normalized, &mut out);
        }

        // ---- 丢弃预热输出（不算可听内容）----
        if skip_out > 0 {
            let frames_out = out.len() / device_channels;
            let drop_frames = skip_out.min(frames_out);
            skip_out -= drop_frames;
            out.drain(..drop_frames * device_channels);
        }
        if out.is_empty() {
            // 整块都被当作预热丢掉：仍要推进源位置，但不入队；缓冲放回池里
            src_fed += frames as u64;
            shared.src_fed.store(src_fed, Relaxed);
            free.push(out);
            continue;
        }

        let out_frames = out.len() / device_channels;

        // ---- 入队（移动所有权；满时拿回来重试，设备断开或退出时立即收尾）----
        match send_block_checked(&tx, shared, gen, out, Some(&mut free)) {
            SendOutcome::Sent => {}
            SendOutcome::Aborted => continue,
            SendOutcome::Disconnected => {
                shared.playing.store(false, Relaxed);
                return Ok(());
            }
        }

        src_fed += frames as u64;
        shared.src_fed.store(src_fed, Relaxed);
        let produced = shared.out_produced.load(Relaxed) + out_frames as u64;
        shared.out_produced.store(produced, Relaxed);

        // ---- 更新可听位置、A-B 循环与题间自动暂停 ----
        match update_pos_and_triggers(
            shared,
            src_fed,
            produced,
            rate_scale,
            stretch.speed(),
            src_rate,
        ) {
            TriggerAction::LoopTo(la) => {
                pending_seek = Some(la);
                gen += 1;
                shared.gen.store(gen, Release);
                continue;
            }
            TriggerAction::StopAt(stop_at) => {
                playing = false;
                resume_at = Some(stop_at);
                gen += 1;
                shared.gen.store(gen, Release);
                continue;
            }
            TriggerAction::None => {}
        }

        if eof {
            // 下一轮 src_block 会为空，进入上面的收尾分支（把变速器残留输出吐完）
            let _ = eof;
        }
    }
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
