//! 播放引擎后台传输线程状态机与音频块处理。

use super::helpers::{
    normalize_channels, send_block_checked, step_draining_eof, update_pos_and_triggers, DrainStep,
    SendOutcome, TriggerAction,
};
use super::{clamp_target, Cmd, Shared, QUEUE_BLOCKS};
use crate::decode::Decoder;
use crate::resample::LinearResampler;
use crate::source::AudioInput;
use crate::stretch::{Stretcher, BLOCK_FRAMES};
use crossbeam_channel::{Receiver, Sender};
use lime_core::Result;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::Arc;
use std::time::Duration;

struct WorkerState {
    dec: Decoder,
    src_rate: u32,
    src_ch: usize,
    device_rate: u32,
    device_channels: usize,
    rate_scale: f64,
    stretch: Stretcher,
    resampler: Option<LinearResampler>,
    playing: bool,
    pending_seek: Option<u64>,
    resume_at: Option<u64>,
    src_fed: u64,
    gen: u64,
    skip_out: usize,
    src_block: Vec<f32>,
    norm: Vec<f32>,
    resample_pending: Vec<f32>,
    resampled: Vec<f32>,
    free: Vec<Vec<f32>>,
    cmd_buf: Vec<Cmd>,
    draining_eof: bool,
}

impl WorkerState {
    fn new(
        input: &AudioInput,
        device_rate: u32,
        device_channels: usize,
        start_pos_ms: u64,
    ) -> Result<Self> {
        let dec = Decoder::open_input(input)?;
        let src_rate = dec.sample_rate;
        let src_ch = dec.channels;
        let stretch = Stretcher::new(device_channels, device_rate);
        let skip_out = stretch.warmup_frames();
        let resampler = (src_rate != device_rate)
            .then(|| LinearResampler::new(src_rate, device_rate, device_channels));
        let src_fed = if start_pos_ms > 0 {
            (start_pos_ms as f64 / 1000.0 * src_rate as f64) as u64
        } else {
            0
        };
        Ok(Self {
            dec,
            src_rate,
            src_ch,
            device_rate,
            device_channels,
            rate_scale: src_rate as f64 / device_rate as f64,
            stretch,
            resampler,
            playing: false,
            pending_seek: (start_pos_ms > 0).then_some(start_pos_ms),
            resume_at: None,
            src_fed,
            gen: 0,
            skip_out,
            src_block: Vec::new(),
            norm: Vec::new(),
            resample_pending: Vec::new(),
            resampled: Vec::new(),
            free: Vec::new(),
            cmd_buf: Vec::with_capacity(8),
            draining_eof: false,
        })
    }

    fn reclaim_buffers(&mut self, recycle_rx: &Receiver<Vec<f32>>) {
        while let Ok(v) = recycle_rx.try_recv() {
            if self.free.len() < QUEUE_BLOCKS + 4 {
                self.free.push(v);
            }
        }
    }

    fn bump_gen(&mut self, shared: &Shared) {
        self.gen += 1;
        shared.gen.store(self.gen, Release);
    }

    fn drain_commands(&mut self, cmd: &Receiver<Cmd>, shared: &Shared) -> bool {
        self.cmd_buf.clear();
        if self.playing {
            self.cmd_buf.extend(cmd.try_iter());
        } else {
            match cmd.recv() {
                Ok(c) => self.cmd_buf.push(c),
                Err(_) => return false,
            }
            self.cmd_buf.extend(cmd.try_iter());
        }
        let pending = std::mem::take(&mut self.cmd_buf);
        let mut keep_running = true;
        for c in pending {
            if !self.apply_command(c, shared) {
                keep_running = false;
                break;
            }
        }
        self.cmd_buf.clear();
        keep_running
    }

    fn apply_command(&mut self, c: Cmd, shared: &Shared) -> bool {
        match c {
            Cmd::Quit => {
                shared.playing.store(false, Relaxed);
                return false;
            }
            Cmd::Play => self.cmd_play(shared),
            Cmd::Pause => self.cmd_pause(shared),
            Cmd::Seek(ms) => self.cmd_seek(ms, shared),
            Cmd::SetSpeed(s) => self.cmd_set_speed(s, shared),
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
        true
    }

    fn cmd_play(&mut self, shared: &Shared) {
        if let Some(ms) = self.resume_at.take() {
            self.pending_seek = Some(ms);
        } else if shared.eof.load(Relaxed) {
            self.pending_seek = Some(0);
        }
        self.playing = true;
        shared.playing.store(true, Relaxed);
    }

    fn cmd_pause(&mut self, shared: &Shared) {
        let audible = shared.pos_ms.load(Relaxed);
        self.playing = false;
        self.draining_eof = false;
        shared.playing.store(false, Relaxed);
        self.resume_at = Some(audible);
        self.bump_gen(shared);
    }

    fn cmd_seek(&mut self, ms: u64, shared: &Shared) {
        self.pending_seek = Some(ms);
        self.resume_at = None;
        self.draining_eof = false;
        if !self.playing {
            shared.pos_ms.store(clamp_target(ms, shared), Relaxed);
        }
        self.bump_gen(shared);
    }

    fn cmd_set_speed(&mut self, s: f32, shared: &Shared) {
        let old_speed = self.stretch.speed();
        self.stretch.set_speed(s);
        shared.speed_milli.store((s * 1000.0) as u64, Relaxed);
        if self.playing && (old_speed - s).abs() > 1e-4 {
            self.pending_seek = Some(shared.pos_ms.load(Relaxed));
            self.draining_eof = false;
            self.bump_gen(shared);
        }
    }

    fn apply_pending_seek(&mut self, shared: &Shared) -> Result<()> {
        let Some(ms) = self.pending_seek.take() else {
            return Ok(());
        };
        let target = clamp_target(ms, shared);
        self.dec.seek_ms(target)?;
        self.stretch.reset();
        self.skip_out = self.stretch.warmup_frames();
        self.resample_pending.clear();
        if let Some(r) = self.resampler.as_mut() {
            *r = LinearResampler::new(self.src_rate, self.device_rate, self.device_channels);
        }
        self.src_fed = (target as f64 / 1000.0 * self.src_rate as f64) as u64;
        shared.src_fed.store(self.src_fed, Relaxed);
        shared.out_produced.store(0, Relaxed);
        shared.out_consumed.store(0, Relaxed);
        shared.pos_ms.store(target, Relaxed);
        shared.eof.store(false, Relaxed);
        shared.finished.store(false, Relaxed);
        self.draining_eof = false;
        Ok(())
    }

    fn step_eof_drain(&mut self, shared: &Shared) -> bool {
        match step_draining_eof(
            shared,
            self.src_fed,
            self.rate_scale,
            self.stretch.speed(),
            self.src_rate,
        ) {
            DrainStep::Disconnected => return false,
            DrainStep::Wait => {}
            DrainStep::Done => {
                self.playing = false;
                self.draining_eof = false;
                self.resume_at = Some(0);
            }
            DrainStep::LoopTo(la) => {
                self.pending_seek = Some(la);
                self.draining_eof = false;
                self.bump_gen(shared);
            }
            DrainStep::StopAt(stop_at) => {
                self.playing = false;
                self.draining_eof = false;
                self.resume_at = Some(stop_at);
                self.bump_gen(shared);
            }
        }
        true
    }

    fn decode_block(&mut self) -> Result<()> {
        self.src_block.clear();
        while self.src_block.len() < BLOCK_FRAMES * self.src_ch {
            match self.dec.next_packet()? {
                Some(buf) => self.src_block.extend_from_slice(buf),
                None => break,
            }
        }
        Ok(())
    }

    fn flush_tail(&mut self, tx: &Sender<(u64, Vec<f32>)>, shared: &Shared) -> bool {
        let tail_frames = self.stretch.latency_frames().max(BLOCK_FRAMES);
        let mut out = self.free.pop().unwrap_or_default();
        out.clear();
        out.resize(tail_frames * self.device_channels, 0.0);
        self.stretch.flush(&mut out);
        let tail_out_frames = (out.len() / self.device_channels) as u64;
        match send_block_checked(tx, shared, self.gen, out, None) {
            SendOutcome::Sent => {
                let produced = shared.out_produced.load(Relaxed) + tail_out_frames;
                shared.out_produced.store(produced, Relaxed);
                self.draining_eof = true;
                true
            }
            SendOutcome::Aborted => true,
            SendOutcome::Disconnected => {
                shared.playing.store(false, Relaxed);
                false
            }
        }
    }

    fn process_and_send(&mut self, tx: &Sender<(u64, Vec<f32>)>, shared: &Shared) -> bool {
        let frames = self.src_block.len() / self.src_ch;
        let normalized = normalize_channels(
            &self.src_block,
            self.src_ch,
            self.device_channels,
            &mut self.norm,
        );
        let mut out = self.free.pop().unwrap_or_default();
        if let Some(r) = self.resampler.as_mut() {
            r.process_streaming(&mut self.resample_pending, normalized, &mut self.resampled);
            if self.resampled.is_empty() {
                self.advance_src(frames, shared, out);
                return true;
            }
            self.stretch.process_into(&self.resampled, &mut out);
        } else {
            self.stretch.process_into(normalized, &mut out);
        }
        if self.skip_out > 0 {
            let drop_frames = self.skip_out.min(out.len() / self.device_channels);
            self.skip_out -= drop_frames;
            out.drain(..drop_frames * self.device_channels);
        }
        if out.is_empty() {
            self.advance_src(frames, shared, out);
            return true;
        }
        let out_frames = out.len() / self.device_channels;
        match send_block_checked(tx, shared, self.gen, out, Some(&mut self.free)) {
            SendOutcome::Sent => {}
            SendOutcome::Aborted => return true,
            SendOutcome::Disconnected => {
                shared.playing.store(false, Relaxed);
                return false;
            }
        }
        self.src_fed += frames as u64;
        shared.src_fed.store(self.src_fed, Relaxed);
        let produced = shared.out_produced.load(Relaxed) + out_frames as u64;
        shared.out_produced.store(produced, Relaxed);
        self.apply_trigger_action(produced, shared);
        true
    }

    fn advance_src(&mut self, frames: usize, shared: &Shared, buf: Vec<f32>) {
        self.src_fed += frames as u64;
        shared.src_fed.store(self.src_fed, Relaxed);
        self.free.push(buf);
    }

    fn apply_trigger_action(&mut self, produced: u64, shared: &Shared) {
        match update_pos_and_triggers(
            shared,
            self.src_fed,
            produced,
            self.rate_scale,
            self.stretch.speed(),
            self.src_rate,
        ) {
            TriggerAction::LoopTo(la) => {
                self.pending_seek = Some(la);
                self.bump_gen(shared);
            }
            TriggerAction::StopAt(stop_at) => {
                self.playing = false;
                self.resume_at = Some(stop_at);
                self.bump_gen(shared);
            }
            TriggerAction::None => {}
        }
    }
}

/// 传输线程：解码 → （重采样）→ 变速 → 入队；同时负责跳转/循环/自动暂停。
#[allow(clippy::too_many_arguments)]
pub(super) fn worker_loop(
    input: &AudioInput,
    shared: &Arc<Shared>,
    tx: Sender<(u64, Vec<f32>)>,
    recycle_rx: Receiver<Vec<f32>>,
    cmd: Receiver<Cmd>,
    device_rate: u32,
    device_channels: usize,
    start_pos_ms: u64,
) -> Result<()> {
    let mut ws = WorkerState::new(input, device_rate, device_channels, start_pos_ms)?;
    loop {
        ws.reclaim_buffers(&recycle_rx);
        if !ws.drain_commands(&cmd, shared) {
            return Ok(());
        }
        if !ws.playing {
            continue;
        }
        if ws.gen != shared.ack_gen.load(Acquire) {
            if shared.stream_failed.load(Acquire) || shared.quit.load(Acquire) {
                shared.playing.store(false, Relaxed);
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        ws.apply_pending_seek(shared)?;
        if ws.draining_eof {
            if !ws.step_eof_drain(shared) {
                return Ok(());
            }
            continue;
        }
        ws.decode_block()?;
        if ws.src_block.is_empty() {
            if !ws.flush_tail(&tx, shared) {
                return Ok(());
            }
            continue;
        }
        if !ws.process_and_send(&tx, shared) {
            return Ok(());
        }
    }
}
