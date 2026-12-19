//! `engine.rs` 的工作线程辅助函数（位置/循环/自动暂停判定、EOF 排空、安全入队）。

use super::Shared;
use crossbeam_channel::{Sender, TrySendError};
use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::time::Duration;

pub(crate) enum TriggerAction {
    None,
    LoopTo(u64),
    StopAt(u64),
}

pub(crate) enum DrainStep {
    Wait,
    Done,
    Disconnected,
    LoopTo(u64),
    StopAt(u64),
}

pub(crate) enum SendOutcome {
    Sent,
    Aborted,
    Disconnected,
}

pub(crate) fn update_pos_and_triggers(
    shared: &Shared,
    src_fed: u64,
    produced: u64,
    rate_scale: f64,
    speed: f32,
    src_rate: u32,
) -> TriggerAction {
    let consumed = shared.out_consumed.load(Relaxed);
    let pending_out = produced.saturating_sub(consumed);
    let pending_src = (pending_out as f64 * rate_scale * speed as f64) as u64;
    let audible_frames = src_fed.saturating_sub(pending_src);
    let pos_ms = (audible_frames as f64 / src_rate as f64 * 1000.0) as u64;
    shared.pos_ms.store(pos_ms, Relaxed);

    let (la, lb, left) = (
        shared.loop_a_ms.load(Relaxed),
        shared.loop_b_ms.load(Relaxed),
        shared.loop_left.load(Relaxed),
    );
    if lb > la && left > 0 && pos_ms >= lb {
        shared.loop_left.store(left - 1, Relaxed);
        return TriggerAction::LoopTo(la);
    }

    let stop_at = shared.stop_at_ms.load(Relaxed);
    if stop_at > 0 && pos_ms >= stop_at {
        shared.pos_ms.store(stop_at, Relaxed);
        shared.reached_stop.store(true, Relaxed);
        shared.stop_at_ms.store(0, Relaxed);
        shared.playing.store(false, Relaxed);
        return TriggerAction::StopAt(stop_at);
    }

    TriggerAction::None
}

pub(crate) fn step_draining_eof(
    shared: &Shared,
    src_fed: u64,
    rate_scale: f64,
    speed: f32,
    src_rate: u32,
) -> DrainStep {
    if shared.stream_failed.load(Acquire) || shared.quit.load(Acquire) {
        shared.playing.store(false, Relaxed);
        return DrainStep::Disconnected;
    }
    let produced = shared.out_produced.load(Relaxed);
    let consumed = shared.out_consumed.load(Relaxed);
    match update_pos_and_triggers(shared, src_fed, produced, rate_scale, speed, src_rate) {
        TriggerAction::LoopTo(la) => return DrainStep::LoopTo(la),
        TriggerAction::StopAt(stop_at) => return DrainStep::StopAt(stop_at),
        TriggerAction::None => {}
    }
    if consumed >= produced {
        shared.eof.store(true, Relaxed);
        shared.finished.store(true, Relaxed);
        shared.playing.store(false, Relaxed);
        DrainStep::Done
    } else {
        std::thread::sleep(Duration::from_millis(8));
        DrainStep::Wait
    }
}

pub(crate) fn send_block_checked(
    tx: &Sender<(u64, Vec<f32>)>,
    shared: &Shared,
    gen: u64,
    block: Vec<f32>,
    mut free: Option<&mut Vec<Vec<f32>>>,
) -> SendOutcome {
    let mut b = block;
    loop {
        match tx.try_send((gen, b)) {
            Ok(()) => return SendOutcome::Sent,
            Err(TrySendError::Full(v)) => {
                if shared.stream_failed.load(Acquire) || shared.quit.load(Acquire) {
                    if let Some(pool) = free.as_deref_mut() {
                        pool.push(v.1);
                    }
                    return SendOutcome::Disconnected;
                }
                std::thread::sleep(Duration::from_millis(3));
                if shared.gen.load(Acquire) != gen {
                    if let Some(pool) = free.as_deref_mut() {
                        pool.push(v.1);
                    }
                    return SendOutcome::Aborted;
                }
                b = v.1;
            }
            Err(TrySendError::Disconnected(_)) => return SendOutcome::Disconnected,
        }
    }
}

pub(crate) fn normalize_channels<'a>(
    src_block: &'a [f32],
    src_ch: usize,
    device_channels: usize,
    norm: &'a mut Vec<f32>,
) -> &'a [f32] {
    let frames = src_block.len() / src_ch;
    norm.clear();
    if src_ch == device_channels {
        src_block
    } else if src_ch == 1 {
        norm.reserve(frames * device_channels);
        for &v in src_block.iter().take(frames) {
            for _ in 0..device_channels {
                norm.push(v);
            }
        }
        norm
    } else {
        norm.reserve(frames * device_channels);
        for f in 0..frames {
            for c in 0..device_channels {
                norm.push(src_block[f * src_ch + c.min(src_ch - 1)]);
            }
        }
        norm
    }
}
