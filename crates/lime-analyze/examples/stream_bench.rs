//! 长音频流式分析性能基准测试（立体声转单声道 + 能量包络 + 叮咚带通包络 + 结构/叮咚检测）。
//!
//! 用法：cargo run --release -p lime-analyze --example stream_bench

use lime_analyze::{
    detect_chimes_from_envelopes, detect_structure, AnalyzeParams, BandEnvelopeAccumulator,
    EnvelopeAccumulator,
};
use std::f32::consts::PI;
use std::hint::black_box;
use std::time::Instant;

fn synth_stereo_long_audio(sr: u32, dur_s: usize) -> Vec<f32> {
    let total_frames = sr as usize * dur_s;
    let mut stereo = Vec::with_capacity(total_frames * 2);
    let cycle_frames = sr as usize * 30;
    let chime_ding_start = sr as usize * 25;
    let chime_dong_start = chime_ding_start + (sr as usize * 59) / 100;
    let chime_len = sr as usize;

    for i in 0..total_frames {
        let pos = i % cycle_frames;
        let t = i as f32 / sr as f32;
        let mut s = 0.0f32;
        if pos < sr as usize * 22 {
            // 语音段（带包络调制）
            let env = (2.0 * PI * 3.2 * t).sin().abs();
            s = 0.25
                * env
                * (0.6 * (2.0 * PI * 320.0 * t).sin() + 0.4 * (2.0 * PI * 1150.0 * t).sin());
        } else if pos >= chime_ding_start && pos < chime_ding_start + chime_len {
            let lt = (pos - chime_ding_start) as f32 / sr as f32;
            s = 0.22 * (-lt / 0.25).exp() * (2.0 * PI * 2578.0 * lt).sin();
        }
        if pos >= chime_dong_start && pos < chime_dong_start + chime_len {
            let lt = (pos - chime_dong_start) as f32 / sr as f32;
            s += 0.18 * (-lt / 0.25).exp() * (2.0 * PI * 2039.0 * lt).sin();
        }
        // 其余为数字静音 (0.0)
        stereo.push(s);
        stereo.push(s * 0.9);
    }
    stereo
}

fn bench_case(name: &str, dur_s: usize, iters: usize) {
    let sr = 48_000u32;
    let params = AnalyzeParams::default();
    let stereo = synth_stereo_long_audio(sr, dur_s);
    // 典型 MP3/AAC 解码帧：1152 帧 -> 2304 个交错 f32
    let packet_samples = 1152 * 2;

    // 1. 立体声转单声道（模拟 cli.rs）
    let mut mono = Vec::with_capacity(stereo.len() / 2);
    let mut t_mono_total = 0.0f64;
    let mut t_env_total = 0.0f64;
    let mut t_chime_total = 0.0f64;

    let mut last_env_len = 0usize;
    let mut last_chimes_len = 0usize;
    let mut last_speech_len = 0usize;
    let mut last_checksum = 0.0f64;

    // Warm-up + measured iterations
    for iter in 0..=iters {
        let mut energy = EnvelopeAccumulator::new(sr, params.frame_ms, params.hop_ms);
        let mut ding = BandEnvelopeAccumulator::new(sr, params.chime.ding_hz, &params.chime);
        let mut dong = BandEnvelopeAccumulator::new(sr, params.chime.dong_hz, &params.chime);

        let mut mono_ns = 0u128;
        let mut env_ns = 0u128;
        let mut chime_ns = 0u128;

        for pkt in stereo.chunks(packet_samples) {
            let t0 = Instant::now();
            mono.clear();
            for frame in pkt.as_chunks::<2>().0 {
                mono.push((frame[0] + frame[1]) * 0.5);
            }
            mono_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            energy.push(black_box(&mono));
            env_ns += t1.elapsed().as_nanos();

            let t2 = Instant::now();
            ding.push(black_box(&mono));
            dong.push(black_box(&mono));
            chime_ns += t2.elapsed().as_nanos();
        }

        let t1 = Instant::now();
        let (energy_env, energy_hop_ms) = energy.finish();
        env_ns += t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let structure = detect_structure(&energy_env, sr, &params);
        let (ding_env, ding_ms) = ding.finish();
        let (dong_env, dong_ms) = dong.finish();
        let chimes = detect_chimes_from_envelopes(
            &energy_env,
            energy_hop_ms,
            &ding_env,
            ding_ms,
            &dong_env,
            dong_ms,
            &params.chime,
        );
        chime_ns += t2.elapsed().as_nanos();

        if iter > 0 {
            t_mono_total += mono_ns as f64 / 1e6;
            t_env_total += env_ns as f64 / 1e6;
            t_chime_total += chime_ns as f64 / 1e6;
        }
        last_env_len = energy_env.len();
        last_chimes_len = chimes.len();
        last_speech_len = structure.speech.len();
        let mid = energy_env.len() / 2;
        last_checksum = energy_env.first().copied().unwrap_or(0.0) as f64
            + energy_env.get(mid).copied().unwrap_or(0.0) as f64
            + energy_env.last().copied().unwrap_or(0.0) as f64;
    }

    let mono_ms = t_mono_total / iters as f64;
    let env_ms = t_env_total / iters as f64;
    let chime_ms = t_chime_total / iters as f64;
    let total_ms = mono_ms + env_ms + chime_ms;
    let rt_x = (dur_s as f64 * 1000.0) / total_ms;

    println!(
        "{name:<8} ({dur_s:4}s) | mono={mono_ms:6.2}ms | env={env_ms:7.2}ms | chime+det={chime_ms:7.2}ms | total={total_ms:7.2}ms ({rt_x:6.1}x RT) | env_len={last_env_len} speech={last_speech_len} chimes={last_chimes_len} chk={last_checksum:.4}"
    );
}

fn main() {
    println!("=== lime-analyze streaming benchmark (48 kHz stereo) ===");
    bench_case("audio15m", 900, 3);
    bench_case("audio30m", 1800, 2);
}
