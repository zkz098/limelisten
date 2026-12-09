//! 声学特征提取（Log-Mel）与 DTW 相似度计算的性能基准测试。
//!
//! 用法：cargo run --release -p lime-analyze --example acoustic_bench

use lime_analyze::{extract_log_mel, log_mel_dtw_similarity};
use std::f32::consts::PI;
use std::hint::black_box;
use std::time::Instant;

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

fn bench_case(name: &str, dur_s: f32, iters: usize) {
    let sr = 16_000u32;
    let freqs = [
        (220.0, 900.0),
        (440.0, 1800.0),
        (310.0, 1300.0),
        (520.0, 2400.0),
        (270.0, 1150.0),
        (490.0, 2100.0),
    ];
    let a = synth_speech_like(sr, &freqs, dur_s);
    let b: Vec<f32> = synth_speech_like(sr, &freqs, dur_s * 1.08)
        .into_iter()
        .map(|s| s * 0.5)
        .collect();

    // Warm-up
    let fa_warm = black_box(extract_log_mel(black_box(&a), sr));
    let fb_warm = black_box(extract_log_mel(black_box(&b), sr));
    let _ = black_box(log_mel_dtw_similarity(
        black_box(&fa_warm),
        black_box(&fb_warm),
    ));

    let t0 = Instant::now();
    let mut fa = fa_warm;
    for _ in 0..iters {
        fa = black_box(extract_log_mel(black_box(&a), sr));
    }
    let extract_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let fb = extract_log_mel(&b, sr);

    let t1 = Instant::now();
    let mut sim = 0.0f32;
    for _ in 0..iters {
        sim = black_box(log_mel_dtw_similarity(black_box(&fa), black_box(&fb)));
    }
    let dtw_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let frames_a = fa.num_frames();
    let frames_b = fb.num_frames();
    let us_per_frame = if frames_a > 0 {
        (extract_ms * 1000.0) / frames_a as f64
    } else {
        0.0
    };
    let band = (frames_a.abs_diff(frames_b) + 10).max(frames_a.max(frames_b) / 5);
    let approx_cells = frames_a * (2 * band + 1).min(frames_b);
    let ns_per_cell = if approx_cells > 0 {
        (dtw_ms * 1_000_000.0) / approx_cells as f64
    } else {
        0.0
    };

    println!(
        "{name:<8} | frames=({frames_a}, {frames_b}) | extract={extract_ms:8.3} ms ({us_per_frame:6.2} us/frame) | dtw={dtw_ms:8.3} ms ({ns_per_cell:5.2} ns/cell) | sim={sim:.6}"
    );
}

fn main() {
    println!("=== lime-analyze acoustic benchmark (16 kHz) ===");
    bench_case("short20", 20.0, 5);
    bench_case("long60", 60.0, 3);
    bench_case("mono120", 120.0, 2);
}
