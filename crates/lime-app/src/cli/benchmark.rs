//! Parakeet-TDT 转写性能测速（3:1 标准）与基准 15 秒 WAV 生成。

use super::streaming::dump_16k_wav;
use crate::paths;
use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug)]
enum BenchResult {
    Success { elapsed: f64, speedup: f64 },
    Missing,
    Error(String),
}

pub fn prepare_benchmark_wav(sample_path: Option<&str>) -> Result<(PathBuf, f64)> {
    let cache_dir = paths::data_dir().join("cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let bench_wav = cache_dir.join("benchmark_15s.16k.wav");

    let src = if let Some(p) = sample_path {
        PathBuf::from(p)
    } else {
        let candidates = [
            PathBuf::from("samples/训练2.mp3"),
            PathBuf::from("samples/训练1.mp3"),
            PathBuf::from("samples/听力音频1.mp3"),
            PathBuf::from("samples/9.2听力练习一.mp3"),
            PathBuf::from(".tools/clip2min.wav"),
        ];
        candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
            anyhow!(
                "请先打开任意一个音频文件后再开始测速（命令行可使用 `limelisten --bench <音频>` 指定样本）"
            )
        })?
    };

    let info = lime_audio::probe(&src)?;
    let mut dec = lime_audio::decode::Decoder::open(&src)?;
    let channels = dec.channels;
    let target_frames = (info.sample_rate as usize) * 15;
    let mut mono: Vec<f32> = Vec::with_capacity(target_frames);

    while mono.len() < target_frames {
        let Some(buf) = dec.next_packet()? else {
            break;
        };
        if channels <= 1 {
            let take = (target_frames - mono.len()).min(buf.len());
            mono.extend_from_slice(&buf[..take]);
        } else {
            for frame in buf.chunks(channels) {
                if mono.len() >= target_frames {
                    break;
                }
                mono.push(frame.iter().sum::<f32>() / channels as f32);
            }
        }
    }

    let actual_dur_s = mono.len() as f64 / info.sample_rate as f64;
    if actual_dur_s < 3.0 {
        return Err(anyhow!("样本音频过短（需至少 3 秒）: {actual_dur_s:.1}s"));
    }

    dump_16k_wav(&mono, info.sample_rate, &bench_wav)?;
    Ok((bench_wav, actual_dur_s))
}

fn run_single_model_bench(
    meta: &paths::ModelSpecMeta,
    test_wav: &Path,
    audio_dur_s: f64,
    threads: usize,
) -> (BenchResult, Option<String>) {
    println!(
        "---------------------------------------------------------------------------------------"
    );
    let Some(model_dir) = paths::find_model_by_spec(meta.spec) else {
        println!(">> 规格 [{}]: [未检测到模型目录，跳过]", meta.name);
        return (BenchResult::Missing, None);
    };
    let dir_name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(meta.dir_name)
        .to_string();
    println!(">> 正在测速 [{}] (目录: {dir_name})...", meta.name);

    let engine = lime_asr::ParakeetTdt::new(&model_dir).with_threads(threads);
    let start = std::time::Instant::now();
    match engine.transcribe_wav(test_wav, Arc::new(AtomicBool::new(false)), |_| {}) {
        Ok(_) => {
            let elapsed = start.elapsed().as_secs_f64();
            let speedup = audio_dur_s / elapsed.max(1e-6);
            let verdict = if speedup >= 10.0 {
                "★★★★★ 极速推荐 (远超 3:1)"
            } else if speedup >= 3.0 {
                "★★★☆☆ 达标推荐 (符合 3:1)"
            } else {
                "★☆☆☆☆ 偏慢 (低于 3:1 标准)"
            };
            println!("   耗时: {elapsed:.2}s | 转写倍速: {speedup:.1}x | 评定: {verdict}");
            (BenchResult::Success { elapsed, speedup }, Some(dir_name))
        }
        Err(e) => {
            let msg = e.to_string();
            println!("   ❌ 运行失败: {msg}");
            (BenchResult::Error(msg), Some(dir_name))
        }
    }
}

fn print_bench_summary(results: &[(&paths::ModelSpecMeta, BenchResult, Option<String>)]) {
    println!("\n================================== 测速评估汇总与推荐 ==================================");
    println!(
        "{:<14} {:<14} {:<24} {:<10} {:<10} {:<16}",
        "规格", "型号名称", "本地目录", "实测耗时", "转写倍速", "3:1标准判定"
    );
    println!(
        "----------------------------------------------------------------------------------------"
    );

    let mut best_spec = None;
    let mut best_speedup = 0.0f64;
    for (meta, res, dir_name) in results {
        let fname = dir_name.as_deref().unwrap_or("未找到");
        match res {
            BenchResult::Success { elapsed, speedup } => {
                let pass_str = if *speedup >= 3.0 {
                    "✅ 达标推荐"
                } else {
                    "⚠️ 偏慢"
                };
                println!(
                    "{:<14} {:<14} {:<24} {:<9.2}s {:<9.1}x {:<16}",
                    meta.spec, meta.name, fname, elapsed, speedup, pass_str
                );
                if *speedup >= 3.0 && best_spec.is_none() {
                    best_spec = Some((meta.spec, meta.name, *speedup));
                }
                best_speedup = best_speedup.max(*speedup);
            }
            BenchResult::Missing => println!(
                "{:<14} {:<14} {:<24} {:<10} {:<10} {:<16}",
                meta.spec, meta.name, fname, "--", "--", "[未下载]"
            ),
            BenchResult::Error(e) => println!(
                "{:<14} {:<14} {:<24} {:<10} {:<10} {:<16}",
                meta.spec, meta.name, fname, "Error", "--", e
            ),
        }
    }

    println!(
        "----------------------------------------------------------------------------------------"
    );
    println!("【硬件适配最终建议】:");
    if let Some((spec, label, speedup)) = best_spec {
        println!("👉 推荐规格: [{label}] (代号: {spec})");
        println!("   本机转写倍速可达 {speedup:.1}x（含模型加载），处理 15 分钟听力体验极佳！");
    } else if best_speedup > 0.0 {
        println!(
            "👉 本机测得的最高倍速为 {best_speedup:.1}x（包含冷启动加载耗时，长音频均摊后更快）。"
        );
    } else {
        println!(
            "👉 未检测到可正常运行的 Parakeet-TDT 模型，请在「系统设置 → 模型与测速」一键下载。"
        );
    }
    println!("========================================================================================\n");
}

pub fn cmd_benchmark(sample_path: Option<&str>) -> Result<()> {
    println!("========================== Parakeet-TDT 转写性能测速 (3:1 标准) ==========================");
    lime_asr::check_vc_redist_x64()
        .map_err(|m| anyhow!("{m}。请访问 {} 下载安装后重试。", lime_asr::VC_REDIST_URL))?;
    println!("正在准备 15 秒基准测试音频...");
    let (test_wav, audio_dur_s) = prepare_benchmark_wav(sample_path)?;
    println!(
        "基准音频准备完毕: {} (时长: {:.1}s)",
        test_wav.display(),
        audio_dur_s
    );
    println!(
        "推理引擎: 内置 Parakeet-TDT (ONNX Runtime CPU, 线程数: {})",
        lime_asr::default_threads()
    );
    println!("判定标准: 3:1 标准 (倍速比 S >= 3.0x)\n");

    let threads = lime_asr::default_threads();
    let mut results = Vec::new();
    for meta in paths::MODEL_SPECS {
        let (res, name) = run_single_model_bench(meta, &test_wav, audio_dur_s, threads);
        results.push((meta, res, name));
    }
    print_bench_summary(&results);
    Ok(())
}
