//! Whisper 转写性能测速（3:1 标准）与基准 15 秒 WAV 生成。

use super::streaming::dump_16k_wav;
use crate::paths;
use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};

#[derive(Debug)]
enum BenchResult {
    Success { elapsed: f64, speedup: f64 },
    Timeout,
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

fn spawn_whisper_bench(
    exe: &Path,
    model_path: &Path,
    test_wav: &Path,
    out_base: &Path,
    threads: usize,
) -> Result<std::process::Child> {
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(test_wav)
        .arg("-l")
        .arg("en")
        .arg("-t")
        .arg(threads.to_string())
        .arg("-oj")
        .arg("-ml")
        .arg("1")
        .arg("-sow")
        .arg("-mc")
        .arg("0")
        .arg("-pp")
        .arg("-of")
        .arg(out_base)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000 | 0x0000_4000);
    }
    cmd.spawn()
        .map_err(|e| anyhow!("spawn whisper failed: {e}"))
}

fn format_exit_error(status: std::process::ExitStatus) -> String {
    #[cfg(windows)]
    if let Some(code) = status.code() {
        if lime_asr::is_dll_load_error(code) {
            return "缺少 VC++ 运行库 (x64)，请安装 vc_redist.x64.exe".into();
        }
    }
    format!("whisper exit code: {status}")
}

fn run_single_model_bench(
    exe: &Path,
    spec: &str,
    label: &str,
    test_wav: &Path,
    audio_dur_s: f64,
    threads: usize,
) -> Result<(BenchResult, Option<String>)> {
    println!(
        "---------------------------------------------------------------------------------------"
    );
    let Some(model_path) = paths::find_model_by_spec(spec) else {
        println!(">> 规格 [{label}]: [未检测到模型文件，跳过]");
        return Ok((BenchResult::Missing, None));
    };
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(spec)
        .to_string();
    println!(">> 正在测速 [{label}] (模型: {model_name})...");

    let out_base = paths::cache_dir().join(format!("bench_{spec}"));
    let start = std::time::Instant::now();
    let mut child = spawn_whisper_bench(exe, &model_path, test_wav, &out_base, threads)?;

    let outcome = loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                let elapsed = start.elapsed().as_secs_f64();
                let speedup = audio_dur_s / elapsed;
                let verdict = if speedup >= 10.0 {
                    "★★★★★ 极速推荐 (远超 3:1)"
                } else if speedup >= 3.0 {
                    "★★★☆☆ 达标推荐 (符合 3:1)"
                } else {
                    "★☆☆☆☆ 不建议 (低于 3:1 标准，转译偏慢)"
                };
                println!("   耗时: {elapsed:.2}s | 转写倍速: {speedup:.1}x | 评定: {verdict}");
                break BenchResult::Success { elapsed, speedup };
            }
            Ok(Some(status)) => {
                let msg = format_exit_error(status);
                println!("   ❌ 运行失败: {msg}");
                break BenchResult::Error(msg);
            }
            Ok(None) if start.elapsed().as_secs_f64() > audio_dur_s => {
                let _ = child.kill();
                let _ = child.wait();
                println!(
                    "   ⚠️ 耗时超过音频时长 ({:.1}s)！RTF > 1.0 (慢于原声播放)，触发超时熔断并主动终止！",
                    audio_dur_s
                );
                break BenchResult::Timeout;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => {
                let msg = e.to_string();
                println!("   ❌ 运行失败: {msg}");
                break BenchResult::Error(msg);
            }
        }
    };
    Ok((outcome, Some(model_name)))
}

fn print_bench_summary(results: &[(&str, &str, BenchResult, Option<String>)]) {
    println!("\n================================== 测速评估汇总与推荐 ==================================");
    println!(
        "{:<8} {:<18} {:<24} {:<10} {:<10} {:<16}",
        "规格", "型号名称", "本地文件", "实测耗时", "转写倍速", "3:1标准判定"
    );
    println!(
        "----------------------------------------------------------------------------------------"
    );

    let mut best_spec = None;
    let mut best_speedup = 0.0f64;
    for (spec, label, res, model_name) in results {
        let fname = model_name.as_deref().unwrap_or("未找到");
        match res {
            BenchResult::Success { elapsed, speedup } => {
                let pass_str = if *speedup >= 3.0 {
                    "✅ 达标推荐"
                } else {
                    "⚠️ 不建议"
                };
                println!(
                    "{:<8} {:<18} {:<24} {:<9.2}s {:<9.1}x {:<16}",
                    spec, label, fname, elapsed, speedup, pass_str
                );
                if *speedup >= 3.0 && best_spec.is_none() {
                    best_spec = Some((*spec, *label, *speedup));
                }
                best_speedup = best_speedup.max(*speedup);
            }
            BenchResult::Timeout => println!(
                "{:<8} {:<18} {:<24} {:<10} {:<10} {:<16}",
                spec, label, fname, "> 15.0s", "< 1.0x", "❌ 超时熔断"
            ),
            BenchResult::Missing => println!(
                "{:<8} {:<18} {:<24} {:<10} {:<10} {:<16}",
                spec, label, fname, "--", "--", "[未下载]"
            ),
            BenchResult::Error(e) => println!(
                "{:<8} {:<18} {:<24} {:<10} {:<10} {:<16}",
                spec, label, fname, "Error", "--", e
            ),
        }
    }

    println!(
        "----------------------------------------------------------------------------------------"
    );
    println!("【硬件适配最终建议】:");
    if let Some((spec, label, speedup)) = best_spec {
        println!("👉 推荐规格: [{label}] (代号: {spec})");
        println!(
            "   本机转写倍速可达 {speedup:.1}x（远快于 3:1 标准），处理 15 分钟听力仅需约 {:.1} 秒，体验极佳！",
            900.0 / speedup
        );
    } else if best_speedup > 0.0 {
        println!("👉 本机测得的最高倍速仅为 {best_speedup:.1}x（未达到 3:1 标准要求）。");
        println!("   建议：由于转写耗时较长，建议使用更轻量的 base/tiny 模型，或配合预生成的 .limed 缓存文件。");
    } else {
        println!("👉 未检测到可正常运行的模型，或当前环境速度过慢已全部熔断。");
        println!("   建议：请检查模型文件与运行环境，或直接加载 .limed 缓存。");
    }
    println!("========================================================================================\n");
}

pub fn cmd_benchmark(sample_path: Option<&str>) -> Result<()> {
    println!("============================= Whisper 转写性能测速 (3:1 标准) =============================");
    println!("正在准备 15 秒基准测试音频...");
    let (test_wav, audio_dur_s) = prepare_benchmark_wav(sample_path)?;
    println!(
        "基准音频准备完毕: {} (时长: {:.1}s)",
        test_wav.display(),
        audio_dur_s
    );
    let exe = paths::find_whisper_exe().ok_or_else(|| {
        anyhow!("找不到 whisper-cli.exe（请放置在 tools/whisper/ 或 .tools/ 目录）")
    })?;
    println!("Whisper 引擎: {}", exe.display());
    println!(
        "判定标准: 3:1 标准 (3 分钟音频需 1 分钟以内完成, 即倍速比 S >= 3.0x, 15s 耗时 <= 5.0s)"
    );
    println!(
        "超时熔断: 若转写耗时 > {:.1}s (RTF > 1.0, 慢于原声播放), 将主动终止并跳至下一规格\n",
        audio_dur_s
    );

    let models = [
        ("turbo", "Turbo (large-v3)"),
        ("small", "Small (.en)"),
        ("base", "Base (.en)"),
        ("tiny", "Tiny (.en)"),
    ];
    let threads = lime_asr::default_threads();
    let mut results = Vec::new();
    for (spec, label) in &models {
        let (res, name) =
            run_single_model_bench(&exe, spec, label, &test_wav, audio_dur_s, threads)?;
        results.push((*spec, *label, res, name));
    }
    print_bench_summary(&results);
    Ok(())
}
