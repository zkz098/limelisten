use super::*;
use lime_analyze::{detect_structure, AnalyzeParams};

/// 流式导出 16 kHz 转写输入：采样率/时长正确（内存不随音频时长增长）。
#[test]
fn export_16k_wav_streaming() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let src = dir.join(format!("lime_export_src_{pid}.wav"));
    let dst = dir.join(format!("lime_export_dst_{pid}.wav"));
    let rate = 48_000u32;
    let secs = 3u32;
    let tone: Vec<f32> = (0..rate * secs)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin())
        .collect();
    lime_audio::render::write_wav(&src, &tone, 1, rate).expect("write src");

    export_16k_wav(&src, &dst).expect("export");
    let info = lime_audio::probe(&dst).expect("probe dst");
    assert_eq!(info.sample_rate, 16_000);
    assert_eq!(info.channels, 1);
    assert!(
        (info.duration_ms as i64 - secs as i64 * 1000).abs() < 20,
        "duration {} ms",
        info.duration_ms
    );

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&dst);
}

/// 切分时顺手写出的 16 kHz WAV 必须完整、格式正确（转写阶段直接复用）。
#[test]
fn streaming_analysis_exports_valid_16k_wav() {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("lime_export_analyze_{}.wav", std::process::id()));
    let sr = 48_000u32;
    let x: Vec<f32> = (0..sr as usize * 2)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();
    lime_audio::render::write_wav(&src, &x, 1, sr).expect("write src");
    let wav = wav_16k_path(&src);
    let _ = std::fs::remove_file(&wav);

    let _core = analyze_and_export_wav(&src, |_| {}).expect("analyze");
    assert!(wav.is_file(), "应生成 16k 转写缓存");
    let info = lime_audio::probe(&wav).expect("probe 16k");
    assert_eq!(info.sample_rate, 16_000);
    assert_eq!(info.channels, 1);
    assert!((info.duration_ms as i64 - 2_000).abs() < 50);

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&wav);
}

/// 流式分析必须与「整段解码 + 包络 + 叮咚」的旧路径得到同样的结构与章节。
#[test]
fn streaming_analysis_matches_full_decode() {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("lime_stream_analyze_{}.wav", std::process::id()));
    let sr = 48_000u32;
    let mut x = vec![0.0f32; sr as usize * 4];
    for (i, v) in x.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        if (0.5..1.5).contains(&t) || (2.5..3.8).contains(&t) {
            *v = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
    }
    lime_audio::render::write_wav(&src, &x, 1, sr).expect("write src");

    let core = analyze(&src, |_| {}).expect("streaming analyze");

    let info = lime_audio::probe(&src).unwrap();
    let mut dec = lime_audio::decode::Decoder::open(&src).unwrap();
    let mut mono = Vec::new();
    while let Some(buf) = dec.next_packet().unwrap() {
        mono.extend_from_slice(buf);
    }
    let params = AnalyzeParams::default();
    let env = lime_analyze::energy_envelope(&mono, info.sample_rate, &params);
    let mut expected = detect_structure(&env, info.sample_rate, &params);
    expected.has_digital_silence =
        !lime_analyze::digital_silence_spans(&mono, info.sample_rate, 500).is_empty();
    assert!(expected.has_digital_silence, "测试素材应包含数字静音");

    assert_eq!(core.structure.speech, expected.speech);
    assert_eq!(core.structure.gaps, expected.gaps);
    assert_eq!(core.structure.duration_ms, expected.duration_ms);
    assert!(core.structure.has_digital_silence);

    let chimes = lime_analyze::detect_chimes(&mono, info.sample_rate, &params.chime);
    assert_eq!(core.chimes, chimes);
    assert_eq!(
        core.chapters,
        lime_analyze::build_chapters(&expected, &[], &chimes, &params)
    );

    let _ = std::fs::remove_file(&src);
}
