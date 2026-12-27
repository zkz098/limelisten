//! CLI 诊断与缓存子命令：analyze、assert、transcribe、chapters、limed 导入导出。

use super::streaming::{analyze, analyze_and_export_wav, transcribe, AnalysisCore};
use super::{
    asr_fingerprint, asr_params_fingerprint, assign_sentences_to_chapters, fmt_ms,
    print_chapter_tree,
};
use anyhow::{anyhow, Result};
use lime_analyze::{AnalyzeParams, Chime, GapKind};
use lime_core::{Chapter, ChapterLevel, LimedFile, LimedMeta};
use lime_store::Store;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub fn cmd_analyze(file: &str) -> Result<()> {
    let core = analyze(Path::new(file), |_m| {})?;
    println!("file: {file}");
    println!(
        "duration: {} ({:.1}s)  sr={} ch={}  digital_silence={}",
        fmt_ms(core.info.duration_ms),
        core.info.duration_ms as f64 / 1000.0,
        core.info.sample_rate,
        core.info.channels,
        core.structure.has_digital_silence
    );
    let n = |k: GapKind| core.structure.gaps.iter().filter(|g| g.kind == k).count();
    println!(
        "speech_islands: {}  gaps: {}  (material {} / question {} / sentence {})",
        core.structure.speech.len(),
        core.structure.gaps.len(),
        n(GapKind::Material),
        n(GapKind::Question),
        n(GapKind::Sentence)
    );
    println!(
        "chimes: {}（叮 2578Hz → 咚 2039Hz，Δ≈0.59s）",
        core.chimes.len()
    );
    for c in core.chimes.iter().take(40) {
        println!(
            "    叮咚 叮 {:>9} ({:6.1}dB) -> 咚 {:>9} ({:6.1}dB) conf={:.2}",
            fmt_ms(c.ding_ms),
            c.ding_db,
            fmt_ms(c.dong_ms),
            c.dong_db,
            c.confidence
        );
    }
    println!("章节:");
    print_chapter_tree(&core.chapters, usize::MAX);
    Ok(())
}

/// 自动断言（P0 验收口径，见 docs/PLAN.md §8）
pub fn cmd_assert(files: &[String]) -> Result<()> {
    let params = AnalyzeParams::default();
    let mut all = true;
    for f in files {
        let core = analyze(Path::new(f), |_| {})?;
        let rep = assertions(&core, &params);
        println!(
            "==== {} ====",
            Path::new(f)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        );
        for l in &rep.lines {
            println!("  {l}");
        }
        println!("  => {}", if rep.pass { "PASS" } else { "FAIL" });
        all &= rep.pass;
    }
    if !all {
        std::process::exit(1);
    }
    Ok(())
}

pub struct AssertReport {
    pub pass: bool,
    pub lines: Vec<String>,
}

pub fn assertions(core: &AnalysisCore, params: &AnalyzeParams) -> AssertReport {
    use lime_analyze::collect_boundaries;
    let bounds = collect_boundaries(&core.structure, &core.chimes, params);
    let mut lines = Vec::new();
    let mut pass = true;

    let mut a_ok = 0usize;
    for b in &bounds {
        let in_gap = core.structure.gaps.iter().any(|g| {
            g.kind != GapKind::Sentence
                && g.start_ms <= b.next_start_ms
                && g.end_ms >= b.next_start_ms
        });
        let near_chime = core
            .chimes
            .iter()
            .any(|c| (c.ding_ms as i64 - b.next_start_ms as i64).abs() <= 1500);
        if in_gap || near_chime {
            a_ok += 1;
        } else {
            lines.push(format!(
                "A FAIL: 边界 {} 既不在静音内也不靠叮咚",
                fmt_ms(b.next_start_ms)
            ));
        }
    }
    lines.push(format!(
        "A: 边界定位合理 {a_ok}/{}（要求 100%）",
        bounds.len()
    ));
    if a_ok != bounds.len() {
        pass = false;
    }

    let mats: Vec<&Chapter> = core
        .chapters
        .iter()
        .filter(|c| c.level == ChapterLevel::Material)
        .collect();
    let mut b_ok = true;
    for w in mats.windows(2) {
        if w[1].start_ms < w[0].end_ms {
            lines.push(format!(
                "B FAIL: 材料重叠 {} -> {}",
                fmt_ms(w[0].end_ms),
                fmt_ms(w[1].start_ms)
            ));
            b_ok = false;
            continue;
        }
        if w[1].start_ms > w[0].end_ms {
            let (a, b) = (w[0].end_ms, w[1].start_ms);
            let in_gap = core
                .structure
                .gaps
                .iter()
                .any(|g| g.kind != GapKind::Sentence && g.start_ms <= a && g.end_ms >= b);
            let has_chime = core
                .chimes
                .iter()
                .any(|c| c.ding_ms >= a && c.dong_ms <= b + 500);
            if !(in_gap || has_chime) {
                lines.push(format!(
                    "B FAIL: 材料间空隙不属于答题间隔/叮咚 {} – {}",
                    fmt_ms(a),
                    fmt_ms(b)
                ));
                b_ok = false;
            }
        }
    }
    if core.chapters.iter().any(|c| c.end_ms <= c.start_ms) {
        lines.push("B FAIL: 存在空章节".into());
        b_ok = false;
    }
    let covered = mats.first().map(|m| m.start_ms).unwrap_or(0)
        == core.structure.speech.first().map(|s| s.0).unwrap_or(0)
        && mats.last().map(|m| m.end_ms).unwrap_or(0)
            == core
                .structure
                .speech
                .last()
                .map(|s| s.1)
                .unwrap_or(core.info.duration_ms);
    lines.push(format!(
        "B: 不重叠+非空+覆盖语音首尾 {}",
        if covered && b_ok { "是" } else { "否" }
    ));
    pass &= b_ok && covered;

    let strong: Vec<&Chime> = core
        .chimes
        .iter()
        .filter(|c| c.confidence >= params.chime.min_confidence)
        .collect();
    let mut c_ok = 0usize;
    for ch in &strong {
        if bounds
            .iter()
            .any(|b| (b.next_start_ms as i64 - ch.ding_ms as i64).abs() <= 1500)
        {
            c_ok += 1;
        }
    }
    let rate = if strong.is_empty() {
        1.0
    } else {
        c_ok as f32 / strong.len() as f32
    };
    lines.push(format!(
        "C: 叮咚与边界重合 {c_ok}/{} = {:.0}%（要求 ≥80%）",
        strong.len(),
        rate * 100.0
    ));
    if rate < 0.8 {
        pass = false;
    }

    lines.push(format!(
        "汇总: 时长 {} / 材料 {} / 题 {} / 叮咚 {}（强 {}）",
        fmt_ms(core.info.duration_ms),
        mats.len(),
        core.chapters.len() - mats.len(),
        core.chimes.len(),
        strong.len()
    ));
    AssertReport { pass, lines }
}

/// 只跑 ASR 链路（不启 GUI）：打印前 N 句 + 吸附前后对比
pub fn cmd_transcribe(file: &str, show: usize) -> Result<()> {
    let mut core = analyze_and_export_wav(Path::new(file), |m| eprintln!("[analysis] {m}"))?;
    let t0 = std::time::Instant::now();
    let tr = transcribe(&core, Arc::new(AtomicBool::new(false)), |m, p| {
        eprintln!("[asr {:.0}%] {m}", p * 100.0)
    })?;
    println!(
        "转写完成：{} 原始词 → {} 吸附词 → {} 句，地标对数 {}，用时 {:?}",
        tr.raw_words.len(),
        tr.words.len(),
        tr.sentences.len(),
        tr.landmarks.len(),
        t0.elapsed()
    );
    if let Some(fp) = asr_fingerprint() {
        println!("转写管线指纹：{fp}");
    }
    println!("\n=== 地标诊断 ===");
    println!(
        "{}",
        lime_analyze::snap::landmark_diagnosis(&tr.raw_words, &core.structure, &core.chimes)
    );
    if !tr.landmarks.is_empty() {
        println!("\n=== 地标配对（念白 Text-N ↔ 叮咚）===");
        for (w, r) in tr.landmarks.iter().take(12) {
            println!("   whisper {:>9} ms  ↔  真实 {:>9} ms", w, r);
        }
    }
    println!("\n=== 吸附前 vs 吸附后（前 12 个词）===");
    for (raw, sn) in tr.raw_words.iter().zip(tr.words.iter()).take(12) {
        println!(
            "  {:>9} → {:>9} ms  {:.1}s→{:.1}s  {:?}",
            raw.start_ms,
            sn.start_ms,
            raw.start_ms as f64 / 1000.0,
            sn.start_ms as f64 / 1000.0,
            raw.text.trim()
        );
    }

    let mk = |m| lime_analyze::snap::snap_by_mode(&tr.raw_words, &core.structure, m);
    let by_index = mk(lime_analyze::snap::SnapMode::Index);
    let by_ratio = mk(lime_analyze::snap::SnapMode::Ratio);
    let by_affine = mk(lime_analyze::snap::SnapMode::Affine);
    let by_landmark = &tr.words;
    if let Some(f) = lime_analyze::snap::fit_affine(&tr.raw_words, &core.structure) {
        println!(
            "\n仿射拟合: t_real = {:.0} ms + {:.4} × t_whisper  （k→1 表示 Whisper 时间轴几乎无需拉伸）",
            f.a_ms, f.k
        );
    }
    println!("\n=== 吸附策略对比（只列带 text/one/two/three 的词）===");
    println!(
        "   {:>12} {:>8} {:>9} {:>9} {:>9} {:>9}   text",
        "raw(ms)", "(s)", "index", "ratio", "affine", "地标"
    );
    let mut shown = 0;
    for i in 0..tr.raw_words.len() {
        let raw = &tr.raw_words[i];
        let l = raw.text.to_ascii_lowercase();
        if !(l.contains("text") || l.contains("one") || l.contains("two") || l.contains("three")) {
            continue;
        }
        println!(
            "   {:>12} {:>8.1} {:>9} {:>9} {:>9} {:>9}   {}",
            raw.start_ms,
            raw.start_ms as f64 / 1000.0,
            by_index[i].start_ms,
            by_ratio[i].start_ms,
            by_affine[i].start_ms,
            by_landmark[i].start_ms,
            raw.text.trim()
        );
        shown += 1;
        if shown >= 14 {
            break;
        }
    }
    println!(
        "\n（本文件强叮咚时刻(ms)：{:?}）",
        core.chimes
            .iter()
            .filter(|c| c.confidence >= 0.35)
            .map(|c| c.ding_ms)
            .take(8)
            .collect::<Vec<_>>()
    );
    println!("\n=== 句子（前 {show} 句）===");
    let merged = lime_analyze::merge_repeated_materials_with(
        &core.chapters,
        &tr.sentences,
        &lime_analyze::RepeatParams::default(),
    );
    core.chapters = merged.chapters;
    if merged.merged > 0 {
        println!("（合并同材料重复朗读 {0} 处）", merged.merged);
    }
    let mut sentences = tr.sentences.clone();
    assign_sentences_to_chapters(&mut sentences, &core.chapters);
    for s in sentences.iter().take(show) {
        println!(
            "  [{:>9} – {:>9}]  chapter={:?}  {}",
            fmt_ms(s.start_ms),
            fmt_ms(s.end_ms),
            s.chapter,
            s.text
        );
    }
    Ok(())
}

/// `--chapters <音频>`：按左侧导航的读法（本地库 chapter 表）打印两级章节树。
pub fn cmd_chapters(file: &str) -> Result<()> {
    let path = std::fs::canonicalize(file).map_err(|e| anyhow!("找不到文件 {file}: {e}"))?;
    let full = path.to_string_lossy().to_string();
    let key = full.strip_prefix(r"\\?\").unwrap_or(&full).to_string();
    let db_path = crate::paths::data_dir().join("library.redb");
    if !db_path.is_file() {
        return Err(anyhow!(
            "本地库还不存在（{}）；先在 GUI 里打开一次该音频，或跑 --limed 生成缓存",
            db_path.display()
        ));
    }
    let store = Store::open(&db_path).map_err(|e| anyhow!("{e}"))?;
    let media_id = match store.get_media_by_path(&key).map_err(|e| anyhow!("{e}"))? {
        Some(m) => Some(m.id),
        None => {
            let name = path.file_name().map(|n| n.to_string_lossy().to_string());
            let all = store.list_media().map_err(|e| anyhow!("{e}"))?;
            all.into_iter()
                .filter(|m| name.as_deref().is_some_and(|n| m.filename == n))
                .max_by_key(|m| m.id)
                .map(|m| m.id)
        }
    };
    let media_id = media_id.ok_or_else(|| {
        anyhow!(
            "本地库还没有 {}：先在 GUI 里打开一次（会自动入库）",
            path.display()
        )
    })?;
    let chapters = store.load_chapters(media_id).map_err(|e| anyhow!("{e}"))?;

    println!("==== 本地库章节树: {} ====", path.display());
    println!("  库文件: {}", db_path.display());
    if chapters.is_empty() {
        println!("  尚无章节（需要先跑 ① 切分，或导入同名 .limed）");
        return Ok(());
    }
    print_chapter_tree(&chapters, usize::MAX);
    Ok(())
}

/// 预先完成切分和转译，并压缩保存为 .limed 缓存文件。
pub fn cmd_export_limed(file: &str) -> Result<PathBuf> {
    let path = Path::new(file);
    if !path.is_file() {
        return Err(anyhow!("音频文件不存在: {file}"));
    }
    println!("==== 开始预处理并打包 .limed 缓存: {} ====", path.display());
    let mut core = analyze_and_export_wav(path, |m| println!("  [切分] {m}"))?;

    let sentences = {
        println!("  正在执行 Whisper 逐词转写与时间戳吸附...");
        let tr = transcribe(&core, Arc::new(AtomicBool::new(false)), |m, p| {
            println!("    [转写进度 {:.0}%] {m}", p * 100.0);
        })?;
        let rep = lime_analyze::merge_repeated_materials_with(
            &core.chapters,
            &tr.sentences,
            &lime_analyze::RepeatParams::default(),
        );
        if rep.merged > 0 {
            println!("  合并同材料重复朗读：{} 处", rep.merged);
        }
        core.chapters = rep.chapters;
        let mut sents = tr.sentences;
        assign_sentences_to_chapters(&mut sents, &core.chapters);
        sents
    };

    let meta = LimedMeta {
        audio_filename: path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        duration_ms: core.info.duration_ms,
        sample_rate: core.info.sample_rate,
        channels: core.info.channels,
        file_size: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        version: 1,
        generator: format!("limelisten {}", env!("CARGO_PKG_VERSION")),
        asr_fp: asr_params_fingerprint().unwrap_or_default(),
    };

    let limed = LimedFile::new(
        meta,
        lime_core::normalize_chapters(&core.chapters),
        sentences,
    );
    let out_path = path.with_extension("limed");
    limed.save(&out_path)?;

    let size_bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("\n✅ 成功生成 .limed 缓存文件: {}", out_path.display());
    println!("  章节总数: {}", limed.chapters.len());
    println!("  字幕句数: {}", limed.sentences.len());
    println!(
        "  文件大小: {:.2} KB (zstd 压缩)",
        size_bytes as f64 / 1024.0
    );
    Ok(out_path)
}

/// 查看 .limed 缓存文件内容。
pub fn cmd_show_limed(file: &str) -> Result<()> {
    let path = Path::new(file);
    if !path.is_file() {
        return Err(anyhow!("文件不存在: {file}"));
    }
    let limed = LimedFile::load(path)?;
    let chapters = lime_core::normalize_chapters(&limed.chapters);
    println!("==== LIMED 缓存信息: {} ====", path.display());
    println!("  关联音频: {}", limed.meta.audio_filename);
    println!(
        "  音频时长: {} ({:.1}s)",
        fmt_ms(limed.meta.duration_ms),
        limed.meta.duration_ms as f64 / 1000.0
    );
    println!(
        "  采样参数: {} Hz | {} 声道",
        limed.meta.sample_rate, limed.meta.channels
    );
    println!("  原文件大小: {} 字节", limed.meta.file_size);
    println!("  生成工具: {}", limed.meta.generator);
    let fp_state = match asr_params_fingerprint() {
        None => "（未检测到转写指纹）".to_string(),
        Some(cur) if limed.meta.asr_fp == cur => "✓ 与当前转写参数一致".to_string(),
        Some(_) if limed.meta.asr_fp.is_empty() => {
            "✗ 旧格式/无指纹（字幕会失效，需重新转写）".to_string()
        }
        Some(_) => "✗ 与当前转写参数不一致（字幕会失效，需重新转写）".to_string(),
    };
    println!(
        "  字幕指纹: {fp_state}（{}）",
        if limed.meta.asr_fp.is_empty() {
            "空"
        } else {
            limed.meta.asr_fp.as_str()
        }
    );
    println!("\n[章节结构] 共 {} 节:", chapters.len());
    print_chapter_tree(&chapters, 15);
    println!("\n[字幕预览] 共 {} 句:", limed.sentences.len());
    for s in limed.sentences.iter().take(8) {
        println!(
            "  [{:>9} – {:>9}] {}",
            fmt_ms(s.start_ms),
            fmt_ms(s.end_ms),
            s.text
        );
    }
    if limed.sentences.len() > 8 {
        println!("  ... 以及其他 {} 句字幕", limed.sentences.len() - 8);
    }
    Ok(())
}
