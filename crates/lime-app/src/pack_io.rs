//! `.limepack` 单文件便携课程包的应用层读写、导出与 CLI 命令。

use crate::{cli, paths, MainWindow};
use anyhow::Result;
use lime_audio::AudioInfo;
use lime_core::{
    find_matching_limed, is_pack_path, Chapter, LimePack, LimedFile, LimedMeta, MaterialExercise,
    PackManifest, Sentence,
};
use std::path::{Path, PathBuf};

/// 构建统一的 `LimedMeta`（同时供 `.limed` 与 `.limepack` 复用）。
pub fn build_limed_meta(path: &Path, info: AudioInfo) -> LimedMeta {
    LimedMeta {
        audio_filename: path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        duration_ms: info.duration_ms,
        sample_rate: info.sample_rate,
        channels: info.channels,
        file_size: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        version: 1,
        generator: format!("limelisten {}", env!("CARGO_PKG_VERSION")),
        asr_fp: cli::asr_params_fingerprint().unwrap_or_default(),
    }
}

/// 加载与当前路径匹配的 `LimedFile`：
/// - 若是 `.limepack`，直接从课包读取内嵌的 `data/track.limed`，并在存在内嵌 `.limeword` 时自动释放到 `models/tts/`；
/// - 否则按既有规则查找同目录匹配的 `.limed`。
pub fn load_cached_limed(
    ui: &MainWindow,
    path: &Path,
    duration_ms: u64,
    file_size: Option<u64>,
) -> Option<LimedFile> {
    if is_pack_path(path) {
        let inspected = LimePack::inspect(path).ok()?;
        if inspected.manifest.has_limeword {
            let _ = sync_embedded_limeword(path);
        }
        crate::tts::refresh_tts_ui(ui);
        return Some(inspected.limed);
    }
    find_matching_limed(path, duration_ms, file_size).map(|(_, limed)| limed)
}

/// GUI「保存工程」交互封装（在 `.limepack` 上原地更新，普通音频保存同目录 `.limed`）。
pub fn save_project_ui(
    ui: &MainWindow,
    path: Option<PathBuf>,
    info: Option<AudioInfo>,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) {
    let Some(path) = path else {
        ui.set_status("未打开音频".into());
        return;
    };
    let Some(info) = info else {
        ui.set_status("无可保存数据".into());
        return;
    };
    if chapters.is_empty() && sentences.is_empty() && exercises.is_empty() {
        ui.set_status("无可保存数据".into());
        return;
    }
    match save_project(&path, info, chapters, sentences, exercises) {
        Ok(target) => ui.set_status(
            format!(
                "已保存 {}",
                target.file_name().unwrap_or_default().to_string_lossy()
            )
            .into(),
        ),
        Err(e) => ui.set_status(format!("保存失败: {e}").into()),
    }
}

/// GUI「导出便携课包」交互封装。
pub fn export_pack_ui(
    ui: &MainWindow,
    path: Option<PathBuf>,
    info: Option<AudioInfo>,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) {
    let Some(path) = path else {
        ui.set_status("未打开音频".into());
        return;
    };
    let Some(info) = info else {
        ui.set_status("无可打包数据".into());
        return;
    };
    if chapters.is_empty() && sentences.is_empty() && exercises.is_empty() {
        ui.set_status("无可打包数据".into());
        return;
    }
    let default_name = path
        .with_extension("limepack")
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "course.limepack".into());
    let Some(out_path) = rfd::FileDialog::new()
        .set_file_name(&default_name)
        .add_filter("LimeListen 便携课程包", &["limepack"])
        .save_file()
    else {
        return;
    };
    match export_pack(&path, &out_path, info, chapters, sentences, exercises) {
        Ok(manifest) => {
            let mb = std::fs::metadata(&out_path)
                .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let lw_tag = if manifest.has_limeword {
                " · 含词库"
            } else {
                ""
            };
            ui.set_status(
                format!(
                    "已导出课包 {} ({:.1} MB{})",
                    out_path.file_name().unwrap_or_default().to_string_lossy(),
                    mb,
                    lw_tag
                )
                .into(),
            );
        }
        Err(e) => ui.set_status(format!("导出课包失败: {e}").into()),
    }
}

/// 若 `.limepack` 内嵌了 `.limeword`，将其落盘到 `models/tts/`（同名同大小则跳过），
/// 让无 ONNX 运行时的教室一体机打开课包即可直接单词带读。
fn sync_embedded_limeword(pack_path: &Path) -> Result<()> {
    let Some(bytes) = LimePack::read_limeword(pack_path)? else {
        return Ok(());
    };
    let stem = pack_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("course");
    let dst = paths::tts_models_dir().join(format!("{stem}.limeword"));
    let unchanged = std::fs::metadata(&dst)
        .map(|m| m.len() == bytes.len() as u64)
        .unwrap_or(false);
    if !unchanged {
        std::fs::write(&dst, &bytes)?;
    }
    Ok(())
}

/// 查找与当前音频配套的 `.limeword`（优先同目录同名，其次 `models/tts/<stem>.limeword`）。
pub fn find_matching_limeword(audio_path: &Path) -> Option<PathBuf> {
    let sibling = audio_path.with_extension("limeword");
    if sibling.is_file() {
        return Some(sibling);
    }
    let stem = audio_path.file_stem()?.to_str()?;
    let in_tts_dir = paths::tts_models_dir().join(format!("{stem}.limeword"));
    in_tts_dir.is_file().then_some(in_tts_dir)
}

/// 保存当前工程：若打开的是 `.limepack` 则原地更新课包，否则保存同目录 `.limed`。
pub fn save_project(
    path: &Path,
    info: AudioInfo,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) -> Result<PathBuf> {
    let meta = build_limed_meta(path, info);
    let limed = LimedFile::new(meta, chapters, sentences).with_exercises(exercises);
    if is_pack_path(path) {
        LimePack::update_limed(path, path, &limed)?;
        return Ok(path.to_path_buf());
    }
    let target = path.with_extension("limed");
    limed.save(&target)?;
    Ok(target)
}

/// 导出为单文件便携课程包 `.limepack`（自动附带同名 `.limeword`，若存在）。
pub fn export_pack(
    src_path: &Path,
    out_path: &Path,
    info: AudioInfo,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) -> Result<PackManifest> {
    let meta = build_limed_meta(src_path, info);
    let limed = LimedFile::new(meta, chapters, sentences).with_exercises(exercises);
    if is_pack_path(src_path) {
        return Ok(LimePack::update_limed(src_path, out_path, &limed)?);
    }
    let lw = find_matching_limeword(src_path);
    Ok(LimePack::create(out_path, src_path, &limed, lw.as_deref())?)
}

/// CLI: `limelisten --pack <音频> [--out <输出.limepack>]`
pub fn cmd_export_pack(audio_file: &str, out_opt: Option<&str>) -> Result<PathBuf> {
    let audio_path = Path::new(audio_file);
    if !audio_path.is_file() {
        anyhow::bail!("音频文件不存在: {audio_file}");
    }
    let info = lime_audio::probe(audio_path)?;
    let size = std::fs::metadata(audio_path)?.len();

    let limed = if let Some((_, existing)) =
        find_matching_limed(audio_path, info.duration_ms, Some(size))
    {
        println!(
            "复用已有 .limed 缓存（{} 章节 / {} 句字幕 / {} 组试题）",
            existing.chapters.len(),
            existing.sentences.len(),
            existing.exercises.len(),
        );
        existing
    } else {
        let limed_path = cli::cmd_export_limed(audio_file)?;
        LimedFile::load(&limed_path)?
    };

    let out_path = out_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| audio_path.with_extension("limepack"));
    let lw = find_matching_limeword(audio_path);
    let manifest = LimePack::create(&out_path, audio_path, &limed, lw.as_deref())?;

    println!("\n✅ 已生成单文件便携课程包: {}", out_path.display());
    println!(
        "  音频条目: {} ({:.2} MB, Stored 零落盘直读)",
        manifest.audio_entry,
        manifest.audio_size as f64 / (1024.0 * 1024.0),
    );
    println!(
        "  章节: {} | 字幕: {} 句 | 试题: {} 组 | 内嵌词库: {}",
        limed.chapters.len(),
        limed.sentences.len(),
        limed.exercises.len(),
        if manifest.has_limeword { "是" } else { "否" },
    );
    Ok(out_path)
}

/// CLI: `limelisten --show-pack <课包.limepack>`
pub fn cmd_show_pack(pack_file: &str) -> Result<()> {
    let path = Path::new(pack_file);
    let inspected = LimePack::inspect(path)?;
    let m = &inspected.manifest;
    let l = &inspected.limed;
    println!("==== .limepack 课程包信息: {} ====", path.display());
    println!("  格式版本: v{}", m.schema_version);
    println!("  课程标题: {}", m.title);
    println!(
        "  音频条目: {} ({:.2} MB, 偏移 {}, {})",
        inspected.audio.entry_name,
        inspected.audio.len as f64 / (1024.0 * 1024.0),
        inspected.audio.offset,
        if inspected.audio.compressed {
            "压缩·需解压回退"
        } else {
            "Stored·零落盘直读"
        }
    );
    println!(
        "  音频规格: {} | {} Hz | {} ch",
        cli::fmt_ms(m.duration_ms),
        m.sample_rate,
        m.channels
    );
    println!("  生成工具: {}", m.generator);
    println!(
        "  内含数据: {} 章节 | {} 句字幕 | {} 组试题 | 内嵌词库: {}",
        l.chapters.len(),
        l.sentences.len(),
        l.exercises.len(),
        if m.has_limeword { "是" } else { "否" }
    );
    Ok(())
}
