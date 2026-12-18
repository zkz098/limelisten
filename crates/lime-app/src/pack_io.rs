//! `.limepack` 单文件便携课程包（单轨与多轨合集）的应用层读写、导出与 CLI 命令。

use crate::{cli, paths, MainWindow};
use anyhow::Result;
use lime_audio::AudioInfo;
use lime_core::{
    find_matching_limed, format_pack_track_path, is_pack_or_track_path, is_pack_path,
    split_pack_track_path, Chapter, LimePack, LimedFile, LimedMeta, MaterialExercise,
    PackAudioSource, PackManifest, PackTrackInput, Sentence,
};
use lime_store::Store;
use std::path::{Path, PathBuf};

/// 构建统一的 `LimedMeta`（同时供 `.limed` 与 `.limepack` 复用）。
pub fn build_limed_meta(path: &Path, info: AudioInfo) -> LimedMeta {
    let (real_path, _) = split_pack_track_path(path);
    LimedMeta {
        audio_filename: real_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        duration_ms: info.duration_ms,
        sample_rate: info.sample_rate,
        channels: info.channels,
        file_size: std::fs::metadata(&real_path).map(|m| m.len()).unwrap_or(0),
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
/// - 若是 `.limepack` 或 `<pack>#<track_id>`，直接从课包读取对应轨的 `.limed`，并在存在内嵌 `.limeword` 时自动释放到 `models/tts/`；
/// - 否则按既有规则查找同目录匹配的 `.limed`。
pub fn load_cached_limed(
    ui: &MainWindow,
    path: &Path,
    duration_ms: u64,
    file_size: Option<u64>,
) -> Option<LimedFile> {
    let (base_path, track_id) = split_pack_track_path(path);
    if is_pack_path(&base_path) {
        let inspected = LimePack::inspect_track(&base_path, track_id.as_deref()).ok()?;
        if inspected.manifest.has_limeword {
            let _ = sync_embedded_limeword(&base_path);
        }
        crate::tts::refresh_tts_ui(ui);
        return Some(inspected.limed);
    }
    find_matching_limed(path, duration_ms, file_size).map(|(_, limed)| limed)
}

/// GUI「保存工程」交互封装（在 `.limepack` 上原地更新对应轨，普通音频保存同目录 `.limed`）。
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
    let (base_path, _) = split_pack_track_path(&path);
    let default_name = base_path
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

/// GUI「导出合集课包（多音频 + 题目）」交互封装。
///
/// 允许一次选择多个音频或已有 `.limepack`，优先复用本地数据库中的章节/字幕/试题，
/// 其次复用同目录 `.limed`，合并打包为单个多轨 `.limepack`。
pub fn export_multi_pack_ui(ui: &MainWindow, store: &Store) {
    let Some(picked) = rfd::FileDialog::new()
        .set_title("选择要打包进合集的音频或课包（可多选）")
        .add_filter(
            "音频 / 课包",
            &[
                "mp3", "wav", "flac", "ogg", "m4a", "aac", "opus", "limepack",
            ],
        )
        .pick_files()
    else {
        return;
    };
    if picked.is_empty() {
        return;
    }

    let default_name = if picked.len() == 1 {
        picked[0]
            .with_extension("limepack")
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "bundle.limepack".into())
    } else {
        "合集课包.limepack".into()
    };
    let Some(out_path) = rfd::FileDialog::new()
        .set_title("保存合集课程包")
        .set_file_name(&default_name)
        .add_filter("LimeListen 便携课程包", &["limepack"])
        .save_file()
    else {
        return;
    };

    match export_multi_pack(&picked, &out_path, Some(store)) {
        Ok(manifest) => {
            let mb = std::fs::metadata(&out_path)
                .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let total_ex: usize = manifest.tracks.iter().map(|t| t.exercise_count).sum();
            ui.set_status(
                format!(
                    "已导出合集课包 {}（{} 轨 · {} 组试题 · {:.1} MB）",
                    out_path.file_name().unwrap_or_default().to_string_lossy(),
                    manifest.tracks.len(),
                    total_ex,
                    mb
                )
                .into(),
            );
        }
        Err(e) => ui.set_status(format!("导出合集课包失败: {e}").into()),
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

/// 保存当前工程：若打开的是 `.limepack`（或其中某轨）则原地更新对应轨，否则保存同目录 `.limed`。
pub fn save_project(
    path: &Path,
    info: AudioInfo,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) -> Result<PathBuf> {
    let meta = build_limed_meta(path, info);
    let limed = LimedFile::new(meta, chapters, sentences).with_exercises(exercises);
    let (base_path, track_id) = split_pack_track_path(path);
    if is_pack_path(&base_path) {
        LimePack::update_track_limed(&base_path, &base_path, track_id.as_deref(), &limed)?;
        return Ok(base_path);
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
    let (base_path, track_id) = split_pack_track_path(src_path);
    if is_pack_path(&base_path) {
        return Ok(LimePack::update_track_limed(
            &base_path,
            out_path,
            track_id.as_deref(),
            &limed,
        )?);
    }
    let lw = find_matching_limeword(src_path);
    Ok(LimePack::create(out_path, src_path, &limed, lw.as_deref())?)
}

/// 将多个音频/课包文件合并导出为多轨 `.limepack`。
pub fn export_multi_pack(
    inputs: &[PathBuf],
    out_path: &Path,
    store: Option<&Store>,
) -> Result<PackManifest> {
    if inputs.is_empty() {
        anyhow::bail!("请至少提供一个音频或课包文件");
    }

    struct OwnedTrack {
        title: Option<String>,
        pack_path: PathBuf,
        track_id: Option<String>,
        is_pack: bool,
        limed: LimedFile,
    }

    let mut owned: Vec<OwnedTrack> = Vec::new();
    let mut first_lw: Option<PathBuf> = None;

    for raw in inputs {
        let (base_path, explicit_track) = split_pack_track_path(raw);
        if is_pack_path(&base_path) {
            let manifest = LimePack::inspect_manifest(&base_path)?;
            let tracks = if let Some(tid) = explicit_track {
                vec![manifest.find_track(Some(&tid))?]
            } else {
                manifest.resolved_tracks()
            };
            for tr in tracks {
                let virtual_path = format_pack_track_path(&base_path, &tr.id);
                let limed = load_limed_from_store_or_pack(&virtual_path, &base_path, &tr.id, store)?;
                owned.push(OwnedTrack {
                    title: Some(tr.title),
                    pack_path: base_path.clone(),
                    track_id: Some(tr.id),
                    is_pack: true,
                    limed,
                });
            }
            continue;
        }

        if !raw.is_file() {
            anyhow::bail!("音频文件不存在: {}", raw.display());
        }
        if first_lw.is_none() {
            first_lw = find_matching_limeword(raw);
        }
        let info = lime_audio::probe(raw)?;
        let size = std::fs::metadata(raw)?.len();
        let limed = load_limed_from_store_or_disk(raw, info, size, store)?;
        let title = raw
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty());
        owned.push(OwnedTrack {
            title,
            pack_path: raw.clone(),
            track_id: None,
            is_pack: false,
            limed,
        });
    }

    let track_inputs: Vec<PackTrackInput<'_>> = owned
        .iter()
        .map(|o| PackTrackInput {
            id: None,
            title: o.title.clone(),
            audio: if o.is_pack {
                PackAudioSource::PackEntry {
                    pack_path: o.pack_path.as_path(),
                    track_id: o.track_id.clone(),
                }
            } else {
                PackAudioSource::File(o.pack_path.as_path())
            },
            limed: &o.limed,
        })
        .collect();

    Ok(LimePack::create_multi(
        out_path,
        None,
        &track_inputs,
        first_lw.as_deref(),
    )?)
}

fn load_limed_from_store_or_pack(
    virtual_path: &Path,
    pack_path: &Path,
    track_id: &str,
    store: Option<&Store>,
) -> Result<LimedFile> {
    let mut inspected = LimePack::inspect_track(pack_path, Some(track_id))?;
    if let Some(st) = store {
        if let Ok(Some(media)) = st.get_media_by_path(&virtual_path.to_string_lossy()) {
            let chapters = st.load_chapters(media.id).unwrap_or_default();
            let sentences = st.load_sentences(media.id).unwrap_or_default();
            let exercises = st.load_exercises(media.id).unwrap_or_default();
            if !chapters.is_empty() {
                inspected.limed.chapters = chapters;
            }
            if !sentences.is_empty() {
                inspected.limed.sentences = sentences;
            }
            if !exercises.is_empty() {
                inspected.limed.exercises = exercises;
            }
        }
    }
    Ok(inspected.limed)
}

fn load_limed_from_store_or_disk(
    audio_path: &Path,
    info: AudioInfo,
    size: u64,
    store: Option<&Store>,
) -> Result<LimedFile> {
    let disk_limed = find_matching_limed(audio_path, info.duration_ms, Some(size)).map(|(_, l)| l);
    if let Some(st) = store {
        if let Ok(Some(media)) = st.get_media_by_path(&audio_path.to_string_lossy()) {
            let chapters = st.load_chapters(media.id).unwrap_or_default();
            let sentences = st.load_sentences(media.id).unwrap_or_default();
            let exercises = st.load_exercises(media.id).unwrap_or_default();
            if !chapters.is_empty() || !sentences.is_empty() || !exercises.is_empty() {
                let mut limed = disk_limed.unwrap_or_else(|| {
                    LimedFile::new(build_limed_meta(audio_path, info), vec![], vec![])
                });
                if !chapters.is_empty() {
                    limed.chapters = chapters;
                }
                if !sentences.is_empty() {
                    limed.sentences = sentences;
                }
                if !exercises.is_empty() {
                    limed.exercises = exercises;
                }
                return Ok(limed);
            }
        }
    }
    if let Some(existing) = disk_limed {
        return Ok(existing);
    }
    Ok(LimedFile::new(
        build_limed_meta(audio_path, info),
        vec![],
        vec![],
    ))
}

/// CLI: `limelisten --pack <音频> [输出.limepack]`（单轨快捷）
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

/// CLI: `limelisten --pack <音频1> <音频2>... [--out <输出.limepack>]`
pub fn cmd_export_pack_args(raw_args: &[String]) -> Result<PathBuf> {
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut out_opt: Option<String> = None;

    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--out" | "-o" => {
                let v = raw_args
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--out 缺少输出路径参数"))?;
                out_opt = Some(v.clone());
                i += 2;
            }
            s => {
                inputs.push(PathBuf::from(s));
                i += 1;
            }
        }
    }

    // 兼容旧用法：limelisten --pack <音频> <输出.limepack>
    if out_opt.is_none() && inputs.len() == 2 && is_pack_path(&inputs[1]) && !inputs[1].is_file() {
        let out = inputs.pop().unwrap();
        out_opt = Some(out.to_string_lossy().to_string());
    }

    if inputs.is_empty() {
        anyhow::bail!("用法: limelisten --pack <音频1> [音频2...] [--out <输出.limepack>]");
    }

    if inputs.len() == 1 && !is_pack_or_track_path(&inputs[0]) {
        return cmd_export_pack(&inputs[0].to_string_lossy(), out_opt.as_deref());
    }

    // 多轨打包：若某裸音频没有 .limed，先自动切分转写生成缓存，确保每轨都有完整数据
    for p in &inputs {
        if !is_pack_or_track_path(p) && p.is_file() {
            let info = lime_audio::probe(p)?;
            let size = std::fs::metadata(p)?.len();
            if find_matching_limed(p, info.duration_ms, Some(size)).is_none() {
                let _ = cli::cmd_export_limed(&p.to_string_lossy())?;
            }
        }
    }

    let out_path = out_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("bundle.limepack"));
    let manifest = export_multi_pack(&inputs, &out_path, None)?;

    println!(
        "\n✅ 已生成多轨合集课程包: {}（共 {} 轨）",
        out_path.display(),
        manifest.tracks.len()
    );
    for t in &manifest.tracks {
        println!(
            "  [{}] {} | {} | {:.2} MB | {} 章节 / {} 句字幕 / {} 组试题",
            t.id,
            t.title,
            cli::fmt_ms(t.duration_ms),
            t.audio_size as f64 / (1024.0 * 1024.0),
            t.chapter_count,
            t.sentence_count,
            t.exercise_count,
        );
    }
    Ok(out_path)
}

/// CLI: `limelisten --show-pack <课包.limepack>`
pub fn cmd_show_pack(pack_file: &str) -> Result<()> {
    let path = Path::new(pack_file);
    let manifest = LimePack::inspect_manifest(path)?;
    let tracks = manifest.resolved_tracks();
    println!("==== .limepack 课程包信息: {} ====", path.display());
    println!("  格式版本: v{}", manifest.schema_version);
    println!("  课程标题: {}", manifest.title);
    println!(
        "  轨数: {} | 生成工具: {} | 内嵌词库: {}",
        tracks.len(),
        manifest.generator,
        if manifest.has_limeword { "是" } else { "否" }
    );

    for t in &tracks {
        let inspected = LimePack::inspect_track(path, Some(&t.id))?;
        let l = &inspected.limed;
        println!(
            "\n  ── 轨 [{}] {} ──",
            t.id, t.title
        );
        println!(
            "    音频条目: {} ({:.2} MB, 偏移 {}, {})",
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
            "    音频规格: {} | {} Hz | {} ch",
            cli::fmt_ms(t.duration_ms),
            t.sample_rate,
            t.channels
        );
        println!(
            "    内含数据: {} 章节 | {} 句字幕 | {} 组试题",
            l.chapters.len(),
            l.sentences.len(),
            l.exercises.len(),
        );
    }
    Ok(())
}
