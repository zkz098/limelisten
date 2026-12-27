//! `.limepack` 单轨/多轨创建、原地更新与原子写盘。

use super::reader::read_manifest_from_archive;
use super::{
    default_generator, unix_now_secs, LimePack, PackAudioSource, PackManifest, PackTrackInput,
    PackTrackMeta, LIMED_ENTRY, LIMEWORD_ENTRY, MANIFEST_ENTRY, PACK_SCHEMA_VERSION,
};
use crate::{Error, LimedFile, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

impl LimePack {
    /// 将单条音频、`.limed` 数据和可选的 `.limeword` 词库打包为单文件 `.limepack`。
    pub fn create(
        out_path: &Path,
        audio_path: &Path,
        limed: &LimedFile,
        limeword_path: Option<&Path>,
    ) -> Result<PackManifest> {
        let audio_meta = std::fs::metadata(audio_path)
            .map_err(|e| Error::Io(format!("读取音频元信息失败 {}: {e}", audio_path.display())))?;
        let audio_ext = normalized_audio_ext(audio_path);
        let audio_entry = format!("audio/track.{audio_ext}");
        let audio_filename = audio_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("track.{audio_ext}"));
        let title = audio_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| audio_filename.clone());

        let has_limeword = limeword_path.is_some_and(|p| p.is_file());
        let track = PackTrackMeta {
            id: "01".into(),
            title: title.clone(),
            audio_entry: audio_entry.clone(),
            limed_entry: LIMED_ENTRY.into(),
            audio_filename: audio_filename.clone(),
            audio_ext: audio_ext.clone(),
            audio_size: audio_meta.len(),
            duration_ms: limed.meta.duration_ms,
            sample_rate: limed.meta.sample_rate,
            channels: limed.meta.channels,
            chapter_count: limed.chapters.len(),
            sentence_count: limed.sentences.len(),
            exercise_count: limed.exercises.len(),
        };
        let manifest = PackManifest {
            schema_version: PACK_SCHEMA_VERSION,
            title,
            audio_entry,
            audio_filename,
            audio_ext,
            audio_size: audio_meta.len(),
            duration_ms: limed.meta.duration_ms,
            sample_rate: limed.meta.sample_rate,
            channels: limed.meta.channels,
            has_limeword,
            created_at: unix_now_secs(),
            generator: limed.meta.generator.clone(),
            tracks: vec![track],
        };

        let tmp_path = temp_sibling_path(out_path);
        ensure_parent_dir(out_path)?;

        let write_res = write_new_pack(
            &tmp_path,
            &manifest,
            limed,
            audio_path,
            if has_limeword { limeword_path } else { None },
        );
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        replace_file_atomic(&tmp_path, out_path)?;
        Ok(manifest)
    }

    /// 将多组「音频 + `.limed`（章节/字幕/试题）」打包为单个多轨合集 `.limepack`（v2）。
    pub fn create_multi(
        out_path: &Path,
        pack_title: Option<&str>,
        items: &[PackTrackInput<'_>],
        limeword_path: Option<&Path>,
    ) -> Result<PackManifest> {
        if items.is_empty() {
            return Err(Error::Pack("至少需要一条音频才能打包课程包".into()));
        }

        let mut used_ids = HashSet::new();
        let mut tracks = Vec::with_capacity(items.len());
        let mut resolved_sources: Vec<ResolvedAudioSource> = Vec::with_capacity(items.len());

        for (idx, item) in items.iter().enumerate() {
            let raw_id = item
                .id
                .as_deref()
                .map(sanitize_track_id)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{:02}", idx + 1));
            let id = make_unique_id(&raw_id, &mut used_ids);

            let src_info = resolve_audio_source(&item.audio)?;
            let title = item
                .title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| src_info.default_title.clone());

            let audio_entry = format!("tracks/{id}/audio.{}", src_info.ext);
            let limed_entry = format!("tracks/{id}/track.limed");
            tracks.push(PackTrackMeta {
                id,
                title,
                audio_entry,
                limed_entry,
                audio_filename: src_info.filename.clone(),
                audio_ext: src_info.ext.clone(),
                audio_size: src_info.size,
                duration_ms: item.limed.meta.duration_ms.max(src_info.duration_ms),
                sample_rate: if item.limed.meta.sample_rate > 0 {
                    item.limed.meta.sample_rate
                } else {
                    src_info.sample_rate
                },
                channels: if item.limed.meta.channels > 0 {
                    item.limed.meta.channels
                } else {
                    src_info.channels
                },
                chapter_count: item.limed.chapters.len(),
                sentence_count: item.limed.sentences.len(),
                exercise_count: item.limed.exercises.len(),
            });
            resolved_sources.push(src_info);
        }

        let first = &tracks[0];
        let title = pack_title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                out_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| first.title.clone());
        let generator = items
            .iter()
            .find_map(|it| {
                (!it.limed.meta.generator.is_empty()).then(|| it.limed.meta.generator.clone())
            })
            .unwrap_or_else(default_generator);
        let has_limeword = limeword_path.is_some_and(|p| p.is_file());

        let manifest = PackManifest {
            schema_version: PACK_SCHEMA_VERSION,
            title,
            audio_entry: first.audio_entry.clone(),
            audio_filename: first.audio_filename.clone(),
            audio_ext: first.audio_ext.clone(),
            audio_size: first.audio_size,
            duration_ms: first.duration_ms,
            sample_rate: first.sample_rate,
            channels: first.channels,
            has_limeword,
            created_at: unix_now_secs(),
            generator,
            tracks,
        };

        let tmp_path = temp_sibling_path(out_path);
        ensure_parent_dir(out_path)?;

        let write_res = write_multi_pack(
            &tmp_path,
            &manifest,
            items,
            &resolved_sources,
            if has_limeword { limeword_path } else { None },
        );
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        replace_file_atomic(&tmp_path, out_path)?;
        Ok(manifest)
    }

    /// 原地或另存更新已有 `.limepack` 内默认轨（第 1 轨）的 `.limed`。
    pub fn update_limed(
        src_pack: &Path,
        dst_pack: &Path,
        limed: &LimedFile,
    ) -> Result<PackManifest> {
        Self::update_track_limed(src_pack, dst_pack, None, limed)
    }

    /// 原地或另存更新已有 `.limepack` 内指定轨的 `.limed`（章节/字幕/试题）。
    pub fn update_track_limed(
        src_pack: &Path,
        dst_pack: &Path,
        track_id: Option<&str>,
        limed: &LimedFile,
    ) -> Result<PackManifest> {
        let src_file = File::open(src_pack)
            .map_err(|e| Error::Io(format!("打开源课包失败 {}: {e}", src_pack.display())))?;
        let mut archive = ZipArchive::new(src_file)
            .map_err(|e| Error::Pack(format!("解析源课包 ZIP 失败: {e}")))?;

        let mut manifest = read_manifest_from_archive(&mut archive)?;
        let mut tracks = manifest.resolved_tracks();
        let target_idx = match track_id {
            None => 0,
            Some(id) => tracks
                .iter()
                .position(|t| t.id == id)
                .ok_or_else(|| Error::Pack(format!("源课包缺少目标轨: {id}")))?,
        };

        if let Some(t) = tracks.get_mut(target_idx) {
            t.duration_ms = limed.meta.duration_ms.max(t.duration_ms);
            t.chapter_count = limed.chapters.len();
            t.sentence_count = limed.sentences.len();
            t.exercise_count = limed.exercises.len();
        }
        if target_idx == 0 {
            manifest.duration_ms = limed.meta.duration_ms.max(manifest.duration_ms);
        }
        manifest.created_at = unix_now_secs();
        if !limed.meta.generator.is_empty() {
            manifest.generator = limed.meta.generator.clone();
        }
        if !manifest.tracks.is_empty() || tracks.len() > 1 {
            manifest.tracks = tracks.clone();
        }

        let target_limed_entry = tracks[target_idx].limed_entry.clone();
        let tmp_path = temp_sibling_path(dst_pack);
        ensure_parent_dir(dst_pack)?;

        let write_res = write_updated_pack(
            &tmp_path,
            &mut archive,
            &manifest,
            &tracks,
            &target_limed_entry,
            limed,
        );
        drop(archive);
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        replace_file_atomic(&tmp_path, dst_pack)?;
        Ok(manifest)
    }
}

struct ResolvedAudioSource {
    filename: String,
    default_title: String,
    ext: String,
    size: u64,
    duration_ms: u64,
    sample_rate: u32,
    channels: u16,
    kind: ResolvedAudioKind,
}

enum ResolvedAudioKind {
    File(PathBuf),
    PackEntry {
        pack_path: PathBuf,
        entry_name: String,
    },
}

fn resolve_audio_source(src: &PackAudioSource<'_>) -> Result<ResolvedAudioSource> {
    match src {
        PackAudioSource::File(audio_path) => {
            let meta = std::fs::metadata(audio_path).map_err(|e| {
                Error::Io(format!("读取音频元信息失败 {}: {e}", audio_path.display()))
            })?;
            let ext = normalized_audio_ext(audio_path);
            let filename = audio_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("track.{ext}"));
            let default_title = audio_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| filename.clone());
            Ok(ResolvedAudioSource {
                filename,
                default_title,
                ext,
                size: meta.len(),
                duration_ms: 0,
                sample_rate: 0,
                channels: 0,
                kind: ResolvedAudioKind::File(audio_path.to_path_buf()),
            })
        }
        PackAudioSource::PackEntry {
            pack_path,
            track_id,
        } => {
            let manifest = LimePack::inspect_manifest(pack_path)?;
            let track = manifest.find_track(track_id.as_deref())?;
            Ok(ResolvedAudioSource {
                filename: track.audio_filename,
                default_title: track.title,
                ext: track.audio_ext,
                size: track.audio_size,
                duration_ms: track.duration_ms,
                sample_rate: track.sample_rate,
                channels: track.channels,
                kind: ResolvedAudioKind::PackEntry {
                    pack_path: pack_path.to_path_buf(),
                    entry_name: track.audio_entry,
                },
            })
        }
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Error::Io(format!("创建输出目录失败: {e}")))?;
        }
    }
    Ok(())
}

fn write_new_pack(
    tmp_path: &Path,
    manifest: &PackManifest,
    limed: &LimedFile,
    audio_path: &Path,
    limeword_path: Option<&Path>,
) -> Result<()> {
    let out = File::create(tmp_path)
        .map_err(|e| Error::Io(format!("创建临时课包失败 {}: {e}", tmp_path.display())))?;
    let mut writer = ZipWriter::new(out);
    write_manifest(&mut writer, manifest)?;
    write_limed_entry(&mut writer, LIMED_ENTRY, limed)?;

    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    writer
        .start_file(&manifest.audio_entry, stored)
        .map_err(|e| Error::Pack(format!("写入音频条目头失败: {e}")))?;
    let mut audio_file = File::open(audio_path)
        .map_err(|e| Error::Io(format!("打开音频失败 {}: {e}", audio_path.display())))?;
    std::io::copy(&mut audio_file, &mut writer)
        .map_err(|e| Error::Io(format!("写入音频流失败: {e}")))?;

    if let Some(lw_path) = limeword_path {
        writer
            .start_file(LIMEWORD_ENTRY, stored)
            .map_err(|e| Error::Pack(format!("写入词库条目头失败: {e}")))?;
        let mut lw_file = File::open(lw_path)
            .map_err(|e| Error::Io(format!("打开词库失败 {}: {e}", lw_path.display())))?;
        std::io::copy(&mut lw_file, &mut writer)
            .map_err(|e| Error::Io(format!("写入词库流失败: {e}")))?;
    }

    writer
        .finish()
        .map_err(|e| Error::Pack(format!("完成课包写入失败: {e}")))?;
    Ok(())
}

fn write_multi_pack(
    tmp_path: &Path,
    manifest: &PackManifest,
    items: &[PackTrackInput<'_>],
    sources: &[ResolvedAudioSource],
    limeword_path: Option<&Path>,
) -> Result<()> {
    let out = File::create(tmp_path)
        .map_err(|e| Error::Io(format!("创建临时课包失败 {}: {e}", tmp_path.display())))?;
    let mut writer = ZipWriter::new(out);
    write_manifest(&mut writer, manifest)?;

    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for ((track, item), src) in manifest.tracks.iter().zip(items.iter()).zip(sources.iter()) {
        write_limed_entry(&mut writer, &track.limed_entry, item.limed)?;
        writer
            .start_file(&track.audio_entry, stored)
            .map_err(|e| Error::Pack(format!("写入音频条目头失败 {}: {e}", track.audio_entry)))?;
        copy_audio_source(&mut writer, &src.kind)?;
    }

    if let Some(lw_path) = limeword_path {
        writer
            .start_file(LIMEWORD_ENTRY, stored)
            .map_err(|e| Error::Pack(format!("写入词库条目头失败: {e}")))?;
        let mut lw_file = File::open(lw_path)
            .map_err(|e| Error::Io(format!("打开词库失败 {}: {e}", lw_path.display())))?;
        std::io::copy(&mut lw_file, &mut writer)
            .map_err(|e| Error::Io(format!("写入词库流失败: {e}")))?;
    }

    writer
        .finish()
        .map_err(|e| Error::Pack(format!("完成多轨课包写入失败: {e}")))?;
    Ok(())
}

fn copy_audio_source(writer: &mut ZipWriter<File>, kind: &ResolvedAudioKind) -> Result<()> {
    match kind {
        ResolvedAudioKind::File(audio_path) => {
            let mut audio_file = File::open(audio_path)
                .map_err(|e| Error::Io(format!("打开音频失败 {}: {e}", audio_path.display())))?;
            std::io::copy(&mut audio_file, writer)
                .map_err(|e| Error::Io(format!("写入音频流失败: {e}")))?;
        }
        ResolvedAudioKind::PackEntry {
            pack_path,
            entry_name,
        } => {
            let pf = File::open(pack_path)
                .map_err(|e| Error::Io(format!("打开源课包失败 {}: {e}", pack_path.display())))?;
            let mut src_archive =
                ZipArchive::new(pf).map_err(|e| Error::Pack(format!("解析源课包失败: {e}")))?;
            let mut entry = src_archive
                .by_name(entry_name)
                .map_err(|e| Error::Pack(format!("源课包缺少音频条目 {entry_name}: {e}")))?;
            std::io::copy(&mut entry, writer)
                .map_err(|e| Error::Io(format!("拷贝源课包音频流失败: {e}")))?;
        }
    }
    Ok(())
}

fn write_updated_pack(
    tmp_path: &Path,
    archive: &mut ZipArchive<File>,
    manifest: &PackManifest,
    tracks: &[PackTrackMeta],
    target_limed_entry: &str,
    limed: &LimedFile,
) -> Result<()> {
    let out = File::create(tmp_path)
        .map_err(|e| Error::Io(format!("创建临时课包失败 {}: {e}", tmp_path.display())))?;
    let mut writer = ZipWriter::new(out);
    write_manifest(&mut writer, manifest)?;

    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for track in tracks {
        if track.limed_entry == target_limed_entry {
            write_limed_entry(&mut writer, &track.limed_entry, limed)?;
        } else {
            let mut old_limed = archive.by_name(&track.limed_entry).map_err(|e| {
                Error::Pack(format!("源课包缺少 limed 条目 {}: {e}", track.limed_entry))
            })?;
            writer
                .start_file(&track.limed_entry, stored)
                .map_err(|e| Error::Pack(format!("写入 limed 头失败: {e}")))?;
            std::io::copy(&mut old_limed, &mut writer)
                .map_err(|e| Error::Io(format!("拷贝 limed 流失败: {e}")))?;
        }

        let mut audio_entry = archive
            .by_name(&track.audio_entry)
            .map_err(|e| Error::Pack(format!("源课包缺少音频条目 {}: {e}", track.audio_entry)))?;
        writer
            .start_file(&track.audio_entry, stored)
            .map_err(|e| Error::Pack(format!("写入音频条目头失败: {e}")))?;
        std::io::copy(&mut audio_entry, &mut writer)
            .map_err(|e| Error::Io(format!("拷贝音频流失败: {e}")))?;
    }

    if let Ok(mut lw_entry) = archive.by_name(LIMEWORD_ENTRY) {
        writer
            .start_file(LIMEWORD_ENTRY, stored)
            .map_err(|e| Error::Pack(format!("写入词库条目头失败: {e}")))?;
        std::io::copy(&mut lw_entry, &mut writer)
            .map_err(|e| Error::Io(format!("拷贝词库流失败: {e}")))?;
    }

    writer
        .finish()
        .map_err(|e| Error::Pack(format!("完成课包更新失败: {e}")))?;
    Ok(())
}

fn write_manifest(writer: &mut ZipWriter<File>, manifest: &PackManifest) -> Result<()> {
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let manifest_bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|e| Error::Pack(format!("序列化 manifest 失败: {e}")))?;
    writer
        .start_file(MANIFEST_ENTRY, deflated)
        .map_err(|e| Error::Pack(format!("写入 manifest 头失败: {e}")))?;
    writer
        .write_all(&manifest_bytes)
        .map_err(|e| Error::Io(format!("写入 manifest 失败: {e}")))?;
    Ok(())
}

fn write_limed_entry(
    writer: &mut ZipWriter<File>,
    entry_name: &str,
    limed: &LimedFile,
) -> Result<()> {
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let limed_bytes = limed.encode()?;
    writer
        .start_file(entry_name, stored)
        .map_err(|e| Error::Pack(format!("写入 limed 头失败: {e}")))?;
    writer
        .write_all(&limed_bytes)
        .map_err(|e| Error::Io(format!("写入 limed 失败: {e}")))?;
    Ok(())
}

fn sanitize_track_id(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect()
}

fn make_unique_id(base: &str, used: &mut HashSet<String>) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{base}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

fn normalized_audio_ext(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or_else(|| "mp3".into())
}

fn temp_sibling_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let name = target
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "course.limepack".into());
    target.with_file_name(format!(".{name}.tmp.{pid}"))
}

fn replace_file_atomic(tmp_path: &Path, dst_path: &Path) -> Result<()> {
    match std::fs::rename(tmp_path, dst_path) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            if dst_path.exists() {
                std::fs::remove_file(dst_path).map_err(|e| {
                    let _ = std::fs::remove_file(tmp_path);
                    Error::Io(format!("替换旧课包失败: {e}"))
                })?;
                std::fs::rename(tmp_path, dst_path).map_err(|e| {
                    let _ = std::fs::remove_file(tmp_path);
                    Error::Io(format!("重命名临时课包失败: {e}"))
                })
            } else {
                let _ = std::fs::remove_file(tmp_path);
                Err(Error::Io(format!("重命名临时课包失败: {first_err}")))
            }
        }
    }
}
