//! `.limepack` 单文件便携课程包格式规范与编解码（支持单轨 v1 与多轨合集 v2）。
//!
//! 采用标准 ZIP 容器，兼顾随机快读元数据、音频零落盘直读与未来附件扩展：
//! - 单轨布局：
//!   - `manifest.json`（Deflated）：课程包清单（版本、标题、音频定位与元信息）
//!   - `data/track.limed`（Stored，内部已 zstd 压缩）：章节、字幕、试题与转写指纹
//!   - `audio/track.<ext>`（Stored，不压缩）：原始音频字节流，支持按 `(offset, len)` 切片直读
//!   - `optional/words.limeword`（可选，Stored）：预推理离线单词带读语音包
//! - 多轨合集布局（v2，包含多个「音频 + 题目/章节/字幕」组合）：
//!   - `manifest.json`（Deflated）：含 `tracks: Vec<PackTrackMeta>`
//!   - `tracks/<id>/audio.<ext>`（Stored，不压缩）：各轨原始音频，支持零落盘切片直读
//!   - `tracks/<id>/track.limed`（Stored，内部已 zstd 压缩）：各轨章节、字幕、试题
//!   - `optional/words.limeword`（可选，Stored）：包级共享离线词库

use crate::{Error, LimedFile, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const PACK_EXTENSION: &str = "limepack";
pub const PACK_SCHEMA_VERSION_V1: u32 = 1;
pub const PACK_SCHEMA_VERSION: u32 = 2;
pub const MANIFEST_ENTRY: &str = "manifest.json";
pub const LIMED_ENTRY: &str = "data/track.limed";
pub const LIMEWORD_ENTRY: &str = "optional/words.limeword";

const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_LIMED_ENTRY_BYTES: usize = 64 * 1024 * 1024;
const MAX_LIMEWORD_ENTRY_BYTES: usize = 256 * 1024 * 1024;
const MAX_AUDIO_ENTRY_BYTES: usize = 512 * 1024 * 1024;

/// 多轨课程包中的单条「音频 + 题目/章节/字幕」组合元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackTrackMeta {
    /// 轨唯一标识（如 `"01"`、`"02"`），用于路径定位 `<pack>#<id>`。
    pub id: String,
    /// 展示标题（如 `"训练1"`、`"2025年真题套1"`）。
    pub title: String,
    /// ZIP 内音频条目路径（如 `"tracks/01/audio.mp3"` 或单轨 `"audio/track.mp3"`）。
    pub audio_entry: String,
    /// ZIP 内 `.limed` 条目路径（如 `"tracks/01/track.limed"` 或单轨 `"data/track.limed"`）。
    pub limed_entry: String,
    pub audio_filename: String,
    pub audio_ext: String,
    pub audio_size: u64,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(default)]
    pub chapter_count: usize,
    #[serde(default)]
    pub sentence_count: usize,
    #[serde(default)]
    pub exercise_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackManifest {
    pub schema_version: u32,
    pub title: String,
    #[serde(default)]
    pub audio_entry: String,
    #[serde(default)]
    pub audio_filename: String,
    #[serde(default)]
    pub audio_ext: String,
    #[serde(default)]
    pub audio_size: u64,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub sample_rate: u32,
    #[serde(default)]
    pub channels: u16,
    #[serde(default)]
    pub has_limeword: bool,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default = "default_generator")]
    pub generator: String,
    /// v2 多轨列表；v1 课包为空，读取时通过 `resolved_tracks()` 自动归一化。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tracks: Vec<PackTrackMeta>,
}

impl PackManifest {
    /// 返回规范化的轨列表（v1 单轨课包自动合成 1 条 `PackTrackMeta`）。
    pub fn resolved_tracks(&self) -> Vec<PackTrackMeta> {
        if !self.tracks.is_empty() {
            return self.tracks.clone();
        }
        vec![PackTrackMeta {
            id: "01".into(),
            title: self.title.clone(),
            audio_entry: self.audio_entry.clone(),
            limed_entry: LIMED_ENTRY.into(),
            audio_filename: self.audio_filename.clone(),
            audio_ext: self.audio_ext.clone(),
            audio_size: self.audio_size,
            duration_ms: self.duration_ms,
            sample_rate: self.sample_rate,
            channels: self.channels,
            chapter_count: 0,
            sentence_count: 0,
            exercise_count: 0,
        }]
    }

    /// 是否包含多个音频+题目组合。
    pub fn is_multi_track(&self) -> bool {
        self.tracks.len() > 1
    }

    /// 按可选 `track_id` 解析目标轨；`None` 返回第 1 轨。
    pub fn find_track(&self, track_id: Option<&str>) -> Result<PackTrackMeta> {
        let tracks = self.resolved_tracks();
        if tracks.is_empty() {
            return Err(Error::Pack("课包不包含任何音频轨".into()));
        }
        match track_id {
            None => Ok(tracks[0].clone()),
            Some(id) => tracks
                .into_iter()
                .find(|t| t.id == id)
                .ok_or_else(|| Error::Pack(format!("课包中未找到音频轨: {id}"))),
        }
    }
}

fn default_generator() -> String {
    "limelisten".into()
}

/// 打包多轨课包时的单轨音频来源。
#[derive(Debug, Clone)]
pub enum PackAudioSource<'a> {
    /// 磁盘上的裸音频文件。
    File(&'a Path),
    /// 已有 `.limepack` 课包内的某条音频（零重编码流式拷贝）。
    PackEntry {
        pack_path: &'a Path,
        track_id: Option<String>,
    },
}

/// 打包多轨课包时的单轨输入（音频源 + 对应 `.limed` 数据）。
#[derive(Debug, Clone)]
pub struct PackTrackInput<'a> {
    /// 可选自定义轨 ID；留空自动按 `"01"`、`"02"`... 编号。
    pub id: Option<String>,
    /// 可选展示标题；留空取源文件名或源轨标题。
    pub title: Option<String>,
    pub audio: PackAudioSource<'a>,
    pub limed: &'a LimedFile,
}

/// 课程包内音频条目的字节切片定位信息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackAudioSlice {
    pub entry_name: String,
    pub offset: u64,
    pub len: u64,
    pub ext: String,
    /// 若外部工具重压缩了 ZIP，导致音频条目不是 `Stored`，此项为 `true`（调用方需走解压回退）。
    pub compressed: bool,
}

/// 解析 `.limepack` 指定轨后得到的完整元数据视图（不加载音频体到内存）。
#[derive(Debug, Clone, PartialEq)]
pub struct PackInspection {
    pub manifest: PackManifest,
    pub track: PackTrackMeta,
    pub limed: LimedFile,
    pub audio: PackAudioSlice,
}

/// 判断路径本身是否为 `.limepack` 文件（不含 `#track_id` 后缀）。
pub fn is_pack_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(PACK_EXTENSION))
}

/// 拆分虚拟课包轨路径：`<pack_path>#<track_id>` -> `(pack_path, Some(track_id))`。
///
/// 仅当 `#` 之前的部分以 `.limepack` 结尾且 `#` 之后非空时才视作课包轨定位符，
/// 避免误伤文件名中带有 `#` 的普通音频文件。
pub fn split_pack_track_path(path: &Path) -> (PathBuf, Option<String>) {
    if let Some(raw) = path.to_str() {
        if let Some((prefix, suffix)) = raw.rsplit_once('#') {
            if !suffix.is_empty() && is_pack_path(Path::new(prefix)) {
                return (PathBuf::from(prefix), Some(suffix.to_string()));
            }
        }
    }
    (path.to_path_buf(), None)
}

/// 构造指向 `.limepack` 内指定轨的虚拟定位路径：`<pack_path>#<track_id>`。
pub fn format_pack_track_path(pack_path: &Path, track_id: &str) -> PathBuf {
    let mut s = pack_path.as_os_str().to_os_string();
    s.push("#");
    s.push(track_id);
    PathBuf::from(s)
}

/// 判断路径是否为 `.limepack` 或其虚拟轨定位路径（`<pack>#<track_id>`）。
pub fn is_pack_or_track_path(path: &Path) -> bool {
    let (base, _) = split_pack_track_path(path);
    is_pack_path(&base)
}

pub struct LimePack;

impl LimePack {
    /// 将单条音频、`.limed` 数据和可选的 `.limeword` 词库打包为单文件 `.limepack`。
    ///
    /// 先写入同目录临时文件，再原子重命名覆盖目标，防止中途中断损坏已有文件。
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
    ///
    /// 支持混合打包裸音频文件与已有 `.limepack` 中的音频轨（零重编码流式拷贝）。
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

    /// 原地或另存更新已有 `.limepack` 内指定轨的 `.limed`（章节/字幕/试题），
    /// 保留所有轨的原始音频流、其余轨的 `.limed` 与可选 `.limeword` 不做重编码。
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

    /// 快速读取课包清单（仅解压 `manifest.json`，不读取音频与 `.limed`）。
    pub fn inspect_manifest(path: &Path) -> Result<PackManifest> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        read_manifest_from_archive(&mut archive)
    }

    /// 快速定位课包内默认轨（第 1 轨）的音频切片。
    pub fn inspect_audio_slice(path: &Path) -> Result<PackAudioSlice> {
        Self::inspect_track_audio_slice(path, None)
    }

    /// 快速定位课包内指定轨的音频切片（仅读 `manifest.json` 与 ZIP 目录，不解压字幕与音频）。
    pub fn inspect_track_audio_slice(
        path: &Path,
        track_id: Option<&str>,
    ) -> Result<PackAudioSlice> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let manifest = read_manifest_from_archive(&mut archive)?;
        let track = manifest.find_track(track_id)?;
        locate_audio_slice(&mut archive, &track.audio_entry, &track.audio_ext)
    }

    /// 完整读取课包默认轨（第 1 轨）的清单、`.limed` 数据与音频切片定位。
    pub fn inspect(path: &Path) -> Result<PackInspection> {
        Self::inspect_track(path, None)
    }

    /// 完整读取课包指定轨的清单、`.limed` 数据与音频切片定位（不将音频读入内存）。
    pub fn inspect_track(path: &Path, track_id: Option<&str>) -> Result<PackInspection> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let manifest = read_manifest_from_archive(&mut archive)?;
        let track = manifest.find_track(track_id)?;
        let limed = read_limed_from_archive(&mut archive, &track.limed_entry)?;
        let audio = locate_audio_slice(&mut archive, &track.audio_entry, &track.audio_ext)?;
        Ok(PackInspection {
            manifest,
            track,
            limed,
            audio,
        })
    }

    /// 读取被外部工具压缩的音频条目字节（仅在 `PackAudioSlice::compressed == true` 时兜底使用）。
    pub fn read_audio_bytes(path: &Path, entry_name: &str) -> Result<Vec<u8>> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let mut entry = archive
            .by_name(entry_name)
            .map_err(|e| Error::Pack(format!("课包缺少音频条目 {entry_name}: {e}")))?;
        read_zip_entry_bounded(&mut entry, MAX_AUDIO_ENTRY_BYTES, "课包音频")
    }

    /// 读取可选内嵌的 `.limeword` 词库原始字节。
    pub fn read_limeword(path: &Path) -> Result<Option<Vec<u8>>> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let mut entry = match archive.by_name(LIMEWORD_ENTRY) {
            Ok(e) => e,
            Err(zip::result::ZipError::FileNotFound) => return Ok(None),
            Err(e) => return Err(Error::Pack(format!("读取内嵌词库失败: {e}"))),
        };
        let buf = read_zip_entry_bounded(&mut entry, MAX_LIMEWORD_ENTRY_BYTES, "内嵌词库")?;
        Ok(Some(buf))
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
        match &src.kind {
            ResolvedAudioKind::File(audio_path) => {
                let mut audio_file = File::open(audio_path).map_err(|e| {
                    Error::Io(format!("打开音频失败 {}: {e}", audio_path.display()))
                })?;
                std::io::copy(&mut audio_file, &mut writer)
                    .map_err(|e| Error::Io(format!("写入音频流失败: {e}")))?;
            }
            ResolvedAudioKind::PackEntry {
                pack_path,
                entry_name,
            } => {
                let pf = File::open(pack_path).map_err(|e| {
                    Error::Io(format!("打开源课包失败 {}: {e}", pack_path.display()))
                })?;
                let mut src_archive =
                    ZipArchive::new(pf).map_err(|e| Error::Pack(format!("解析源课包失败: {e}")))?;
                let mut entry = src_archive
                    .by_name(entry_name)
                    .map_err(|e| Error::Pack(format!("源课包缺少音频条目 {entry_name}: {e}")))?;
                std::io::copy(&mut entry, &mut writer)
                    .map_err(|e| Error::Io(format!("拷贝源课包音频流失败: {e}")))?;
            }
        }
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

fn read_zip_entry_bounded(
    entry: &mut zip::read::ZipFile<'_, File>,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let cap = entry.size().min(max_bytes as u64).min(1024 * 1024) as usize;
    let mut bytes = Vec::with_capacity(cap);
    entry
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Io(format!("读取 {label} 失败: {e}")))?;
    if bytes.len() > max_bytes {
        return Err(Error::Pack(format!(
            "{label} 体积超出上限（{} MiB）",
            max_bytes / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

fn read_manifest_from_archive(archive: &mut ZipArchive<File>) -> Result<PackManifest> {
    let mut entry = archive
        .by_name(MANIFEST_ENTRY)
        .map_err(|e| Error::Pack(format!("课包缺少 {MANIFEST_ENTRY}: {e}")))?;
    let bytes = read_zip_entry_bounded(&mut entry, MAX_MANIFEST_BYTES, MANIFEST_ENTRY)?;
    let manifest: PackManifest = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Pack(format!("解析 {MANIFEST_ENTRY} 失败: {e}")))?;
    if manifest.schema_version < PACK_SCHEMA_VERSION_V1
        || manifest.schema_version > PACK_SCHEMA_VERSION
    {
        return Err(Error::Pack(format!(
            "不支持的课包版本: v{}（当前支持 v{}–v{}）",
            manifest.schema_version, PACK_SCHEMA_VERSION_V1, PACK_SCHEMA_VERSION
        )));
    }
    Ok(manifest)
}

fn read_limed_from_archive(archive: &mut ZipArchive<File>, entry_name: &str) -> Result<LimedFile> {
    let mut entry = archive
        .by_name(entry_name)
        .map_err(|e| Error::Pack(format!("课包缺少 {entry_name}: {e}")))?;
    let bytes = read_zip_entry_bounded(&mut entry, MAX_LIMED_ENTRY_BYTES, entry_name)?;
    LimedFile::decode(&bytes)
}

fn locate_audio_slice(
    archive: &mut ZipArchive<File>,
    audio_entry: &str,
    audio_ext: &str,
) -> Result<PackAudioSlice> {
    let entry = archive
        .by_name(audio_entry)
        .map_err(|e| Error::Pack(format!("课包缺少音频条目 {audio_entry}: {e}")))?;
    let data_start = entry.data_start();
    let compressed = entry.compression() != CompressionMethod::Stored || data_start.is_none();
    let offset = data_start.unwrap_or(0);
    let len = entry.size();
    Ok(PackAudioSlice {
        entry_name: audio_entry.to_string(),
        offset,
        len,
        ext: audio_ext.to_string(),
        compressed,
    })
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
            // Windows 上若目标已存在，std::fs::rename 可能失败；先删除再重命名兜底。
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

fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Chapter, ChapterLevel, ChapterSource, ExerciseQuestion, LimedMeta, MaterialExercise,
        Sentence, Word,
    };
    use std::io::Seek;

    fn sample_limed(name: &str, ex_stem: Option<&str>) -> LimedFile {
        let meta = LimedMeta {
            audio_filename: format!("{name}.mp3"),
            duration_ms: 42_000,
            sample_rate: 44_100,
            channels: 2,
            file_size: 16,
            created_at: 1_700_000_000,
            version: 1,
            generator: "limelisten-test".into(),
            asr_fp: "asr-pipeline/test".into(),
        };
        let chapters = vec![Chapter {
            seq: 0,
            level: ChapterLevel::Material,
            parent: None,
            ordinal: 1,
            start_ms: 0,
            end_ms: 42_000,
            title: format!("{name} 材料 1"),
            source: ChapterSource::Structure,
            confidence: 0.96,
            locked: false,
        }];
        let sentences = vec![Sentence {
            start_ms: 100,
            end_ms: 900,
            text: format!("Hello from {name}."),
            words: vec![Word {
                start_ms: 100,
                end_ms: 500,
                text: "Hello".into(),
            }],
            chapter: Some(0),
        }];
        let mut limed = LimedFile::new(meta, chapters, sentences);
        if let Some(stem) = ex_stem {
            limed.exercises = vec![MaterialExercise::new(
                1,
                "Text 1",
                vec![ExerciseQuestion::new(
                    1,
                    stem,
                    vec!["A. One".into(), "B. Two".into(), "C. Three".into()],
                )],
            )];
        }
        limed
    }

    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "limelisten_pack_{}_{}_{}",
            tag,
            std::process::id(),
            unix_now_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn split_and_format_pack_track_paths() {
        let pack = PathBuf::from("/tmp/set1.limepack");
        let track_ref = format_pack_track_path(&pack, "02");
        assert_eq!(track_ref, PathBuf::from("/tmp/set1.limepack#02"));
        assert!(is_pack_or_track_path(&track_ref));
        assert_eq!(
            split_pack_track_path(&track_ref),
            (pack.clone(), Some("02".into()))
        );

        // 普通带 # 的音频文件名不应被误判为课包轨
        let raw_mp3 = PathBuf::from("/tmp/unit#1.mp3");
        assert!(!is_pack_or_track_path(&raw_mp3));
        assert_eq!(split_pack_track_path(&raw_mp3), (raw_mp3, None));
    }

    #[test]
    fn create_inspect_and_slice_roundtrip() {
        let dir = test_dir("roundtrip");
        let audio_path = dir.join("lesson1.mp3");
        let audio_bytes = b"FAKE-MP3-HEADER-AND-FRAMES-0123456789abcdef".to_vec();
        std::fs::write(&audio_path, &audio_bytes).unwrap();

        let pack_path = dir.join("lesson1.limepack");
        let limed = sample_limed("lesson1", None);
        let manifest = LimePack::create(&pack_path, &audio_path, &limed, None).unwrap();
        assert_eq!(manifest.schema_version, PACK_SCHEMA_VERSION);
        assert_eq!(manifest.audio_entry, "audio/track.mp3");
        assert!(!manifest.has_limeword);
        assert!(is_pack_path(&pack_path));

        let inspected = LimePack::inspect(&pack_path).unwrap();
        assert_eq!(inspected.limed, limed);
        assert!(!inspected.audio.compressed);
        assert_eq!(inspected.audio.len, audio_bytes.len() as u64);

        // 验证 offset + len 切片字节与原音频完全一致（零落盘直读前提）
        let mut f = File::open(&pack_path).unwrap();
        f.seek(std::io::SeekFrom::Start(inspected.audio.offset))
            .unwrap();
        let mut slice_buf = vec![0u8; inspected.audio.len as usize];
        f.read_exact(&mut slice_buf).unwrap();
        assert_eq!(slice_buf, audio_bytes);

        let quick_slice = LimePack::inspect_audio_slice(&pack_path).unwrap();
        assert_eq!(quick_slice, inspected.audio);
        assert!(LimePack::read_limeword(&pack_path).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_with_limeword_and_update_limed_preserves_assets() {
        let dir = test_dir("update");
        let audio_path = dir.join("demo.wav");
        let audio_bytes = vec![0x55u8; 4096];
        std::fs::write(&audio_path, &audio_bytes).unwrap();

        let lw_path = dir.join("demo.limeword");
        let lw_bytes = b"LIMEWORD-MOCK-PAYLOAD".to_vec();
        std::fs::write(&lw_path, &lw_bytes).unwrap();

        let pack_path = dir.join("demo.limepack");
        let mut limed = sample_limed("demo", None);
        let manifest = LimePack::create(&pack_path, &audio_path, &limed, Some(&lw_path)).unwrap();
        assert!(manifest.has_limeword);

        limed.chapters[0].title = "修改后的材料名".into();
        LimePack::update_limed(&pack_path, &pack_path, &limed).unwrap();

        let inspected = LimePack::inspect(&pack_path).unwrap();
        assert_eq!(inspected.limed.chapters[0].title, "修改后的材料名");
        assert!(!inspected.audio.compressed);
        assert_eq!(inspected.audio.len, audio_bytes.len() as u64);
        assert_eq!(LimePack::read_limeword(&pack_path).unwrap(), Some(lw_bytes));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_track_create_inspect_slice_and_partial_update() {
        let dir = test_dir("multi");
        let a1 = dir.join("set1.mp3");
        let a2 = dir.join("set2.wav");
        let b1 = b"TRACK-ONE-AUDIO-PAYLOAD-AAAA1111".to_vec();
        let b2 = b"TRACK-TWO-AUDIO-PAYLOAD-BBBB22223333".to_vec();
        std::fs::write(&a1, &b1).unwrap();
        std::fs::write(&a2, &b2).unwrap();

        let l1 = sample_limed("set1", Some("Where is the speaker?"));
        let mut l2 = sample_limed("set2", Some("What does the woman want?"));

        let pack_path = dir.join("bundle.limepack");
        let inputs = vec![
            PackTrackInput {
                id: None,
                title: Some("2025 模拟卷一".into()),
                audio: PackAudioSource::File(&a1),
                limed: &l1,
            },
            PackTrackInput {
                id: None,
                title: Some("2025 模拟卷二".into()),
                audio: PackAudioSource::File(&a2),
                limed: &l2,
            },
        ];
        let manifest =
            LimePack::create_multi(&pack_path, Some("2025 冲刺合集"), &inputs, None).unwrap();
        assert_eq!(manifest.schema_version, PACK_SCHEMA_VERSION);
        assert!(manifest.is_multi_track());
        assert_eq!(manifest.tracks.len(), 2);
        assert_eq!(manifest.tracks[0].id, "01");
        assert_eq!(manifest.tracks[1].id, "02");
        assert_eq!(manifest.tracks[0].exercise_count, 1);
        assert_eq!(manifest.tracks[1].exercise_count, 1);

        // 验证两轨都能独立零拷贝切片读取，且各自题目完全隔离
        let t1 = LimePack::inspect_track(&pack_path, Some("01")).unwrap();
        let t2 = LimePack::inspect_track(&pack_path, Some("02")).unwrap();
        assert_eq!(
            t1.limed.exercises[0].questions[0].stem,
            "Where is the speaker?"
        );
        assert_eq!(
            t2.limed.exercises[0].questions[0].stem,
            "What does the woman want?"
        );

        let mut f = File::open(&pack_path).unwrap();
        let mut read_slice = |s: &PackAudioSlice| {
            f.seek(std::io::SeekFrom::Start(s.offset)).unwrap();
            let mut buf = vec![0u8; s.len as usize];
            f.read_exact(&mut buf).unwrap();
            buf
        };
        assert_eq!(read_slice(&t1.audio), b1);
        assert_eq!(read_slice(&t2.audio), b2);

        // 仅更新第 2 轨题目，验证第 1 轨音频与题目完好无损
        l2.exercises[0].questions[0].stem = "Updated question stem?".into();
        LimePack::update_track_limed(&pack_path, &pack_path, Some("02"), &l2).unwrap();

        let t1_after = LimePack::inspect_track(&pack_path, Some("01")).unwrap();
        let t2_after = LimePack::inspect_track(&pack_path, Some("02")).unwrap();
        assert_eq!(t1_after.limed, l1);
        assert_eq!(
            t2_after.limed.exercises[0].questions[0].stem,
            "Updated question stem?"
        );
        let mut f2 = File::open(&pack_path).unwrap();
        f2.seek(std::io::SeekFrom::Start(t1_after.audio.offset))
            .unwrap();
        let mut check1 = vec![0u8; t1_after.audio.len as usize];
        f2.read_exact(&mut check1).unwrap();
        assert_eq!(check1, b1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
