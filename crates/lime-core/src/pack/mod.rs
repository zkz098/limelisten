//! `.limepack` 单文件便携课程包格式规范与编解码（支持单轨 v1 与多轨合集 v2）。
//!
//! 采用标准 ZIP 容器，兼顾随机快读元数据、音频零落盘直读与未来附件扩展：
//! - 单轨布局：
//!   - `manifest.json`（Deflated）：课程包清单
//!   - `data/track.limed`（Stored，内部已 zstd 压缩）：章节、字幕、试题与转写指纹
//!   - `audio/track.<ext>`（Stored，不压缩）：原始音频字节流，支持按 `(offset, len)` 切片直读
//!   - `optional/words.limeword`（可选，Stored）：预推理离线单词带读语音包
//! - 多轨合集布局（v2）：
//!   - `manifest.json`（Deflated）：含 `tracks: Vec<PackTrackMeta>`
//!   - `tracks/<id>/audio.<ext>`（Stored，不压缩）：各轨原始音频
//!   - `tracks/<id>/track.limed`（Stored，内部已 zstd 压缩）：各轨章节、字幕、试题
//!   - `optional/words.limeword`（可选，Stored）：包级共享离线词库

mod reader;
mod writer;

use crate::{Error, LimedFile, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PACK_EXTENSION: &str = "limepack";
pub const PACK_SCHEMA_VERSION_V1: u32 = 1;
pub const PACK_SCHEMA_VERSION: u32 = 2;
pub const MANIFEST_ENTRY: &str = "manifest.json";
pub const LIMED_ENTRY: &str = "data/track.limed";
pub const LIMEWORD_ENTRY: &str = "optional/words.limeword";

/// 多轨课程包中的单条「音频 + 题目/章节/字幕」组合元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackTrackMeta {
    pub id: String,
    pub title: String,
    pub audio_entry: String,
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

pub(super) fn default_generator() -> String {
    "limelisten".into()
}

/// 打包多轨课包时的单轨音频来源。
#[derive(Debug, Clone)]
pub enum PackAudioSource<'a> {
    File(&'a Path),
    PackEntry {
        pack_path: &'a Path,
        track_id: Option<String>,
    },
}

/// 打包多轨课包时的单轨输入（音频源 + 对应 `.limed` 数据）。
#[derive(Debug, Clone)]
pub struct PackTrackInput<'a> {
    pub id: Option<String>,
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

pub(super) fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
