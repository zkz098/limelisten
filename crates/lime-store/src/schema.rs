//! redb 表定义与持久化记录结构。

use lime_core::{Chapter, Error, MaterialExercise, Result, Sentence};
use redb::TableDefinition;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

pub const SCHEMA_VERSION: i64 = 5;

pub const META_TABLE: TableDefinition<&str, u64> = TableDefinition::new("meta");
pub const MEDIA_TABLE: TableDefinition<i64, &[u8]> = TableDefinition::new("media");
pub const MEDIA_PATH_INDEX: TableDefinition<&str, i64> = TableDefinition::new("media_path_index");
pub const ANALYSIS_TABLE: TableDefinition<i64, &[u8]> = TableDefinition::new("analysis");
pub const CHAPTER_TABLE: TableDefinition<i64, &[u8]> = TableDefinition::new("chapter");
pub const SENTENCE_TABLE: TableDefinition<i64, &[u8]> = TableDefinition::new("sentence");
pub const EXERCISE_TABLE: TableDefinition<i64, &[u8]> = TableDefinition::new("exercise");
pub const PROGRESS_TABLE: TableDefinition<i64, (i64, i64, i64)> = TableDefinition::new("progress");
pub const LISTEN_STAT_TABLE: TableDefinition<(i64, i64), (i64, i64, i64)> =
    TableDefinition::new("listen_stat");

pub const KEY_NEXT_MEDIA_ID: &str = "next_media_id";
pub const KEY_SCHEMA_VERSION: &str = "schema_version";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaItem {
    pub id: i64,
    pub path: String,
    pub filename: String,
    pub duration_ms: u64,
    pub pos_ms: u64,
    pub chapter_ordinal: u32,
    pub is_analyzed: bool,
    pub plays: u32,
}

/// 文件夹扫描得到的一条待入库媒体（不占用 UI 线程做文件 IO）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaUpsert {
    pub path: String,
    pub size: i64,
    pub mtime: i64,
    pub duration_ms: i64,
    pub sample_rate: i64,
    pub channels: i64,
    pub title: Option<String>,
}

/// 批量导出的单轨完整写回 payload（在单个写事务内提交）。
#[derive(Debug, Clone)]
pub struct TrackWriteBack {
    pub media: MediaUpsert,
    pub chapters: Vec<Chapter>,
    pub sentences: Vec<Sentence>,
    pub exercises: Vec<MaterialExercise>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct MediaRecord {
    pub id: i64,
    pub path: String,
    pub size: i64,
    pub mtime: i64,
    pub duration_ms: i64,
    pub sample_rate: i64,
    pub channels: i64,
    pub added_at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnalysisRecord {
    pub model: String,
    pub params_hash: String,
    pub words_json_path: String,
    pub created_at: i64,
    pub version: i64,
}

pub(crate) fn store_err(e: impl std::fmt::Display) -> Error {
    Error::Store(e.to_string())
}

pub(crate) fn encode_json<T: Serialize + ?Sized>(val: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(val).map_err(store_err)
}

pub(crate) fn decode_json<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(store_err)
}

pub(crate) fn json_array_non_empty(bytes: &[u8]) -> bool {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| i + 1)
        .unwrap_or(start);
    let trimmed = &bytes[start..end];
    trimmed.len() > 2 && trimmed != b"[]" && trimmed != b"null"
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
