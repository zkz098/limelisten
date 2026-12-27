//! `.limepack` 课包读取、清单检查、切片定位与有界解压。

use super::{
    LimePack, PackAudioSlice, PackInspection, PackManifest, LIMEWORD_ENTRY, MANIFEST_ENTRY,
    PACK_SCHEMA_VERSION, PACK_SCHEMA_VERSION_V1,
};
use crate::{Error, LimedFile, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::{CompressionMethod, ZipArchive};

const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
const MAX_LIMED_ENTRY_BYTES: usize = 64 * 1024 * 1024;
const MAX_LIMEWORD_ENTRY_BYTES: usize = 256 * 1024 * 1024;
const MAX_AUDIO_ENTRY_BYTES: usize = 512 * 1024 * 1024;

impl LimePack {
    /// 快速读取课包清单（仅解压 `manifest.json`，不读取音频与 `.limed`）。
    pub fn inspect_manifest(path: &Path) -> Result<PackManifest> {
        let mut archive = open_pack_archive(path)?;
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
        let mut archive = open_pack_archive(path)?;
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
        let mut archive = open_pack_archive(path)?;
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
        let mut archive = open_pack_archive(path)?;
        let mut entry = archive
            .by_name(entry_name)
            .map_err(|e| Error::Pack(format!("课包缺少音频条目 {entry_name}: {e}")))?;
        read_zip_entry_bounded(&mut entry, MAX_AUDIO_ENTRY_BYTES, "课包音频")
    }

    /// 读取可选内嵌的 `.limeword` 词库原始字节。
    pub fn read_limeword(path: &Path) -> Result<Option<Vec<u8>>> {
        let mut archive = open_pack_archive(path)?;
        let mut entry = match archive.by_name(LIMEWORD_ENTRY) {
            Ok(e) => e,
            Err(zip::result::ZipError::FileNotFound) => return Ok(None),
            Err(e) => return Err(Error::Pack(format!("读取内嵌词库失败: {e}"))),
        };
        let buf = read_zip_entry_bounded(&mut entry, MAX_LIMEWORD_ENTRY_BYTES, "内嵌词库")?;
        Ok(Some(buf))
    }
}

fn open_pack_archive(path: &Path) -> Result<ZipArchive<File>> {
    let file =
        File::open(path).map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
    ZipArchive::new(file).map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))
}

pub(super) fn read_zip_entry_bounded(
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

pub(super) fn read_manifest_from_archive(archive: &mut ZipArchive<File>) -> Result<PackManifest> {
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
