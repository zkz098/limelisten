//! `.limepack` 单文件便携课程包格式规范与编解码。
//!
//! 采用标准 ZIP 容器，兼顾随机快读元数据、音频零落盘直读与未来附件扩展：
//! - `manifest.json`（Deflated）：课程包清单（版本、标题、音频定位与元信息）
//! - `data/track.limed`（Stored，内部已 zstd 压缩）：章节、字幕、试题与转写指纹
//! - `audio/track.<ext>`（Stored，不压缩）：原始音频字节流，支持按 `(offset, len)` 切片直读
//! - `optional/words.limeword`（可选，Stored）：预推理离线单词带读语音包

use crate::{Error, LimedFile, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const PACK_EXTENSION: &str = "limepack";
pub const PACK_SCHEMA_VERSION: u32 = 1;
pub const MANIFEST_ENTRY: &str = "manifest.json";
pub const LIMED_ENTRY: &str = "data/track.limed";
pub const LIMEWORD_ENTRY: &str = "optional/words.limeword";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackManifest {
    pub schema_version: u32,
    pub title: String,
    pub audio_entry: String,
    pub audio_filename: String,
    pub audio_ext: String,
    pub audio_size: u64,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(default)]
    pub has_limeword: bool,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default = "default_generator")]
    pub generator: String,
}

fn default_generator() -> String {
    "limelisten".into()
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

/// 解析 `.limepack` 后得到的完整元数据视图（不加载音频体到内存）。
#[derive(Debug, Clone, PartialEq)]
pub struct PackInspection {
    pub manifest: PackManifest,
    pub limed: LimedFile,
    pub audio: PackAudioSlice,
}

/// 判断路径是否为 `.limepack` 课程包。
pub fn is_pack_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(PACK_EXTENSION))
}

pub struct LimePack;

impl LimePack {
    /// 将音频文件、`.limed` 数据和可选的 `.limeword` 词库打包为单文件 `.limepack`。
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
        let manifest = PackManifest {
            schema_version: PACK_SCHEMA_VERSION,
            title,
            audio_entry: audio_entry.clone(),
            audio_filename,
            audio_ext,
            audio_size: audio_meta.len(),
            duration_ms: limed.meta.duration_ms,
            sample_rate: limed.meta.sample_rate,
            channels: limed.meta.channels,
            has_limeword,
            created_at: unix_now_secs(),
            generator: limed.meta.generator.clone(),
        };

        let tmp_path = temp_sibling_path(out_path);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| Error::Io(format!("创建输出目录失败: {e}")))?;
            }
        }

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

    /// 原地或另存更新已有 `.limepack` 内的 `data/track.limed`（章节/字幕/试题），
    /// 保留原有音频流与可选 `.limeword` 不做重编码。
    pub fn update_limed(
        src_pack: &Path,
        dst_pack: &Path,
        limed: &LimedFile,
    ) -> Result<PackManifest> {
        let src_file = File::open(src_pack)
            .map_err(|e| Error::Io(format!("打开源课包失败 {}: {e}", src_pack.display())))?;
        let mut archive = ZipArchive::new(src_file)
            .map_err(|e| Error::Pack(format!("解析源课包 ZIP 失败: {e}")))?;

        let mut manifest = read_manifest_from_archive(&mut archive)?;
        manifest.duration_ms = limed.meta.duration_ms.max(manifest.duration_ms);
        manifest.created_at = unix_now_secs();
        if !limed.meta.generator.is_empty() {
            manifest.generator = limed.meta.generator.clone();
        }

        let tmp_path = temp_sibling_path(dst_pack);
        if let Some(parent) = dst_pack.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| Error::Io(format!("创建输出目录失败: {e}")))?;
            }
        }

        let write_res = write_updated_pack(&tmp_path, &mut archive, &manifest, limed);
        drop(archive);
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        replace_file_atomic(&tmp_path, dst_pack)?;
        Ok(manifest)
    }

    /// 快速定位课包内音频切片（仅读 `manifest.json` 与 ZIP 目录，不解压字幕与音频）。
    pub fn inspect_audio_slice(path: &Path) -> Result<PackAudioSlice> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let manifest = read_manifest_from_archive(&mut archive)?;
        locate_audio_slice(&mut archive, &manifest)
    }

    /// 完整读取课包清单、`.limed` 数据与音频切片定位（不将音频读入内存）。
    pub fn inspect(path: &Path) -> Result<PackInspection> {
        let file = File::open(path)
            .map_err(|e| Error::Io(format!("打开课包失败 {}: {e}", path.display())))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| Error::Pack(format!("无效的 .limepack 文件: {e}")))?;
        let manifest = read_manifest_from_archive(&mut archive)?;
        let limed = read_limed_from_archive(&mut archive)?;
        let audio = locate_audio_slice(&mut archive, &manifest)?;
        Ok(PackInspection {
            manifest,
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
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry
            .read_to_end(&mut buf)
            .map_err(|e| Error::Io(format!("读取课包音频失败: {e}")))?;
        Ok(buf)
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
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry
            .read_to_end(&mut buf)
            .map_err(|e| Error::Io(format!("读取内嵌词库字节失败: {e}")))?;
        Ok(Some(buf))
    }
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

    write_manifest_and_limed(&mut writer, manifest, limed)?;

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

fn write_updated_pack(
    tmp_path: &Path,
    archive: &mut ZipArchive<File>,
    manifest: &PackManifest,
    limed: &LimedFile,
) -> Result<()> {
    let out = File::create(tmp_path)
        .map_err(|e| Error::Io(format!("创建临时课包失败 {}: {e}", tmp_path.display())))?;
    let mut writer = ZipWriter::new(out);

    write_manifest_and_limed(&mut writer, manifest, limed)?;

    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    {
        let mut audio_entry = archive
            .by_name(&manifest.audio_entry)
            .map_err(|e| Error::Pack(format!("源课包缺少音频条目: {e}")))?;
        writer
            .start_file(&manifest.audio_entry, stored)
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

fn write_manifest_and_limed(
    writer: &mut ZipWriter<File>,
    manifest: &PackManifest,
    limed: &LimedFile,
) -> Result<()> {
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

    let manifest_bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|e| Error::Pack(format!("序列化 manifest 失败: {e}")))?;
    writer
        .start_file(MANIFEST_ENTRY, deflated)
        .map_err(|e| Error::Pack(format!("写入 manifest 头失败: {e}")))?;
    writer
        .write_all(&manifest_bytes)
        .map_err(|e| Error::Io(format!("写入 manifest 失败: {e}")))?;

    let limed_bytes = limed.encode()?;
    writer
        .start_file(LIMED_ENTRY, stored)
        .map_err(|e| Error::Pack(format!("写入 limed 头失败: {e}")))?;
    writer
        .write_all(&limed_bytes)
        .map_err(|e| Error::Io(format!("写入 limed 失败: {e}")))?;
    Ok(())
}

fn read_manifest_from_archive(archive: &mut ZipArchive<File>) -> Result<PackManifest> {
    let mut entry = archive
        .by_name(MANIFEST_ENTRY)
        .map_err(|e| Error::Pack(format!("课包缺少 {MANIFEST_ENTRY}: {e}")))?;
    let mut bytes = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Io(format!("读取 {MANIFEST_ENTRY} 失败: {e}")))?;
    let manifest: PackManifest = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Pack(format!("解析 {MANIFEST_ENTRY} 失败: {e}")))?;
    if manifest.schema_version != PACK_SCHEMA_VERSION {
        return Err(Error::Pack(format!(
            "不支持的课包版本: {}（当前支持 v{}）",
            manifest.schema_version, PACK_SCHEMA_VERSION
        )));
    }
    Ok(manifest)
}

fn read_limed_from_archive(archive: &mut ZipArchive<File>) -> Result<LimedFile> {
    let mut entry = archive
        .by_name(LIMED_ENTRY)
        .map_err(|e| Error::Pack(format!("课包缺少 {LIMED_ENTRY}: {e}")))?;
    let mut bytes = Vec::with_capacity(entry.size() as usize);
    entry
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Io(format!("读取 {LIMED_ENTRY} 失败: {e}")))?;
    LimedFile::decode(&bytes)
}

fn locate_audio_slice(
    archive: &mut ZipArchive<File>,
    manifest: &PackManifest,
) -> Result<PackAudioSlice> {
    let entry = archive
        .by_name(&manifest.audio_entry)
        .map_err(|e| Error::Pack(format!("课包缺少音频条目 {}: {e}", manifest.audio_entry)))?;
    let data_start = entry.data_start();
    let compressed = entry.compression() != CompressionMethod::Stored || data_start.is_none();
    let offset = data_start.unwrap_or(0);
    let len = entry.size();
    Ok(PackAudioSlice {
        entry_name: manifest.audio_entry.clone(),
        offset,
        len,
        ext: manifest.audio_ext.clone(),
        compressed,
    })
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
    use crate::{Chapter, ChapterLevel, ChapterSource, LimedMeta, Sentence, Word};
    use std::io::Seek;

    fn sample_limed() -> LimedFile {
        let meta = LimedMeta {
            audio_filename: "lesson1.mp3".into(),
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
            title: "材料 1".into(),
            source: ChapterSource::Structure,
            confidence: 0.96,
            locked: false,
        }];
        let sentences = vec![Sentence {
            start_ms: 100,
            end_ms: 900,
            text: "Hello world.".into(),
            words: vec![Word {
                start_ms: 100,
                end_ms: 500,
                text: "Hello".into(),
            }],
            chapter: Some(0),
        }];
        LimedFile::new(meta, chapters, sentences)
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
    fn create_inspect_and_slice_roundtrip() {
        let dir = test_dir("roundtrip");
        let audio_path = dir.join("lesson1.mp3");
        let audio_bytes = b"FAKE-MP3-HEADER-AND-FRAMES-0123456789abcdef".to_vec();
        std::fs::write(&audio_path, &audio_bytes).unwrap();

        let pack_path = dir.join("lesson1.limepack");
        let limed = sample_limed();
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
        let mut limed = sample_limed();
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
}
