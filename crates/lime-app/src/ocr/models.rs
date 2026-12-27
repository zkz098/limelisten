//! PP-OCRv4 / PP-OCRv6 模型下载、解压、rten 模型加载与并发 Worker 配置。

use crate::download::{curl_download, write_bytes_atomic};
use crate::paths;
use rten::{Model, ModelOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const DET_BATCH_SIZE: usize = 4;

/// 根据页数、批大小与 CPU 核数计算 `(worker_count, intra_threads_per_worker)`。
pub(super) fn worker_pool_config(page_count: usize, batch_size: usize) -> (usize, usize) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let num_batches = page_count.div_ceil(batch_size.max(1));
    if page_count < 4 || cores < 4 || num_batches < 2 {
        return (1, ocr_intra_threads());
    }
    let workers = (cores / 4).clamp(2, 4).min(num_batches);
    let intra = (cores / workers).clamp(2, 4);
    (workers, intra)
}

pub(super) fn ocr_intra_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if cores <= 2 {
        cores.max(1)
    } else if cores <= 4 {
        cores - 1
    } else {
        (cores / 2).clamp(2, 4)
    }
}

pub(super) fn ensure_ocr_models_for_tier(
    tier: paths::OcrModelTier,
    on_status: &mut impl FnMut(&str),
) -> Result<(PathBuf, PathBuf), String> {
    if let Some(pair) = paths::find_ocr_model_pair(tier) {
        return Ok(pair);
    }
    let dir = paths::ocr_models_dir();
    if tier == paths::OcrModelTier::V4Mobile {
        let whl = dir.join("rapidocr.whl");
        download_any_mirror(
            paths::RAPIDOCR_WHL_URLS,
            &whl,
            paths::RAPIDOCR_WHL_BYTES,
            "PP-OCRv4 模型包",
            on_status,
        )?;
        on_status("正在解压 PP-OCRv4 模型…");
        let det_dest = dir.join(tier.det_filename());
        let rec_dest = dir.join(tier.rec_filename());
        let res = extract_ocr_models(&whl, &det_dest, &rec_dest);
        let _ = std::fs::remove_file(&whl);
        res?;
        return Ok((det_dest, rec_dest));
    }

    let det_path = match paths::find_ocr_model_file(tier.det_filename()) {
        Some(p) => p,
        None => {
            let dest = dir.join(tier.det_filename());
            let (urls, bytes) = tier.det_urls_and_bytes();
            download_onnx_atomic(
                urls,
                &dest,
                bytes,
                &format!("{} 检测模型", tier.label()),
                on_status,
            )?;
            dest
        }
    };
    let rec_path = match paths::find_ocr_model_file(tier.rec_filename()) {
        Some(p) => p,
        None => {
            let dest = dir.join(tier.rec_filename());
            let (urls, bytes) = tier.rec_urls_and_bytes();
            download_onnx_atomic(
                urls,
                &dest,
                bytes,
                &format!("{} 识别模型", tier.label()),
                on_status,
            )?;
            dest
        }
    };
    Ok((det_path, rec_path))
}

fn download_onnx_atomic(
    urls: &[&str],
    dest: &Path,
    expected_bytes: u64,
    label: &str,
    on_status: &mut impl FnMut(&str),
) -> Result<(), String> {
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let res = download_any_mirror(urls, &part, expected_bytes, label, on_status);
    if let Err(e) = res {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    std::fs::rename(&part, dest).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        format!("写入 {label} 失败: {e}")
    })
}

fn download_any_mirror(
    urls: &[&str],
    dest: &Path,
    expected_bytes: u64,
    label: &str,
    on_status: &mut impl FnMut(&str),
) -> Result<(), String> {
    let mut last_err = String::new();
    for url in urls {
        let _ = std::fs::remove_file(dest);
        on_status(&format!("正在下载 {label}…"));
        match curl_download(url, dest, expected_bytes, |_, info| {
            on_status(&format!("正在下载 {label}：{info}"));
        }) {
            Ok(()) => return Ok(()),
            Err(e) => last_err = e,
        }
    }
    Err(format!("下载 {label} 失败: {last_err}"))
}

fn extract_ocr_models(archive: &Path, det_dest: &Path, rec_dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive).map_err(|e| format!("打开 OCR 压缩包失败: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("解析 OCR whl 失败: {e}"))?;
    let mut got_det = false;
    let mut got_rec = false;

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("读取条目失败: {e}"))?;
        let Ok(name) = entry.name().map(|s| s.to_string()) else {
            continue;
        };
        let target = if name.ends_with(paths::OCR_DET_FILENAME) {
            got_det = true;
            det_dest
        } else if name.ends_with(paths::OCR_REC_FILENAME) {
            got_rec = true;
            rec_dest
        } else {
            continue;
        };
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("解压模型失败: {e}"))?;
        write_bytes_atomic(target, &buf)?;
    }

    if got_det && got_rec {
        Ok(())
    } else {
        Err("压缩包内未找到完整的 PP-OCRv4 det/rec 模型".into())
    }
}

pub(super) fn load_rten_model(path: &Path, label: &str) -> Result<Model, String> {
    ModelOptions::with_all_ops()
        .prepack_weights(true)
        .load_file(path)
        .map_err(|e| format!("加载 OCR {label} 模型失败: {e}"))
}

pub(super) fn load_vocab_from_model(rec: &Model) -> Result<Vec<String>, String> {
    let raw = rec
        .metadata()
        .get("character")
        .ok_or_else(|| "OCR Rec 模型缺少 character 字典元数据".to_string())?;
    let mut vocab = Vec::with_capacity(20000);
    vocab.push(String::new()); // 0 = CTC blank
    for line in raw.lines() {
        vocab.push(line.to_string());
    }
    vocab.push(" ".to_string());
    Ok(vocab)
}
