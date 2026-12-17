//! ONNX Runtime 动态库与 PP-OCRv4 模型下载、解压、Session 构建与并发 Worker 配置。

use crate::download::{curl_download, write_bytes_atomic};
use crate::paths;
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::io::Read;
use std::path::{Path, PathBuf};

pub(super) const DET_BATCH_SIZE: usize = 4;

/// 根据页数、批大小与 CPU 核数计算 `(worker_count, intra_threads_per_worker)`。
pub(super) fn worker_pool_config(page_count: usize, batch_size: usize) -> (usize, usize) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if page_count < 4 || cores < 8 || page_count.div_ceil(batch_size.max(1)) < 2 {
        return (1, ocr_intra_threads());
    }
    let intra = (cores / 4).clamp(2, 4);
    (2, intra)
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

pub(super) fn ensure_ort_available(on_status: &mut impl FnMut(&str)) -> Result<PathBuf, String> {
    if let Some(p) = paths::find_onnxruntime_dylib() {
        return Ok(p);
    }
    let dir = paths::tts_tools_dir();
    let archive_path = dir.join("ort.whl");
    download_any_mirror(
        paths::ORT_ARCHIVE_URLS,
        &archive_path,
        paths::ORT_ARCHIVE_BYTES,
        "ONNX Runtime",
        on_status,
    )?;
    on_status("正在解压 ONNX Runtime…");
    let dest = dir.join(paths::ORT_DYLIB_NAME);
    let res = crate::tts::extract_ort_dylib(&archive_path, &dest);
    let _ = std::fs::remove_file(&archive_path);
    res?;
    Ok(dest)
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

pub(super) fn load_ocr_session_with_ep(
    env: &ort::environment::Environment,
    path: &Path,
    threads: usize,
    label: &str,
) -> Result<(Session, bool), String> {
    #[cfg(windows)]
    if std::env::var("LIMELISTEN_OCR_CPU").ok().as_deref() != Some("1") {
        match load_ocr_directml_session(env, path, threads, label) {
            Ok(session) => return Ok((session, true)),
            Err(e) => eprintln!("[ocr] {label} DirectML 不可用，回退 CPU: {e}"),
        }
    }
    load_ocr_session(env, path, threads, label).map(|s| (s, false))
}

#[cfg(windows)]
fn load_ocr_directml_session(
    env: &ort::environment::Environment,
    path: &Path,
    threads: usize,
    label: &str,
) -> Result<Session, String> {
    let ep = ort::ep::DirectML::default()
        .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
        .build()
        .error_on_failure();
    Session::builder(env)
        .map_err(|e| format!("创建 OCR {label} SessionBuilder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("设置 OCR 优化级别失败: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("设置 OCR 线程数失败: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("设置 OCR inter 线程失败: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("设置 OCR 并行模式失败: {e}"))?
        .with_memory_pattern(false)
        .map_err(|e| format!("关闭 OCR DirectML memory pattern 失败: {e}"))?
        .with_execution_providers([ep])
        .map_err(|e| format!("注册 OCR {label} DirectML EP 失败: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("加载 OCR {label} DirectML 模型失败: {e}"))
}

fn load_ocr_session(
    env: &ort::environment::Environment,
    path: &Path,
    threads: usize,
    label: &str,
) -> Result<Session, String> {
    Session::builder(env)
        .map_err(|e| format!("创建 OCR {label} SessionBuilder 失败: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("设置 OCR 优化级别失败: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("设置 OCR 线程数失败: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("设置 OCR inter 线程失败: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("设置 OCR 并行模式失败: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("加载 OCR {label} 模型失败: {e}"))
}

pub(super) fn load_vocab_from_session(rec: &Session) -> Result<Vec<String>, String> {
    let meta = rec
        .metadata()
        .map_err(|e| format!("读取 OCR Rec 元数据失败: {e}"))?;
    let raw = meta
        .custom("character")
        .ok_or_else(|| "OCR Rec 模型缺少 character 字典元数据".to_string())?;
    let mut vocab = Vec::with_capacity(20000);
    vocab.push(String::new()); // 0 = CTC blank
    for line in raw.lines() {
        vocab.push(line.to_string());
    }
    vocab.push(" ".to_string());
    Ok(vocab)
}
