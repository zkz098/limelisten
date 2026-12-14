//! 多套试卷 PDF 两阶段按需识别、磁盘缓存与试题导入编排。

use crate::ocr::OcrEngine;
use crate::paths;
use lime_core::exercise_ocr::{
    build_pdf_catalog, normalize_ocr_exercise_text, parse_page_range, pick_best_paper_index,
    split_ocr_papers, PdfPaperEntry,
};
use lime_core::pdf::{extract_pdf_jpeg_spans, PdfPageSpan};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

const MAX_EXERCISE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const PDF_CACHE_MAX_FILES: usize = 200;
const PDF_CACHE_MAX_BYTES: u64 = 32 * 1024 * 1024;

static CACHED_OCR_ENGINE: Mutex<Option<OcrEngine>> = Mutex::new(None);
static CACHED_PDF: Mutex<Option<CachedPdf>> = Mutex::new(None);

type CachedPdfData = (String, Arc<Vec<u8>>, Arc<Vec<PdfPageSpan>>);

struct CachedPdf {
    path: PathBuf,
    len: u64,
    mtime: Option<SystemTime>,
    fp: String,
    bytes: Arc<Vec<u8>>,
    spans: Arc<Vec<PdfPageSpan>>,
}

fn with_ocr_engine<R, S: FnMut(&str)>(
    on_status: &mut S,
    f: impl FnOnce(&mut OcrEngine, &mut S) -> Result<R, String>,
) -> Result<R, String> {
    let mut guard = CACHED_OCR_ENGINE
        .lock()
        .map_err(|_| "OCR 引擎锁异常".to_string())?;
    if guard.is_none() {
        let loaded = OcrEngine::load_or_download(&mut *on_status)?;
        *guard = Some(loaded);
    }
    let engine = guard.as_mut().expect("OCR engine initialized");
    f(engine, on_status)
}

fn load_or_cache_pdf(path: &Path) -> Result<CachedPdfData, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_EXERCISE_FILE_BYTES {
        return Err("文件过大（超过 64 MB）".into());
    }
    let len = meta.len();
    let mtime = meta.modified().ok();
    {
        let guard = CACHED_PDF
            .lock()
            .map_err(|_| "PDF 缓存锁异常".to_string())?;
        if let Some(c) = guard.as_ref() {
            if c.path == path && c.len == len && c.mtime == mtime {
                return Ok((c.fp.clone(), Arc::clone(&c.bytes), Arc::clone(&c.spans)));
            }
        }
    }
    let bytes = Arc::new(std::fs::read(path).map_err(|e| e.to_string())?);
    let spans = Arc::new(extract_pdf_jpeg_spans(&bytes).map_err(|e| e.to_string())?);
    let fp = pdf_fingerprint(&bytes);
    if let Ok(mut guard) = CACHED_PDF.lock() {
        *guard = Some(CachedPdf {
            path: path.to_path_buf(),
            len,
            mtime,
            fp: fp.clone(),
            bytes: Arc::clone(&bytes),
            spans: Arc::clone(&spans),
        });
    }
    Ok((fp, bytes, spans))
}

/// 试题文件提取结果：直接文本（单套/Word/指定页码）或按需识别的多套 PDF 目录。
pub enum LoadedExerciseSource {
    Direct {
        text: String,
        notice: Option<String>,
    },
    PdfCatalog {
        pdf_path: PathBuf,
        entries: Vec<PdfPaperEntry>,
        initial_idx: usize,
        initial_text: String,
    },
}

#[derive(Serialize, Deserialize)]
struct CatalogCache {
    total_pages: usize,
    entries: Vec<PdfPaperEntry>,
}

/// 从扫描版 PDF 字节中按页码范围提取并识别文字（供 `--ocr-pdf` CLI 与测试使用）。
pub fn extract_pdf_text_with_ocr(
    bytes: &[u8],
    page_range: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<String, String> {
    on_status("正在提取 PDF 扫描页…");
    let spans = extract_pdf_jpeg_spans(bytes).map_err(|e| e.to_string())?;
    let indices: Vec<usize> = match page_range {
        Some(spec) => {
            parse_page_range(spec, spans.len())?.unwrap_or_else(|| (0..spans.len()).collect())
        }
        None => (0..spans.len()).collect(),
    };
    let fp = pdf_fingerprint(bytes);
    let page_texts = ocr_pages_with_cache(bytes, &spans, &indices, &fp, &mut on_status)?;
    let out: Vec<String> = page_texts
        .into_iter()
        .filter(|t| !t.trim().is_empty())
        .collect();
    if out.is_empty() {
        return Err("未能从 PDF 扫描页中识别出有效文字".into());
    }
    Ok(normalize_ocr_exercise_text(&out.join("\n\x0c\n")))
}

/// 统一加载 `.docx` / `.pdf` 试题文件：多页未指定范围的 PDF 先建目录并按需识别匹配试卷。
pub fn load_exercise_source(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    audio_path: Option<&Path>,
    mut on_status: impl FnMut(&str),
) -> Result<LoadedExerciseSource, String> {
    let is_pdf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    if !is_pdf {
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        if meta.len() > MAX_EXERCISE_FILE_BYTES {
            return Err("文件过大（超过 64 MB）".into());
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let text = lime_core::docx::extract_docx_text(&bytes).map_err(|e| e.to_string())?;
        if !listening_only {
            return Ok(LoadedExerciseSource::Direct { text, notice: None });
        }
        let section = lime_core::exercise_section::extract_listening_section(&text);
        let notice = (!section.found)
            .then(|| "未识别到听力部分标题，已导入全文，请手动检查是否包含阅读题".to_string());
        return Ok(LoadedExerciseSource::Direct {
            text: section.text,
            notice,
        });
    }

    load_pdf_source(path, page_range, audio_path, &mut on_status)
}

fn load_pdf_source(
    path: &Path,
    page_range: &str,
    audio_path: Option<&Path>,
    on_status: &mut impl FnMut(&str),
) -> Result<LoadedExerciseSource, String> {
    on_status("正在提取 PDF 扫描页…");
    let (fp, bytes, spans) = load_or_cache_pdf(path)?;

    if let Some(indices) = parse_page_range(page_range, spans.len())? {
        let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, on_status)?;
        return finalize_direct_pdf(texts);
    }
    if spans.len() <= 3 {
        let indices: Vec<usize> = (0..spans.len()).collect();
        let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, on_status)?;
        return finalize_direct_pdf(texts);
    }

    let entries = load_or_scan_catalog(&bytes, &spans, &fp, on_status)?;
    if entries.len() < 2 {
        let indices: Vec<usize> = (0..spans.len()).collect();
        let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, on_status)?;
        return finalize_direct_pdf(texts);
    }

    let initial_idx = pick_best_catalog_index(&entries, audio_path);
    let entry = &entries[initial_idx];
    let last_page = spans.len().saturating_sub(1);
    let start_page = entry.start_page.min(last_page);
    let end_page = entry.end_page.min(last_page);
    let indices: Vec<usize> = (start_page..=end_page).collect();
    let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, on_status)?;
    let initial_text = extract_single_paper_text(&texts, entry);
    Ok(LoadedExerciseSource::PdfCatalog {
        pdf_path: path.to_path_buf(),
        entries,
        initial_idx,
        initial_text,
    })
}

fn finalize_direct_pdf(page_texts: Vec<String>) -> Result<LoadedExerciseSource, String> {
    let out: Vec<String> = page_texts
        .into_iter()
        .filter(|t| !t.trim().is_empty())
        .collect();
    if out.is_empty() {
        return Err("未能从 PDF 扫描页中识别出有效文字".into());
    }
    Ok(LoadedExerciseSource::Direct {
        text: normalize_ocr_exercise_text(&out.join("\n\x0c\n")),
        notice: None,
    })
}

/// 按需识别目录中指定的一套试卷（命中磁盘缓存时跳过 OCR 引擎加载）。
pub fn load_catalog_paper(
    pdf_path: &Path,
    entry: &PdfPaperEntry,
    mut on_status: impl FnMut(&str),
) -> Result<String, String> {
    on_status(&format!("正在准备「{}」…", entry.title));
    let (fp, bytes, spans) = load_or_cache_pdf(pdf_path)?;
    if spans.is_empty() {
        return Err("未在 PDF 中检测到扫描页面图像".into());
    }
    let start = entry.start_page.min(spans.len() - 1);
    let end = entry.end_page.min(spans.len() - 1).max(start);
    let indices: Vec<usize> = (start..=end).collect();
    let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, &mut on_status)?;
    let text = extract_single_paper_text(&texts, entry);
    if text.trim().is_empty() {
        return Err("未能从所选试卷页中识别出有效文字".into());
    }
    Ok(text)
}

fn extract_single_paper_text(page_texts: &[String], entry: &PdfPaperEntry) -> String {
    let joined = page_texts
        .iter()
        .filter(|t| !t.trim().is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join("\n\x0c\n");
    let normalized = normalize_ocr_exercise_text(&joined);
    let papers = split_ocr_papers(&normalized);
    if papers.len() <= 1 {
        return papers
            .into_iter()
            .next()
            .map(|(_, body)| body)
            .unwrap_or(normalized);
    }
    let keys: Vec<&str> = papers.iter().map(|(t, _)| t.as_str()).collect();
    let idx = papers
        .iter()
        .position(|(t, _)| t == &entry.match_key || t.ends_with(&entry.paper_marker))
        .unwrap_or_else(|| pick_best_paper_index(&keys, &entry.match_key));
    papers
        .into_iter()
        .nth(idx)
        .map(|(_, body)| body)
        .unwrap_or(normalized)
}

fn load_or_scan_catalog(
    bytes: &[u8],
    spans: &[PdfPageSpan],
    fp: &str,
    on_status: &mut impl FnMut(&str),
) -> Result<Vec<PdfPaperEntry>, String> {
    let cache_path = pdf_ocr_cache_dir().join(format!("catalog_v1_{fp}.json"));
    if let Ok(raw) = std::fs::read_to_string(&cache_path) {
        if let Ok(cached) = serde_json::from_str::<CatalogCache>(&raw) {
            if cached.total_pages == spans.len() && !cached.entries.is_empty() {
                on_status("已命中本地 PDF 目录缓存");
                return Ok(cached.entries);
            }
        }
    }

    let jpegs: Vec<&[u8]> = spans.iter().map(|s| &bytes[s.range.clone()]).collect();
    let hits = with_ocr_engine(on_status, |engine, on_status| {
        engine.scan_headers_pipelined(&jpegs, |pos, total| {
            on_status(&format!(
                "正在快速扫描 PDF 目录（{}/{} 页）…",
                pos + 1,
                total
            ));
        })
    })?;
    let entries = build_pdf_catalog(&hits);
    if !entries.is_empty() {
        let payload = CatalogCache {
            total_pages: spans.len(),
            entries: entries.clone(),
        };
        if let Ok(json) = serde_json::to_string(&payload) {
            let _ = crate::download::write_bytes_atomic(&cache_path, json.as_bytes());
            prune_pdf_ocr_cache(&pdf_ocr_cache_dir());
        }
    }
    Ok(entries)
}

fn ocr_pages_with_cache(
    bytes: &[u8],
    spans: &[PdfPageSpan],
    indices: &[usize],
    fp: &str,
    on_status: &mut impl FnMut(&str),
) -> Result<Vec<String>, String> {
    let cache_dir = pdf_ocr_cache_dir();
    let mut results = vec![String::new(); indices.len()];
    let mut missing: Vec<(usize, usize)> = Vec::new();

    for (pos, &page_idx) in indices.iter().enumerate() {
        let p = page_cache_path(&cache_dir, fp, page_idx);
        if let Ok(cached) = std::fs::read_to_string(&p) {
            if !cached.trim().is_empty() {
                results[pos] = cached;
                continue;
            }
        }
        missing.push((pos, page_idx));
    }
    if missing.is_empty() {
        on_status("已命中本地 PDF OCR 缓存");
        return Ok(results);
    }

    let jpegs: Vec<&[u8]> = missing
        .iter()
        .map(|&(_, page_idx)| &bytes[spans[page_idx].range.clone()])
        .collect();
    let fresh = with_ocr_engine(on_status, |engine, on_status| {
        engine.recognize_jpegs_pipelined(&jpegs, |k, total| {
            let page_idx = missing[k].1;
            on_status(&format!(
                "正在 OCR 识别第 {}/{} 页（PDF 第 {} 页）…",
                k + 1,
                total,
                page_idx + 1
            ));
        })
    })?;

    for ((pos, page_idx), text) in missing.into_iter().zip(fresh) {
        let p = page_cache_path(&cache_dir, fp, page_idx);
        if !text.trim().is_empty() {
            let _ = crate::download::write_bytes_atomic(&p, text.as_bytes());
        }
        results[pos] = text;
    }
    prune_pdf_ocr_cache(&cache_dir);
    Ok(results)
}

fn pdf_ocr_cache_dir() -> PathBuf {
    let dir = paths::cache_dir().join("pdf_ocr");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn page_cache_path(dir: &Path, fp: &str, page_idx: usize) -> PathBuf {
    dir.join(format!("page_v1_{fp}_p{page_idx}.txt"))
}

fn pdf_fingerprint(bytes: &[u8]) -> String {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    let mut hash = FNV_OFFSET;
    let feed = |h: &mut u64, slice: &[u8]| {
        for &b in slice {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };
    feed(&mut hash, &(bytes.len() as u64).to_le_bytes());
    let chunk = 64 * 1024;
    if bytes.len() <= chunk * 3 {
        feed(&mut hash, bytes);
    } else {
        feed(&mut hash, &bytes[..chunk]);
        let mid = bytes.len() / 2 - chunk / 2;
        feed(&mut hash, &bytes[mid..mid + chunk]);
        feed(&mut hash, &bytes[bytes.len() - chunk..]);
    }
    format!("{:x}_{hash:016x}", bytes.len())
}

fn prune_pdf_ocr_cache(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        total = total.saturating_add(meta.len());
        files.push((
            meta.modified().unwrap_or(std::time::UNIX_EPOCH),
            meta.len(),
            p,
        ));
    }
    if files.len() <= PDF_CACHE_MAX_FILES && total <= PDF_CACHE_MAX_BYTES {
        return;
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    let mut count = files.len();
    for (_, sz, p) in files {
        if count <= PDF_CACHE_MAX_FILES && total <= PDF_CACHE_MAX_BYTES {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            count = count.saturating_sub(1);
            total = total.saturating_sub(sz);
        }
    }
}

/// 根据当前音频文件名匹配最可能的试卷下标。
pub fn pick_initial_paper_index(papers: &[(String, String)], audio_path: Option<&Path>) -> usize {
    let Some(name) = audio_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    else {
        return 0;
    };
    let keys: Vec<&str> = papers.iter().map(|(t, _)| t.as_str()).collect();
    pick_best_paper_index(&keys, name)
}

fn pick_best_catalog_index(entries: &[PdfPaperEntry], audio_path: Option<&Path>) -> usize {
    let Some(name) = audio_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    else {
        return 0;
    };
    let keys: Vec<&str> = entries.iter().map(|e| e.match_key.as_str()).collect();
    pick_best_paper_index(&keys, name)
}

/// 将提取到的试题来源（直出文本或 PDF 目录）刷新到导入弹窗 UI。
pub fn apply_loaded_exercise_source(
    ui: &crate::MainWindow,
    ocr_papers: &mut Vec<(String, String)>,
    pdf_catalog: &mut Option<(PathBuf, Vec<PdfPaperEntry>)>,
    audio_path: Option<&Path>,
    file_name: &str,
    loaded: LoadedExerciseSource,
) {
    match loaded {
        LoadedExerciseSource::Direct { text, notice } => {
            *pdf_catalog = None;
            let papers = split_ocr_papers(&text);
            let idx = pick_initial_paper_index(&papers, audio_path);
            let names: Vec<slint::SharedString> =
                papers.iter().map(|(t, _)| t.as_str().into()).collect();
            let shown = papers
                .get(idx)
                .map(|p| p.1.as_str())
                .unwrap_or(&text)
                .to_string();
            *ocr_papers = papers;

            ui.set_exercise_ocr_papers(slint::ModelRc::new(slint::VecModel::from(names)));
            ui.set_exercise_ocr_paper_idx(idx as i32);
            ui.set_exercise_import_text(shown.into());
            ui.set_exercise_import_error("".into());
            let notice = notice.unwrap_or_default();
            let status = if notice.is_empty() {
                format!("已读取 {file_name}，请检查提取结果后导入")
            } else {
                format!("已读取 {file_name}，但未识别到听力分区，已导入全文")
            };
            ui.set_exercise_import_notice(notice.into());
            ui.set_status(status.into());
        }
        LoadedExerciseSource::PdfCatalog {
            pdf_path,
            entries,
            initial_idx,
            initial_text,
        } => {
            let names: Vec<slint::SharedString> =
                entries.iter().map(|e| e.title.as_str().into()).collect();
            let papers: Vec<(String, String)> = entries
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let body = if i == initial_idx {
                        initial_text.clone()
                    } else {
                        String::new()
                    };
                    (e.title.clone(), body)
                })
                .collect();
            *ocr_papers = papers;
            *pdf_catalog = Some((pdf_path, entries));

            ui.set_exercise_ocr_papers(slint::ModelRc::new(slint::VecModel::from(names)));
            ui.set_exercise_ocr_paper_idx(initial_idx as i32);
            ui.set_exercise_import_text(initial_text.into());
            ui.set_exercise_import_error("".into());
            ui.set_exercise_import_notice(
                "已识别 PDF 试卷目录并预加载匹配试卷；点击列表其它试卷将按需识别。".into(),
            );
            ui.set_status(format!("已读取 {file_name} 目录，请核对或切换试卷").into());
        }
    }
}

/// 按需识别完目录中的某套试卷后，更新缓存状态与弹窗文本框。
pub fn apply_loaded_catalog_paper(
    ui: &crate::MainWindow,
    ocr_papers: &mut [(String, String)],
    idx: usize,
    text: String,
) {
    let title = if let Some(slot) = ocr_papers.get_mut(idx) {
        slot.1 = text.clone();
        slot.0.clone()
    } else {
        "所选试卷".to_string()
    };
    ui.set_exercise_ocr_paper_idx(idx as i32);
    ui.set_exercise_import_text(text.into());
    ui.set_exercise_import_error("".into());
    ui.set_status(format!("已识别「{title}」，请检查提取结果后导入").into());
}
