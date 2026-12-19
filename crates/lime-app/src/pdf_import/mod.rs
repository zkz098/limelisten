//! 多套试卷 PDF 两阶段按需识别、渐进式目录扫描、磁盘缓存与试题导入编排。

mod ui;

pub use ui::{
    handle_pdf_ui_event, load_catalog_paper_for_ui, load_exercise_source_for_ui, PdfUiEvent,
};

use crate::ocr::OcrEngine;
use crate::paths::{self, OcrModelTier};
use lime_core::exercise_ocr::{
    build_pdf_catalog, normalize_ocr_exercise_text, parse_page_range, pick_best_paper_index,
    pick_best_paper_with_score, split_ocr_papers, PageHeaderHit, PdfPaperEntry,
};
use lime_core::pdf::{extract_pdf_jpeg_spans, PdfPageSpan};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

const MAX_EXERCISE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const PDF_CACHE_MAX_FILES: usize = 200;
const PDF_CACHE_MAX_BYTES: u64 = 32 * 1024 * 1024;
const CATALOG_WAVE_PAGES: usize = 8;
const EARLY_MATCH_MIN_SCORE: u32 = 95;

static CACHED_OCR_ENGINES: Mutex<Vec<(OcrModelTier, OcrEngine)>> = Mutex::new(Vec::new());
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

pub(crate) fn resolve_ocr_tiers_from_spec(spec: Option<&str>) -> (OcrModelTier, OcrModelTier) {
    match spec.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("v4" | "v4-mobile") => (OcrModelTier::V4Mobile, OcrModelTier::V4Mobile),
        Some("v6-small" | "small") => (OcrModelTier::V6Small, OcrModelTier::V6Small),
        Some("v6-medium" | "medium") => (OcrModelTier::V6Medium, OcrModelTier::V6Medium),
        Some("hybrid" | "v6-hybrid") => (OcrModelTier::V6Small, OcrModelTier::V6Medium),
        _ => (OcrModelTier::V6Small, OcrModelTier::V6Small),
    }
}

fn resolve_ocr_tiers() -> (OcrModelTier, OcrModelTier) {
    let env_val = std::env::var("LIMELISTEN_OCR_TIER").ok();
    resolve_ocr_tiers_from_spec(env_val.as_deref())
}

fn with_ocr_engine_tier<R, S: FnMut(&str)>(
    tier: OcrModelTier,
    on_status: &mut S,
    f: impl FnOnce(&mut OcrEngine, &mut S) -> Result<R, String>,
) -> Result<R, String> {
    let mut guard = CACHED_OCR_ENGINES
        .lock()
        .map_err(|_| "OCR 引擎锁异常".to_string())?;
    let idx = if let Some(pos) = guard.iter().position(|(t, _)| *t == tier) {
        pos
    } else {
        let loaded = OcrEngine::load_or_download_tier(tier, &mut *on_status)?;
        if guard.len() >= 2 {
            guard.remove(0);
        }
        guard.push((tier, loaded));
        guard.len() - 1
    };
    f(&mut guard[idx].1, on_status)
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
        catalog_complete: bool,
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
    let (_, body_tier) = resolve_ocr_tiers();
    let fp = pdf_fingerprint(bytes);
    let page_texts = ocr_pages_with_cache(bytes, &spans, &indices, &fp, body_tier, &mut on_status)?;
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
#[allow(dead_code)]
pub fn load_exercise_source(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    audio_path: Option<&Path>,
    mut on_status: impl FnMut(&str),
) -> Result<LoadedExerciseSource, String> {
    let mut out = None;
    let cancel = AtomicBool::new(false);
    load_exercise_source_impl(
        path,
        page_range,
        listening_only,
        audio_path,
        &cancel,
        false,
        &mut on_status,
        |src| out = Some(src),
        |_, _| {},
    )?;
    out.ok_or_else(|| "未能加载试题文档".to_string())
}

/// 渐进式加载试题文件：匹配当前音频的试卷一旦闭合即刻返回，剩余目录页在后台扫描补全。
#[allow(clippy::too_many_arguments)]
pub fn load_exercise_source_progressive(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    audio_path: Option<&Path>,
    cancel: &AtomicBool,
    mut on_status: impl FnMut(&str),
    on_initial_ready: impl FnOnce(LoadedExerciseSource),
    on_catalog_updated: impl FnOnce(PathBuf, Vec<PdfPaperEntry>),
) -> Result<(), String> {
    load_exercise_source_impl(
        path,
        page_range,
        listening_only,
        audio_path,
        cancel,
        true,
        &mut on_status,
        on_initial_ready,
        on_catalog_updated,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_exercise_source_impl(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    audio_path: Option<&Path>,
    cancel: &AtomicBool,
    allow_early_stop: bool,
    on_status: &mut impl FnMut(&str),
    on_initial_ready: impl FnOnce(LoadedExerciseSource),
    on_catalog_updated: impl FnOnce(PathBuf, Vec<PdfPaperEntry>),
) -> Result<(), String> {
    let is_pdf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    if !is_pdf {
        let src = load_docx_source(path, listening_only)?;
        on_initial_ready(src);
        return Ok(());
    }

    load_pdf_source(
        path,
        page_range,
        audio_path,
        cancel,
        allow_early_stop,
        on_status,
        on_initial_ready,
        on_catalog_updated,
    )
}

fn load_docx_source(path: &Path, listening_only: bool) -> Result<LoadedExerciseSource, String> {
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
    Ok(LoadedExerciseSource::Direct {
        text: section.text,
        notice,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_pdf_source(
    path: &Path,
    page_range: &str,
    audio_path: Option<&Path>,
    cancel: &AtomicBool,
    allow_early_stop: bool,
    on_status: &mut impl FnMut(&str),
    on_initial_ready: impl FnOnce(LoadedExerciseSource),
    on_catalog_updated: impl FnOnce(PathBuf, Vec<PdfPaperEntry>),
) -> Result<(), String> {
    on_status("正在提取 PDF 扫描页…");
    let (fp, bytes, spans) = load_or_cache_pdf(path)?;
    let (catalog_tier, body_tier) = resolve_ocr_tiers();

    if let Some(indices) = parse_page_range(page_range, spans.len())? {
        let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, body_tier, on_status)?;
        on_initial_ready(finalize_direct_pdf(texts)?);
        return Ok(());
    }
    if spans.len() <= 3 {
        let indices: Vec<usize> = (0..spans.len()).collect();
        let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, body_tier, on_status)?;
        on_initial_ready(finalize_direct_pdf(texts)?);
        return Ok(());
    }

    if let Some(cached) = read_cached_catalog(&fp, catalog_tier, spans.len(), on_status) {
        let src = finalize_catalog_source(
            path, &bytes, &spans, &fp, cached, audio_path, true, body_tier, on_status,
        )?;
        on_initial_ready(src);
        return Ok(());
    }

    if allow_early_stop && audio_path.is_some() {
        return scan_catalog_progressive(
            path,
            &bytes,
            &spans,
            &fp,
            audio_path,
            cancel,
            catalog_tier,
            body_tier,
            on_status,
            on_initial_ready,
            on_catalog_updated,
        );
    }

    let entries = scan_full_catalog(&bytes, &spans, &fp, catalog_tier, on_status)?;
    let src = finalize_catalog_source(
        path, &bytes, &spans, &fp, entries, audio_path, true, body_tier, on_status,
    )?;
    on_initial_ready(src);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_catalog_source(
    path: &Path,
    bytes: &[u8],
    spans: &[PdfPageSpan],
    fp: &str,
    entries: Vec<PdfPaperEntry>,
    audio_path: Option<&Path>,
    catalog_complete: bool,
    body_tier: OcrModelTier,
    on_status: &mut impl FnMut(&str),
) -> Result<LoadedExerciseSource, String> {
    if entries.len() < 2 {
        let indices: Vec<usize> = (0..spans.len()).collect();
        let texts = ocr_pages_with_cache(bytes, spans, &indices, fp, body_tier, on_status)?;
        return finalize_direct_pdf(texts);
    }
    let initial_idx = pick_best_catalog_index(&entries, audio_path);
    let initial_text = ocr_catalog_entry(
        bytes,
        spans,
        fp,
        &entries[initial_idx],
        body_tier,
        on_status,
    )?;
    Ok(LoadedExerciseSource::PdfCatalog {
        pdf_path: path.to_path_buf(),
        entries,
        initial_idx,
        initial_text,
        catalog_complete,
    })
}

fn ocr_catalog_entry(
    bytes: &[u8],
    spans: &[PdfPageSpan],
    fp: &str,
    entry: &PdfPaperEntry,
    body_tier: OcrModelTier,
    on_status: &mut impl FnMut(&str),
) -> Result<String, String> {
    let last_page = spans.len().saturating_sub(1);
    let start_page = entry.start_page.min(last_page);
    let end_page = entry.end_page.min(last_page).max(start_page);
    let indices: Vec<usize> = (start_page..=end_page).collect();
    let texts = ocr_pages_with_cache(bytes, spans, &indices, fp, body_tier, on_status)?;
    Ok(extract_single_paper_text(&texts, entry))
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
    let (_, body_tier) = resolve_ocr_tiers();
    let texts = ocr_pages_with_cache(&bytes, &spans, &indices, &fp, body_tier, &mut on_status)?;
    let text = extract_single_paper_text(&texts, entry);
    if text.trim().is_empty() {
        return Err("未能从所选试卷页中识别出有效文字".into());
    }
    Ok(text)
}

/// 扫描整本 PDF 的试卷目录（供批量配对向导使用，不提前识别单套正文；命中磁盘缓存时秒返）。
/// 返回 `(试卷目录, 总页数)`；若 PDF 只有单套试卷或未检测到多套标题，会返回单条覆盖全本的目录项。
pub fn scan_pdf_catalog_for_batch(
    path: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(f32, &str),
) -> Result<(Vec<PdfPaperEntry>, usize), String> {
    on_progress(0.02, "正在提取 PDF 扫描页…");
    let (fp, bytes, spans) = load_or_cache_pdf(path)?;
    let total_pages = spans.len();
    if total_pages == 0 {
        return Err("未在 PDF 中检测到扫描页面图像（文字版 PDF 请先转为扫描版或 .docx）".into());
    }
    let (catalog_tier, _) = resolve_ocr_tiers();

    let mut status_msg = String::new();
    if let Some(cached) = read_cached_catalog(&fp, catalog_tier, total_pages, &mut |m| {
        status_msg = m.to_string();
    }) {
        on_progress(
            1.0,
            &format!(
                "已命中缓存：共 {} 套试卷（{} 页）",
                cached.len(),
                total_pages
            ),
        );
        return Ok((cached, total_pages));
    }

    let mut all_hits: Vec<Vec<PageHeaderHit>> = Vec::with_capacity(total_pages);
    while all_hits.len() < total_pages {
        if cancel.load(Ordering::Relaxed) {
            return Err("已取消扫描".into());
        }
        let wave_start = all_hits.len();
        let wave_end = (wave_start + CATALOG_WAVE_PAGES).min(total_pages);
        let jpegs: Vec<&[u8]> = spans[wave_start..wave_end]
            .iter()
            .map(|s| &bytes[s.range.clone()])
            .collect();
        let mut status_cb = |msg: &str| {
            let ratio = (wave_start as f32 / total_pages as f32).clamp(0.02, 0.98);
            on_progress(ratio, msg);
        };
        let wave_hits = with_ocr_engine_tier(catalog_tier, &mut status_cb, |engine, on_status| {
            engine.scan_headers_pipelined(&jpegs, |pos, _| {
                let done = (wave_start + pos + 1).min(total_pages);
                on_status(&format!("正在扫描 PDF 目录（{done}/{total_pages} 页）…"));
            })
        })?;
        all_hits.extend(wave_hits);
        let ratio = (all_hits.len() as f32 / total_pages as f32).clamp(0.05, 0.98);
        on_progress(
            ratio,
            &format!("正在扫描 PDF 目录（{}/{total_pages} 页）…", all_hits.len()),
        );
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("已取消扫描".into());
    }

    let mut entries = build_pdf_catalog(&all_hits);
    if entries.is_empty() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("整本试题")
            .to_string();
        let page_tag = if total_pages == 1 {
            "P1".to_string()
        } else {
            format!("P1-{total_pages}")
        };
        entries.push(PdfPaperEntry {
            title: format!("{stem} ({page_tag})"),
            match_key: stem,
            paper_marker: String::new(),
            start_page: 0,
            end_page: total_pages - 1,
        });
    } else {
        write_cached_catalog(&fp, catalog_tier, total_pages, &entries);
    }

    on_progress(
        1.0,
        &format!(
            "扫描完成：共发现 {} 套试卷（{} 页）",
            entries.len(),
            total_pages
        ),
    );
    Ok((entries, total_pages))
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

fn read_cached_catalog(
    fp: &str,
    tier: OcrModelTier,
    total_pages: usize,
    on_status: &mut impl FnMut(&str),
) -> Option<Vec<PdfPaperEntry>> {
    let cache_path = pdf_ocr_cache_dir().join(format!("catalog_v2_{}_{fp}.json", tier.id()));
    let raw = std::fs::read_to_string(&cache_path).ok()?;
    let cached = serde_json::from_str::<CatalogCache>(&raw).ok()?;
    if cached.total_pages == total_pages && !cached.entries.is_empty() {
        on_status("已命中本地 PDF 目录缓存");
        return Some(cached.entries);
    }
    None
}

fn write_cached_catalog(
    fp: &str,
    tier: OcrModelTier,
    total_pages: usize,
    entries: &[PdfPaperEntry],
) {
    if entries.is_empty() {
        return;
    }
    let cache_path = pdf_ocr_cache_dir().join(format!("catalog_v2_{}_{fp}.json", tier.id()));
    let payload = CatalogCache {
        total_pages,
        entries: entries.to_vec(),
    };
    if let Ok(json) = serde_json::to_string(&payload) {
        let _ = crate::download::write_bytes_atomic(&cache_path, json.as_bytes());
        prune_pdf_ocr_cache(&pdf_ocr_cache_dir());
    }
}

fn scan_full_catalog(
    bytes: &[u8],
    spans: &[PdfPageSpan],
    fp: &str,
    catalog_tier: OcrModelTier,
    on_status: &mut impl FnMut(&str),
) -> Result<Vec<PdfPaperEntry>, String> {
    let jpegs: Vec<&[u8]> = spans.iter().map(|s| &bytes[s.range.clone()]).collect();
    let hits = with_ocr_engine_tier(catalog_tier, on_status, |engine, on_status| {
        engine.scan_headers_pipelined(&jpegs, |pos, total| {
            on_status(&format!(
                "正在快速扫描 PDF 目录（{}/{} 页）…",
                pos + 1,
                total
            ));
        })
    })?;
    let entries = build_pdf_catalog(&hits);
    write_cached_catalog(fp, catalog_tier, spans.len(), &entries);
    Ok(entries)
}

#[allow(clippy::too_many_arguments)]
fn scan_catalog_progressive(
    path: &Path,
    bytes: &[u8],
    spans: &[PdfPageSpan],
    fp: &str,
    audio_path: Option<&Path>,
    cancel: &AtomicBool,
    catalog_tier: OcrModelTier,
    body_tier: OcrModelTier,
    on_status: &mut impl FnMut(&str),
    on_initial_ready: impl FnOnce(LoadedExerciseSource),
    on_catalog_updated: impl FnOnce(PathBuf, Vec<PdfPaperEntry>),
) -> Result<(), String> {
    let total_pages = spans.len();
    let mut all_hits: Vec<Vec<PageHeaderHit>> = Vec::with_capacity(total_pages);
    let mut on_initial = Some(on_initial_ready);

    while all_hits.len() < total_pages {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let wave_start = all_hits.len();
        let wave_end = (wave_start + CATALOG_WAVE_PAGES).min(total_pages);
        let jpegs: Vec<&[u8]> = spans[wave_start..wave_end]
            .iter()
            .map(|s| &bytes[s.range.clone()])
            .collect();
        let wave_hits = with_ocr_engine_tier(catalog_tier, on_status, |engine, on_status| {
            let emit_progress = on_initial.is_some();
            engine.scan_headers_pipelined(&jpegs, |pos, _| {
                if emit_progress {
                    on_status(&format!(
                        "正在快速扫描 PDF 目录（{}/{} 页）…",
                        (wave_start + pos + 1).min(total_pages),
                        total_pages
                    ));
                }
            })
        })?;
        all_hits.extend(wave_hits);

        if on_initial.is_some() && all_hits.len() < total_pages {
            if let Some((entries, best_idx)) = try_early_match_catalog(&all_hits, audio_path) {
                let initial_text =
                    ocr_catalog_entry(bytes, spans, fp, &entries[best_idx], body_tier, on_status)?;
                if let Some(cb) = on_initial.take() {
                    cb(LoadedExerciseSource::PdfCatalog {
                        pdf_path: path.to_path_buf(),
                        entries,
                        initial_idx: best_idx,
                        initial_text,
                        catalog_complete: false,
                    });
                }
            }
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let full_entries = build_pdf_catalog(&all_hits);
    write_cached_catalog(fp, catalog_tier, total_pages, &full_entries);

    if on_initial.is_none() {
        on_catalog_updated(path.to_path_buf(), full_entries);
    } else if let Some(cb) = on_initial.take() {
        let src = finalize_catalog_source(
            path,
            bytes,
            spans,
            fp,
            full_entries,
            audio_path,
            true,
            body_tier,
            on_status,
        )?;
        cb(src);
    }
    Ok(())
}

fn try_early_match_catalog(
    hits_so_far: &[Vec<PageHeaderHit>],
    audio_path: Option<&Path>,
) -> Option<(Vec<PdfPaperEntry>, usize)> {
    let name = audio_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())?;
    let entries = build_pdf_catalog(hits_so_far);
    if entries.len() < 2 {
        return None;
    }
    let keys: Vec<&str> = entries.iter().map(|e| e.match_key.as_str()).collect();
    let (best_idx, score) = pick_best_paper_with_score(&keys, name);
    if score >= EARLY_MATCH_MIN_SCORE && best_idx + 1 < entries.len() {
        Some((entries, best_idx))
    } else {
        None
    }
}

fn ocr_pages_with_cache(
    bytes: &[u8],
    spans: &[PdfPageSpan],
    indices: &[usize],
    fp: &str,
    body_tier: OcrModelTier,
    on_status: &mut impl FnMut(&str),
) -> Result<Vec<String>, String> {
    let cache_dir = pdf_ocr_cache_dir();
    let mut results = vec![String::new(); indices.len()];
    let mut missing: Vec<(usize, usize)> = Vec::new();

    for (pos, &page_idx) in indices.iter().enumerate() {
        let p = page_cache_path(&cache_dir, body_tier, fp, page_idx);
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
    let fresh = with_ocr_engine_tier(body_tier, on_status, |engine, on_status| {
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
        let p = page_cache_path(&cache_dir, body_tier, fp, page_idx);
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

fn page_cache_path(dir: &Path, tier: OcrModelTier, fp: &str, page_idx: usize) -> PathBuf {
    dir.join(format!("page_v2_{}_{fp}_p{page_idx}.txt", tier.id()))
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
