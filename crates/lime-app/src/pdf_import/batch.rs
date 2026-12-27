//! 跨试卷汇总去重页码的批量 PDF OCR（解锁多 Worker 并发并仅清理一次缓存）。

use super::{
    extract_single_paper_text, load_or_cache_pdf, page_cache_path, pdf_ocr_cache_dir,
    prune_pdf_ocr_cache, resolve_ocr_tiers, with_ocr_engine_tier,
};
use lime_core::exercise_ocr::PdfPaperEntry;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const BATCH_OCR_WAVE_PAGES: usize = 8;

/// 批量按需识别多套试卷目录：
/// - 汇总所有选中试卷的未命中页码并去重；
/// - 按波次送入多 Worker OCR 流水线；
/// - 整批完成后仅执行一次缓存目录淘汰。
pub fn load_catalog_papers_batch(
    pdf_path: &Path,
    entries: &[(usize, PdfPaperEntry)],
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(f32, &str),
) -> Result<HashMap<usize, Result<String, String>>, String> {
    if entries.is_empty() {
        return Ok(HashMap::new());
    }
    let (fp, bytes, spans) = load_or_cache_pdf(pdf_path)?;
    if spans.is_empty() {
        return Err("未在 PDF 中检测到扫描页面图像".into());
    }
    let (_, body_tier) = resolve_ocr_tiers();
    let last_page = spans.len() - 1;
    let unique_pages = collect_unique_pages(entries, last_page);
    let cache_dir = pdf_ocr_cache_dir();
    let (mut page_map, missing) =
        split_cached_and_missing(&cache_dir, body_tier, &fp, &unique_pages);

    if !missing.is_empty() {
        run_missing_waves(
            &bytes,
            &spans,
            &fp,
            body_tier,
            &cache_dir,
            &missing,
            cancel,
            &mut page_map,
            &mut on_progress,
        )?;
        prune_pdf_ocr_cache(&cache_dir);
    } else {
        on_progress(1.0, "已命中本地 PDF OCR 缓存");
    }

    Ok(assemble_paper_results(entries, last_page, &page_map))
}

fn collect_unique_pages(entries: &[(usize, PdfPaperEntry)], last_page: usize) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for (_, entry) in entries {
        let start = entry.start_page.min(last_page);
        let end = entry.end_page.min(last_page).max(start);
        for p in start..=end {
            set.insert(p);
        }
    }
    set.into_iter().collect()
}

fn split_cached_and_missing(
    cache_dir: &Path,
    tier: crate::paths::OcrModelTier,
    fp: &str,
    pages: &[usize],
) -> (HashMap<usize, String>, Vec<usize>) {
    let mut page_map = HashMap::with_capacity(pages.len());
    let mut missing = Vec::new();
    for &page_idx in pages {
        let p = page_cache_path(cache_dir, tier, fp, page_idx);
        if let Ok(cached) = std::fs::read_to_string(&p) {
            if !cached.trim().is_empty() {
                page_map.insert(page_idx, cached);
                continue;
            }
        }
        missing.push(page_idx);
    }
    (page_map, missing)
}

#[allow(clippy::too_many_arguments)]
fn run_missing_waves(
    bytes: &[u8],
    spans: &[lime_core::pdf::PdfPageSpan],
    fp: &str,
    body_tier: crate::paths::OcrModelTier,
    cache_dir: &Path,
    missing: &[usize],
    cancel: &AtomicBool,
    page_map: &mut HashMap<usize, String>,
    on_progress: &mut impl FnMut(f32, &str),
) -> Result<(), String> {
    let total_missing = missing.len();
    let mut completed = 0usize;
    for wave in missing.chunks(BATCH_OCR_WAVE_PAGES) {
        if cancel.load(Ordering::Relaxed) {
            return Err("导出已取消".into());
        }
        let jpegs: Vec<&[u8]> = wave
            .iter()
            .map(|&page_idx| &bytes[spans[page_idx].range.clone()])
            .collect();
        let mut status_cb = |msg: &str| {
            let ratio = (completed as f32 / total_missing as f32).clamp(0.0, 1.0);
            on_progress(ratio, msg);
        };
        let fresh = with_ocr_engine_tier(body_tier, &mut status_cb, |engine, on_status| {
            engine.recognize_jpegs_pipelined(&jpegs, |k, _| {
                let done = completed + k + 1;
                on_status(&format!("正在批量 OCR 识别（{done}/{total_missing} 页）…"));
            })
        })?;
        for (&page_idx, text) in wave.iter().zip(fresh) {
            if !text.trim().is_empty() {
                let p = page_cache_path(cache_dir, body_tier, fp, page_idx);
                let _ = crate::download::write_bytes_atomic(&p, text.as_bytes());
            }
            page_map.insert(page_idx, text);
        }
        completed += wave.len();
        let ratio = (completed as f32 / total_missing as f32).clamp(0.0, 1.0);
        on_progress(
            ratio,
            &format!("已完成批量 OCR 识别（{completed}/{total_missing} 页）"),
        );
    }
    Ok(())
}

fn assemble_paper_results(
    entries: &[(usize, PdfPaperEntry)],
    last_page: usize,
    page_map: &HashMap<usize, String>,
) -> HashMap<usize, Result<String, String>> {
    let mut out = HashMap::with_capacity(entries.len());
    for (paper_idx, entry) in entries {
        let start = entry.start_page.min(last_page);
        let end = entry.end_page.min(last_page).max(start);
        let texts: Vec<String> = (start..=end)
            .map(|p| page_map.get(&p).cloned().unwrap_or_default())
            .collect();
        let text = extract_single_paper_text(&texts, entry);
        let res = if text.trim().is_empty() {
            Err("未能从所选试卷页中识别出有效文字".into())
        } else {
            Ok(text)
        };
        out.insert(*paper_idx, res);
    }
    out
}
