//! PDF 字节内存缓存、OCR 页文本与目录磁盘缓存及淘汰策略。

use crate::paths::OcrModelTier;
use lime_core::exercise_ocr::PdfPaperEntry;
use lime_core::pdf::{extract_pdf_jpeg_spans, PdfPageSpan};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

const MAX_EXERCISE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const PDF_CACHE_MAX_FILES: usize = 1000;
const PDF_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024;

static CACHED_PDF: Mutex<Option<CachedPdf>> = Mutex::new(None);

pub(super) type CachedPdfData = (String, Arc<Vec<u8>>, Arc<Vec<PdfPageSpan>>);

struct CachedPdf {
    path: PathBuf,
    len: u64,
    mtime: Option<SystemTime>,
    fp: String,
    bytes: Arc<Vec<u8>>,
    spans: Arc<Vec<PdfPageSpan>>,
}

#[derive(Serialize, Deserialize)]
struct CatalogCache {
    total_pages: usize,
    entries: Vec<PdfPaperEntry>,
}

pub(super) fn load_or_cache_pdf(path: &Path) -> Result<CachedPdfData, String> {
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

pub(super) fn read_cached_catalog(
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

pub(super) fn write_cached_catalog(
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

pub(super) fn pdf_ocr_cache_dir() -> PathBuf {
    let dir = crate::paths::cache_dir().join("pdf_ocr");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub(super) fn page_cache_path(
    dir: &Path,
    tier: OcrModelTier,
    fp: &str,
    page_idx: usize,
) -> PathBuf {
    dir.join(format!("page_v2_{}_{fp}_p{page_idx}.txt", tier.id()))
}

pub(super) fn pdf_fingerprint(bytes: &[u8]) -> String {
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

pub(super) fn prune_pdf_ocr_cache(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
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
            meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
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
