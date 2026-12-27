//! 基于纯 Rust `rten` + PP-OCRv4/v6 ONNX 模型的离线扫描版 PDF OCR 引擎。
//!
//! 零 C++ / ONNX Runtime 动态库依赖；支持共享模型权重的多 Worker 页面级并发、
//! 多页批量 Det 以及跨页动态分桶 Rec。

mod models;
mod parallel;
mod preprocess;

use image::RgbImage;
use rten::{Model, RunOptions, ThreadPool, Value};
use std::path::Path;
use std::sync::Arc;

use models::{
    ensure_ocr_models_for_tier, load_rten_model, load_vocab_from_model, ocr_intra_threads,
    DET_BATCH_SIZE,
};
use parallel::run_jpegs_parallel_batched;
#[cfg(test)]
use preprocess::build_bgr_nchw;
use preprocess::{
    build_header_hits, ctc_greedy_decode, db_postprocess, det_target_dims,
    filter_header_candidates, group_boxes_into_rows, join_page_lines, map_raw_boxes,
    write_bgr_nchw_into, TextBox, CATALOG_DET_MAX_SIDE, DET_MAX_SIDE, REC_HEIGHT,
};

const BODY_BATCH_SIZE: usize = 2;
const REC_BATCH_SIZE: usize = 8;
const CATALOG_REC_BATCH_SIZE: usize = 12;
const REC_MAX_PAD_RATIO: f32 = 1.4;
const REC_SHORT_WIDTH_THRESHOLD: u32 = 104;

/// 跨页 Rec 推理项，记录所属页、行、列及归一化宽度。
#[derive(Clone, Copy)]
struct RecItem {
    page_idx: usize,
    row_idx: usize,
    col_idx: usize,
    bbox: TextBox,
    rec_w: u32,
}

/// 单个独立的 OCR 推理工作单元（共享只读 `Arc<Model>` 权重，持有独立 `ThreadPool`）。
pub(super) struct OcrWorker {
    det: Arc<Model>,
    rec: Arc<Model>,
    thread_pool: Arc<ThreadPool>,
}

impl OcrWorker {
    fn from_shared(det: Arc<Model>, rec: Arc<Model>, threads: usize) -> Self {
        let pool = ThreadPool::with_num_threads(threads.max(1));
        Self {
            det,
            rec,
            thread_pool: Arc::new(pool),
        }
    }

    fn run_opts(&self) -> RunOptions {
        RunOptions::default().with_thread_pool(Some(Arc::clone(&self.thread_pool)))
    }

    fn recognize_rgb_batch(
        &mut self,
        rgbs: &[&RgbImage],
        vocab: &[String],
    ) -> Result<Vec<String>, String> {
        let page_boxes = self.detect_boxes_batch(rgbs, DET_MAX_SIDE)?;
        let page_rows: Vec<Vec<Vec<TextBox>>> =
            page_boxes.into_iter().map(group_boxes_into_rows).collect();
        let page_texts =
            self.recognize_rows_across_pages(rgbs, &page_rows, vocab, REC_BATCH_SIZE, true)?;
        Ok(page_rows
            .iter()
            .zip(page_texts.iter())
            .map(|(rows, texts)| join_page_lines(rows, texts))
            .collect())
    }

    fn scan_headers_batch(
        &mut self,
        rgbs: &[&RgbImage],
        vocab: &[String],
    ) -> Result<Vec<Vec<lime_core::exercise_ocr::PageHeaderHit>>, String> {
        let page_boxes = self.detect_boxes_batch(rgbs, CATALOG_DET_MAX_SIDE)?;
        let page_rows: Vec<Vec<Vec<TextBox>>> = page_boxes
            .into_iter()
            .zip(rgbs.iter())
            .map(|(boxes, rgb)| {
                let cands = filter_header_candidates(boxes, rgb.width(), rgb.height());
                group_boxes_into_rows(cands)
            })
            .collect();
        let page_texts = self.recognize_rows_across_pages(
            rgbs,
            &page_rows,
            vocab,
            CATALOG_REC_BATCH_SIZE,
            true,
        )?;
        Ok(rgbs
            .iter()
            .zip(page_rows.iter().zip(page_texts.iter()))
            .map(|(rgb, (rows, texts))| {
                if rows.is_empty() {
                    Vec::new()
                } else {
                    build_header_hits(rows, texts, rgb.height())
                }
            })
            .collect())
    }

    /// 对多页图像按 `(det_w, det_h)` 分组执行批量文本检测，失败时回退到单页检测。
    fn detect_boxes_batch(
        &mut self,
        rgbs: &[&RgbImage],
        max_side_limit: u32,
    ) -> Result<Vec<Vec<TextBox>>, String> {
        if rgbs.is_empty() {
            return Ok(Vec::new());
        }
        if rgbs.len() == 1 {
            return Ok(vec![
                self.detect_boxes_with_max_side(rgbs[0], max_side_limit)?
            ]);
        }

        let mut groups: Vec<((u32, u32), Vec<usize>)> = Vec::new();
        for (idx, rgb) in rgbs.iter().enumerate() {
            let dims = det_target_dims(rgb.width(), rgb.height(), max_side_limit);
            if let Some((_, list)) = groups.iter_mut().find(|(d, _)| *d == dims) {
                list.push(idx);
            } else {
                groups.push((dims, vec![idx]));
            }
        }

        let mut out = vec![Vec::new(); rgbs.len()];
        for (dims, idxs) in groups {
            if idxs.len() == 1 {
                let i = idxs[0];
                out[i] = self.detect_boxes_with_max_side(rgbs[i], max_side_limit)?;
                continue;
            }
            if self
                .run_det_batch_group(rgbs, &idxs, dims, &mut out)
                .is_err()
            {
                for i in idxs {
                    out[i] = self.detect_boxes_with_max_side(rgbs[i], max_side_limit)?;
                }
            }
        }
        Ok(out)
    }

    fn run_det_batch_group(
        &mut self,
        rgbs: &[&RgbImage],
        idxs: &[usize],
        (det_w, det_h): (u32, u32),
        out: &mut [Vec<TextBox>],
    ) -> Result<(), String> {
        let batch_len = idxs.len();
        let plane = 3 * det_h as usize * det_w as usize;
        let mut buf = vec![0.0f32; batch_len * plane];
        for (slot, &idx) in idxs.iter().enumerate() {
            let rgb = rgbs[idx];
            let crop = TextBox {
                x0: 0,
                y0: 0,
                x1: rgb.width(),
                y1: rgb.height(),
            };
            write_bgr_nchw_into(
                rgb,
                crop,
                det_w,
                det_h,
                det_w as usize,
                &mut buf[slot * plane..(slot + 1) * plane],
            );
        }
        let input = Value::from_shape([batch_len, 3, det_h as usize, det_w as usize], buf)
            .map_err(|e| format!("构造 Det 批量张量失败: {e}"))?;
        let output = self
            .det
            .run_one(input.into(), Some(self.run_opts()))
            .map_err(|e| format!("运行 OCR Det 批量推理失败: {e}"))?;
        let (shape, data) = output
            .into_shape_vec::<f32, 4>()
            .map_err(|e| format!("读取 OCR Det 批量输出失败: {e}"))?;
        if shape[0] != batch_len {
            return Err(format!("意外的 Det 批量输出维度: {shape:?}"));
        }
        let channels = shape[1].max(1);
        let h = shape[2];
        let w = shape[3];
        let stride = channels * h * w;
        if h == 0 || w == 0 || data.len() < batch_len * stride {
            return Err("OCR Det 批量输出尺寸不足".into());
        }
        for (slot, &idx) in idxs.iter().enumerate() {
            let prob = &data[slot * stride..slot * stride + h * w];
            let raw_boxes = db_postprocess(prob, w, h);
            out[idx] = map_raw_boxes(
                raw_boxes,
                rgbs[idx].width(),
                rgbs[idx].height(),
                det_w,
                det_h,
            );
        }
        Ok(())
    }

    fn detect_boxes_with_max_side(
        &mut self,
        rgb: &RgbImage,
        max_side_limit: u32,
    ) -> Result<Vec<TextBox>, String> {
        let orig_w = rgb.width();
        let orig_h = rgb.height();
        let (det_w, det_h) = det_target_dims(orig_w, orig_h, max_side_limit);
        let buf = preprocess::build_bgr_nchw(
            rgb,
            TextBox {
                x0: 0,
                y0: 0,
                x1: orig_w,
                y1: orig_h,
            },
            det_w,
            det_h,
        );
        let input = Value::from_shape([1, 3, det_h as usize, det_w as usize], buf)
            .map_err(|e| format!("构造 Det 输入张量失败: {e}"))?;
        let output = self
            .det
            .run_one(input.into(), Some(self.run_opts()))
            .map_err(|e| format!("运行 OCR Det 失败: {e}"))?;
        let (shape, data) = output
            .into_shape_vec::<f32, 4>()
            .map_err(|e| format!("读取 OCR Det 输出失败: {e}"))?;
        let h = shape[2];
        let w = shape[3];
        let raw_boxes = db_postprocess(&data[..h * w], w, h);
        Ok(map_raw_boxes(raw_boxes, orig_w, orig_h, det_w, det_h))
    }

    fn recognize_rows_across_pages(
        &mut self,
        rgbs: &[&RgbImage],
        page_rows: &[Vec<Vec<TextBox>>],
        vocab: &[String],
        max_batch: usize,
        dynamic_bucket: bool,
    ) -> Result<Vec<Vec<Vec<String>>>, String> {
        let mut out: Vec<Vec<Vec<String>>> = page_rows
            .iter()
            .map(|rows| rows.iter().map(|r| vec![String::new(); r.len()]).collect())
            .collect();
        let mut items = collect_rec_items(page_rows);
        items.sort_by_key(|it| it.rec_w);

        let mut start = 0usize;
        while start < items.len() {
            let end = if dynamic_bucket {
                next_rec_chunk_end(&items, start, max_batch)
            } else {
                (start + max_batch).min(items.len())
            };
            let chunk = &items[start..end];
            if chunk.len() == 1
                || self
                    .recognize_rec_batch_multi(rgbs, chunk, dynamic_bucket, vocab, &mut out)
                    .is_err()
            {
                for it in chunk {
                    out[it.page_idx][it.row_idx][it.col_idx] =
                        self.recognize_box(rgbs[it.page_idx], it.bbox, vocab)?;
                }
            }
            start = end;
        }
        Ok(out)
    }

    fn recognize_rec_batch_multi(
        &mut self,
        rgbs: &[&RgbImage],
        chunk: &[RecItem],
        dynamic_bucket: bool,
        vocab: &[String],
        out: &mut [Vec<Vec<String>>],
    ) -> Result<(), String> {
        let max_w = chunk.last().map(|it| it.rec_w).unwrap_or(8) as usize;
        let batch_w = rec_batch_align_width(max_w, dynamic_bucket, chunk[0].rec_w);
        let rec_h = REC_HEIGHT as usize;
        let slot_len = 3 * rec_h * batch_w;
        let mut buf = vec![0.0f32; chunk.len() * slot_len];
        for (slot, it) in chunk.iter().enumerate() {
            write_bgr_nchw_into(
                rgbs[it.page_idx],
                it.bbox,
                it.rec_w,
                REC_HEIGHT,
                batch_w,
                &mut buf[slot * slot_len..(slot + 1) * slot_len],
            );
        }
        let input = Value::from_shape([chunk.len(), 3, rec_h, batch_w], buf)
            .map_err(|e| format!("构造 Rec 批量张量失败: {e}"))?;
        let output = self
            .rec
            .run_one(input.into(), Some(self.run_opts()))
            .map_err(|e| format!("运行 OCR Rec 批量推理失败: {e}"))?;
        let (shape, data) = output
            .into_shape_vec::<f32, 3>()
            .map_err(|e| format!("读取 OCR Rec 批量输出失败: {e}"))?;
        if shape[0] != chunk.len() {
            return Err(format!("意外的 Rec 批量输出维度: {shape:?}"));
        }
        let steps = shape[1];
        let classes = shape[2];
        let stride = steps * classes;
        for (k, it) in chunk.iter().enumerate() {
            out[it.page_idx][it.row_idx][it.col_idx] =
                ctc_greedy_decode(&data[k * stride..(k + 1) * stride], steps, classes, vocab);
        }
        Ok(())
    }

    fn recognize_box(
        &mut self,
        rgb: &RgbImage,
        b: TextBox,
        vocab: &[String],
    ) -> Result<String, String> {
        let (bw, bh) = (b.width(), b.height());
        if bw < 4 || bh < 4 {
            return Ok(String::new());
        }
        let rec_w = ((REC_HEIGHT as f32 * (bw as f32 / bh as f32)).ceil() as u32).max(8);
        let buf = preprocess::build_bgr_nchw(rgb, b, rec_w, REC_HEIGHT);
        let input = Value::from_shape([1, 3, REC_HEIGHT as usize, rec_w as usize], buf)
            .map_err(|e| format!("构造 Rec 输入张量失败: {e}"))?;
        let output = self
            .rec
            .run_one(input.into(), Some(self.run_opts()))
            .map_err(|e| format!("运行 OCR Rec 失败: {e}"))?;
        let (shape, data) = output
            .into_shape_vec::<f32, 3>()
            .map_err(|e| format!("读取 OCR Rec 输出失败: {e}"))?;
        Ok(ctc_greedy_decode(&data, shape[1], shape[2], vocab))
    }
}

fn collect_rec_items(page_rows: &[Vec<Vec<TextBox>>]) -> Vec<RecItem> {
    let mut items = Vec::new();
    for (page_idx, rows) in page_rows.iter().enumerate() {
        for (row_idx, row) in rows.iter().enumerate() {
            for (col_idx, &bbox) in row.iter().enumerate() {
                let (bw, bh) = (bbox.width(), bbox.height());
                if bw >= 4 && bh >= 4 {
                    let rec_w =
                        ((REC_HEIGHT as f32 * (bw as f32 / bh as f32)).ceil() as u32).max(8);
                    items.push(RecItem {
                        page_idx,
                        row_idx,
                        col_idx,
                        bbox,
                        rec_w,
                    });
                }
            }
        }
    }
    items
}

fn rec_batch_align_width(max_w: usize, dynamic_bucket: bool, first_rec_w: u32) -> usize {
    if dynamic_bucket && first_rec_w < REC_SHORT_WIDTH_THRESHOLD {
        max_w
    } else {
        max_w.div_ceil(8).max(1) * 8
    }
}

fn next_rec_chunk_end(items: &[RecItem], start: usize, max_batch: usize) -> usize {
    let first = items[start];
    let min_w = first.rec_w as f32;
    let mut end = start + 1;
    while end < items.len() && (end - start) < max_batch {
        let cur = items[end];
        if first.rec_w < REC_SHORT_WIDTH_THRESHOLD {
            if cur.rec_w != first.rec_w {
                break;
            }
        } else if (end - start) >= 2 && (cur.rec_w as f32) > min_w * REC_MAX_PAD_RATIO {
            break;
        }
        end += 1;
    }
    end
}

/// 离线 PP-OCR 引擎（纯 Rust `rten`），支持共享模型权重的多 Worker 页面级并行。
pub struct OcrEngine {
    det: Arc<Model>,
    rec: Arc<Model>,
    pub(super) primary: OcrWorker,
    pub(super) extra_workers: Vec<OcrWorker>,
    pub(super) vocab: Arc<Vec<String>>,
}

impl OcrEngine {
    /// 确保默认 PP-OCRv6 Small 模型就绪（缺失时自动下载），并加载引擎。
    #[allow(dead_code)]
    pub fn load_or_download(on_status: impl FnMut(&str)) -> Result<Self, String> {
        Self::load_or_download_tier(crate::paths::OcrModelTier::V6Small, on_status)
    }

    /// 确保指定档位 OCR 模型就绪（缺失时自动下载），并加载引擎。
    pub fn load_or_download_tier(
        tier: crate::paths::OcrModelTier,
        mut on_status: impl FnMut(&str),
    ) -> Result<Self, String> {
        let (det_path, rec_path) = ensure_ocr_models_for_tier(tier, &mut on_status)?;
        Self::load(&det_path, &rec_path)
    }

    /// 从已知路径加载引擎（并行初始化 Det 与 Rec 模型）。
    pub fn load(det_path: &Path, rec_path: &Path) -> Result<Self, String> {
        let (det, rec) = std::thread::scope(|s| -> Result<(Model, Model), String> {
            let h_det = s.spawn(|| load_rten_model(det_path, "Det"));
            let h_rec = s.spawn(|| load_rten_model(rec_path, "Rec"));
            let det = h_det
                .join()
                .map_err(|_| "加载 OCR Det 线程异常".to_string())??;
            let rec = h_rec
                .join()
                .map_err(|_| "加载 OCR Rec 线程异常".to_string())??;
            Ok((det, rec))
        })?;
        let vocab = Arc::new(load_vocab_from_model(&rec)?);
        let det = Arc::new(det);
        let rec = Arc::new(rec);
        let primary =
            OcrWorker::from_shared(Arc::clone(&det), Arc::clone(&rec), ocr_intra_threads());
        Ok(Self {
            det,
            rec,
            primary,
            extra_workers: Vec::new(),
            vocab,
        })
    }

    pub(super) fn ensure_workers(&mut self, target_workers: usize, worker_threads: usize) {
        let target_extra = target_workers.saturating_sub(1);
        while self.extra_workers.len() < target_extra {
            self.extra_workers.push(OcrWorker::from_shared(
                Arc::clone(&self.det),
                Arc::clone(&self.rec),
                worker_threads,
            ));
        }
    }

    /// 识别已解码 RGB 图像中的文字并按阅读顺序拼接为多行文本。
    #[allow(dead_code)]
    pub fn recognize_rgb(&mut self, rgb: &RgbImage) -> Result<String, String> {
        let mut out = self.primary.recognize_rgb_batch(&[rgb], &self.vocab)?;
        Ok(out.pop().unwrap_or_default())
    }

    /// 轻量级单页标题扫描：使用低分辨率检测，仅识别顶部区域与居中短标题框。
    #[allow(dead_code)]
    pub fn scan_page_headers(
        &mut self,
        rgb: &RgbImage,
    ) -> Result<Vec<lime_core::exercise_ocr::PageHeaderHit>, String> {
        let mut out = self.primary.scan_headers_batch(&[rgb], &self.vocab)?;
        Ok(out.pop().unwrap_or_default())
    }

    /// 多 Worker 并行解码与全页 OCR 识别（跨小批动态分桶 Rec，兼顾吞吐与识别精度）。
    pub fn recognize_jpegs_pipelined(
        &mut self,
        jpegs: &[&[u8]],
        on_page: impl FnMut(usize, usize),
    ) -> Result<Vec<String>, String> {
        self.recognize_jpegs_pipelined_cancellable(jpegs, None, on_page)
    }

    /// 可取消的多 Worker 并行全页 OCR 识别（避免波次硬屏障造成 Worker 长尾空转）。
    pub fn recognize_jpegs_pipelined_cancellable(
        &mut self,
        jpegs: &[&[u8]],
        cancel: Option<&std::sync::atomic::AtomicBool>,
        on_page: impl FnMut(usize, usize),
    ) -> Result<Vec<String>, String> {
        let batch_size = if jpegs.len() >= 4 { BODY_BATCH_SIZE } else { 1 };
        run_jpegs_parallel_batched(
            self,
            jpegs,
            batch_size,
            cancel,
            on_page,
            &|worker, rgbs, vocab| worker.recognize_rgb_batch(rgbs, vocab),
        )
    }

    /// 多 Worker 并行解码与轻量级批量标题目录扫描。
    pub fn scan_headers_pipelined(
        &mut self,
        jpegs: &[&[u8]],
        on_page: impl FnMut(usize, usize),
    ) -> Result<Vec<Vec<lime_core::exercise_ocr::PageHeaderHit>>, String> {
        run_jpegs_parallel_batched(
            self,
            jpegs,
            DET_BATCH_SIZE,
            None,
            on_page,
            &|worker, rgbs, vocab| worker.scan_headers_batch(rgbs, vocab),
        )
    }
}

#[cfg(test)]
#[path = "../ocr_tests.rs"]
mod tests;
