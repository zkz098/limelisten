//! 基于 ONNX Runtime + PP-OCRv4（RapidOCR）的离线扫描版 PDF OCR 引擎。
//!
//! 直接复用项目已有的 `ort` 动态库加载机制；模型首次使用时从 PyPI 镜像自动下载
//! `rapidocr_onnxruntime` 轻量 wheel（约 15.5 MB）并解压 `det` + `rec` ONNX 模型。

use crate::download::curl_download;
use crate::paths;
use image::{ImageFormat, RgbImage};
use ndarray::Array4;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const DET_MAX_SIDE: u32 = 1536;
const DET_THRESH: f32 = 0.30;
const DET_BOX_THRESH: f32 = 0.50;
const DET_UNCLIP_RATIO: f32 = 1.60;
const REC_HEIGHT: u32 = 48;
const REC_MIN_SCORE: f32 = 0.50;

/// 单个检测到的文本框（原图像素坐标）。
#[derive(Debug, Clone, Copy)]
struct TextBox {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl TextBox {
    fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    fn y_center(self) -> f32 {
        (self.y0 + self.y1) as f32 * 0.5
    }
}

/// 离线 PP-OCRv4 引擎。
pub struct OcrEngine {
    det: Session,
    rec: Session,
    det_input_name: String,
    rec_input_name: String,
    vocab: Vec<String>,
}

impl OcrEngine {
    /// 确保 ORT 动态库与 PP-OCRv4 模型就绪（缺失时自动下载），并加载引擎。
    pub fn load_or_download(mut on_status: impl FnMut(&str)) -> Result<Self, String> {
        let dylib = ensure_ort_available(&mut on_status)?;
        let (det_path, rec_path) = ensure_ocr_models(&mut on_status)?;
        Self::load(&dylib, &det_path, &rec_path)
    }

    /// 从已知路径加载引擎。
    pub fn load(dylib_path: &Path, det_path: &Path, rec_path: &Path) -> Result<Self, String> {
        let env = lime_tts::ensure_ort_env(dylib_path).map_err(|e| e.to_string())?;
        let det = Session::builder(env)
            .map_err(|e| format!("创建 OCR Det SessionBuilder 失败: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("设置 OCR 优化级别失败: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("设置 OCR 线程数失败: {e}"))?
            .commit_from_file(det_path)
            .map_err(|e| format!("加载 OCR Det 模型失败: {e}"))?;

        let rec = Session::builder(env)
            .map_err(|e| format!("创建 OCR Rec SessionBuilder 失败: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("设置 OCR 优化级别失败: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("设置 OCR 线程数失败: {e}"))?
            .commit_from_file(rec_path)
            .map_err(|e| format!("加载 OCR Rec 模型失败: {e}"))?;

        let det_input_name = det
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());
        let rec_input_name = rec
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let vocab = load_vocab_from_session(&rec)?;
        Ok(Self {
            det,
            rec,
            det_input_name,
            rec_input_name,
            vocab,
        })
    }

    /// 识别单页 JPEG 图像中的文字并按阅读顺序拼接为多行文本。
    pub fn recognize_jpeg(&mut self, jpeg_bytes: &[u8]) -> Result<String, String> {
        let dyn_img = image::load_from_memory_with_format(jpeg_bytes, ImageFormat::Jpeg)
            .map_err(|e| format!("解码 PDF 扫描图像失败: {e}"))?;
        let rgb = dyn_img.to_rgb8();
        let boxes = self.detect_boxes(&rgb)?;
        if boxes.is_empty() {
            return Ok(String::new());
        }
        let rows = group_boxes_into_rows(boxes);
        let mut lines = Vec::with_capacity(rows.len());
        for row in rows {
            let mut line = String::new();
            let mut prev_x1: Option<u32> = None;
            for b in row {
                let text = self.recognize_box(&rgb, b)?;
                if text.is_empty() {
                    continue;
                }
                if let Some(px1) = prev_x1 {
                    let gap = b.x0.saturating_sub(px1) as f32;
                    if gap > (b.height() as f32 * 0.35) && !line.ends_with(' ') {
                        line.push(' ');
                    }
                }
                line.push_str(&text);
                prev_x1 = Some(b.x1);
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_string());
            }
        }
        Ok(lines.join("\n"))
    }

    fn detect_boxes(&mut self, rgb: &RgbImage) -> Result<Vec<TextBox>, String> {
        let orig_w = rgb.width();
        let orig_h = rgb.height();
        let max_side = orig_w.max(orig_h).max(1);
        let scale = if max_side > DET_MAX_SIDE {
            DET_MAX_SIDE as f32 / max_side as f32
        } else {
            1.0
        };
        let det_w = (((orig_w as f32 * scale) / 32.0).round() as u32).max(1) * 32;
        let det_h = (((orig_h as f32 * scale) / 32.0).round() as u32).max(1) * 32;

        let input = build_bgr_nchw(rgb, 0, 0, orig_w, orig_h, det_w, det_h);
        let tensor = TensorRef::from_array_view(&input)
            .map_err(|e| format!("构造 Det 输入张量失败: {e}"))?;
        let outputs = self
            .det
            .run(ort::inputs![self.det_input_name.as_str() => tensor])
            .map_err(|e| format!("运行 OCR Det 失败: {e}"))?;

        let (_, out_val) = outputs
            .iter()
            .next()
            .ok_or_else(|| "OCR Det 无输出".to_string())?;
        let (shape, data) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取 OCR Det 输出失败: {e}"))?;
        if shape.len() < 4 {
            return Err(format!("意外的 Det 输出维度: {shape:?}"));
        }
        let h = shape[2] as usize;
        let w = shape[3] as usize;
        let prob = &data[..h * w];

        let raw_boxes = db_postprocess(prob, w, h);
        let sx = orig_w as f32 / det_w as f32;
        let sy = orig_h as f32 / det_h as f32;
        Ok(raw_boxes
            .into_iter()
            .map(|b| TextBox {
                x0: ((b.x0 as f32 * sx).floor() as u32).min(orig_w),
                y0: ((b.y0 as f32 * sy).floor() as u32).min(orig_h),
                x1: ((b.x1 as f32 * sx).ceil() as u32).min(orig_w),
                y1: ((b.y1 as f32 * sy).ceil() as u32).min(orig_h),
            })
            .filter(|b| b.width() >= 4 && b.height() >= 4)
            .collect())
    }

    fn recognize_box(&mut self, rgb: &RgbImage, b: TextBox) -> Result<String, String> {
        let bw = b.width();
        let bh = b.height();
        if bw < 4 || bh < 4 {
            return Ok(String::new());
        }
        let rec_w = ((REC_HEIGHT as f32 * (bw as f32 / bh as f32)).ceil() as u32).max(8);
        let input = build_bgr_nchw(rgb, b.x0, b.y0, bw, bh, rec_w, REC_HEIGHT);
        let tensor = TensorRef::from_array_view(&input)
            .map_err(|e| format!("构造 Rec 输入张量失败: {e}"))?;
        let outputs = self
            .rec
            .run(ort::inputs![self.rec_input_name.as_str() => tensor])
            .map_err(|e| format!("运行 OCR Rec 失败: {e}"))?;

        let (_, out_val) = outputs
            .iter()
            .next()
            .ok_or_else(|| "OCR Rec 无输出".to_string())?;
        let (shape, data) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取 OCR Rec 输出失败: {e}"))?;
        if shape.len() != 3 {
            return Err(format!("意外的 Rec 输出维度: {shape:?}"));
        }
        let steps = shape[1] as usize;
        let classes = shape[2] as usize;
        Ok(ctc_greedy_decode(data, steps, classes, &self.vocab))
    }
}

fn load_vocab_from_session(rec: &Session) -> Result<Vec<String>, String> {
    let meta = rec
        .metadata()
        .map_err(|e| format!("读取 OCR Rec 元数据失败: {e}"))?;
    let raw = meta
        .custom("character")
        .ok_or_else(|| "OCR Rec 模型缺少 character 字典元数据".to_string())?;
    let mut vocab = Vec::with_capacity(7000);
    vocab.push(String::new()); // 0 = CTC blank
    for line in raw.lines() {
        vocab.push(line.to_string());
    }
    vocab.push(" ".to_string());
    Ok(vocab)
}

fn ctc_greedy_decode(data: &[f32], steps: usize, classes: usize, vocab: &[String]) -> String {
    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut score_sum = 0.0f32;
    let mut score_cnt = 0usize;

    for t in 0..steps {
        let row = &data[t * classes..(t + 1) * classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch) = vocab.get(best_idx) {
                text.push_str(ch);
                score_sum += best_val;
                score_cnt += 1;
            }
        }
        prev_idx = best_idx;
    }

    if score_cnt == 0 || (score_sum / score_cnt as f32) < REC_MIN_SCORE {
        return String::new();
    }
    text
}

/// 将原图裁剪区域双线性缩放到 `(dst_w, dst_h)` 并输出 BGR NCHW `(val/255 - 0.5) / 0.5`。
fn build_bgr_nchw(
    rgb: &RgbImage,
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Array4<f32> {
    let mut arr = Array4::<f32>::zeros((1, 3, dst_h as usize, dst_w as usize));
    let scale_x = crop_w as f32 / dst_w as f32;
    let scale_y = crop_h as f32 / dst_h as f32;
    let max_x = (crop_x + crop_w).min(rgb.width()).saturating_sub(1);
    let max_y = (crop_y + crop_h).min(rgb.height()).saturating_sub(1);

    for dy in 0..dst_h {
        let sy =
            (crop_y as f32 + (dy as f32 + 0.5) * scale_y - 0.5).clamp(crop_y as f32, max_y as f32);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(max_y);
        let wy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = (crop_x as f32 + (dx as f32 + 0.5) * scale_x - 0.5)
                .clamp(crop_x as f32, max_x as f32);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(max_x);
            let wx = sx - x0 as f32;

            let p00 = rgb.get_pixel(x0, y0).0;
            let p10 = rgb.get_pixel(x1, y0).0;
            let p01 = rgb.get_pixel(x0, y1).0;
            let p11 = rgb.get_pixel(x1, y1).0;

            for c in 0..3 {
                let rgb_ch = 2 - c; // BGR 顺序
                let v0 = p00[rgb_ch] as f32 * (1.0 - wx) + p10[rgb_ch] as f32 * wx;
                let v1 = p01[rgb_ch] as f32 * (1.0 - wx) + p11[rgb_ch] as f32 * wx;
                let v = v0 * (1.0 - wy) + v1 * wy;
                arr[[0, c, dy as usize, dx as usize]] = (v / 255.0 - 0.5) / 0.5;
            }
        }
    }
    arr
}

fn db_postprocess(prob: &[f32], w: usize, h: usize) -> Vec<TextBox> {
    let dilated = dilate_prob_map(prob, w, h);
    let mut visited = vec![false; w * h];
    let mut boxes = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if !dilated[start] || visited[start] {
                continue;
            }
            let (min_x, min_y, max_x, max_y) = bfs_component(&dilated, &mut visited, w, h, sx, sy);
            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            if bw < 3.0 || bh < 3.0 {
                continue;
            }
            if box_mean_score(prob, w, min_x, min_y, max_x, max_y) < DET_BOX_THRESH {
                continue;
            }
            let offset = (bw * bh * DET_UNCLIP_RATIO) / (2.0 * (bw + bh));
            let x0 = (min_x as f32 - offset).max(0.0) as u32;
            let y0 = (min_y as f32 - offset).max(0.0) as u32;
            let x1 = ((max_x as f32 + 1.0 + offset).ceil() as u32).min(w as u32);
            let y1 = ((max_y as f32 + 1.0 + offset).ceil() as u32).min(h as u32);
            boxes.push(TextBox { x0, y0, x1, y1 });
        }
    }
    boxes
}

fn dilate_prob_map(prob: &[f32], w: usize, h: usize) -> Vec<bool> {
    let mut dilated = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if prob[y * w + x] <= DET_THRESH {
                continue;
            }
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(h - 1);
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(w - 1);
            for ny in y_lo..=y_hi {
                dilated[ny * w + x_lo..=ny * w + x_hi].fill(true);
            }
        }
    }
    dilated
}

fn bfs_component(
    dilated: &[bool],
    visited: &mut [bool],
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
) -> (usize, usize, usize, usize) {
    let mut queue = VecDeque::new();
    visited[sy * w + sx] = true;
    queue.push_back((sx, sy));
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx, sy, sx, sy);

    while let Some((cx, cy)) = queue.pop_front() {
        min_x = min_x.min(cx);
        min_y = min_y.min(cy);
        max_x = max_x.max(cx);
        max_y = max_y.max(cy);

        let neighbors = [
            (cx > 0).then(|| (cx - 1, cy)),
            (cx + 1 < w).then(|| (cx + 1, cy)),
            (cy > 0).then(|| (cx, cy - 1)),
            (cy + 1 < h).then(|| (cx, cy + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let idx = ny * w + nx;
            if dilated[idx] && !visited[idx] {
                visited[idx] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    (min_x, min_y, max_x, max_y)
}

fn box_mean_score(
    prob: &[f32],
    w: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for yy in min_y..=max_y {
        for &p in &prob[yy * w + min_x..=yy * w + max_x] {
            sum += p;
            cnt += 1;
        }
    }
    sum / cnt.max(1) as f32
}

fn group_boxes_into_rows(mut boxes: Vec<TextBox>) -> Vec<Vec<TextBox>> {
    boxes.sort_by(|a, b| {
        a.y_center()
            .partial_cmp(&b.y_center())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x0.cmp(&b.x0))
    });

    let mut rows: Vec<Vec<TextBox>> = Vec::new();
    for b in boxes {
        if let Some(last_row) = rows.last_mut() {
            let ref_box = last_row[0];
            let tol = (ref_box.height().min(b.height()) as f32 * 0.55).max(8.0);
            if (b.y_center() - ref_box.y_center()).abs() <= tol {
                last_row.push(b);
                continue;
            }
        }
        rows.push(vec![b]);
    }
    for row in &mut rows {
        row.sort_by_key(|b| b.x0);
    }
    rows
}

fn ensure_ort_available(on_status: &mut impl FnMut(&str)) -> Result<PathBuf, String> {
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

fn ensure_ocr_models(on_status: &mut impl FnMut(&str)) -> Result<(PathBuf, PathBuf), String> {
    if let (Some(det), Some(rec)) = (paths::find_ocr_det_model(), paths::find_ocr_rec_model()) {
        return Ok((det, rec));
    }
    let dir = paths::ocr_models_dir();
    let whl = dir.join("rapidocr.whl");
    download_any_mirror(
        paths::RAPIDOCR_WHL_URLS,
        &whl,
        paths::RAPIDOCR_WHL_BYTES,
        "PP-OCRv4 模型包",
        on_status,
    )?;
    on_status("正在解压 PP-OCRv4 模型…");
    let det_dest = dir.join(paths::OCR_DET_FILENAME);
    let rec_dest = dir.join(paths::OCR_REC_FILENAME);
    let res = extract_ocr_models(&whl, &det_dest, &rec_dest);
    let _ = std::fs::remove_file(&whl);
    res?;
    Ok((det_dest, rec_dest))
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
        let mut out =
            std::fs::File::create(target).map_err(|e| format!("创建模型文件失败: {e}"))?;
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("解压模型失败: {e}"))?;
        out.write_all(&buf)
            .map_err(|e| format!("写入模型失败: {e}"))?;
    }

    if got_det && got_rec {
        Ok(())
    } else {
        Err("压缩包内未找到完整的 PP-OCRv4 det/rec 模型".into())
    }
}

/// 从扫描版 PDF 字节中逐页提取图像并执行离线 PP-OCRv4 识别与试题文本修复。
pub fn extract_pdf_text_with_ocr(
    bytes: &[u8],
    page_range: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<String, String> {
    on_status("正在提取 PDF 扫描页…");
    let pages = lime_core::pdf::extract_pdf_jpegs(bytes).map_err(|e| e.to_string())?;
    let indices: Vec<usize> = match page_range {
        Some(spec) => lime_core::exercise_ocr::parse_page_range(spec, pages.len())?
            .unwrap_or_else(|| (0..pages.len()).collect()),
        None => (0..pages.len()).collect(),
    };
    let total = indices.len();
    let mut engine = OcrEngine::load_or_download(&mut on_status)?;
    let mut out = Vec::with_capacity(total);
    for (pos, page_idx) in indices.into_iter().enumerate() {
        on_status(&format!(
            "正在 OCR 识别第 {}/{} 页（PDF 第 {} 页）…",
            pos + 1,
            total,
            page_idx + 1
        ));
        let text = engine.recognize_jpeg(&pages[page_idx].jpeg)?;
        if !text.trim().is_empty() {
            out.push(text);
        }
    }
    if out.is_empty() {
        return Err("未能从 PDF 扫描页中识别出有效文字".into());
    }
    Ok(lime_core::exercise_ocr::normalize_ocr_exercise_text(
        &out.join("\n\n"),
    ))
}

/// 统一处理 `.docx` / `.pdf` 试题文件提取，并按需截取听力部分。
pub fn extract_exercise_file(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    on_status: impl FnMut(&str),
) -> Result<(String, Option<String>), String> {
    const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_FILE_BYTES {
        return Err("文件过大（超过 64 MB）".into());
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let is_pdf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    let text = if is_pdf {
        extract_pdf_text_with_ocr(&bytes, Some(page_range), on_status)?
    } else {
        lime_core::docx::extract_docx_text(&bytes).map_err(|e| e.to_string())?
    };
    if !listening_only || is_pdf {
        return Ok((text, None));
    }
    let section = lime_core::exercise_section::extract_listening_section(&text);
    let notice = (!section.found)
        .then(|| "未识别到听力部分标题，已导入全文，请手动检查是否包含阅读题".to_string());
    Ok((section.text, notice))
}

/// 根据当前音频文件名自动匹配最可能的试卷下标（如文件名含 `试卷B` 则优先选中）。
pub fn pick_initial_paper_index(papers: &[(String, String)], audio_path: Option<&Path>) -> usize {
    let Some(name) = audio_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    else {
        return 0;
    };
    papers
        .iter()
        .position(|(title, _)| name.contains(title))
        .unwrap_or(0)
}

/// 将提取到的试题文本按试卷拆分并刷新导入弹窗 UI。
pub fn apply_loaded_exercise_text(
    ui: &crate::MainWindow,
    ocr_papers: &mut Vec<(String, String)>,
    audio_path: Option<&Path>,
    file_name: &str,
    text: String,
    notice: Option<String>,
) {
    let papers = lime_core::exercise_ocr::split_ocr_papers(&text);
    let idx = pick_initial_paper_index(&papers, audio_path);
    let names: Vec<slint::SharedString> = papers.iter().map(|(t, _)| t.as_str().into()).collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use lime_core::{ExerciseMode, INTRO_TITLE};

    #[test]
    fn real_pdf_and_audio_end_to_end_when_present() {
        let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
        let audio_path = Path::new(
            "../../听力宝典音频1-12/008 2026版高考英语听力宝典强化训练 天津版-模拟试题1 试卷A 英美.mp3",
        );
        if !pdf_path.is_file() || !audio_path.is_file() {
            return;
        }

        let pdf_bytes = std::fs::read(pdf_path).expect("read pdf");
        let ocr_text =
            extract_pdf_text_with_ocr(&pdf_bytes, Some("1-2"), |_| {}).expect("ocr pages 1-2");
        let papers = lime_core::exercise_ocr::split_ocr_papers(&ocr_text);
        assert!(
            papers.len() >= 2,
            "expected 试卷A and 试卷B, got {}",
            papers.len()
        );

        let idx = pick_initial_paper_index(&papers, Some(audio_path));
        assert_eq!(papers[idx].0, "试卷A");

        let core = crate::cli::analyze_and_export_wav(audio_path, |_| {}).expect("analyze audio");
        let raw_mat_count = crate::tianjin_merge::count_non_intro_materials(&core.chapters);
        let parsed = crate::tianjin_merge::parse_exercises_for_mode(
            &papers[idx].1,
            raw_mat_count,
            ExerciseMode::TianjinGaokao,
        );
        assert_eq!(parsed.len(), 8, "试卷A should parse into 8 material groups");
        let total_q: usize = parsed.iter().map(|m| m.questions.len()).sum();
        assert_eq!(total_q, 15, "试卷A should have 15 questions");
        for m in &parsed {
            for q in &m.questions {
                assert_eq!(q.options.len(), 3, "Q{} options: {:?}", q.num, q.options);
            }
        }

        let merged = crate::tianjin_merge::maybe_merge_tianjin_chapters(
            &core.chapters,
            parsed.len(),
            Some(audio_path),
            ExerciseMode::TianjinGaokao,
            raw_mat_count,
        )
        .expect("should merge excess materials");
        assert_eq!(merged.merged, 4);
        let final_mats: Vec<_> = merged
            .chapters
            .iter()
            .filter(|c| c.is_material() && c.title != INTRO_TITLE)
            .collect();
        assert_eq!(final_mats.len(), 8);
    }
}
