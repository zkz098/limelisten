//! OCR 图像解码、预处理（BGR NCHW 缩放归一化）、DB 后处理与 CTC 贪心解码。

use image::{ImageFormat, RgbImage};
use std::collections::VecDeque;

pub(super) const DET_MAX_SIDE: u32 = 1024;
pub(super) const CATALOG_DET_MAX_SIDE: u32 = 480;
const DET_THRESH: f32 = 0.30;
const DET_BOX_THRESH: f32 = 0.50;
const DET_UNCLIP_RATIO: f32 = 1.60;
pub(super) const REC_HEIGHT: u32 = 48;
const REC_MIN_SCORE: f32 = 0.50;

/// 单个检测到的文本框（原图像素坐标）。
#[derive(Debug, Clone, Copy)]
pub(super) struct TextBox {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl TextBox {
    pub fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    pub fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    pub fn y_center(self) -> f32 {
        (self.y0 + self.y1) as f32 * 0.5
    }
}

pub(super) fn decode_jpeg_rgb(jpeg_bytes: &[u8]) -> Result<RgbImage, String> {
    image::load_from_memory_with_format(jpeg_bytes, ImageFormat::Jpeg)
        .map(|img| img.to_rgb8())
        .map_err(|e| format!("解码 PDF 扫描图像失败: {e}"))
}

pub(super) fn det_target_dims(orig_w: u32, orig_h: u32, max_side_limit: u32) -> (u32, u32) {
    let max_side = orig_w.max(orig_h).max(1);
    let scale = if max_side > max_side_limit {
        max_side_limit as f32 / max_side as f32
    } else {
        1.0
    };
    let det_w = (((orig_w as f32 * scale) / 32.0).round() as u32).max(1) * 32;
    let det_h = (((orig_h as f32 * scale) / 32.0).round() as u32).max(1) * 32;
    (det_w, det_h)
}

pub(super) fn map_raw_boxes(
    raw_boxes: Vec<TextBox>,
    orig_w: u32,
    orig_h: u32,
    det_w: u32,
    det_h: u32,
) -> Vec<TextBox> {
    let sx = orig_w as f32 / det_w as f32;
    let sy = orig_h as f32 / det_h as f32;
    raw_boxes
        .into_iter()
        .map(|b| TextBox {
            x0: ((b.x0 as f32 * sx).floor() as u32).min(orig_w),
            y0: ((b.y0 as f32 * sy).floor() as u32).min(orig_h),
            x1: ((b.x1 as f32 * sx).ceil() as u32).min(orig_w),
            y1: ((b.y1 as f32 * sy).ceil() as u32).min(orig_h),
        })
        .filter(|b| b.width() >= 4 && b.height() >= 4)
        .collect()
}

pub(super) fn filter_header_candidates(
    boxes: Vec<TextBox>,
    img_w: u32,
    img_h: u32,
) -> Vec<TextBox> {
    let w_f = img_w.max(1) as f32;
    let h_f = img_h.max(1) as f32;
    boxes
        .into_iter()
        .filter(|b| {
            let y_ratio = b.y_center() / h_f;
            let x_center = (b.x0 + b.x1) as f32 * 0.5 / w_f;
            let w_ratio = b.width() as f32 / w_f;
            y_ratio <= 0.28 || ((0.25..=0.75).contains(&x_center) && w_ratio <= 0.45)
        })
        .collect()
}

pub(super) fn build_header_hits(
    rows: &[Vec<TextBox>],
    row_texts: &[Vec<String>],
    img_h: u32,
) -> Vec<lime_core::exercise_ocr::PageHeaderHit> {
    let h_f = img_h.max(1) as f32;
    let mut hits = Vec::with_capacity(rows.len());
    for (row, texts) in rows.iter().zip(row_texts.iter()) {
        let text = join_row_text(row, texts);
        if text.is_empty() {
            continue;
        }
        let y_avg = row.iter().map(|b| b.y_center()).sum::<f32>() / row.len().max(1) as f32 / h_f;
        hits.push(lime_core::exercise_ocr::PageHeaderHit {
            text,
            y_ratio: y_avg,
        });
    }
    hits
}

pub(super) fn join_page_lines(rows: &[Vec<TextBox>], row_texts: &[Vec<String>]) -> String {
    let lines: Vec<String> = rows
        .iter()
        .zip(row_texts.iter())
        .filter_map(|(row, texts)| {
            let line = join_row_text(row, texts);
            (!line.is_empty()).then_some(line)
        })
        .collect();
    lines.join("\n")
}

pub(super) fn argmax_f32(row: &[f32]) -> (usize, f32) {
    let mut best_vals = [f32::NEG_INFINITY; 8];
    let mut best_idxs = [0u32; 8];
    let (chunks, remainder) = row.as_chunks::<8>();
    let rem_base = row.len() - remainder.len();

    for (ci, chunk) in chunks.iter().enumerate() {
        let base = (ci * 8) as u32;
        for k in 0..8 {
            let v = chunk[k];
            if v > best_vals[k] {
                best_vals[k] = v;
                best_idxs[k] = base + k as u32;
            }
        }
    }

    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for k in 0..8 {
        let idx = best_idxs[k] as usize;
        let v = best_vals[k];
        if v > best_val || (v == best_val && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    for (k, &v) in remainder.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = rem_base + k;
        }
    }
    (best_idx, best_val)
}

pub(super) fn ctc_greedy_decode(
    data: &[f32],
    steps: usize,
    classes: usize,
    vocab: &[String],
) -> String {
    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut score_sum = 0.0f32;
    let mut score_cnt = 0usize;

    for t in 0..steps {
        let row = &data[t * classes..(t + 1) * classes];
        let (best_idx, best_val) = argmax_f32(row);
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

/// 将原图裁剪区域双线性缩放到 `(dst_w, dst_h)` 并写入指定 `stride_w` 的 BGR NCHW 缓冲。
pub(super) fn write_bgr_nchw_into(
    rgb: &RgbImage,
    crop: TextBox,
    dst_w: u32,
    dst_h: u32,
    stride_w: usize,
    dst: &mut [f32],
) {
    let (crop_w, crop_h) = (crop.width(), crop.height());
    let img_w = rgb.width() as usize;
    let raw = rgb.as_raw();
    let scale_x = crop_w as f32 / dst_w as f32;
    let scale_y = crop_h as f32 / dst_h as f32;
    let max_x = crop.x1.min(rgb.width()).saturating_sub(1);
    let max_y = crop.y1.min(rgb.height()).saturating_sub(1);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    let plane = dh * stride_w;
    let x_lut: Vec<(usize, usize, f32)> = (0..dw)
        .map(|dx| {
            let sx = (crop.x0 as f32 + (dx as f32 + 0.5) * scale_x - 0.5)
                .clamp(crop.x0 as f32, max_x as f32);
            let x0 = sx.floor() as u32;
            (
                x0 as usize * 3,
                (x0 + 1).min(max_x) as usize * 3,
                sx - x0 as f32,
            )
        })
        .collect();
    let (b_plane, rest) = dst.split_at_mut(plane);
    let (g_plane, r_plane) = rest.split_at_mut(plane);
    let norm = 2.0 / 255.0;
    for dy in 0..dh {
        let sy = (crop.y0 as f32 + (dy as f32 + 0.5) * scale_y - 0.5)
            .clamp(crop.y0 as f32, max_y as f32);
        let y0 = sy.floor() as u32;
        let wy = sy - y0 as f32;
        let iwy = 1.0 - wy;
        let row0 = &raw[y0 as usize * img_w * 3..];
        let row1 = &raw[(y0 + 1).min(max_y) as usize * img_w * 3..];
        let dst_off = dy * stride_w;
        for (dx, &(x0_off, x1_off, wx)) in x_lut.iter().enumerate() {
            let iwx = 1.0 - wx;
            let idx = dst_off + dx;
            let ch = |c: usize| -> f32 {
                let v0 = row0[x0_off + c] as f32 * iwx + row0[x1_off + c] as f32 * wx;
                let v1 = row1[x0_off + c] as f32 * iwx + row1[x1_off + c] as f32 * wx;
                (v0 * iwy + v1 * wy) * norm - 1.0
            };
            b_plane[idx] = ch(2);
            g_plane[idx] = ch(1);
            r_plane[idx] = ch(0);
        }
    }
}

/// 将原图裁剪区域双线性缩放到 `(dst_w, dst_h)` 并输出平铺 BGR NCHW `(val/255 - 0.5) / 0.5`。
pub(super) fn build_bgr_nchw(rgb: &RgbImage, crop: TextBox, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let mut data = vec![0.0f32; 3 * dst_h as usize * dst_w as usize];
    write_bgr_nchw_into(rgb, crop, dst_w, dst_h, dst_w as usize, &mut data);
    data
}

pub(super) fn db_postprocess(prob: &[f32], w: usize, h: usize) -> Vec<TextBox> {
    let dilated = dilate_prob_map(prob, w, h);
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::with_capacity(256);
    let mut boxes = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if !dilated[start] || visited[start] {
                continue;
            }
            let (min_x, min_y, max_x, max_y) =
                bfs_component(&dilated, &mut visited, &mut queue, w, h, sx, sy);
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
    queue: &mut VecDeque<(usize, usize)>,
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
) -> (usize, usize, usize, usize) {
    queue.clear();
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

pub(super) fn group_boxes_into_rows(mut boxes: Vec<TextBox>) -> Vec<Vec<TextBox>> {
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

fn join_row_text(row: &[TextBox], texts: &[String]) -> String {
    let mut line = String::new();
    let mut prev_x1: Option<u32> = None;
    for (b, text) in row.iter().zip(texts.iter()) {
        if text.is_empty() {
            continue;
        }
        if let Some(px1) = prev_x1 {
            let gap = b.x0.saturating_sub(px1) as f32;
            if gap > (b.height() as f32 * 0.35) && !line.ends_with(' ') {
                line.push(' ');
            }
        }
        line.push_str(text);
        prev_x1 = Some(b.x1);
    }
    line.trim().to_string()
}
