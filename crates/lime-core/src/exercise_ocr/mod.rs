//! 扫描版试题 OCR 文本后处理：
//! 1. 修复《听力宝典》等试卷中圆圈题号与圆圈选项；
//! 2. 解析 PDF 页码范围字符串（如 `"1-3, 5"`）；
//! 3. 按 `试卷A` / `试卷B` 等标题拆分多套试题、生成 PDF 试卷目录并匹配音频文件名。

mod catalog;
mod matching;
mod normalize;

use serde::{Deserialize, Serialize};

pub use catalog::{build_pdf_catalog, parse_page_range, split_ocr_papers};
pub use matching::{
    match_audios_to_papers, natural_cmp, pick_best_paper_index, pick_best_paper_with_score,
    score_audio_paper_pair, BatchMatchItem, MatchConfidence,
};
pub use normalize::normalize_ocr_exercise_text;

/// 多套试卷 PDF 的目录条目。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfPaperEntry {
    /// 供 UI 展示的标题，如 `"模拟试题1 试卷A (P1-2)"`。
    pub title: String,
    /// 用于匹配音频文件名的规范化关键字，如 `"模拟试题1 试卷A"`。
    pub match_key: String,
    /// 起始页（0-based，含）。
    pub start_page: usize,
    /// 结束页（0-based，含）。
    pub end_page: usize,
    /// 试卷内小标记，如 `"试卷A"` / `"试卷B"`。
    pub paper_marker: String,
}

/// 单页轻量级标题扫描命中的文本行及纵向相对位置。
#[derive(Debug, Clone)]
pub struct PageHeaderHit {
    pub text: String,
    /// 文本框纵向中心在页面高度中的比例 `[0.0, 1.0]`。
    pub y_ratio: f32,
}

#[cfg(test)]
#[path = "../exercise_ocr_tests.rs"]
mod tests;
