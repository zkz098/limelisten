//! 命令行模式：切分、断言、转写、引擎自测。GUI 与 CLI 共用同一套分析函数。

mod benchmark;
mod commands;
mod streaming;

pub use benchmark::{cmd_benchmark, prepare_benchmark_wav};
pub use commands::{
    cmd_analyze, cmd_assert, cmd_chapters, cmd_export_limed, cmd_show_limed, cmd_transcribe,
};
pub use streaming::{
    analyze, analyze_and_export_wav, export_16k_wav, transcribe, wav_16k_path, AnalysisCore,
};

use crate::paths;
use lime_core::{Chapter, ChapterLevel, Sentence};

/// 当前转写管线的指纹（模型 + 解码参数 + 语言）。
pub fn asr_fingerprint() -> Option<String> {
    let model = paths::default_model();
    Some(lime_asr::pipeline_fingerprint(
        model.as_deref(),
        lime_asr::DEFAULT_LANGUAGE,
    ))
}

/// 只含解码参数 + 语言的指纹：`.limed` 这类可拷贝分享的缓存按它判有效。
pub fn asr_params_fingerprint() -> Option<String> {
    Some(lime_asr::pipeline_params_fingerprint(
        lime_asr::DEFAULT_LANGUAGE,
    ))
}

/// 转写所用模型的名字（落库展示用）。
pub fn asr_model_label() -> String {
    paths::default_model()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .unwrap_or_else(|| "parakeet-tdt".into())
}

/// 把句子归属到“题”级章节（没有题级则归属材料级）
pub fn assign_sentences_to_chapters(sentences: &mut [Sentence], chapters: &[Chapter]) {
    let q: Vec<(usize, u64, u64)> = chapters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.level == ChapterLevel::Question)
        .map(|(i, c)| (i, c.start_ms, c.end_ms))
        .collect();
    let m: Vec<(usize, u64, u64)> = chapters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.level == ChapterLevel::Material)
        .map(|(i, c)| (i, c.start_ms, c.end_ms))
        .collect();
    for s in sentences.iter_mut() {
        let mid = s.start_ms + (s.end_ms - s.start_ms) / 2;
        s.chapter = q
            .iter()
            .find(|(_, a, b)| mid >= *a && mid < *b)
            .or_else(|| m.iter().find(|(_, a, b)| mid >= *a && mid < *b))
            .map(|(i, _, _)| *i);
    }
}

pub fn fmt_ms(ms: u64) -> String {
    let total = ms / 1000;
    let (m, s) = (total / 60, total % 60);
    format!("{m:02}:{s:02}.{:01}", (ms % 1000) / 100)
}

/// 打印两级章节树（与左侧导航同构，用于核对材料/题是否归位）。
pub fn print_chapter_tree(chapters: &[Chapter], limit: usize) {
    let n_mat = chapters.iter().filter(|c| c.is_material()).count();
    println!(
        "  共 {} 节：{} 材料 / {} 题 · 规范顺序 {}",
        chapters.len(),
        n_mat,
        chapters.len() - n_mat,
        if lime_core::chapters_are_canonical(chapters) {
            "✓"
        } else {
            "✗ (需要 normalize)"
        }
    );
    for c in chapters.iter().take(limit) {
        let indent = if c.is_material() { "" } else { "    " };
        println!(
            "  {indent}{:?} {:<22} {:>9} – {:>9}  conf={:.2}{}",
            c.seq,
            c.title,
            fmt_ms(c.start_ms),
            fmt_ms(c.end_ms),
            c.confidence,
            if c.locked { " [人工锁定]" } else { "" }
        );
    }
    if chapters.len() > limit {
        println!("  ... 以及其他 {} 个章节", chapters.len() - limit);
    }
}

#[cfg(test)]
#[path = "../cli_tests.rs"]
mod tests;
