//! 批量配对向导的配对计算与表格增量刷新辅助函数。

use super::{BatchPackState, BatchPairItem};
use crate::{cli, BatchPairRow, MainWindow};
use lime_core::exercise_ocr::{match_audios_to_papers, MatchConfidence, PdfPaperEntry};
use slint::{Model, ModelRc, VecModel};
use std::collections::HashMap;
use std::rc::Rc;

pub(super) fn rebuild_auto_pairs(st: &mut BatchPackState) {
    let audio_names: Vec<&str> = st.audios.iter().map(|a| a.filename.as_str()).collect();
    let paper_keys: Vec<&str> = st.papers.iter().map(|p| p.match_key.as_str()).collect();
    let matches = match_audios_to_papers(&audio_names, &paper_keys);

    st.pairs = st
        .audios
        .iter()
        .enumerate()
        .map(|(idx, audio)| {
            let m = &matches[idx];
            BatchPairItem {
                audio: audio.clone(),
                enabled: true,
                title: audio.default_title.clone(),
                paper_idx: m.paper_idx,
                base_confidence: m.confidence,
                confidence: m.confidence,
            }
        })
        .collect();
    recompute_confidences(&mut st.pairs);
}

pub(super) fn recompute_confidences(pairs: &mut [BatchPairItem]) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for p in pairs.iter() {
        if p.enabled {
            if let Some(pi) = p.paper_idx {
                *counts.entry(pi).or_insert(0) += 1;
            }
        }
    }
    for p in pairs.iter_mut() {
        p.confidence = match p.paper_idx {
            None => MatchConfidence::Unmatched,
            Some(pi) => {
                if p.enabled && counts.get(&pi).copied().unwrap_or(0) > 1 {
                    MatchConfidence::Conflict
                } else if p.base_confidence == MatchConfidence::Medium {
                    MatchConfidence::Medium
                } else {
                    MatchConfidence::High
                }
            }
        };
    }
}

fn build_pair_row(idx: usize, item: &BatchPairItem, papers: &[PdfPaperEntry]) -> BatchPairRow {
    let (conf_code, conf_label) = match item.confidence {
        MatchConfidence::High => (0, "高置信"),
        MatchConfidence::Medium => (1, "需确认"),
        MatchConfidence::Conflict => (2, "冲突"),
        MatchConfidence::Unmatched => (3, "未匹配"),
    };
    let paper_title = item
        .paper_idx
        .and_then(|pi| papers.get(pi))
        .map(|e| e.title.clone())
        .unwrap_or_else(|| "（不绑定试题 / 仅音频）".to_string());
    let cache_badge = match (
        item.audio.has_subtitles,
        item.audio.has_chapters,
        item.audio.has_exercises,
    ) {
        (true, _, true) => "已有字幕/章节/试题",
        (true, _, false) => "已有字幕与章节",
        (false, true, true) => "已有章节与试题",
        (false, true, false) => "已有章节缓存",
        (false, false, true) => "已有试题 · 待切分",
        (false, false, false) => "待自动切分",
    };
    BatchPairRow {
        row_index: idx as i32,
        enabled: item.enabled,
        title: item.title.clone().into(),
        filename: item.audio.filename.clone().into(),
        duration_str: cli::fmt_ms(item.audio.info.duration_ms).into(),
        cache_badge: cache_badge.into(),
        paper_idx: item.paper_idx.map(|i| i as i32).unwrap_or(-1),
        paper_title: paper_title.into(),
        confidence: conf_code,
        confidence_label: conf_label.into(),
    }
}

pub(super) fn sync_pairing_ui(ui: &MainWindow, st: &mut BatchPackState) {
    let (mut matched, mut review, mut conflict, mut unmatched) = (0i32, 0i32, 0i32, 0i32);
    let (mut enabled_count, mut enabled_with_paper) = (0i32, 0i32);
    let mut rows = Vec::with_capacity(st.pairs.len());

    for (idx, item) in st.pairs.iter().enumerate() {
        if item.enabled {
            enabled_count += 1;
            if item.paper_idx.is_some() {
                enabled_with_paper += 1;
            }
        }
        match item.confidence {
            MatchConfidence::High => matched += 1,
            MatchConfidence::Medium => review += 1,
            MatchConfidence::Conflict => conflict += 1,
            MatchConfidence::Unmatched => unmatched += 1,
        }
        if st.only_anomalies && item.confidence == MatchConfidence::High {
            continue;
        }
        rows.push(build_pair_row(idx, item, &st.papers));
    }

    ui.set_bp_matched_count(matched);
    ui.set_bp_review_count(review);
    ui.set_bp_conflict_count(conflict);
    ui.set_bp_unmatched_count(unmatched);
    ui.set_bp_enabled_count(enabled_count);
    ui.set_bp_enabled_with_paper_count(enabled_with_paper);

    let model = st.rows_model.get_or_insert_with(|| {
        let m = Rc::new(VecModel::default());
        ui.set_bp_rows(ModelRc::from(m.clone()));
        m
    });
    if model.row_count() == rows.len() {
        for (i, row) in rows.into_iter().enumerate() {
            if model.row_data(i).as_ref() != Some(&row) {
                model.set_row_data(i, row);
            }
        }
    } else {
        model.set_vec(rows);
    }
}
