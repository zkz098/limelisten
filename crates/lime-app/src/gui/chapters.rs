//! 章节规范化、折叠/展开、行构造、步进以及播放进度/统计队列辅助。

use super::exercises::update_exercise_sync;
use super::GuiState;
use crate::{ChapterRow, MainWindow};
use lime_audio::Engine;
use lime_core::{normalize_chapters, Chapter};
use lime_store::Store;
use slint::{ModelRc, VecModel};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::Ordering;

pub(super) fn apply_range(st: &GuiState, ui: &MainWindow, a: u64, b: u64) {
    if let Some(eng) = st.engine.as_ref() {
        eng.set_loop(a, b, st.loop_count);
        eng.set_stop_at(if st.auto_pause { b } else { 0 });
        eng.seek_ms(a);
    }
    ui.set_position(a as f32);
}

pub(super) fn queue_progress(st: &GuiState, store: &Store, media_id: i64, pos_ms: u64, ord: u32) {
    if let Some(saver) = st.progress_saver.as_ref() {
        saver.save(media_id, pos_ms, ord);
    } else {
        let _ = store.save_progress(media_id, pos_ms, ord);
    }
}

pub(super) fn queue_bump_stat(
    st: &GuiState,
    store: &Store,
    media_id: i64,
    chapter_id: i64,
    loops: bool,
) {
    if let Some(saver) = st.progress_saver.as_ref() {
        saver.bump_stat(media_id, chapter_id, loops);
    } else {
        let _ = store.bump_stat(media_id, chapter_id, loops);
    }
}

pub(super) fn create_engine_at(st: &GuiState, path: &Path, ms: u64) -> lime_core::Result<Engine> {
    if let Some(core) = st.core.as_ref() {
        Engine::new_at_with_info(path, core.info, ms)
    } else {
        Engine::new_at(path, ms)
    }
}

pub(super) fn queue_current_progress(ui: &MainWindow, st: &GuiState, store: &Store, pos_ms: u64) {
    if let Some(mid) = st.media_id {
        let ord = (ui.get_current().max(0) + 1) as u32;
        queue_progress(st, store, mid, pos_ms, ord);
    }
}

pub(super) fn flush_and_cancel_current_track(ui: &MainWindow, st: &GuiState, store: &Store) {
    if let Some(cancel) = st.transcribe_cancel.as_ref() {
        cancel.store(true, Ordering::SeqCst);
    }
    let pos = st
        .engine
        .as_ref()
        .map(|e| e.shared().pos_ms())
        .unwrap_or_else(|| ui.get_position().max(0.0).round() as u64);
    queue_current_progress(ui, st, store, pos);
}

pub(super) fn canonical_chapters(list: &[Chapter]) -> Vec<Chapter> {
    normalize_chapters(list)
}

pub(super) fn save_and_reload_chapters(
    store: &Rc<RefCell<Store>>,
    media_id: Option<i64>,
    fresh: Vec<Chapter>,
) -> Vec<Chapter> {
    let Some(mid) = media_id else {
        return fresh;
    };
    let fresh = canonical_chapters(&fresh);
    match store.borrow().load_chapters(mid) {
        Ok(existing) if !existing.is_empty() && existing == fresh => return existing,
        _ => {}
    }
    if let Err(e) = store.borrow().replace_chapters(mid, &fresh) {
        eprintln!("[limelisten] 章节落库失败: {e}");
    }
    match store.borrow().load_chapters(mid) {
        Ok(saved) if !saved.is_empty() => saved,
        _ => fresh,
    }
}

pub(super) fn reload_chapters(
    ui: &MainWindow,
    st: &mut GuiState,
    chapters: Vec<Chapter>,
    keep_seq: u32,
) {
    let hidden = hidden_rows(&chapters, &st.collapsed_materials);
    let current = chapters
        .iter()
        .position(|c| c.seq == keep_seq)
        .map(|p| uncloak_current(&chapters, &hidden, p as i32))
        .unwrap_or(-1);
    let rows = chapter_rows_from_list(&chapters, &st.collapsed_materials);
    let total = chapters.len() as i32;
    let range = chapters
        .get(current.max(0) as usize)
        .map(|c| (c.start_ms, c.end_ms));

    if let Some(core) = st.core.as_mut() {
        core.chapters = chapters;
    }
    ui.set_chapter_total(total);
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
    ui.set_current(current);
    if let Some((a, b)) = range {
        apply_range(st, ui, a, b);
    }
}

pub(super) fn set_chapter_rows(
    ui: &MainWindow,
    chapters: &[Chapter],
    collapsed: &HashMap<u32, bool>,
) {
    let rows = chapter_rows_from_list(chapters, collapsed);
    ui.set_chapter_total(chapters.len() as i32);
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
}

pub(super) fn material_collapsed(
    chapters: &[Chapter],
    collapsed: &HashMap<u32, bool>,
    idx: usize,
) -> bool {
    let Some(c) = chapters.get(idx) else {
        return false;
    };
    if !c.is_material() {
        return false;
    }
    let intro_seq = chapters.iter().find(|c| c.is_material()).map(|c| c.seq);
    collapsed
        .get(&c.seq)
        .copied()
        .unwrap_or(Some(c.seq) == intro_seq)
}

pub(super) fn hidden_rows(chapters: &[Chapter], collapsed: &HashMap<u32, bool>) -> Vec<bool> {
    let mut hidden = vec![false; chapters.len()];
    for (i, c) in chapters.iter().enumerate() {
        if let Some(p) = c.parent {
            if p < chapters.len() {
                hidden[i] = material_collapsed(chapters, collapsed, p);
            }
        }
    }
    hidden
}

pub(super) fn step_visible(chapters: &[Chapter], hidden: &[bool], cur: i32, dir: i32) -> i32 {
    let n = chapters.len() as i32;
    if n == 0 {
        return cur;
    }
    let mut i = cur + dir;
    while i >= 0 && i < n {
        if !hidden[i as usize] {
            return i;
        }
        i += dir;
    }
    cur.clamp(0, n - 1)
}

pub(super) fn uncloak_current(chapters: &[Chapter], hidden: &[bool], cur: i32) -> i32 {
    let idx = cur as usize;
    if cur < 0 || idx >= chapters.len() || !hidden[idx] {
        return cur;
    }
    chapters[idx].parent.map(|p| p as i32).unwrap_or(cur)
}

pub(super) fn chapters_summary(chapters: &[Chapter]) -> String {
    let n_mat = chapters.iter().filter(|c| c.is_material()).count();
    let n_q = chapters.len() - n_mat;
    let has_intro = chapters
        .iter()
        .find(|c| c.is_material())
        .is_some_and(|c| c.title.trim() == lime_core::INTRO_TITLE);
    if has_intro && n_mat > 1 {
        format!("引言 + {} 材料 / {} 遍", n_mat - 1, n_q)
    } else {
        format!("{n_mat} 材料 / {n_q} 遍")
    }
}

pub(super) fn chapter_rows_from_list(
    chapters: &[Chapter],
    collapsed: &HashMap<u32, bool>,
) -> Vec<ChapterRow> {
    debug_assert!(
        lime_core::chapters_are_canonical(chapters),
        "章节列表必须先是「材料 → 其题」规范顺序，否则左侧导航会错位: {chapters:?}"
    );
    let hidden = hidden_rows(chapters, collapsed);
    let mut sub_counts = vec![0i32; chapters.len()];
    for c in chapters.iter() {
        if let Some(p) = c.parent {
            if p < chapters.len() {
                sub_counts[p] += 1;
            }
        }
    }
    chapters
        .iter()
        .enumerate()
        .filter(|(i, _)| !hidden[*i])
        .map(|(i, c)| ChapterRow {
            chapter_index: i as i32,
            title: c.title.clone().into(),
            time_range: format!(
                "{} – {}",
                crate::cli::fmt_ms(c.start_ms),
                crate::cli::fmt_ms(c.end_ms)
            )
            .into(),
            level: if c.is_material() { 0 } else { 1 },
            sub_count: sub_counts[i],
            confidence: c.confidence,
            low_confidence: c.confidence < 0.8,
            locked: c.locked,
            collapsed: c.is_material() && material_collapsed(chapters, collapsed, i),
        })
        .collect()
}

pub(super) fn select_chapter_row(ui: &MainWindow, st: &mut GuiState, idx: i32) {
    if idx < 0 {
        return;
    }
    st.manual_exercise_sync_mat = None;
    ui.set_current(idx);
    if let Some((a, b)) = st.range(idx as usize) {
        apply_range(st, ui, a, b);
        update_exercise_sync(ui, st, a);
    }
}

pub(super) fn step_chapter(ui: &MainWindow, st: &mut GuiState, dir: i32) {
    let Some(core) = st.core.as_ref() else { return };
    if core.chapters.is_empty() {
        return;
    }
    let hidden = hidden_rows(&core.chapters, &st.collapsed_materials);
    let next = step_visible(&core.chapters, &hidden, ui.get_current(), dir);
    let Some((a, b)) = st.range(next.max(0) as usize) else {
        return;
    };
    st.manual_exercise_sync_mat = None;
    ui.set_current(next);
    if st.engine.is_none() {
        if let Some(path) = st.path.as_ref() {
            match create_engine_at(st, path, a) {
                Ok(eng) => {
                    eng.set_speed(st.speed);
                    eng.set_loop(a, b, st.loop_count);
                    eng.set_stop_at(if st.auto_pause { b } else { 0 });
                    eng.play();
                    st.engine = Some(eng);
                    ui.set_playing(true);
                }
                Err(e) => ui.set_status(format!("播放失败: {e}").into()),
            }
        }
        ui.set_position(a as f32);
    } else {
        apply_range(st, ui, a, b);
    }
    update_exercise_sync(ui, st, a);
}
