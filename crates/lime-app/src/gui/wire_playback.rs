//! 回调绑定：媒体库、课包导出、批量向导、播放控制、章节微调与 TTS/词典。

use super::chapters::{
    apply_range, chapter_rows_from_list, create_engine_at, hidden_rows, material_collapsed,
    queue_current_progress, reload_chapters, select_chapter_row, set_chapter_rows, step_chapter,
    uncloak_current,
};
use super::loader::{
    handle_export_pack, handle_save_project, load_or_analyze_media, spawn_analyze,
};
use super::scan::scan_audio_folder;
use super::subtitles::{export_subtitles_dialog, handle_transcribe_click};
use super::{GuiState, Msg};
use crate::MainWindow;
use crossbeam_channel::Sender;
use lime_core::{ChapterSource, Word};
use lime_store::Store;
use slint::{ComponentHandle, ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

pub(super) fn wire_library_and_pack(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    let (ui_w, st, sr, t, ls) = (
        ui.as_weak(),
        state.clone(),
        store.clone(),
        tx.clone(),
        Rc::clone(last_sentence),
    );
    ui.on_open_file(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let Some(path) = rfd::FileDialog::new()
            .add_filter(
                "音频 / 课包 / LIMED缓存",
                &[
                    "mp3", "wav", "flac", "ogg", "m4a", "aac", "opus", "limed", "limepack",
                ],
            )
            .pick_file()
        else {
            return;
        };
        load_or_analyze_media(path, &ui, &st, &sr, &t, &ls);
    });

    let (ui_w, t) = (ui.as_weak(), tx.clone());
    ui.on_open_folder(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let Some(dir) = rfd::FileDialog::new().pick_folder() else {
            return;
        };
        ui.set_status("正在扫描文件夹…".into());
        let tx = t.clone();
        std::thread::spawn(move || {
            lime_asr::set_current_thread_below_normal();
            let _ = tx.send(Msg::FolderScanned(scan_audio_folder(&dir)));
        });
    });

    let (ui_w, st, sr, t, ls) = (
        ui.as_weak(),
        state.clone(),
        store.clone(),
        tx.clone(),
        Rc::clone(last_sentence),
    );
    ui.on_select_media(move |idx| {
        let Some(ui) = ui_w.upgrade() else { return };
        if idx < 0 {
            return;
        }
        let Some(item) = st.borrow().media_list.get(idx as usize).cloned() else {
            return;
        };
        ui.set_current_media_idx(idx);
        load_or_analyze_media(PathBuf::from(item.path), &ui, &st, &sr, &t, &ls);
    });

    let (ui_w, st, sr, t) = (ui.as_weak(), state.clone(), store.clone(), tx.clone());
    ui.on_analyze(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let Some(path) = st.borrow().path.clone() else {
            ui.set_status("未打开音频".into());
            return;
        };
        spawn_analyze(path, ui_w.clone(), t.clone(), st.clone(), sr.clone());
    });

    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_transcribe(move || {
        if let Some(ui) = ui_w.upgrade() {
            handle_transcribe_click(&ui, &mut st.borrow_mut(), &t);
        }
    });

    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_save_limed(move || {
        if let Some(ui) = ui_w.upgrade() {
            handle_save_project(&ui, &mut st.borrow_mut());
        }
    });

    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_export_pack(move || {
        if let Some(ui) = ui_w.upgrade() {
            handle_export_pack(&ui, &st.borrow());
        }
    });

    let (ui_w, sr) = (ui.as_weak(), store.clone());
    ui.on_export_multi_pack(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::pack_io::export_multi_pack_ui(&ui, &sr.borrow());
        }
    });
}

pub(super) fn wire_batch_pack(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    wire_batch_pack_setup(ui, state, store, tx);
    wire_batch_pack_pairing(ui, state, tx);
    wire_batch_pack_export(ui, state, store, tx, last_sentence);
}

fn wire_batch_pack_setup(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
) {
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_open_batch_pack_modal(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::open_modal(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_close(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::close_modal(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st, sr, t) = (ui.as_weak(), state.clone(), store.clone(), tx.clone());
    ui.on_bp_pick_folder(move || {
        if let Some(ui) = ui_w.upgrade() {
            let emit = crate::batch_pack::make_emitter(&t, Msg::BatchPack);
            crate::batch_pack::pick_folder(
                &ui,
                &mut st.borrow_mut().batch_pack,
                &sr.borrow(),
                emit,
            );
        }
    });
    let (ui_w, st, sr, t) = (ui.as_weak(), state.clone(), store.clone(), tx.clone());
    ui.on_bp_toggle_subdirs(move |include| {
        if let Some(ui) = ui_w.upgrade() {
            let emit = crate::batch_pack::make_emitter(&t, Msg::BatchPack);
            crate::batch_pack::toggle_subdirs(
                &ui,
                &mut st.borrow_mut().batch_pack,
                &sr.borrow(),
                include,
                emit,
            );
        }
    });
    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_bp_pick_pdf(move || {
        if let Some(ui) = ui_w.upgrade() {
            let emit = crate::batch_pack::make_emitter(&t, Msg::BatchPack);
            crate::batch_pack::pick_pdf(&ui, &mut st.borrow_mut().batch_pack, emit);
        }
    });
}

fn wire_batch_pack_pairing(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_go_to_pairing(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::go_to_pairing(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_back_to_setup(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::back_to_setup(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_toggle_only_anomalies(move |only| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::toggle_only_anomalies(&ui, &mut st.borrow_mut().batch_pack, only);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_auto_pair(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::run_auto_pair(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_sequential_pair(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::run_sequential_pair(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_toggle_row_enabled(move |idx| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::toggle_row_enabled(&ui, &mut st.borrow_mut().batch_pack, idx);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_move_row(move |idx, delta| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::move_row(&ui, &mut st.borrow_mut().batch_pack, idx, delta);
        }
    });
    wire_batch_pack_row_overlays(ui, state, tx);
}

fn wire_batch_pack_row_overlays(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_open_paper_picker(move |idx| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::open_paper_picker(&ui, &mut st.borrow_mut().batch_pack, idx);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_close_paper_picker(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::close_paper_picker(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_select_paper(move |ri, pi| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::select_paper(&ui, &mut st.borrow_mut().batch_pack, ri, pi);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_rename_row(move |ri, title| {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::rename_row(
                &ui,
                &mut st.borrow_mut().batch_pack,
                ri,
                title.to_string(),
            );
        }
    });
    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_bp_preview_paper(move |ri| {
        if let Some(ui) = ui_w.upgrade() {
            let emit = crate::batch_pack::make_emitter(&t, Msg::BatchPack);
            crate::batch_pack::preview_paper(&ui, &mut st.borrow_mut().batch_pack, ri, emit);
        }
    });
    let ui_w = ui.as_weak();
    ui.on_bp_close_preview(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::close_preview(&ui);
        }
    });
}

fn wire_batch_pack_export(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    let (ui_w, st, sr, t) = (ui.as_weak(), state.clone(), store.clone(), tx.clone());
    ui.on_bp_start_export(move || {
        if let Some(ui) = ui_w.upgrade() {
            let emit = crate::batch_pack::make_emitter(&t, Msg::BatchPack);
            crate::batch_pack::start_export(
                &ui,
                &mut st.borrow_mut().batch_pack,
                &sr.borrow(),
                emit,
            );
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_bp_cancel_export(move || {
        if let Some(ui) = ui_w.upgrade() {
            crate::batch_pack::cancel_export(&ui, &mut st.borrow_mut().batch_pack);
        }
    });
    let (ui_w, st, sr, t, ls) = (
        ui.as_weak(),
        state.clone(),
        store.clone(),
        tx.clone(),
        Rc::clone(last_sentence),
    );
    ui.on_bp_open_exported_pack(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let path = crate::batch_pack::take_exported_pack_path(&ui, &mut st.borrow_mut().batch_pack);
        if let Some(pack_path) = path {
            load_or_analyze_media(pack_path, &ui, &st, &sr, &t, &ls);
        }
    });
}

pub(super) fn wire_playback(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
) {
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_play_pause(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        if st.borrow().engine.is_none() {
            let Some(path) = st.borrow().path.clone() else {
                ui.set_status("未打开音频".into());
                return;
            };
            let pos = ui.get_position().max(0.0).round() as u64;
            let res = create_engine_at(&st.borrow(), &path, pos);
            match res {
                Ok(eng) => {
                    st.borrow_mut().engine = Some(eng);
                    ui.set_status("就绪".into());
                }
                Err(e) => {
                    ui.set_status(format!("播放失败: {e}").into());
                    return;
                }
            }
        }
        let s_ref = st.borrow();
        let Some(eng) = s_ref.engine.as_ref() else {
            return;
        };
        let cur = ui.get_current();
        let (a, b) = if cur >= 0 {
            s_ref
                .range(cur as usize)
                .unwrap_or_else(|| s_ref.whole_range())
        } else {
            s_ref.whole_range()
        };
        eng.set_speed(s_ref.speed);
        eng.set_loop(a, b, s_ref.loop_count);
        eng.set_stop_at(if s_ref.auto_pause && cur >= 0 { b } else { 0 });
        let was_playing = eng.shared().playing();
        eng.toggle();
        if was_playing {
            queue_current_progress(&ui, &s_ref, &sr.borrow(), eng.shared().pos_ms());
        } else if ui.get_wr_is_playing() {
            ui.invoke_wr_pause();
        }
        ui.set_playing(!was_playing);
    });

    wire_navigation_and_modes(ui, state);
}

fn wire_navigation_and_modes(ui: &MainWindow, state: &Rc<RefCell<GuiState>>) {
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_prev_chapter(move || {
        if let Some(ui) = ui_w.upgrade() {
            step_chapter(&ui, &mut st.borrow_mut(), -1);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_next_chapter(move || {
        if let Some(ui) = ui_w.upgrade() {
            step_chapter(&ui, &mut st.borrow_mut(), 1);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_select_chapter(move |idx| {
        if let Some(ui) = ui_w.upgrade() {
            select_chapter_row(&ui, &mut st.borrow_mut(), idx);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_toggle_chapter_collapse(move |idx| {
        let Some(ui) = ui_w.upgrade() else { return };
        toggle_collapse(&ui, &mut st.borrow_mut(), idx.max(0) as usize);
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_seek_to(move |v| {
        let Some(ui) = ui_w.upgrade() else { return };
        if let Some(eng) = st.borrow().engine.as_ref() {
            eng.seek_ms(v.max(0.0) as u64);
        }
        ui.set_position(v);
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_speed_up(move || adjust_speed(&ui_w, &st, 0.25));
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_speed_down(move || adjust_speed(&ui_w, &st, -0.25));
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_loop_cycle(move || cycle_loop(&ui_w, &st));
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_toggle_auto_pause(move || toggle_auto_pause(&ui_w, &st));
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_toggle_transcript(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let show = {
            let mut s = st.borrow_mut();
            s.show_transcript = !s.show_transcript;
            s.show_transcript
        };
        ui.set_show_transcript(show);
        ui.set_status(if show { "显示原文" } else { "隐藏原文" }.into());
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_export_subtitles(move |fmt| {
        if let Some(ui) = ui_w.upgrade() {
            export_subtitles_dialog(&ui, &st, fmt.as_str());
        }
    });
}

fn toggle_collapse(ui: &MainWindow, st: &mut GuiState, idx: usize) {
    let Some(core) = st.core.as_ref() else { return };
    let Some(ch) = core.chapters.get(idx) else {
        return;
    };
    if !ch.is_material() {
        return;
    }
    let (seq, title, chapters) = (ch.seq, ch.title.clone(), core.chapters.clone());
    let was_collapsed = material_collapsed(&chapters, &st.collapsed_materials, idx);
    st.collapsed_materials.insert(seq, !was_collapsed);
    let cur = ui.get_current();
    let hidden = hidden_rows(&chapters, &st.collapsed_materials);
    let cur_visible = uncloak_current(&chapters, &hidden, cur);
    set_chapter_rows(ui, &chapters, &st.collapsed_materials);
    if cur_visible != cur {
        ui.set_current(cur_visible);
        if let Some((a, b)) = st.range(cur_visible.max(0) as usize) {
            apply_range(st, ui, a, b);
        }
    }
    ui.set_status(format!("{} [{title}]", if was_collapsed { "展开" } else { "折叠" }).into());
}

fn adjust_speed(ui_w: &slint::Weak<MainWindow>, st: &Rc<RefCell<GuiState>>, delta: f32) {
    let Some(ui) = ui_w.upgrade() else { return };
    let mut s = st.borrow_mut();
    s.speed = (s.speed + delta).clamp(0.5, 2.0);
    let val = s.speed;
    if let Some(eng) = s.engine.as_ref() {
        eng.set_speed(val);
    }
    ui.set_info(format!("{val:.2}x").into());
}

fn cycle_loop(ui_w: &slint::Weak<MainWindow>, st: &Rc<RefCell<GuiState>>) {
    let Some(ui) = ui_w.upgrade() else { return };
    let mut s = st.borrow_mut();
    s.loop_count = if s.loop_count >= 3 {
        0
    } else {
        s.loop_count + 1
    };
    let n = s.loop_count;
    if let Some((a, b)) = s.range(ui.get_current().max(0) as usize) {
        if let Some(eng) = s.engine.as_ref() {
            eng.set_loop(a, b, n);
        }
    }
    ui.set_loop_count(n as i32);
}

fn toggle_auto_pause(ui_w: &slint::Weak<MainWindow>, st: &Rc<RefCell<GuiState>>) {
    let Some(ui) = ui_w.upgrade() else { return };
    let mut s = st.borrow_mut();
    s.auto_pause = !s.auto_pause;
    let ap = s.auto_pause;
    if let Some(eng) = s.engine.as_ref() {
        let stop = if ap {
            s.range(ui.get_current().max(0) as usize)
                .map(|(_, b)| b)
                .unwrap_or(0)
        } else {
            0
        };
        eng.set_stop_at(stop);
    }
    ui.set_auto_pause(ap);
}

pub(super) fn wire_tts_and_dict(ui: &MainWindow, state: &Rc<RefCell<GuiState>>) {
    let tts_ctrl = crate::tts::TtsController::spawn(ui.as_weak());
    crate::tts::wire_tts(ui, &tts_ctrl);
    let state_wr = state.clone();
    crate::word_read::wire_word_read(ui, &tts_ctrl, move || {
        let st = state_wr.borrow();
        let mut set = std::collections::BTreeSet::new();
        for s in &st.sentences {
            for w in &s.words {
                if lime_tts::g2p::is_speakable_word(&w.text) {
                    set.insert(lime_tts::g2p::normalize_word(&w.text));
                }
            }
        }
        set.into_iter().collect()
    });
    let (ui_w, st, tts_exp) = (ui.as_weak(), state.clone(), tts_ctrl.clone());
    ui.on_export_limeword(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let (words, stem) = {
            let s = st.borrow();
            let stem = s
                .core
                .as_ref()
                .and_then(|c| c.path.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("vocab")
                .to_string();
            let all_words: Vec<Word> = s
                .sentences
                .iter()
                .flat_map(|x| x.words.iter().cloned())
                .collect();
            (all_words, stem)
        };
        tts_exp.export_limeword_from_words(&ui, &words, &stem);
    });
    let st_dict = state.clone();
    crate::dict::wire_dict(ui, &tts_ctrl, move |idx| {
        st_dict
            .borrow()
            .current_words
            .get(idx.max(0) as usize)
            .map(|w| w.text.clone())
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_click_word(move |idx| {
        let Some(ui) = ui_w.upgrade() else { return };
        let s = st.borrow();
        if let Some(w) = s.current_words.get(idx.max(0) as usize) {
            crate::tts::handle_word_click(&ui, s.engine.as_ref(), &tts_ctrl, w.start_ms, &w.text);
        }
    });
}

pub(super) fn wire_chapter_editing(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
) {
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_adjust_chapter(move |delta_s, is_start| {
        let Some(ui) = ui_w.upgrade() else { return };
        adjust_chapter_range(&ui, &mut st.borrow_mut(), &sr, delta_s, is_start);
    });
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_split_current_chapter(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        split_current(&ui, &mut st.borrow_mut(), &sr);
    });
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_merge_next_chapter(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        merge_next(&ui, &mut st.borrow_mut(), &sr);
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_preview_boundary(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        preview_boundary(&ui, &st);
    });
}

fn adjust_chapter_range(
    ui: &MainWindow,
    st: &mut GuiState,
    store: &Rc<RefCell<Store>>,
    delta_s: f32,
    is_start: bool,
) {
    let cur_idx = ui.get_current();
    if cur_idx < 0 {
        return;
    }
    let delta_ms = (delta_s as f64 * 1000.0).round() as i64;
    let (mid, loop_count, auto_pause, collapsed) = (
        st.media_id,
        st.loop_count,
        st.auto_pause,
        st.collapsed_materials.clone(),
    );
    let (seq, s, e, title, rows) = {
        let Some(core) = st.core.as_mut() else { return };
        let Some(ch) = core.chapters.get_mut(cur_idx as usize) else {
            return;
        };
        if is_start {
            ch.start_ms = (ch.start_ms as i64 + delta_ms)
                .clamp(0, ch.end_ms.saturating_sub(100) as i64) as u64;
        } else {
            ch.end_ms = (ch.end_ms as i64 + delta_ms)
                .clamp((ch.start_ms + 100) as i64, core.info.duration_ms as i64)
                as u64;
        }
        ch.source = ChapterSource::Manual;
        ch.locked = true;
        (
            ch.seq,
            ch.start_ms,
            ch.end_ms,
            ch.title.clone(),
            chapter_rows_from_list(&core.chapters, &collapsed),
        )
    };
    if let Some(mid) = mid {
        let _ = store.borrow().update_chapter_range(mid, seq, s, e);
    }
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
    if let Some(eng) = st.engine.as_ref() {
        eng.set_loop(s, e, loop_count);
        eng.set_stop_at(if auto_pause { e } else { 0 });
    }
    ui.set_status(
        format!(
            "微调 [{title}]：{} – {}",
            crate::cli::fmt_ms(s),
            crate::cli::fmt_ms(e)
        )
        .into(),
    );
}

fn split_current(ui: &MainWindow, st: &mut GuiState, store: &Rc<RefCell<Store>>) {
    let cur_idx = ui.get_current();
    if cur_idx < 0 {
        return;
    }
    let pos = ui.get_position() as u64;
    let Some(mid) = st.media_id else {
        ui.set_status("无法拆分".into());
        return;
    };
    let Some(seq) = st
        .core
        .as_ref()
        .and_then(|c| c.chapters.get(cur_idx as usize))
        .map(|c| c.seq)
    else {
        return;
    };
    if !store.borrow().split_chapter(mid, seq, pos).unwrap_or(false) {
        ui.set_status("光标超出章节范围".into());
        return;
    }
    if let Ok(updated) = store.borrow().load_chapters(mid) {
        reload_chapters(ui, st, updated, seq);
        ui.set_status(format!("已在 {} 处拆分", crate::cli::fmt_ms(pos)).into());
    }
}

fn merge_next(ui: &MainWindow, st: &mut GuiState, store: &Rc<RefCell<Store>>) {
    let cur_idx = ui.get_current();
    if cur_idx < 0 {
        return;
    }
    let Some(mid) = st.media_id else {
        ui.set_status("无法合并".into());
        return;
    };
    let Some((seq, title)) = st
        .core
        .as_ref()
        .and_then(|c| c.chapters.get(cur_idx as usize))
        .map(|c| (c.seq, c.title.clone()))
    else {
        return;
    };
    if !store.borrow().merge_next_chapter(mid, seq).unwrap_or(false) {
        ui.set_status(format!("[{title}] 无下一节可合并").into());
        return;
    }
    if let Ok(updated) = store.borrow().load_chapters(mid) {
        reload_chapters(ui, st, updated, seq);
        ui.set_status(format!("已合并 [{title}] 与下一节").into());
    }
}

fn preview_boundary(ui: &MainWindow, state: &Rc<RefCell<GuiState>>) {
    let cur_idx = ui.get_current();
    if cur_idx < 0 {
        return;
    }
    let (path, range) = {
        let st = state.borrow();
        let Some(path) = st.path.clone() else { return };
        let Some(range) = st.range(cur_idx as usize) else {
            return;
        };
        (path, range)
    };
    let end = range.1;
    let start = end.saturating_sub(2000).max(range.0);
    if state.borrow().engine.is_none() {
        let res = create_engine_at(&state.borrow(), &path, start);
        if let Ok(eng) = res {
            state.borrow_mut().engine = Some(eng);
        }
    }
    if let Some(eng) = state.borrow().engine.as_ref() {
        eng.seek_ms(start);
        eng.set_stop_at(end);
        eng.play();
        ui.set_playing(true);
        ui.set_position(start as f32);
        ui.set_status(
            format!(
                "试听：{} – {}",
                crate::cli::fmt_ms(start),
                crate::cli::fmt_ms(end)
            )
            .into(),
        );
    }
}
