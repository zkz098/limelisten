//! 听力试题弹窗、导入对齐、播放同步与跳题。

use super::chapters::{create_engine_at, reload_chapters, save_and_reload_chapters};
use super::{GuiState, Msg};
use crate::{ExerciseQuestionRow, MainWindow, QuestionOptionItem};
use crossbeam_channel::Sender;
use lime_core::ExerciseMode;
use lime_store::Store;
use slint::{ModelRc, VecModel};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) fn format_option(key: char, raw: &str) -> String {
    let trimmed = raw.trim();
    let prefixes = [
        format!("{key}."),
        format!("{key}、"),
        format!("{key}:"),
        format!("{key} "),
    ];
    let upper = trimmed.to_ascii_uppercase();
    let clean = prefixes
        .iter()
        .find(|p| upper.starts_with(p.as_str()))
        .map(|p| trimmed[p.len()..].trim())
        .unwrap_or(trimmed);
    format!("{key}. {clean}")
}

pub(super) fn strip_option_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((prefix, rest)) = trimmed.split_once(['.', '、', ':', ' ']) {
        if prefix.len() == 1
            && prefix
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
        {
            return rest.trim().to_string();
        }
    }
    trimmed.to_string()
}

pub(super) fn init_manual_exercise_modal(ui: &MainWindow, st: &GuiState) {
    ui.set_exercise_modal_tab(1);
    ui.set_edit_q_is_editing(false);
    ui.set_edit_q_original_num(0);

    let mat_ord = st.active_material_ordinal.max(1);
    ui.set_edit_q_mat_ordinal_text(mat_ord.to_string().into());

    let mat_title = st
        .exercises
        .iter()
        .find(|m| m.material_ordinal == mat_ord)
        .map(|m| m.title.clone())
        .or_else(|| {
            st.core.as_ref().and_then(|core| {
                core.chapters
                    .iter()
                    .find(|c| c.is_material() && c.ordinal == mat_ord)
                    .map(|c| c.title.clone())
            })
        })
        .unwrap_or_else(|| format!("材料 {mat_ord}"));
    ui.set_edit_q_mat_title_text(mat_title.into());

    let next_q_num = st
        .exercises
        .iter()
        .flat_map(|m| &m.questions)
        .map(|q| q.num)
        .max()
        .unwrap_or(0)
        + 1;
    ui.set_edit_q_num_text(next_q_num.to_string().into());
    ui.set_edit_q_stem("".into());
    ui.set_edit_q_opt_a("".into());
    ui.set_edit_q_opt_b("".into());
    ui.set_edit_q_opt_c("".into());
    ui.set_edit_q_opt_d("".into());
    ui.set_edit_q_answer("".into());
    ui.set_edit_q_explanation("".into());
    ui.set_edit_q_error("".into());
    ui.set_show_exercise_modal(true);
}

pub(super) fn refresh_exercise_ui(ui: &MainWindow, st: &GuiState) {
    if st.exercises.is_empty() {
        ui.set_has_exercises(false);
        ui.set_current_exercises(ModelRc::new(VecModel::default()));
        ui.set_current_exercise_material_title("".into());
        return;
    }
    ui.set_has_exercises(true);

    let Some(mat) = crate::exercise_sync::resolve_material_for_ui(
        &st.exercises,
        st.active_material_ordinal,
        st.active_question_num,
    ) else {
        ui.set_current_exercises(ModelRc::new(VecModel::default()));
        ui.set_current_exercise_material_title(
            if st.active_material_ordinal == 0 {
                lime_core::INTRO_TITLE
            } else {
                ""
            }
            .into(),
        );
        ui.set_exercise_submitted(st.exercise_submitted);
        return;
    };

    ui.set_current_exercise_material_title(mat.title.clone().into());
    ui.set_exercise_submitted(st.exercise_submitted);

    let rows: Vec<ExerciseQuestionRow> = mat
        .questions
        .iter()
        .map(|q| {
            let selected_opt = st.user_answers.get(&q.num).cloned().unwrap_or_default();
            let opts: Vec<QuestionOptionItem> = q
                .options
                .iter()
                .map(|opt_str| QuestionOptionItem {
                    key: crate::exercise_sync::extract_option_key(opt_str).into(),
                    text: opt_str.clone().into(),
                })
                .collect();
            ExerciseQuestionRow {
                num: q.num as i32,
                stem: q.stem.clone().into(),
                options: ModelRc::new(VecModel::from(opts)),
                selected_opt: selected_opt.into(),
                correct_answer: q.answer.clone().unwrap_or_default().into(),
                explanation: q.explanation.clone().unwrap_or_default().into(),
                is_current: st.active_question_num == Some(q.num),
            }
        })
        .collect();
    ui.set_current_exercises(ModelRc::new(VecModel::from(rows)));
}

pub(super) fn handle_pick_exercise_file(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    tx: &Sender<Msg>,
) {
    let Some(path) = rfd::FileDialog::new()
        .add_filter("试题文档 (*.docx, *.pdf)", &["docx", "pdf"])
        .pick_file()
    else {
        return;
    };
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("试题文档")
        .to_string();
    let listening_only = ui.get_exercise_listening_only();
    let page_range = ui.get_exercise_pdf_page_range().to_string();
    let cancel = Arc::new(AtomicBool::new(false));
    let (audio_path, req_id) = {
        let mut st = state.borrow_mut();
        st.ocr_req_gen = st.ocr_req_gen.wrapping_add(1);
        cancel_pdf_bg(&mut st);
        st.pdf_bg_cancel = Some(Arc::clone(&cancel));
        (st.path.clone(), st.ocr_req_gen)
    };
    ui.set_exercise_import_error("".into());
    ui.set_exercise_import_notice("正在读取文档…".into());
    ui.set_exercise_import_loading(true);
    let tx = tx.clone();
    std::thread::spawn(move || {
        crate::pdf_import::load_exercise_source_for_ui(
            &path,
            &page_range,
            listening_only,
            audio_path.as_deref(),
            &cancel,
            req_id,
            &file_name,
            move |ev| {
                let _ = tx.send(Msg::PdfEvent(ev));
            },
        );
    });
}

pub(super) fn handle_select_ocr_paper(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    tx: &Sender<Msg>,
    idx: i32,
) {
    let Ok(idx_usize) = usize::try_from(idx) else {
        return;
    };
    let mut st = state.borrow_mut();
    if let Some((_, body)) = st.ocr_papers.get(idx_usize) {
        if !body.is_empty() {
            ui.set_exercise_ocr_paper_idx(idx);
            ui.set_exercise_import_text(body.clone().into());
            ui.set_exercise_import_error("".into());
            return;
        }
    }
    let Some((pdf_path, entries)) = st.pdf_catalog.as_ref() else {
        return;
    };
    let Some(entry) = entries.get(idx_usize).cloned() else {
        return;
    };
    let pdf_path = pdf_path.clone();
    st.ocr_req_gen = st.ocr_req_gen.wrapping_add(1);
    let req_id = st.ocr_req_gen;
    drop(st);

    ui.set_exercise_ocr_paper_idx(idx);
    ui.set_exercise_import_error("".into());
    ui.set_exercise_import_notice("正在识别所选试卷…".into());
    ui.set_exercise_import_loading(true);
    let tx = tx.clone();
    std::thread::spawn(move || {
        crate::pdf_import::load_catalog_paper_for_ui(
            &pdf_path,
            &entry,
            req_id,
            idx_usize,
            move |ev| {
                let _ = tx.send(Msg::PdfEvent(ev));
            },
        );
    });
}

pub(super) fn cancel_pdf_bg(st: &mut GuiState) {
    if let Some(cancel) = st.pdf_bg_cancel.take() {
        cancel.store(true, Ordering::Relaxed);
    }
}

pub(super) fn handle_pdf_event(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    ev: crate::pdf_import::PdfUiEvent,
) {
    let mut st = state.borrow_mut();
    let audio_path = st.path.clone();
    let GuiState {
        ocr_req_gen,
        ocr_papers,
        pdf_catalog,
        pdf_bg_cancel,
        ..
    } = &mut *st;
    crate::pdf_import::handle_pdf_ui_event(
        ui,
        *ocr_req_gen,
        audio_path.as_deref(),
        ocr_papers,
        pdf_catalog,
        pdf_bg_cancel,
        ev,
    );
}

pub(super) fn handle_submit_exercise_import(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    tx: &Sender<Msg>,
    text: String,
) {
    if text.trim().is_empty() {
        ui.set_exercise_import_error("请输入或粘贴试题内容".into());
        return;
    }
    let mode = ExerciseMode::from_index(ui.get_exercise_import_mode());
    let (req_id, media_id, chapters, audio_path) = {
        let mut st = state.borrow_mut();
        st.ocr_req_gen = st.ocr_req_gen.wrapping_add(1);
        cancel_pdf_bg(&mut st);
        (
            st.ocr_req_gen,
            st.media_id,
            st.core.as_ref().map(|c| c.chapters.clone()),
            st.path.clone(),
        )
    };
    ui.set_exercise_import_error("".into());
    ui.set_exercise_import_notice("正在解析并对齐试题…".into());
    ui.set_exercise_import_loading(true);
    let tx = tx.clone();
    std::thread::spawn(move || {
        let outcome = crate::tianjin_merge::prepare_exercise_import(
            &text,
            chapters.as_deref(),
            audio_path.as_deref(),
            mode,
        );
        let _ = tx.send(Msg::ExerciseImportPrepared {
            req_id,
            media_id,
            outcome,
        });
    });
}

pub(super) fn finish_exercise_import(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    req_id: u64,
    media_id: Option<i64>,
    outcome: Option<crate::tianjin_merge::ImportOutcome>,
) {
    if state.borrow().ocr_req_gen != req_id || state.borrow().media_id != media_id {
        return;
    }
    ui.set_exercise_import_loading(false);
    let Some(outcome) = outcome else {
        ui.set_exercise_import_notice("".into());
        ui.set_exercise_import_error(
            "未能识别出试题，请确保包含题号（如 1.）和选项（如 A. B.）".into(),
        );
        return;
    };
    {
        let mut st = state.borrow_mut();
        if let Some(chapters) = outcome.merged_chapters {
            let keep_seq = st
                .core
                .as_ref()
                .and_then(|c| c.chapters.get(ui.get_current().max(0) as usize))
                .map(|c| c.seq)
                .unwrap_or(0);
            let updated = save_and_reload_chapters(store, media_id, chapters);
            reload_chapters(ui, &mut st, updated, keep_seq);
        }
        if let Some(mid) = media_id {
            let _ = store.borrow().save_exercises(mid, &outcome.parsed);
        }
        st.exercises = outcome.parsed;
        st.user_answers.clear();
        st.exercise_submitted = false;
        st.manual_exercise_sync_mat = None;
        let pos_ms = st
            .engine
            .as_ref()
            .map(|e| e.shared().pos_ms())
            .unwrap_or_else(|| ui.get_position().max(0.0).round() as u64);
        update_exercise_sync(ui, &mut st, pos_ms);
        refresh_exercise_ui(ui, &st);
    }
    crate::tianjin_merge::finish_import_modal_ui(ui, &outcome.warning, &outcome.status);
}

pub(super) fn update_exercise_sync(ui: &MainWindow, st: &mut GuiState, pos_ms: u64) {
    let Some(core) = st.core.as_ref().filter(|c| !c.chapters.is_empty()) else {
        return;
    };
    if st.exercises.is_empty() {
        return;
    }
    let (mat_ord, q_num) = crate::exercise_sync::resolve_exercise_sync(
        &core.chapters,
        pos_ms,
        st.active_material_ordinal,
    );
    if !crate::exercise_sync::should_apply_exercise_sync(&mut st.manual_exercise_sync_mat, mat_ord)
    {
        return;
    }
    if mat_ord != st.active_material_ordinal || q_num != st.active_question_num {
        st.active_material_ordinal = mat_ord;
        st.active_question_num = q_num;
        refresh_exercise_ui(ui, st);
    }
}

pub(super) fn step_exercise_material(ui: &MainWindow, st: &mut GuiState, dir: i32) {
    if st.exercises.is_empty() {
        return;
    }
    let pos_ms = st
        .engine
        .as_ref()
        .map(|e| e.shared().pos_ms())
        .unwrap_or_else(|| ui.get_position().max(0.0).round() as u64);
    if let Some(core) = st.core.as_ref().filter(|c| !c.chapters.is_empty()) {
        let (resolved_mat, _) = crate::exercise_sync::resolve_exercise_sync(
            &core.chapters,
            pos_ms,
            st.active_material_ordinal,
        );
        st.manual_exercise_sync_mat = Some(resolved_mat);
    }
    st.active_material_ordinal = crate::exercise_sync::step_material_ordinal(
        st.active_material_ordinal,
        st.exercises.len(),
        dir,
    );
    st.active_question_num = None;
    refresh_exercise_ui(ui, st);
}

pub(super) fn seek_to_question(ui: &MainWindow, st: &mut GuiState, num: i32) {
    let target_ms = st.core.as_ref().and_then(|core| {
        crate::exercise_sync::find_question_seek_ms(
            &core.chapters,
            &st.exercises,
            num.max(0) as u32,
            st.active_material_ordinal,
        )
    });
    let Some(ms) = target_ms else { return };
    let created = st.engine.is_none();
    if created {
        let Some(path) = st.path.as_ref() else { return };
        match create_engine_at(st, path, ms) {
            Ok(eng) => {
                eng.set_speed(st.speed);
                st.engine = Some(eng);
            }
            Err(e) => {
                ui.set_status(format!("播放失败: {e}").into());
                return;
            }
        }
    }
    st.manual_exercise_sync_mat = None;
    if let Some(eng) = st.engine.as_ref() {
        if !created {
            eng.seek_ms(ms);
        }
        eng.play();
        ui.set_position(ms as f32);
        ui.set_playing(true);
        ui.set_status(format!("跳转至第 {num} 题").into());
    }
    update_exercise_sync(ui, st, ms);
}
