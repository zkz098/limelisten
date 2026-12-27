//! 听力试题相关 UI 回调绑定。

use super::exercises::{
    cancel_pdf_bg, format_option, handle_pick_exercise_file, handle_select_ocr_paper,
    handle_submit_exercise_import, init_manual_exercise_modal, refresh_exercise_ui,
    seek_to_question, step_exercise_material, strip_option_prefix,
};
use super::{GuiState, Msg};
use crate::MainWindow;
use crossbeam_channel::Sender;
use lime_core::{ExerciseQuestion, MaterialExercise};
use lime_store::Store;
use slint::ComponentHandle;
use std::cell::RefCell;
use std::rc::Rc;

pub(super) fn wire_exercises(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
) {
    wire_modal_callbacks(ui, state, store);
    wire_import_and_nav_callbacks(ui, state, tx);
}

fn wire_modal_callbacks(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
) {
    let ui_w = ui.as_weak();
    ui.on_open_exercise_modal(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        ui.set_exercise_modal_tab(0);
        ui.set_exercise_import_error("".into());
        ui.set_exercise_import_notice("".into());
        ui.set_exercise_import_loading(false);
        ui.set_edit_q_is_editing(false);
        ui.set_edit_q_original_num(0);
        ui.set_edit_q_error("".into());
        ui.set_show_exercise_modal(true);
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_open_manual_exercise_modal(move || {
        if let Some(ui) = ui_w.upgrade() {
            init_manual_exercise_modal(&ui, &st.borrow());
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_close_exercise_modal(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let mut s = st.borrow_mut();
        s.ocr_req_gen = s.ocr_req_gen.wrapping_add(1);
        cancel_pdf_bg(&mut s);
        ui.set_show_exercise_modal(false);
        ui.set_exercise_import_error("".into());
        ui.set_exercise_import_notice("".into());
        ui.set_exercise_import_loading(false);
        ui.set_edit_q_is_editing(false);
        ui.set_edit_q_original_num(0);
        ui.set_edit_q_error("".into());
    });
    let ui_w = ui.as_weak();
    ui.on_dismiss_exercise_warning(move || {
        if let Some(ui) = ui_w.upgrade() {
            ui.set_exercise_import_warning("".into());
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_edit_exercise_question(move |num| {
        if let Some(ui) = ui_w.upgrade() {
            populate_edit_modal(&ui, &st.borrow(), num as u32);
        }
    });
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_delete_exercise_question(move |num| {
        if let Some(ui) = ui_w.upgrade() {
            delete_question(&ui, &mut st.borrow_mut(), &sr, num as u32);
        }
    });
    let (ui_w, st, sr) = (ui.as_weak(), state.clone(), store.clone());
    ui.on_save_exercise_question(move |keep_open| {
        if let Some(ui) = ui_w.upgrade() {
            save_question(&ui, &mut st.borrow_mut(), &sr, keep_open);
        }
    });
}

fn wire_import_and_nav_callbacks(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_pick_exercise_file(move || {
        if let Some(ui) = ui_w.upgrade() {
            handle_pick_exercise_file(&ui, &st, &t);
        }
    });
    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_select_ocr_paper(move |idx| {
        if let Some(ui) = ui_w.upgrade() {
            handle_select_ocr_paper(&ui, &st, &t, idx);
        }
    });
    let (ui_w, st, t) = (ui.as_weak(), state.clone(), tx.clone());
    ui.on_submit_exercise_import(move |text_slint| {
        if let Some(ui) = ui_w.upgrade() {
            handle_submit_exercise_import(&ui, &st, &t, text_slint.to_string());
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_select_question_option(move |num, opt_key| {
        let Some(ui) = ui_w.upgrade() else { return };
        let mut s = st.borrow_mut();
        if !s.exercise_submitted {
            s.user_answers.insert(num as u32, opt_key.to_string());
            refresh_exercise_ui(&ui, &s);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_toggle_exercise_submitted(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let mut s = st.borrow_mut();
        s.exercise_submitted = !s.exercise_submitted;
        refresh_exercise_ui(&ui, &s);
        let msg = match (ui.get_exercise_presentation_mode(), s.exercise_submitted) {
            (true, true) => "演示模式：已显示答案与解析",
            (true, false) => "演示模式：已隐藏答案",
            (false, true) => "已交卷：正在核对答案与解析",
            (false, false) => "重新作答模式",
        };
        ui.set_status(msg.into());
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_step_exercise_material(move |dir| {
        if let Some(ui) = ui_w.upgrade() {
            step_exercise_material(&ui, &mut st.borrow_mut(), dir);
        }
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_reset_exercise_exam(move || {
        let Some(ui) = ui_w.upgrade() else { return };
        let mut s = st.borrow_mut();
        s.user_answers.clear();
        s.exercise_submitted = false;
        refresh_exercise_ui(&ui, &s);
        ui.set_status("已清空作答记录".into());
    });
    let (ui_w, st) = (ui.as_weak(), state.clone());
    ui.on_seek_to_question(move |num| {
        if let Some(ui) = ui_w.upgrade() {
            seek_to_question(&ui, &mut st.borrow_mut(), num);
        }
    });
    let ui_w = ui.as_weak();
    ui.on_switch_main_tab(move |tab| {
        if let Some(ui) = ui_w.upgrade() {
            ui.set_main_tab(tab);
        }
    });
}

fn populate_edit_modal(ui: &MainWindow, st: &GuiState, q_num: u32) {
    let target = st.exercises.iter().find_map(|m| {
        m.questions
            .iter()
            .find(|q| q.num == q_num)
            .map(|q| (m.material_ordinal, m.title.clone(), q.clone()))
    });
    let Some((mat_ord, mat_title, q)) = target else {
        return;
    };
    ui.set_exercise_modal_tab(1);
    ui.set_edit_q_is_editing(true);
    ui.set_edit_q_original_num(q.num as i32);
    ui.set_edit_q_mat_ordinal_text(mat_ord.to_string().into());
    ui.set_edit_q_mat_title_text(mat_title.into());
    ui.set_edit_q_num_text(q.num.to_string().into());
    ui.set_edit_q_stem(q.stem.into());
    let opt = |i: usize| strip_option_prefix(q.options.get(i).map(|s| s.as_str()).unwrap_or(""));
    ui.set_edit_q_opt_a(opt(0).into());
    ui.set_edit_q_opt_b(opt(1).into());
    ui.set_edit_q_opt_c(opt(2).into());
    ui.set_edit_q_opt_d(opt(3).into());
    ui.set_edit_q_answer(q.answer.unwrap_or_default().into());
    ui.set_edit_q_explanation(q.explanation.unwrap_or_default().into());
    ui.set_edit_q_error("".into());
    ui.set_show_exercise_modal(true);
}

fn delete_question(ui: &MainWindow, st: &mut GuiState, store: &Rc<RefCell<Store>>, q_num: u32) {
    let mut removed = false;
    for m in st.exercises.iter_mut() {
        let before = m.questions.len();
        m.questions.retain(|q| q.num != q_num);
        removed |= m.questions.len() < before;
    }
    if !removed {
        return;
    }
    st.exercises.retain(|m| !m.questions.is_empty());
    st.user_answers.remove(&q_num);
    if let Some(mid) = st.media_id {
        let _ = store.borrow().save_exercises(mid, &st.exercises);
    }
    refresh_exercise_ui(ui, st);
    ui.set_status(format!("已删除第 {q_num} 题").into());
}

fn parse_positive_u32(ui: &MainWindow, raw: &str, err_msg: &str) -> Option<u32> {
    match raw.trim().parse::<u32>() {
        Ok(n) if n > 0 => Some(n),
        _ => {
            ui.set_edit_q_error(err_msg.into());
            None
        }
    }
}

fn build_edited_question(ui: &MainWindow) -> Option<(u32, String, ExerciseQuestion)> {
    let mat_ord = parse_positive_u32(
        ui,
        ui.get_edit_q_mat_ordinal_text().as_str(),
        "所属材料序号必须为正整数（如 1、2）",
    )?;
    let q_num = parse_positive_u32(
        ui,
        ui.get_edit_q_num_text().as_str(),
        "题号必须为正整数（如 1、2、3）",
    )?;
    let mut mat_title = ui.get_edit_q_mat_title_text().trim().to_string();
    if mat_title.is_empty() {
        mat_title = format!("材料 {mat_ord}");
    }
    let stem = ui.get_edit_q_stem().trim().to_string();
    if stem.is_empty() {
        ui.set_edit_q_error("题干内容不能为空".into());
        return None;
    }
    let (options, opt_c, opt_d) = collect_edited_options(ui)?;
    let answer = parse_edited_answer(ui, &opt_c, &opt_d)?;
    let expl_str = ui.get_edit_q_explanation().trim().to_string();
    let mut q = ExerciseQuestion::new(q_num, stem, options);
    q.answer = answer;
    q.explanation = (!expl_str.is_empty()).then_some(expl_str);
    Some((mat_ord, mat_title, q))
}

fn collect_edited_options(ui: &MainWindow) -> Option<(Vec<String>, String, String)> {
    let (a, b, c, d) = (
        ui.get_edit_q_opt_a().trim().to_string(),
        ui.get_edit_q_opt_b().trim().to_string(),
        ui.get_edit_q_opt_c().trim().to_string(),
        ui.get_edit_q_opt_d().trim().to_string(),
    );
    if a.is_empty() || b.is_empty() {
        ui.set_edit_q_error("选项 A 和 选项 B 均为必填项".into());
        return None;
    }
    let mut options = vec![format_option('A', &a), format_option('B', &b)];
    if !c.is_empty() {
        options.push(format_option('C', &c));
    }
    if !d.is_empty() {
        options.push(format_option('D', &d));
    }
    Some((options, c, d))
}

fn parse_edited_answer(ui: &MainWindow, opt_c: &str, opt_d: &str) -> Option<Option<String>> {
    let ans = ui.get_edit_q_answer().trim().to_ascii_uppercase();
    match ans.as_str() {
        "" => Some(None),
        "A" | "B" => Some(Some(ans)),
        "C" if !opt_c.is_empty() => Some(Some(ans)),
        "C" => {
            ui.set_edit_q_error("标准答案选择了 C，但选项 C 未填写内容".into());
            None
        }
        "D" if !opt_d.is_empty() => Some(Some(ans)),
        "D" => {
            ui.set_edit_q_error("标准答案选择了 D，但选项 D 未填写内容".into());
            None
        }
        _ => Some(None),
    }
}

fn save_question(ui: &MainWindow, st: &mut GuiState, store: &Rc<RefCell<Store>>, keep_open: bool) {
    let Some((mat_ord, mat_title, q)) = build_edited_question(ui) else {
        return;
    };
    let q_num = q.num;
    let orig_num = ui.get_edit_q_original_num() as u32;
    for m in st.exercises.iter_mut() {
        m.questions
            .retain(|item| item.num != q_num && (orig_num == 0 || item.num != orig_num));
    }
    st.exercises
        .retain(|m| m.material_ordinal == mat_ord || !m.questions.is_empty());
    if let Some(target_mat) = st
        .exercises
        .iter_mut()
        .find(|m| m.material_ordinal == mat_ord)
    {
        target_mat.title = mat_title;
        target_mat.questions.push(q);
        target_mat.questions.sort_by_key(|item| item.num);
    } else {
        st.exercises
            .push(MaterialExercise::new(mat_ord, mat_title, vec![q]));
        st.exercises.sort_by_key(|m| m.material_ordinal);
    }
    st.active_material_ordinal = mat_ord;
    st.exercise_submitted = false;
    if let Some(mid) = st.media_id {
        let _ = store.borrow().save_exercises(mid, &st.exercises);
    }
    refresh_exercise_ui(ui, st);
    ui.set_edit_q_error("".into());
    if keep_open {
        let next_num = q_num + 1;
        ui.set_edit_q_is_editing(false);
        ui.set_edit_q_original_num(0);
        ui.set_edit_q_num_text(next_num.to_string().into());
        ui.set_edit_q_stem("".into());
        ui.set_edit_q_opt_a("".into());
        ui.set_edit_q_opt_b("".into());
        ui.set_edit_q_opt_c("".into());
        ui.set_edit_q_opt_d("".into());
        ui.set_edit_q_answer("".into());
        ui.set_edit_q_explanation("".into());
        ui.set_status(format!("已保存试题 第 {q_num} 题，可继续录入第 {next_num} 题").into());
    } else {
        ui.set_show_exercise_modal(false);
        if ui.get_main_tab() == 0 {
            ui.set_main_tab(1);
        }
        ui.set_status(format!("已成功保存试题 第 {q_num} 题").into());
    }
}
