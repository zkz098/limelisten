//! 内置离线词典弹窗控制器：字幕右键查词、手动查词与本地 TTS 朗读联动。

use crate::tts::TtsController;
use crate::MainWindow;
use slint::{ComponentHandle as _, ModelRc, SharedString, VecModel};

/// 执行查词并将结果同步到 Slint 弹窗属性。
pub fn apply_lookup_to_ui(ui: &MainWindow, raw_query: &str) {
    let trimmed = raw_query.trim();
    let norm = lime_dict::normalize_query(trimmed);
    ui.set_dict_query(if norm.is_empty() {
        trimmed.into()
    } else {
        norm.clone().into()
    });

    if norm.is_empty() {
        clear_result(ui);
        return;
    }

    match lime_dict::lookup(&norm) {
        Some(res) => {
            ui.set_dict_found(true);
            ui.set_dict_word(res.entry.word.clone().into());
            ui.set_dict_phonetic(res.entry.phonetic.clone().into());
            let lemma_hint = match res.queried_form {
                Some(ref form) => format!("词形还原：{form} → {}", res.entry.word),
                None => String::new(),
            };
            ui.set_dict_lemma_hint(lemma_hint.into());
            ui.set_dict_translation(res.entry.translation.clone().into());
            ui.set_dict_definition(res.entry.definition.clone().into());
            ui.set_dict_exchange(res.entry.format_exchange().into());

            let badges: Vec<SharedString> = res
                .entry
                .display_badges()
                .into_iter()
                .map(SharedString::from)
                .collect();
            ui.set_dict_badges(ModelRc::new(VecModel::from(badges)));

            let suggestions: Vec<SharedString> = lime_dict::builtin()
                .suggest(&norm, 6)
                .into_iter()
                .filter(|s| !s.eq_ignore_ascii_case(&res.entry.word))
                .take(5)
                .map(SharedString::from)
                .collect();
            ui.set_dict_suggestions(ModelRc::new(VecModel::from(suggestions)));
        }
        None => {
            clear_result(ui);
            let suggestions: Vec<SharedString> = suggest_fallback(&norm)
                .into_iter()
                .map(SharedString::from)
                .collect();
            ui.set_dict_suggestions(ModelRc::new(VecModel::from(suggestions)));
        }
    }
}

fn clear_result(ui: &MainWindow) {
    ui.set_dict_found(false);
    ui.set_dict_word("".into());
    ui.set_dict_phonetic("".into());
    ui.set_dict_lemma_hint("".into());
    ui.set_dict_translation("".into());
    ui.set_dict_definition("".into());
    ui.set_dict_exchange("".into());
    ui.set_dict_badges(ModelRc::new(VecModel::<SharedString>::default()));
    ui.set_dict_suggestions(ModelRc::new(VecModel::<SharedString>::default()));
}

fn suggest_fallback(norm: &str) -> Vec<String> {
    let dict = lime_dict::builtin();
    let direct = dict.suggest(norm, 5);
    if !direct.is_empty() || norm.len() <= 2 {
        return direct;
    }
    // 未命中时逐步缩短前缀给出相近词条
    for len in (2..norm.len()).rev() {
        if norm.is_char_boundary(len) {
            let hits = dict.suggest(&norm[..len], 5);
            if !hits.is_empty() {
                return hits;
            }
        }
    }
    Vec::new()
}

/// 绑定词典弹窗与字幕右键查词回调。
pub fn wire_dict(
    ui: &MainWindow,
    tts_ctrl: &TtsController,
    get_subtitle_word: impl Fn(i32) -> Option<String> + 'static,
) {
    {
        let ui_weak = ui.as_weak();
        ui.on_open_dict_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            ui.set_show_dict_modal(true);
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_close_dict_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            ui.set_show_dict_modal(false);
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_dict_search(move |query| {
            let Some(ui) = ui_weak.upgrade() else { return };
            apply_lookup_to_ui(&ui, query.as_str());
            ui.set_show_dict_modal(true);
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_lookup_word(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let Some(text) = get_subtitle_word(idx) else {
                return;
            };
            apply_lookup_to_ui(&ui, &text);
            ui.set_show_dict_modal(true);
        });
    }
    {
        let ui_weak = ui.as_weak();
        let tts = tts_ctrl.clone();
        ui.on_dict_speak(move |word| {
            let Some(ui) = ui_weak.upgrade() else { return };
            tts.speak_word(&ui, word.as_str());
        });
    }
}
