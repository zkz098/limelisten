//! 内置离线词典弹窗控制器：字幕右键查词、手动查词、实时联想与本地 TTS 朗读联动。

use crate::tts::TtsController;
use crate::MainWindow;
use slint::{ComponentHandle as _, ModelRc, SharedString, VecModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LookupMode {
    Explicit,
    LiveEdit,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct DictViewState {
    pub sync_query: Option<String>,
    pub searched_query: String,
    pub found: bool,
    pub word: String,
    pub phonetic: String,
    pub lemma_hint: String,
    pub translation: String,
    pub definition: String,
    pub exchange: String,
    pub badges: Vec<String>,
    pub suggestions: Vec<String>,
}

/// 纯逻辑查词状态解析：拆分显式查询与实时输入，避免打字过程中误提示未找到或覆盖输入框。
pub(crate) fn resolve_lookup(raw_query: &str, mode: LookupMode) -> DictViewState {
    let trimmed = raw_query.trim();
    let norm = lime_dict::normalize_query(trimmed);
    let sync_query = match mode {
        LookupMode::Explicit => Some(if norm.is_empty() {
            trimmed.to_string()
        } else {
            norm.clone()
        }),
        LookupMode::LiveEdit => None,
    };

    if norm.is_empty() {
        let searched_query = match mode {
            LookupMode::Explicit => trimmed.to_string(),
            LookupMode::LiveEdit => String::new(),
        };
        return DictViewState {
            sync_query,
            searched_query,
            ..Default::default()
        };
    }

    match lime_dict::lookup(&norm) {
        Some(res) => {
            let lemma_hint = match res.queried_form {
                Some(ref form) => format!("词形还原：{form} → {}", res.entry.word),
                None => String::new(),
            };
            let badges = res.entry.display_badges();
            let exchange = res.entry.format_exchange();
            let suggestions = lime_dict::builtin()
                .suggest(&norm, 6)
                .into_iter()
                .filter(|s| !s.eq_ignore_ascii_case(&res.entry.word))
                .take(5)
                .collect();

            DictViewState {
                sync_query,
                searched_query: String::new(),
                found: true,
                word: res.entry.word,
                phonetic: res.entry.phonetic,
                lemma_hint,
                translation: res.entry.translation,
                definition: res.entry.definition,
                exchange,
                badges,
                suggestions,
            }
        }
        None => {
            let searched_query = match mode {
                LookupMode::Explicit => norm.clone(),
                LookupMode::LiveEdit => String::new(),
            };
            DictViewState {
                sync_query,
                searched_query,
                suggestions: suggest_fallback(&norm),
                ..Default::default()
            }
        }
    }
}

fn to_shared_model(items: Vec<String>) -> ModelRc<SharedString> {
    let shared: Vec<SharedString> = items.into_iter().map(SharedString::from).collect();
    ModelRc::new(VecModel::from(shared))
}

fn apply_view_state(ui: &MainWindow, state: DictViewState) {
    if let Some(q) = state.sync_query {
        ui.set_dict_query(q.into());
    }
    ui.set_dict_searched_query(state.searched_query.into());
    ui.set_dict_found(state.found);
    ui.set_dict_word(state.word.into());
    ui.set_dict_phonetic(state.phonetic.into());
    ui.set_dict_lemma_hint(state.lemma_hint.into());
    ui.set_dict_translation(state.translation.into());
    ui.set_dict_definition(state.definition.into());
    ui.set_dict_exchange(state.exchange.into());
    ui.set_dict_badges(to_shared_model(state.badges));
    ui.set_dict_suggestions(to_shared_model(state.suggestions));
}

/// 执行显式查词（按 Enter、点击「查询」、字幕右键查词或点击联想词）并将结果同步到 Slint 弹窗属性。
pub fn apply_lookup_to_ui(ui: &MainWindow, raw_query: &str) {
    apply_view_state(ui, resolve_lookup(raw_query, LookupMode::Explicit));
}

/// 执行实时输入联想与即时出词，不回写输入框也不在未命中时报错。
pub fn apply_live_edit_to_ui(ui: &MainWindow, raw_query: &str) {
    apply_view_state(ui, resolve_lookup(raw_query, LookupMode::LiveEdit));
}

fn suggest_fallback(norm: &str) -> Vec<String> {
    let dict = lime_dict::builtin();
    let direct = dict.suggest(norm, 5);
    if !direct.is_empty() || norm.len() <= 2 {
        return direct;
    }
    // 未命中时逐步缩短前缀给出相近词条（限制上限以防超长输入）
    let max_len = norm.len().min(32);
    for len in (2..max_len).rev() {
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
        ui.on_dict_edited(move |query| {
            let Some(ui) = ui_weak.upgrade() else { return };
            apply_live_edit_to_ui(&ui, query.as_str());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_edit_prefix_suggests_without_not_found_state() {
        let st = resolve_lookup("abando", LookupMode::LiveEdit);
        assert!(!st.found);
        assert_eq!(st.searched_query, "");
        assert_eq!(st.sync_query, None);
        assert!(st
            .suggestions
            .iter()
            .any(|s| s.eq_ignore_ascii_case("abandon")));
    }

    #[test]
    fn live_edit_exact_hit_shows_entry_without_overwriting_input() {
        let st = resolve_lookup("Apple", LookupMode::LiveEdit);
        assert!(st.found);
        assert_eq!(st.word, "apple");
        assert_eq!(st.searched_query, "");
        assert_eq!(st.sync_query, None);
    }

    #[test]
    fn live_edit_empty_or_whitespace_resets_to_idle() {
        for input in ["", "   "] {
            let st = resolve_lookup(input, LookupMode::LiveEdit);
            assert!(!st.found);
            assert_eq!(st.searched_query, "");
            assert_eq!(st.sync_query, None);
            assert!(st.suggestions.is_empty());
        }
    }

    #[test]
    fn explicit_unknown_word_sets_searched_query() {
        let st = resolve_lookup("zzzzqqqq", LookupMode::Explicit);
        assert!(!st.found);
        assert_eq!(st.searched_query, "zzzzqqqq");
        assert_eq!(st.sync_query.as_deref(), Some("zzzzqqqq"));
    }

    #[test]
    fn explicit_punctuation_sets_searched_query() {
        let st = resolve_lookup(" !!! ", LookupMode::Explicit);
        assert!(!st.found);
        assert_eq!(st.searched_query, "!!!");
        assert_eq!(st.sync_query.as_deref(), Some("!!!"));
    }

    #[test]
    fn explicit_whitespace_clears_to_idle() {
        let st = resolve_lookup("   ", LookupMode::Explicit);
        assert!(!st.found);
        assert_eq!(st.searched_query, "");
        assert_eq!(st.sync_query.as_deref(), Some(""));
    }

    #[test]
    fn explicit_hit_normalizes_query_and_clears_searched_query() {
        let st = resolve_lookup("  Abandon! ", LookupMode::Explicit);
        assert!(st.found);
        assert_eq!(st.word, "abandon");
        assert_eq!(st.sync_query.as_deref(), Some("abandon"));
        assert_eq!(st.searched_query, "");
    }
}
