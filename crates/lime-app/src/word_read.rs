//! 单词带读页面控制器：词表解析、文件导入、字幕提取与智能停顿带读控制。

use crate::tts::TtsController;
use crate::tts_session::WordReadConfig;
use crate::{paths, word_presets, MainWindow, WordListEntry};
use lime_tts::POCKET_DEFAULT_VOICE_ID;
use slint::{ComponentHandle as _, Model as _, ModelRc, VecModel};
use std::cell::RefCell;
use std::rc::Rc;

struct ActivePreset {
    label: String,
    lines: Vec<String>,
    group: usize,
}

fn clear_preset_ui(ui: &MainWindow, active: &Rc<RefCell<Option<ActivePreset>>>) {
    *active.borrow_mut() = None;
    ui.set_wr_preset_id("".into());
    ui.set_wr_preset_group(0);
    ui.set_wr_preset_total_groups(0);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedWord {
    pub word: String,
    pub note: String,
}

/// 解析用户输入的单词表文本：
/// - 支持每行一个单词/短语，或逗号/分号分隔；
/// - 自动去除常见序号与标记前缀（如 `1.`、`1)`、`- `、`• `、`■`、`□`、`▲`、`△`、`*`、`★` 等）；
/// - 支持提取行内音标/中文释义作为备注（如 `abandon /əˈbændən/ v. 放弃`）。
pub fn parse_word_list(raw: &str) -> Vec<ParsedWord> {
    let mut out = Vec::new();
    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let has_cjk = line.chars().any(is_cjk);
        let has_sep =
            line.contains(',') || line.contains(';') || line.contains('，') || line.contains('；');
        if !has_cjk && has_sep {
            for part in line.split([',', ';', '，', '；']) {
                if let Some(pw) = parse_single_item(part) {
                    out.push(pw);
                }
            }
        } else if let Some(pw) = parse_single_item(line) {
            out.push(pw);
        }
    }
    out
}

fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn is_leading_marker(c: char) -> bool {
    matches!(
        c,
        '*' | '＊'
            | '•'
            | '·'
            | '‧'
            | '∙'
            | '‣'
            | '⁃'
            | '※'
            | '†'
            | '‡'
            | '§'
            | '√'
            | '〇'
            | '\u{2190}'..='\u{21FF}' // 箭头（→、⇒ 等）
            | '\u{25A0}'..='\u{25FF}' // 几何图形（■、□、▪、▫、▲、△、▶、▸、◆、◇、●、○ 等）
            | '\u{2600}'..='\u{26FF}' // 杂项符号（★、☆、☐、☑、☒ 等）
            | '\u{2700}'..='\u{27BF}' // 装饰符号（✓、✔、✦、✧、❖、➤ 等）
            | '\u{2B00}'..='\u{2BFF}' // 补充几何与星形符号（⬛、⬜、⭐ 等）
            | '\u{1F532}'..='\u{1F53D}' // 彩色几何标记（🔺、🔻、🔸、🔹、🔶、🔷、🔲、🔳 等）
            | '\u{1F7E0}'..='\u{1F7EB}' // 彩色圆点与方块标记（🟥..🟫 等）
            | '\u{FE0E}'
            | '\u{FE0F}' // 紧跟标记符号后的变体选择符
    )
}

fn strip_list_prefix(s: &str) -> &str {
    let mut s = s.trim();
    loop {
        let before = s;
        s = s.trim_start_matches(is_leading_marker).trim_start();

        for bullet in ["- ", "+ ", "– ", "— ", "[ ]", "[x]", "[X]"] {
            if let Some(rest) = s.strip_prefix(bullet) {
                s = rest.trim_start();
                break;
            }
        }

        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            let after_digits = &s[digits..];
            if let Some(rest) = after_digits
                .strip_prefix('.')
                .or_else(|| after_digits.strip_prefix(')'))
                .or_else(|| after_digits.strip_prefix(':'))
                .or_else(|| after_digits.strip_prefix('、'))
                .or_else(|| after_digits.strip_prefix('）'))
            {
                s = rest.trim_start();
            }
        }

        if s.len() == before.len() {
            break;
        }
    }
    s
}

fn parse_single_item(raw: &str) -> Option<ParsedWord> {
    let cleaned = strip_list_prefix(raw);
    if cleaned.is_empty() {
        return None;
    }

    // 切分英文前缀与音标/中文/释义后缀
    let mut split_at = cleaned.len();
    for (idx, ch) in cleaned.char_indices() {
        if !(ch.is_ascii_alphabetic() || ch == '\'' || ch == '-' || ch == ' ') {
            split_at = idx;
            break;
        }
    }

    let word_part = cleaned[..split_at].trim();
    let note_part = cleaned[split_at..].trim();

    // 若包含诸如 "apple n. 苹果"（即释义词性标记如 n./v./adj./adv.），把词性归入 note
    let (word, note) = split_pos_marker(word_part, note_part);
    if !lime_tts::g2p::is_speakable_word(&word) {
        return None;
    }
    Some(ParsedWord { word, note })
}

fn split_pos_marker(word_part: &str, note_part: &str) -> (String, String) {
    let tokens: Vec<&str> = word_part.split_whitespace().collect();
    if tokens.len() >= 2 && note_part.starts_with('.') {
        let last = tokens.last().copied().unwrap_or("");
        if matches!(
            last,
            "n" | "v"
                | "vt"
                | "vi"
                | "adj"
                | "adv"
                | "prep"
                | "conj"
                | "pron"
                | "num"
                | "int"
                | "art"
        ) {
            let w = tokens[..tokens.len() - 1].join(" ");
            let n = format!("{last}{note_part}");
            return (w, n);
        }
    }
    (word_part.to_string(), note_part.to_string())
}

const MAX_SENTENCE_CHARS: usize = 220;

/// 将长段文本按句切分为带读列表项，并附带词数统计作为备注。
pub fn parse_sentence_list(raw: &str) -> Vec<ParsedWord> {
    lime_tts::g2p::split_text_into_sentences(raw, MAX_SENTENCE_CHARS)
        .into_iter()
        .map(|sent| {
            let wc = sent.split_whitespace().count();
            ParsedWord {
                word: sent,
                note: format!("{wc} 词"),
            }
        })
        .collect()
}

fn read_config_from_ui(ui: &MainWindow) -> WordReadConfig {
    let voice_id = ui.get_tts_voice().to_string();
    let voice_id = if voice_id.is_empty() {
        paths::active_tts_engine()
            .map(lime_tts::default_voice_for)
            .unwrap_or(POCKET_DEFAULT_VOICE_ID)
            .to_string()
    } else {
        voice_id
    };
    WordReadConfig {
        voice_id,
        speed: ui.get_wr_read_speed().clamp(0.5, 1.8),
        repeat_count: ui.get_wr_repeat_count().clamp(1, 5) as u8,
        smart_pause: ui.get_wr_smart_pause(),
        smart_multiplier: ui.get_wr_smart_multiplier().clamp(0.5, 4.0),
        fixed_pause_ms: ui.get_wr_fixed_pause_ms().clamp(200, 10_000) as u64,
        loop_list: ui.get_wr_loop_list(),
        sentence_mode: ui.get_wr_sentence_mode(),
    }
}

fn sync_parsed_entries(ui: &MainWindow) -> Vec<String> {
    let raw = ui.get_wr_input_text();
    let parsed = if ui.get_wr_sentence_mode() {
        parse_sentence_list(&raw)
    } else {
        parse_word_list(&raw)
    };
    let rows: Vec<WordListEntry> = parsed
        .iter()
        .enumerate()
        .map(|(i, p)| WordListEntry {
            idx: i as i32,
            word: p.word.clone().into(),
            note: p.note.clone().into(),
        })
        .collect();
    ui.set_wr_entries(ModelRc::new(VecModel::from(rows)));
    parsed.into_iter().map(|p| p.word).collect()
}

fn ensure_tts_for_current_mode(ui: &MainWindow) -> bool {
    if ui.get_wr_sentence_mode() {
        if !paths::tts_installed() {
            ui.set_status("长段文本带读需要下载本地带读引擎".into());
            ui.set_settings_tab(2);
            ui.set_show_bench_modal(true);
            return false;
        }
        if !lime_tts::vc_runtime_available() {
            ui.set_status(lime_tts::vc_runtime_missing_message().into());
            crate::tts::refresh_tts_ui(ui);
            ui.set_settings_tab(2);
            ui.set_show_bench_modal(true);
            crate::tts_session::prompt_vc_runtime_once(&ui.as_weak());
            return false;
        }
        return true;
    }
    if paths::tts_installed()
        && !lime_tts::vc_runtime_available()
        && paths::find_limeword_packs().is_empty()
    {
        ui.set_status(lime_tts::vc_runtime_missing_message().into());
        crate::tts::refresh_tts_ui(ui);
        ui.set_settings_tab(2);
        ui.set_show_bench_modal(true);
        crate::tts_session::prompt_vc_runtime_once(&ui.as_weak());
        return false;
    }
    if !paths::tts_ready() {
        ui.set_status("请先下载单词带读引擎或放入 .limeword 词库包".into());
        ui.set_settings_tab(2);
        ui.set_show_bench_modal(true);
        return false;
    }
    true
}

fn current_ui_words(ui: &MainWindow) -> Vec<String> {
    let model = ui.get_wr_entries();
    (0..model.row_count())
        .filter_map(|i| model.row_data(i).map(|e| e.word.to_string()))
        .collect()
}

pub fn wire_word_read<F>(ui: &MainWindow, ctrl: &TtsController, extract_subtitles: F)
where
    F: Fn() -> Vec<String> + 'static,
{
    let extract_cb = Rc::new(extract_subtitles);
    let active_preset: Rc<RefCell<Option<ActivePreset>>> = Rc::new(RefCell::new(None));

    let ui_weak = ui.as_weak();
    let ctrl_parse = ctrl.clone();
    ui.on_wr_parse_input(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ctrl_parse.stop_read_list();
        let items = sync_parsed_entries(&ui);
        ui.set_wr_current_index(-1);
        let unit = if ui.get_wr_sentence_mode() {
            "个句子"
        } else {
            "个单词"
        };
        ui.set_wr_live_status(format!("已解析 {} {unit}", items.len()).into());
    });

    let ui_weak = ui.as_weak();
    let ctrl_mode = ctrl.clone();
    let preset_mode = active_preset.clone();
    ui.on_wr_toggle_sentence_mode(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ctrl_mode.stop_read_list();
        let next = !ui.get_wr_sentence_mode();
        ui.set_wr_sentence_mode(next);
        if next {
            clear_preset_ui(&ui, &preset_mode);
        }
        let items = sync_parsed_entries(&ui);
        ui.set_wr_current_index(-1);
        if items.is_empty() {
            ui.set_wr_live_status(
                if next {
                    "已切换至长句跟读模式"
                } else {
                    "已切换至单词带读模式"
                }
                .into(),
            );
        } else {
            let msg = if next {
                format!("长句模式：已切分 {} 句", items.len())
            } else {
                format!("单词模式：已解析 {} 词", items.len())
            };
            ui.set_wr_live_status(msg.into());
        }
    });

    let ui_weak = ui.as_weak();
    let ctrl_imp = ctrl.clone();
    let preset_imp = active_preset.clone();
    ui.on_wr_import_file(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("单词表文本", &["txt", "csv", "md"])
            .pick_file()
        else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                ctrl_imp.stop_read_list();
                clear_preset_ui(&ui, &preset_imp);
                ui.set_wr_input_text(text.into());
                let words = sync_parsed_entries(&ui);
                ui.set_wr_current_index(-1);
                ui.set_wr_live_status(format!("已导入 {} 个单词", words.len()).into());
            }
            Err(e) => ui.set_status(format!("读取词表文件失败: {e}").into()),
        }
    });

    let ui_weak = ui.as_weak();
    let ctrl_ext = ctrl.clone();
    let extract = extract_cb.clone();
    let preset_ext = active_preset.clone();
    ui.on_wr_extract_from_subtitles(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let words = extract();
        if words.is_empty() {
            ui.set_status("当前字幕中没有可提取的英文单词".into());
            return;
        }
        ctrl_ext.stop_read_list();
        clear_preset_ui(&ui, &preset_ext);
        ui.set_wr_input_text(words.join("\n").into());
        let parsed = sync_parsed_entries(&ui);
        ui.set_wr_current_index(-1);
        ui.set_wr_live_status(format!("已从字幕提取 {} 个不重复单词", parsed.len()).into());
    });

    let ui_weak = ui.as_weak();
    let ctrl_clear = ctrl.clone();
    let preset_clr = active_preset.clone();
    ui.on_wr_clear_input(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ctrl_clear.stop_read_list();
        clear_preset_ui(&ui, &preset_clr);
        ui.set_wr_input_text("".into());
        ui.set_wr_entries(ModelRc::new(VecModel::default()));
        ui.set_wr_current_index(-1);
        ui.set_wr_live_status("".into());
    });

    let ui_weak = ui.as_weak();
    let ctrl_pre = ctrl.clone();
    let preset_sel = active_preset.clone();
    ui.on_wr_select_preset(move |id| {
        let Some(ui) = ui_weak.upgrade() else { return };
        let id_str = id.to_string();
        let Some(meta) = word_presets::find_preset(&id_str) else {
            return;
        };
        ctrl_pre.stop_read_list();
        let lines = word_presets::load_preset_lines(&id_str);
        let total_groups = word_presets::total_groups(lines.len());
        let total_words = lines.len();
        let group_text = word_presets::slice_group(&lines, 0);
        *preset_sel.borrow_mut() = Some(ActivePreset {
            label: meta.label.to_string(),
            lines,
            group: 0,
        });
        ui.set_wr_preset_id(id);
        ui.set_wr_preset_group(0);
        ui.set_wr_preset_total_groups(total_groups as i32);
        ui.set_wr_input_text(group_text.into());
        sync_parsed_entries(&ui);
        ui.set_wr_current_index(-1);
        ui.set_wr_live_status(
            format!(
                "已加载「{}」第 1/{} 组（词库共 {} 词，按词频排序）",
                meta.label, total_groups, total_words
            )
            .into(),
        );
    });

    let ui_weak = ui.as_weak();
    let ctrl_grp = ctrl.clone();
    let preset_grp = active_preset;
    ui.on_wr_step_preset_group(move |delta| {
        let Some(ui) = ui_weak.upgrade() else { return };
        let mut guard = preset_grp.borrow_mut();
        let Some(ap) = guard.as_mut() else { return };
        let total_groups = word_presets::total_groups(ap.lines.len());
        if total_groups == 0 {
            return;
        }
        let next =
            (ap.group as isize + delta as isize).clamp(0, total_groups as isize - 1) as usize;
        if next == ap.group {
            return;
        }
        ctrl_grp.stop_read_list();
        ap.group = next;
        let group_text = word_presets::slice_group(&ap.lines, next);
        ui.set_wr_preset_group(next as i32);
        ui.set_wr_input_text(group_text.into());
        sync_parsed_entries(&ui);
        ui.set_wr_current_index(-1);
        ui.set_wr_live_status(
            format!(
                "已切换至「{}」第 {}/{} 组",
                ap.label,
                next + 1,
                total_groups
            )
            .into(),
        );
    });

    wire_playback_callbacks(ui, ctrl);
    wire_settings_callbacks(ui, ctrl);
}

fn wire_playback_callbacks(ui: &MainWindow, ctrl: &TtsController) {
    let ui_weak = ui.as_weak();
    let ctrl_start = ctrl.clone();
    ui.on_wr_start_or_resume(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        if !ensure_tts_for_current_mode(&ui) {
            return;
        }
        if ui.get_wr_is_paused() {
            ctrl_start.update_read_config(read_config_from_ui(&ui));
            ctrl_start.resume_read_list();
            return;
        }
        let words = sync_parsed_entries(&ui);
        if words.is_empty() {
            let empty_msg = if ui.get_wr_sentence_mode() {
                "请先输入或导入英文长段文本"
            } else {
                "请先输入或导入单词表"
            };
            ui.set_wr_live_status(empty_msg.into());
            return;
        }
        let cur = ui.get_wr_current_index();
        let start_idx = if cur >= 0 && (cur as usize) < words.len() {
            cur as usize
        } else {
            0
        };
        ctrl_start.start_read_list(words, start_idx, read_config_from_ui(&ui));
    });

    let ctrl_pause = ctrl.clone();
    ui.on_wr_pause(move || ctrl_pause.pause_read_list());

    let ctrl_stop = ctrl.clone();
    ui.on_wr_stop(move || ctrl_stop.stop_read_list());

    let ui_weak = ui.as_weak();
    let ctrl_prev = ctrl.clone();
    ui.on_wr_prev_word(move || {
        if let Some(ui) = ui_weak.upgrade() {
            step_word_direction(&ui, &ctrl_prev, -1);
        }
    });

    let ui_weak = ui.as_weak();
    let ctrl_next = ctrl.clone();
    ui.on_wr_next_word(move || {
        if let Some(ui) = ui_weak.upgrade() {
            step_word_direction(&ui, &ctrl_next, 1);
        }
    });

    let ui_weak = ui.as_weak();
    let ctrl_jump = ctrl.clone();
    ui.on_wr_jump_to_word(move |idx| {
        if let Some(ui) = ui_weak.upgrade() {
            jump_to_word(&ui, &ctrl_jump, idx);
        }
    });
}

fn jump_to_word(ui: &MainWindow, ctrl: &TtsController, idx: i32) {
    if !ensure_tts_for_current_mode(ui) || idx < 0 {
        return;
    }
    let target = idx as usize;
    if ui.get_wr_is_playing() || ui.get_wr_is_paused() {
        ctrl.jump_read_word(target);
    } else {
        let words = current_ui_words(ui);
        if target < words.len() {
            ctrl.start_read_list(words, target, read_config_from_ui(ui));
        }
    }
}

fn step_word_direction(ui: &MainWindow, ctrl: &TtsController, delta: i32) {
    if ui.get_wr_is_playing() || ui.get_wr_is_paused() {
        if delta < 0 {
            ctrl.prev_read_word();
        } else {
            ctrl.next_read_word();
        }
        return;
    }
    if !ensure_tts_for_current_mode(ui) {
        return;
    }
    let words = current_ui_words(ui);
    if words.is_empty() {
        return;
    }
    let cur = ui.get_wr_current_index();
    let target = if delta < 0 {
        if cur > 0 && (cur as usize) < words.len() {
            (cur as usize) - 1
        } else {
            words.len() - 1
        }
    } else if cur >= 0 && (cur as usize + 1) < words.len() {
        (cur as usize) + 1
    } else {
        0
    };
    ctrl.start_read_list(words, target, read_config_from_ui(ui));
}

fn wire_settings_callbacks(ui: &MainWindow, ctrl: &TtsController) {
    let ui_weak = ui.as_weak();
    let ctrl_spd = ctrl.clone();
    ui.on_wr_step_speed(move |delta| {
        let Some(ui) = ui_weak.upgrade() else { return };
        let next = ((ui.get_wr_read_speed() + delta) * 100.0).round() / 100.0;
        ui.set_wr_read_speed(next.clamp(0.6, 1.5));
        ctrl_spd.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_rep = ctrl.clone();
    ui.on_wr_cycle_repeat(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let next = match ui.get_wr_repeat_count() {
            1 => 2,
            2 => 3,
            _ => 1,
        };
        ui.set_wr_repeat_count(next);
        ctrl_rep.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_sp = ctrl.clone();
    ui.on_wr_toggle_smart_pause(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ui.set_wr_smart_pause(!ui.get_wr_smart_pause());
        ctrl_sp.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_mult = ctrl.clone();
    ui.on_wr_step_smart_multiplier(move |delta| {
        let Some(ui) = ui_weak.upgrade() else { return };
        let next = ((ui.get_wr_smart_multiplier() + delta) * 100.0).round() / 100.0;
        ui.set_wr_smart_multiplier(next.clamp(0.75, 3.0));
        ctrl_mult.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_fix = ctrl.clone();
    ui.on_wr_step_fixed_pause(move |delta| {
        let Some(ui) = ui_weak.upgrade() else { return };
        let next = (ui.get_wr_fixed_pause_ms() + delta).clamp(500, 6000);
        ui.set_wr_fixed_pause_ms(next);
        ctrl_fix.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_loop = ctrl.clone();
    ui.on_wr_toggle_loop_list(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ui.set_wr_loop_list(!ui.get_wr_loop_list());
        ctrl_loop.update_read_config(read_config_from_ui(&ui));
    });

    let ui_weak = ui.as_weak();
    let ctrl_exp = ctrl.clone();
    ui.on_wr_export_limeword(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let model = ui.get_wr_entries();
        let mut texts: Vec<String> = (0..model.row_count())
            .filter_map(|i| model.row_data(i))
            .map(|row| row.word.to_string())
            .collect();
        if texts.is_empty() {
            let raw = ui.get_wr_input_text().to_string();
            let parsed = if ui.get_wr_sentence_mode() {
                parse_sentence_list(&raw)
            } else {
                parse_word_list(&raw)
            };
            texts = parsed.into_iter().map(|p| p.word).collect();
        }
        let preset_id = ui.get_wr_preset_id().to_string();
        let stem = if preset_id.trim().is_empty() {
            "word_list"
        } else {
            preset_id.trim()
        };
        ctrl_exp.export_limeword_from_texts(&ui, &texts, stem);
    });
}

#[cfg(test)]
mod tests {
    use super::{parse_sentence_list, parse_word_list, ParsedWord};

    #[test]
    fn parses_plain_and_comma_separated_words() {
        let parsed = parse_word_list("apple, banana; cherry\nhello world");
        assert_eq!(
            parsed,
            vec![
                ParsedWord {
                    word: "apple".into(),
                    note: "".into()
                },
                ParsedWord {
                    word: "banana".into(),
                    note: "".into()
                },
                ParsedWord {
                    word: "cherry".into(),
                    note: "".into()
                },
                ParsedWord {
                    word: "hello world".into(),
                    note: "".into()
                },
            ]
        );
    }

    #[test]
    fn parses_numbered_vocab_with_phonetics_and_gloss() {
        let parsed = parse_word_list(
            "1. abandon /əˈbændən/ v. 放弃\n2) ability n. 能力\n- look forward to 期待",
        );
        assert_eq!(
            parsed,
            vec![
                ParsedWord {
                    word: "abandon".into(),
                    note: "/əˈbændən/ v. 放弃".into()
                },
                ParsedWord {
                    word: "ability".into(),
                    note: "n. 能力".into()
                },
                ParsedWord {
                    word: "look forward to".into(),
                    note: "期待".into()
                },
            ]
        );
    }

    #[test]
    fn parses_paragraph_into_sentence_entries() {
        let parsed =
            parse_sentence_list("My first day at senior high was exciting. Everyone was friendly!");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].word, "My first day at senior high was exciting.");
        assert_eq!(parsed[0].note, "8 词");
        assert_eq!(parsed[1].word, "Everyone was friendly!");
        assert_eq!(parsed[1].note, "3 词");
    }

    #[test]
    fn strips_leading_marker_symbols_with_or_without_spaces() {
        let parsed = parse_word_list(
            "■abandon\n\
             □ banana n. 香蕉\n\
             ▲ look forward to 期待\n\
             △ability\n\
             *apple\n\
             ★cherry\n\
             ▪️date\n\
             🔺eggplant\n\
             1. △abandon /əˈbændən/ v. 放弃\n\
             2) **important adj. 重要的\n\
             - [ ] □orange\n\
             △ 3. pear\n\
             △apple, *banana; ■cherry\n\
             ***\n\
             ■□△\n\
             ■ 第一单元",
        );
        assert_eq!(
            parsed,
            vec![
                ParsedWord {
                    word: "abandon".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "banana".into(),
                    note: "n. 香蕉".into(),
                },
                ParsedWord {
                    word: "look forward to".into(),
                    note: "期待".into(),
                },
                ParsedWord {
                    word: "ability".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "apple".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "cherry".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "date".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "eggplant".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "abandon".into(),
                    note: "/əˈbændən/ v. 放弃".into(),
                },
                ParsedWord {
                    word: "important".into(),
                    note: "adj. 重要的".into(),
                },
                ParsedWord {
                    word: "orange".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "pear".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "apple".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "banana".into(),
                    note: "".into(),
                },
                ParsedWord {
                    word: "cherry".into(),
                    note: "".into(),
                },
            ]
        );
    }
}
