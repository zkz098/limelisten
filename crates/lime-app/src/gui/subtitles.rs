//! 逐词字幕布局、O(1)+二分定位、导出（SRT/LRC/TXT）与触发转写。

use super::{file_label, GuiState, Msg};
use crate::cli::{assign_sentences_to_chapters, transcribe, AnalysisCore};
use crate::paths;
use crate::{MainWindow, WordCell};
use crossbeam_channel::Sender;
use lime_core::{Sentence, Word};
use slint::{ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) fn build_lines(words: &[Word]) -> ModelRc<ModelRc<WordCell>> {
    const MAX_PX: f32 = 600.0;
    let mut lines: Vec<Vec<WordCell>> = Vec::new();
    let mut cur: Vec<WordCell> = Vec::new();
    let mut cur_px = 0.0f32;
    for (i, w) in words.iter().enumerate() {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        let px = t.chars().count() as f32 * 12.5 + 24.0;
        if !cur.is_empty() && cur_px + px > MAX_PX {
            lines.push(std::mem::take(&mut cur));
            cur_px = 0.0;
        }
        cur.push(WordCell {
            text: t.into(),
            start_ms: w.start_ms as i32,
            idx: i as i32,
        });
        cur_px += px;
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    let models: Vec<ModelRc<WordCell>> = lines
        .into_iter()
        .map(|l| ModelRc::new(VecModel::from(l)) as ModelRc<WordCell>)
        .collect();
    ModelRc::new(VecModel::from(models))
}

fn find_sentence_at(sentences: &[Sentence], pos_ms: u64, last: usize) -> Option<usize> {
    let matches = |i: usize| {
        sentences
            .get(i)
            .is_some_and(|s| pos_ms >= s.start_ms && pos_ms < s.end_ms + 400)
    };
    if matches(last) {
        return Some(last);
    }
    if matches(last.saturating_add(1)) {
        return Some(last + 1);
    }
    let idx = sentences.partition_point(|s| s.start_ms <= pos_ms);
    if idx > 0 && matches(idx - 1) {
        return Some(idx - 1);
    }
    if matches(idx) {
        return Some(idx);
    }
    None
}

pub(super) fn update_subtitle(ui: &MainWindow, st: &mut GuiState, pos_ms: u64, last: &Cell<usize>) {
    if st.sentences.is_empty() {
        return;
    }
    let Some(i) = find_sentence_at(&st.sentences, pos_ms, last.get()) else {
        return;
    };
    let s = &st.sentences[i];
    if last.get() != i {
        last.set(i);
        ui.set_lines(build_lines(&s.words));
        st.current_words = s.words.clone();
        let next = st
            .sentences
            .get(i + 1)
            .map(|x| x.text.clone())
            .unwrap_or_default();
        ui.set_next_line(next.into());
    }
    let active = s
        .words
        .iter()
        .position(|w| pos_ms >= w.start_ms && pos_ms < w.end_ms + 120)
        .map(|x| x as i32)
        .unwrap_or(-1);
    ui.set_active_word(active);
}

pub(super) fn export_subtitles_dialog(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, ext: &str) {
    let (base_name, content) = {
        let st = state.borrow();
        if st.sentences.is_empty() {
            ui.set_status("无字幕数据".into());
            return;
        }
        let name = st
            .path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "subtitle".into());
        (name, format_subtitles_content(&st.sentences, ext))
    };
    let filter_name = match ext {
        "lrc" => "LRC 歌词 (*.lrc)",
        "txt" => "TXT 纯文本 (*.txt)",
        _ => "SRT 字幕 (*.srt)",
    };
    let Some(save_path) = rfd::FileDialog::new()
        .set_file_name(format!("{base_name}.{ext}"))
        .add_filter(filter_name, &[ext])
        .save_file()
    else {
        return;
    };
    match std::fs::write(&save_path, content.as_bytes()) {
        Ok(_) => ui.set_status(format!("已导出 {}", file_label(&save_path)).into()),
        Err(e) => ui.set_status(format!("导出失败: {e}").into()),
    }
}

pub(super) fn format_subtitles_content(sentences: &[Sentence], ext: &str) -> String {
    let mut out = String::new();
    match ext {
        "lrc" => {
            for s in sentences {
                out.push_str(&format!("{}{}\n", fmt_lrc_time(s.start_ms), s.text.trim()));
            }
        }
        "txt" => {
            for s in sentences {
                out.push_str(&format!("{}\n", s.text.trim()));
            }
        }
        _ => {
            for (i, s) in sentences.iter().enumerate() {
                out.push_str(&format!(
                    "{}\n{} --> {}\n{}\n\n",
                    i + 1,
                    fmt_srt_time(s.start_ms),
                    fmt_srt_time(s.end_ms),
                    s.text.trim()
                ));
            }
        }
    }
    out
}

pub(super) fn fmt_srt_time(ms: u64) -> String {
    let total_s = ms / 1000;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        total_s / 3600,
        (total_s / 60) % 60,
        total_s % 60,
        ms % 1000
    )
}

pub(super) fn fmt_lrc_time(ms: u64) -> String {
    let total_s = ms / 1000;
    format!(
        "[{:02}:{:02}.{:02}]",
        total_s / 60,
        total_s % 60,
        (ms % 1000) / 10
    )
}

pub(super) fn handle_transcribe_click(ui: &MainWindow, st: &mut GuiState, tx: &Sender<Msg>) {
    if let Some(cancel) = st.transcribe_cancel.as_ref() {
        cancel.store(true, Ordering::SeqCst);
        ui.set_status("正在取消转写…".into());
        return;
    }
    let Some(c) = st.core.as_ref() else {
        ui.set_status("请先切分音频".into());
        return;
    };
    if let Err(msg) = lime_asr::check_vc_redist_x64() {
        ui.set_status(format!("{msg}，请在系统设置中安装").into());
        super::bench::refresh_asr_engine_ui(ui);
        ui.set_settings_tab(0);
        ui.set_show_bench_modal(true);
        return;
    }
    if paths::default_model().is_none() {
        ui.set_status("请先下载 Parakeet-TDT 语音模型".into());
        ui.set_settings_tab(1);
        ui.set_show_bench_modal(true);
        return;
    }
    let busy = st.busy.clone();
    if busy.swap(true, Ordering::SeqCst) {
        ui.set_status("处理中…".into());
        return;
    }
    let core = AnalysisCore {
        path: c.path.clone(),
        info: c.info,
        structure: c.structure.clone(),
        chimes: c.chimes.clone(),
        chapters: c.chapters.clone(),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    st.transcribe_cancel = Some(cancel.clone());
    ui.set_transcribe_progress(0.0);
    let tx2 = tx.clone();
    let track_path = core.path.clone();
    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let r = transcribe(&core, cancel.clone(), |m, p| {
            let _ = tx2.send(Msg::TranscribeProgress {
                path: track_path.clone(),
                progress: p,
                status: m.to_string(),
            });
        });
        match r {
            Ok(t) => {
                let rep = lime_analyze::merge_repeated_materials_with(
                    &core.chapters,
                    &t.sentences,
                    &lime_analyze::RepeatParams::default(),
                );
                let mut sents = t.sentences;
                assign_sentences_to_chapters(&mut sents, &rep.chapters);
                let _ = tx2.send(Msg::TranscribeDone {
                    path: core.path.clone(),
                    sentences: sents,
                    chapters: rep.chapters,
                });
            }
            Err(e) => {
                let msg = if cancel.load(Ordering::SeqCst) {
                    "已取消转写".to_string()
                } else {
                    format!("转写失败: {e}")
                };
                let _ = tx2.send(Msg::Error(msg));
            }
        }
        busy.store(false, Ordering::SeqCst);
    });
}
