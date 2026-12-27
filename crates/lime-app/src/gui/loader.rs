//! 媒体加载、缓存回读、文件夹入库、后台切分与转写完成处理。

use super::chapters::{
    canonical_chapters, chapter_rows_from_list, chapters_summary, flush_and_cancel_current_track,
    hidden_rows, save_and_reload_chapters, set_chapter_rows, uncloak_current,
};
use super::exercises::refresh_exercise_ui;
use super::scan::ScannedAudio;
use super::{file_label, GuiState, Msg};
use crate::cli::{analyze_and_export_wav, AnalysisCore};
use crate::{MainWindow, MediaRow};
use crossbeam_channel::Sender;
use lime_audio::AudioInfo;
use lime_core::{find_accompanying_audio, Chapter, MaterialExercise, Sentence};
use lime_store::{MediaUpsert, Store};
use slint::{ComponentHandle, ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::Ordering;

pub(super) fn handle_folder_scanned(
    files: Vec<ScannedAudio>,
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    if files.is_empty() {
        ui.set_status("未找到音频文件".into());
        return;
    }
    let count = files.len();
    let items: Vec<MediaUpsert> = files
        .iter()
        .map(|f| MediaUpsert {
            path: f.path.to_string_lossy().into_owned(),
            size: f.size,
            mtime: f.mtime,
            duration_ms: f.duration_ms,
            sample_rate: f.sample_rate,
            channels: f.channels,
            title: f.title.clone(),
        })
        .collect();
    match store.borrow().upsert_media_batch(&items) {
        Ok(()) => {
            refresh_media_list(ui, &store.borrow(), &mut state.borrow_mut());
            ui.set_sidebar_tab(1);
            ui.set_status(format!("已导入 {count} 个音频").into());
            if state.borrow().path.is_none() {
                if let Some(first) = files.into_iter().next() {
                    load_or_analyze_media(first.path, ui, state, store, tx, last_sentence);
                }
            }
        }
        Err(e) => ui.set_status(format!("入库失败: {e}").into()),
    }
}

pub(super) fn load_or_analyze_media(
    raw_path: PathBuf,
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    let Some(path) = resolve_media_path(raw_path, ui) else {
        return;
    };
    let (path, expanded_pack_tracks) = expand_multi_pack_tracks(path, ui, store);
    flush_and_cancel_current_track(ui, &state.borrow(), &store.borrow());

    let filename = file_label(&path);
    last_sentence.set(usize::MAX);
    crate::window_fit::reset_track_ui(ui, &filename);

    let Ok(info) = lime_audio::probe(&path) else {
        ui.set_status(format!("解析失败: {}", path.display()).into());
        return;
    };
    ui.set_duration(info.duration_ms as f32);

    let (size, mtime) = file_size_and_mtime(&path);
    let media_id = store
        .borrow()
        .upsert_media(
            &path.to_string_lossy(),
            size,
            mtime,
            info.duration_ms as i64,
            info.sample_rate as i64,
            info.channels as i64,
        )
        .ok();
    reset_state_for_new_track(state, &path, media_id);

    let mut cache_hit = try_load_cached_limed(ui, state, store, &path, info, size, media_id);
    if !cache_hit {
        cache_hit = try_load_store_cache(ui, state, store, &path, info, media_id);
    }

    refresh_media_list(ui, &store.borrow(), &mut state.borrow_mut());
    if expanded_pack_tracks > 1 {
        ui.set_status(
            format!("已载入合集课包：共 {expanded_pack_tracks} 组音频与试题（可在媒体库切换）")
                .into(),
        );
    }
    if !cache_hit {
        {
            let mut st = state.borrow_mut();
            st.exercises.clear();
            reset_exercise_session_ui(ui, &mut st);
        }
        ui.set_status(format!("正在切分：{filename}").into());
        spawn_analyze(path, ui.as_weak(), tx.clone(), state.clone(), store.clone());
    }
}

fn resolve_media_path(path: PathBuf, ui: &MainWindow) -> Option<PathBuf> {
    let is_limed = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("limed"));
    if !is_limed {
        return Some(path);
    }
    let found = find_accompanying_audio(&path);
    if found.is_none() {
        ui.set_status("未找到对应音频文件".into());
    }
    found
}

fn expand_multi_pack_tracks(
    path: PathBuf,
    ui: &MainWindow,
    store: &Rc<RefCell<Store>>,
) -> (PathBuf, usize) {
    if !lime_core::is_pack_path(&path) {
        return (path, 0);
    }
    let Ok(manifest) = lime_core::LimePack::inspect_manifest(&path) else {
        return (path, 0);
    };
    let tracks = manifest.resolved_tracks();
    if tracks.len() <= 1 {
        return (path, 0);
    }
    let (pack_size, pack_mtime) = file_size_and_mtime(&path);
    let items: Vec<MediaUpsert> = tracks
        .iter()
        .map(|tr| MediaUpsert {
            path: lime_core::format_pack_track_path(&path, &tr.id)
                .to_string_lossy()
                .into_owned(),
            size: pack_size,
            mtime: pack_mtime,
            duration_ms: tr.duration_ms as i64,
            sample_rate: tr.sample_rate as i64,
            channels: tr.channels as i64,
            title: Some(format!("{} · {}", manifest.title, tr.title)),
        })
        .collect();
    let _ = store.borrow().upsert_media_batch(&items);
    ui.set_sidebar_tab(1);
    (
        lime_core::format_pack_track_path(&path, &tracks[0].id),
        tracks.len(),
    )
}

fn file_size_and_mtime(path: &Path) -> (i64, i64) {
    let (real_path, _) = lime_core::split_pack_track_path(path);
    let meta = std::fs::metadata(&real_path).ok();
    let size = meta.as_ref().map(|m| m.len() as i64).unwrap_or(0);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    (size, mtime)
}

fn reset_state_for_new_track(state: &Rc<RefCell<GuiState>>, path: &Path, media_id: Option<i64>) {
    let mut st = state.borrow_mut();
    st.path = Some(path.to_path_buf());
    if st.media_id != media_id {
        st.collapsed_materials.clear();
    }
    st.media_id = media_id;
    st.core = None;
    st.sentences.clear();
    st.current_words.clear();
    st.engine = None;
    st.manual_exercise_sync_mat = None;
}

fn try_load_cached_limed(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    path: &Path,
    info: AudioInfo,
    size: i64,
    media_id: Option<i64>,
) -> bool {
    let Some(limed) =
        crate::pack_io::load_cached_limed(ui, path, info.duration_ms, Some(size as u64))
    else {
        return false;
    };
    let limed_stale = subtitle_cache_stale(Some(limed.meta.asr_fp.as_str()), false);
    let db_sents = if limed_stale {
        load_fresh_db_sentences(store, media_id)
    } else {
        None
    };
    let from_db = limed_stale && db_sents.is_some();
    let stale_subtitles = limed_stale && db_sents.is_none();
    let sents = match db_sents {
        Some(s) => s,
        None if stale_subtitles => Vec::new(),
        None => limed.sentences,
    };
    let merged = if sents.is_empty() {
        canonical_chapters(&limed.chapters)
    } else {
        lime_analyze::merge_repeated_materials(&limed.chapters, &sents)
    };
    let chapters = save_and_reload_chapters(store, media_id, merged);
    let existing_ex = media_id
        .and_then(|mid| store.borrow().load_exercises(mid).ok())
        .unwrap_or_default();
    sync_limed_to_store(
        store,
        media_id,
        stale_subtitles,
        from_db,
        &sents,
        &limed.exercises,
        &existing_ex,
    );
    let exercises = if !limed.exercises.is_empty() {
        limed.exercises
    } else {
        existing_ex
    };
    apply_loaded_cache(
        ui, state, store, path, info, media_id, chapters, sents, exercises,
    );
    true
}

fn load_fresh_db_sentences(
    store: &Rc<RefCell<Store>>,
    media_id: Option<i64>,
) -> Option<Vec<Sentence>> {
    let mid = media_id?;
    let st_ref = store.borrow();
    let fp = st_ref.load_analysis(mid).ok().flatten().map(|(_, fp)| fp);
    let sents = st_ref.load_sentences(mid).unwrap_or_default();
    (!sents.is_empty() && !subtitle_cache_stale(fp.as_deref(), true)).then_some(sents)
}

fn sync_limed_to_store(
    store: &Rc<RefCell<Store>>,
    media_id: Option<i64>,
    stale_subtitles: bool,
    from_db: bool,
    sents: &[Sentence],
    limed_ex: &[MaterialExercise],
    existing_ex: &[MaterialExercise],
) {
    let Some(mid) = media_id else { return };
    let st_ref = store.borrow();
    if stale_subtitles {
        let _ = st_ref.clear_sentences(mid);
    } else if !from_db && st_ref.load_sentences(mid).unwrap_or_default() != sents {
        let _ = st_ref.save_sentences(mid, sents);
    }
    if !limed_ex.is_empty() && existing_ex != limed_ex {
        let _ = st_ref.save_exercises(mid, limed_ex);
    }
}

fn try_load_store_cache(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    path: &Path,
    info: AudioInfo,
    media_id: Option<i64>,
) -> bool {
    let Some(mid) = media_id else { return false };
    let (chapters, sents, exercises) = {
        let st_ref = store.borrow();
        let Ok(chapters) = st_ref.load_chapters(mid) else {
            return false;
        };
        if chapters.is_empty() {
            return false;
        }
        let cached_fp = st_ref.load_analysis(mid).ok().flatten().map(|(_, fp)| fp);
        let cached_sents = st_ref.load_sentences(mid).unwrap_or_default();
        let stale = !cached_sents.is_empty() && subtitle_cache_stale(cached_fp.as_deref(), true);
        let sents = if stale {
            let _ = st_ref.clear_sentences(mid);
            Vec::new()
        } else {
            cached_sents
        };
        let chapters = if sents.is_empty() {
            chapters
        } else {
            let merged = lime_analyze::merge_repeated_materials(&chapters, &sents);
            if merged != chapters {
                let _ = st_ref.replace_chapters(mid, &merged);
            }
            merged
        };
        let exercises = st_ref.load_exercises(mid).unwrap_or_default();
        (chapters, sents, exercises)
    };
    apply_loaded_cache(
        ui, state, store, path, info, media_id, chapters, sents, exercises,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn apply_loaded_cache(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    path: &Path,
    info: AudioInfo,
    media_id: Option<i64>,
    chapters: Vec<Chapter>,
    sents: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
) {
    let collapsed = state.borrow().collapsed_materials.clone();
    set_chapter_rows(ui, &chapters, &collapsed);
    ui.set_has_chapters(!chapters.is_empty());
    ui.set_duration(info.duration_ms as f32);
    ui.set_chime_info(chapters_summary(&chapters).into());
    if !sents.is_empty() {
        ui.set_has_subtitles(true);
        ui.set_status(format!("已加载：{} 章节 · {} 句字幕", chapters.len(), sents.len()).into());
    } else {
        ui.set_status(format!("已加载：{} 章节", chapters.len()).into());
    }
    let (saved_pos, saved_ord) = media_id
        .and_then(|mid| store.borrow().get_progress(mid).unwrap_or(None))
        .unwrap_or((0, 0));
    let mut st = state.borrow_mut();
    st.core = Some(AnalysisCore {
        path: path.to_path_buf(),
        info,
        structure: lime_analyze::Structure {
            speech: vec![],
            gaps: vec![],
            duration_ms: info.duration_ms,
            has_digital_silence: false,
        },
        chimes: vec![],
        chapters: chapters.clone(),
    });
    st.sentences = sents;
    st.exercises = exercises;
    reset_exercise_session_ui(ui, &mut st);
    if saved_ord > 0 && (saved_ord as usize) <= chapters.len() {
        let hidden = hidden_rows(&chapters, &collapsed);
        ui.set_current(uncloak_current(&chapters, &hidden, (saved_ord as i32) - 1));
    }
    if saved_pos > 0 {
        ui.set_position(saved_pos as f32);
    }
}

pub(super) fn reset_exercise_session_ui(ui: &MainWindow, st: &mut GuiState) {
    st.user_answers.clear();
    st.exercise_submitted = false;
    st.active_material_ordinal = 1;
    st.active_question_num = None;
    refresh_exercise_ui(ui, st);
}

pub(super) fn subtitle_cache_stale(cached_fp: Option<&str>, full: bool) -> bool {
    let current = if full {
        crate::cli::asr_fingerprint()
    } else {
        crate::cli::asr_params_fingerprint()
    };
    let Some(current) = current else { return false };
    match cached_fp {
        Some(c) => c != current,
        None => true,
    }
}

pub(super) fn handle_save_project(ui: &MainWindow, st: &mut GuiState) {
    if st
        .path
        .as_deref()
        .is_some_and(lime_core::is_pack_or_track_path)
    {
        st.engine = None;
        ui.set_playing(false);
    }
    let info = st.core.as_ref().map(|c| c.info);
    let chapters = st
        .core
        .as_ref()
        .map(|c| c.chapters.clone())
        .unwrap_or_default();
    crate::pack_io::save_project_ui(
        ui,
        st.path.clone(),
        info,
        chapters,
        st.sentences.clone(),
        st.exercises.clone(),
    );
}

pub(super) fn handle_export_pack(ui: &MainWindow, st: &GuiState) {
    let info = st.core.as_ref().map(|c| c.info);
    let chapters = st
        .core
        .as_ref()
        .map(|c| c.chapters.clone())
        .unwrap_or_default();
    crate::pack_io::export_pack_ui(
        ui,
        st.path.clone(),
        info,
        chapters,
        st.sentences.clone(),
        st.exercises.clone(),
    );
}

pub(super) fn refresh_media_list(ui: &MainWindow, store: &Store, state: &mut GuiState) {
    let Ok(items) = store.list_media() else {
        return;
    };
    let rows: Vec<MediaRow> = items
        .iter()
        .map(|item| MediaRow {
            id: item.id as i32,
            title: item.filename.clone().into(),
            duration_str: crate::cli::fmt_ms(item.duration_ms).into(),
            progress_ratio: if item.duration_ms > 0 {
                (item.pos_ms as f32 / item.duration_ms as f32).clamp(0.0, 1.0)
            } else {
                0.0
            },
            is_analyzed: item.is_analyzed,
        })
        .collect();
    ui.set_media_list(ModelRc::new(VecModel::from(rows)));
    state.media_list = items;
    let active_idx = state
        .media_id
        .and_then(|id| state.media_list.iter().position(|m| m.id == id))
        .map(|i| i as i32)
        .unwrap_or(-1);
    ui.set_current_media_idx(active_idx);
}

pub(super) fn spawn_analyze(
    path: PathBuf,
    ui_weak: slint::Weak<MainWindow>,
    tx: Sender<Msg>,
    state: Rc<RefCell<GuiState>>,
    _store: Rc<RefCell<Store>>,
) {
    let busy = state.borrow().busy.clone();
    if busy.swap(true, Ordering::SeqCst) {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_status("处理中…".into());
        }
        return;
    }
    if let Some(ui) = ui_weak.upgrade() {
        ui.set_status("正在切分…".into());
    }
    std::thread::spawn(move || {
        let tx2 = tx.clone();
        lime_asr::set_current_thread_below_normal();
        let r = analyze_and_export_wav(&path, |m| {
            let _ = tx2.send(Msg::Status(m.to_string()));
        });
        match r {
            Ok(core) => {
                let _ = tx.send(Msg::AnalyzeDone(Box::new(core)));
            }
            Err(e) => {
                let _ = tx.send(Msg::Error(format!("切分失败：{e}")));
            }
        }
        busy.store(false, Ordering::SeqCst);
    });
}

pub(super) fn handle_transcribe_done(
    ui: Option<&MainWindow>,
    st: &mut GuiState,
    store: &Rc<RefCell<Store>>,
    last_sentence: &Rc<Cell<usize>>,
    path: PathBuf,
    sentences: Vec<Sentence>,
    chapters: Vec<Chapter>,
) {
    st.transcribe_cancel = None;
    if let Some(ui) = ui {
        ui.set_transcribe_progress(-1.0);
    }
    if st.path.as_ref() != Some(&path) {
        return;
    }
    let Some(ui) = ui else { return };
    ui.set_has_subtitles(true);
    last_sentence.set(usize::MAX);
    if let Some(mid) = st.media_id {
        let fp = crate::cli::asr_fingerprint().unwrap_or_default();
        let model = crate::cli::asr_model_label();
        let _ = store.borrow().save_sentences(mid, &sentences);
        let _ = store.borrow().save_analysis(mid, &model, &fp, "");
    }
    refresh_media_list(ui, &store.borrow(), st);
    let changed = st.core.as_ref().is_some_and(|c| c.chapters != chapters);
    let mut summary = format!("转写完成：{} 句", sentences.len());
    if changed {
        let fresh = canonical_chapters(&chapters);
        let saved = save_and_reload_chapters(store, st.media_id, fresh);
        if let Some(core) = st.core.as_mut() {
            core.chapters = saved.clone();
        }
        let hidden = hidden_rows(&saved, &st.collapsed_materials);
        let current = uncloak_current(&saved, &hidden, ui.get_current());
        set_chapter_rows(ui, &saved, &st.collapsed_materials);
        ui.set_current(current);
        ui.set_has_chapters(!saved.is_empty());
        summary = format!(
            "转写完成：{} 句 · {}",
            sentences.len(),
            chapters_summary(&saved)
        );
    }
    st.sentences = sentences;
    ui.set_status(summary.into());
}

pub(super) fn handle_analyze_done(
    ui: Option<&MainWindow>,
    st: &mut GuiState,
    store: &Rc<RefCell<Store>>,
    core: AnalysisCore,
) {
    if st.path.as_ref() != Some(&core.path) {
        return;
    }
    let Some(ui) = ui else { return };
    let fresh = canonical_chapters(&core.chapters);
    let chapters = save_and_reload_chapters(store, st.media_id, fresh);
    let hidden = hidden_rows(&chapters, &st.collapsed_materials);
    let current = uncloak_current(&chapters, &hidden, ui.get_current());
    let rows = chapter_rows_from_list(&chapters, &st.collapsed_materials);
    let summary = chapters_summary(&chapters);
    ui.set_chapter_total(chapters.len() as i32);
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
    ui.set_current(current);
    ui.set_has_chapters(!chapters.is_empty());
    ui.set_duration(core.info.duration_ms as f32);
    ui.set_chime_info(summary.clone().into());
    ui.set_status(format!("切分完成：{summary}").into());
    if st.media_id.is_some() {
        refresh_media_list(ui, &store.borrow(), st);
    }
    let idx = ui.get_current().max(0) as usize;
    let range = chapters.get(idx).map(|c| (c.start_ms, c.end_ms));
    st.core = Some(AnalysisCore {
        path: core.path,
        info: core.info,
        structure: core.structure,
        chimes: core.chimes,
        chapters,
    });
    if let (Some(eng), Some((a, b))) = (st.engine.as_ref(), range) {
        eng.set_loop(a, b, st.loop_count);
        eng.set_stop_at(if st.auto_pause { b } else { 0 });
    }
}
