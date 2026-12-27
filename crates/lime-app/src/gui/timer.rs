//! UI 定时器、后台消息分发与脏值检查进度同步。

use super::bench::{finish_whisper_download, refresh_bench_models_ui, refresh_whisper_ui};
use super::chapters::{hidden_rows, queue_bump_stat, queue_progress, step_visible};
use super::exercises::{finish_exercise_import, handle_pdf_event, update_exercise_sync};
use super::loader::{
    handle_analyze_done, handle_folder_scanned, handle_transcribe_done, refresh_media_list,
};
use super::subtitles::update_subtitle;
use super::{GuiState, Msg};
use crate::MainWindow;
use crossbeam_channel::{Receiver, Sender};
use lime_store::Store;
use slint::ComponentHandle;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::Ordering;

struct TimerTrackers {
    last_underruns: Cell<u64>,
    last_pos_ms: Cell<u64>,
    last_playing: Cell<Option<bool>>,
    last_time_key: Cell<(u64, u64)>,
    interval_ms: Cell<u64>,
    timer_weak: std::rc::Weak<slint::Timer>,
}

pub(super) fn start_ui_timer(
    ui: &MainWindow,
    state: Rc<RefCell<GuiState>>,
    store: Rc<RefCell<Store>>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    last_sentence: Rc<Cell<usize>>,
) {
    let ui_weak = ui.as_weak();
    let timer = Rc::new(slint::Timer::default());
    let trackers = Rc::new(TimerTrackers {
        last_underruns: Cell::new(u64::MAX),
        last_pos_ms: Cell::new(u64::MAX),
        last_playing: Cell::new(None),
        last_time_key: Cell::new((u64::MAX, u64::MAX)),
        interval_ms: Cell::new(200),
        timer_weak: Rc::downgrade(&timer),
    });

    timer.start(
        slint::TimerMode::Repeated,
        std::time::Duration::from_millis(200),
        move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            while let Ok(m) = rx.try_recv() {
                dispatch_msg(&ui, &state, &store, &tx, &last_sentence, m);
            }
            on_ui_timer_tick(&ui, &state, &store, &last_sentence, &trackers);
        },
    );
    std::mem::forget(timer);
}

fn on_ui_timer_tick(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    last_sentence: &Rc<Cell<usize>>,
    trackers: &TimerTrackers,
) {
    let playing_now = state
        .borrow()
        .engine
        .as_ref()
        .is_some_and(|e| e.shared().playing());
    let desired_ms = if playing_now { 50u64 } else { 200u64 };
    if trackers.interval_ms.get() != desired_ms {
        trackers.interval_ms.set(desired_ms);
        if let Some(t) = trackers.timer_weak.upgrade() {
            t.set_interval(std::time::Duration::from_millis(desired_ms));
        }
    }

    let (pos, stream_dead) = poll_engine_tick(
        ui,
        state,
        store,
        &trackers.last_underruns,
        &trackers.last_pos_ms,
        &trackers.last_playing,
    );
    if stream_dead {
        state.borrow_mut().engine = None;
        ui.set_playing(false);
        trackers.last_playing.set(Some(false));
        ui.set_status("音频输出设备已断开，请重新点击播放恢复".into());
    }

    sync_playing_progress(ui, state, store, playing_now, pos);
    sync_position_views(ui, state, last_sentence, trackers, pos);
}

fn sync_playing_progress(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    playing_now: bool,
    pos: u64,
) {
    if !playing_now {
        return;
    }
    let mut st = state.borrow_mut();
    if let Some(mid) = st.media_id {
        if st.last_progress_save.elapsed() >= std::time::Duration::from_secs(3) {
            st.last_progress_save = std::time::Instant::now();
            queue_progress(
                &st,
                &store.borrow(),
                mid,
                pos,
                (ui.get_current().max(0) + 1) as u32,
            );
        }
    }
}

fn sync_position_views(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    last_sentence: &Rc<Cell<usize>>,
    trackers: &TimerTrackers,
    pos: u64,
) {
    let dur = ui.get_duration() as u64;
    let time_key = (pos / 100, dur / 100);
    if trackers.last_time_key.get() != time_key {
        trackers.last_time_key.set(time_key);
        ui.set_time_display(
            format!("{} / {}", crate::cli::fmt_ms(pos), crate::cli::fmt_ms(dur)).into(),
        );
    }

    let pos_changed = trackers.last_pos_ms.get() != pos || last_sentence.get() == usize::MAX;
    trackers.last_pos_ms.set(pos);
    if pos_changed {
        if ui.get_has_subtitles() {
            update_subtitle(ui, &mut state.borrow_mut(), pos, last_sentence);
        }
        if ui.get_has_exercises() {
            update_exercise_sync(ui, &mut state.borrow_mut(), pos);
        }
    }
}

fn dispatch_msg(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
    msg: Msg,
) {
    match msg {
        Msg::Status(s) => ui.set_status(s.into()),
        Msg::TranscribeProgress {
            path,
            progress,
            status,
        } => {
            if state.borrow().path.as_ref() == Some(&path) {
                ui.set_status(status.into());
                ui.set_transcribe_progress(progress);
            }
        }
        Msg::Error(e) => {
            state.borrow_mut().transcribe_cancel = None;
            ui.set_transcribe_progress(-1.0);
            ui.set_status(e.into());
        }
        Msg::BenchModelUpdate {
            spec,
            bench_status,
            is_recommended,
        } => {
            let mut st = state.borrow_mut();
            st.bench_results
                .insert(spec, (bench_status, is_recommended));
            refresh_bench_models_ui(ui, &st);
        }
        Msg::BenchDone { summary } => {
            ui.set_is_benchmarking(false);
            ui.set_bench_summary(summary.into());
            let st = state.borrow();
            st.is_benchmarking.store(false, Ordering::Relaxed);
            refresh_bench_models_ui(ui, &st);
        }
        Msg::DownloadProgress {
            spec,
            progress,
            status_text,
        } => {
            let mut st = state.borrow_mut();
            st.downloading_spec = Some((spec, progress, status_text));
            refresh_bench_models_ui(ui, &st);
        }
        Msg::DownloadDone { success, msg, .. } => {
            let mut st = state.borrow_mut();
            st.downloading_spec = None;
            st.is_downloading.store(false, Ordering::Relaxed);
            refresh_bench_models_ui(ui, &st);
            ui.set_status(msg.into());
            if success {
                ui.set_bench_summary("模型下载完成".into());
            }
        }
        Msg::WhisperDownloadProgress {
            id,
            progress,
            status_text,
        } => {
            let mut st = state.borrow_mut();
            st.whisper_downloading = Some((id, progress, status_text));
            refresh_whisper_ui(ui, &mut st);
        }
        Msg::WhisperDownloadDone { success, msg, .. } => {
            finish_whisper_download(ui, &mut state.borrow_mut(), success, msg)
        }
        Msg::FolderScanned(files) => {
            handle_folder_scanned(files, ui, state, store, tx, last_sentence);
        }
        Msg::PdfEvent(ev) => handle_pdf_event(ui, state, ev),
        Msg::BatchPack(ev) => {
            let updated = {
                let mut st = state.borrow_mut();
                crate::batch_pack::handle_event(ui, &mut st.batch_pack, &store.borrow(), ev)
            };
            if updated {
                refresh_media_list(ui, &store.borrow(), &mut state.borrow_mut());
            }
        }
        Msg::ExerciseImportPrepared {
            req_id,
            media_id,
            outcome,
        } => {
            finish_exercise_import(ui, state, store, req_id, media_id, outcome);
        }
        Msg::TranscribeDone {
            path,
            sentences,
            chapters,
        } => {
            handle_transcribe_done(
                Some(ui),
                &mut state.borrow_mut(),
                store,
                last_sentence,
                path,
                sentences,
                chapters,
            );
        }
        Msg::AnalyzeDone(core) => {
            handle_analyze_done(Some(ui), &mut state.borrow_mut(), store, *core);
        }
    }
}

fn poll_engine_tick(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    last_underruns: &Cell<u64>,
    last_pos_ms: &Cell<u64>,
    last_playing: &Cell<Option<bool>>,
) -> (u64, bool) {
    let mut pos = ui.get_position() as u64;
    let st = state.borrow();
    let Some(eng) = st.engine.as_ref() else {
        return (pos, false);
    };
    let sh = eng.shared();
    if sh.stream_failed() {
        return (pos, true);
    }
    pos = sh.pos_ms();
    if last_pos_ms.get() != pos {
        ui.set_position(pos as f32);
    }
    let playing = sh.playing();
    if last_playing.get() != Some(playing) {
        last_playing.set(Some(playing));
        ui.set_playing(playing);
    }
    let underruns = sh.underruns();
    if last_underruns.get() != underruns {
        last_underruns.set(underruns);
        ui.set_underruns(format!("underrun {underruns}").into());
    }
    if sh.take_reached_stop() {
        let cur = ui.get_current();
        let next = match st.core.as_ref() {
            Some(core) if !core.chapters.is_empty() => {
                let hidden = hidden_rows(&core.chapters, &st.collapsed_materials);
                step_visible(&core.chapters, &hidden, cur, 1)
            }
            _ => cur,
        };
        if next != cur && st.auto_pause {
            ui.set_current(next);
            if let Some((a, b)) = st.range(next as usize) {
                eng.set_loop(a, b, st.loop_count);
                eng.set_stop_at(b);
            }
            ui.set_status("已暂停".into());
        }
        if let Some(mid) = st.media_id {
            if cur >= 0 {
                queue_bump_stat(&st, &store.borrow(), mid, (cur + 1) as i64, false);
            }
            queue_progress(&st, &store.borrow(), mid, pos, (cur.max(0) + 1) as u32);
        }
    }
    (pos, false)
}
