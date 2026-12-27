//! GUI 装配：Slint 界面 ↔ 后台分析线程 ↔ 播放引擎 ↔ redb 本地库与缓存。

mod bench;
mod chapters;
mod exercises;
mod loader;
mod scan;
mod subtitles;
mod timer;
mod wire_exercises;
mod wire_playback;

use crate::cli::AnalysisCore;
use crate::paths;
use crate::MainWindow;
use crossbeam_channel::{unbounded, Receiver, Sender};
use lime_audio::Engine;
use lime_core::{Chapter, MaterialExercise, Sentence, Word};
use lime_store::{MediaItem, ProgressSaver, Store};
use slint::ComponentHandle;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[cfg(test)]
use chapters::{
    chapter_rows_from_list, chapters_summary, hidden_rows, step_visible, uncloak_current,
};
#[cfg(test)]
use exercises::{format_option, init_manual_exercise_modal, strip_option_prefix};
#[cfg(test)]
use lime_core::{normalize_chapters, ChapterSource, ExerciseQuestion, LimedFile, LimedMeta};
#[cfg(test)]
use loader::{handle_analyze_done, handle_transcribe_done, subtitle_cache_stale};
#[cfg(test)]
use subtitles::format_subtitles_content;

enum Msg {
    Status(String),
    AnalyzeDone(Box<AnalysisCore>),
    TranscribeProgress {
        path: PathBuf,
        progress: f32,
        status: String,
    },
    TranscribeDone {
        path: PathBuf,
        sentences: Vec<Sentence>,
        chapters: Vec<Chapter>,
    },
    Error(String),
    #[allow(dead_code)]
    BenchModelUpdate {
        spec: String,
        bench_status: String,
        is_recommended: bool,
    },
    BenchDone {
        summary: String,
    },
    DownloadProgress {
        spec: String,
        progress: f32,
        status_text: String,
    },
    DownloadDone {
        #[allow(dead_code)]
        spec: String,
        success: bool,
        msg: String,
    },
    WhisperDownloadProgress {
        id: String,
        progress: f32,
        status_text: String,
    },
    WhisperDownloadDone {
        #[allow(dead_code)]
        id: String,
        success: bool,
        msg: String,
    },
    FolderScanned(Vec<scan::ScannedAudio>),
    PdfEvent(crate::pdf_import::PdfUiEvent),
    BatchPack(crate::batch_pack::BatchPackEvent),
    ExerciseImportPrepared {
        req_id: u64,
        media_id: Option<i64>,
        outcome: Option<crate::tianjin_merge::ImportOutcome>,
    },
}

struct GuiState {
    media_id: Option<i64>,
    path: Option<PathBuf>,
    core: Option<AnalysisCore>,
    sentences: Vec<Sentence>,
    current_words: Vec<Word>,
    engine: Option<Engine>,
    speed: f32,
    loop_count: u32,
    auto_pause: bool,
    show_transcript: bool,
    busy: Arc<AtomicBool>,
    media_list: Vec<MediaItem>,
    last_progress_save: std::time::Instant,
    bench_results: HashMap<String, (String, bool)>,
    downloading_spec: Option<(String, f32, String)>,
    whisper_downloading: Option<(String, f32, String)>,
    collapsed_materials: HashMap<u32, bool>,
    is_downloading: Arc<AtomicBool>,
    is_downloading_cli: Arc<AtomicBool>,
    is_benchmarking: Arc<AtomicBool>,
    exercises: Vec<MaterialExercise>,
    user_answers: HashMap<u32, String>,
    exercise_submitted: bool,
    active_material_ordinal: u32,
    active_question_num: Option<u32>,
    manual_exercise_sync_mat: Option<u32>,
    progress_saver: Option<ProgressSaver>,
    whisper_check: Option<(PathBuf, Option<std::time::SystemTime>, Result<(), String>)>,
    ocr_papers: Vec<(String, String)>,
    pdf_catalog: Option<(PathBuf, Vec<lime_core::exercise_ocr::PdfPaperEntry>)>,
    pdf_bg_cancel: Option<Arc<AtomicBool>>,
    ocr_req_gen: u64,
    transcribe_cancel: Option<Arc<AtomicBool>>,
    batch_pack: crate::batch_pack::BatchPackState,
}

impl Default for GuiState {
    fn default() -> Self {
        Self {
            media_id: None,
            path: None,
            core: None,
            sentences: Vec::new(),
            current_words: Vec::new(),
            engine: None,
            speed: 1.0,
            loop_count: 0,
            auto_pause: false,
            show_transcript: true,
            busy: Arc::new(AtomicBool::new(false)),
            media_list: Vec::new(),
            last_progress_save: std::time::Instant::now(),
            bench_results: HashMap::new(),
            downloading_spec: None,
            whisper_downloading: None,
            collapsed_materials: HashMap::new(),
            is_downloading: Arc::new(AtomicBool::new(false)),
            is_downloading_cli: Arc::new(AtomicBool::new(false)),
            is_benchmarking: Arc::new(AtomicBool::new(false)),
            exercises: Vec::new(),
            user_answers: HashMap::new(),
            exercise_submitted: false,
            active_material_ordinal: 1,
            active_question_num: None,
            manual_exercise_sync_mat: None,
            progress_saver: None,
            whisper_check: None,
            ocr_papers: Vec::new(),
            pdf_catalog: None,
            pdf_bg_cancel: None,
            ocr_req_gen: 0,
            transcribe_cancel: None,
            batch_pack: crate::batch_pack::BatchPackState::default(),
        }
    }
}

impl GuiState {
    fn range(&self, idx: usize) -> Option<(u64, u64)> {
        let core = self.core.as_ref()?;
        core.chapters.get(idx).map(|c| (c.start_ms, c.end_ms))
    }

    fn whole_range(&self) -> (u64, u64) {
        (
            0,
            self.core.as_ref().map(|c| c.info.duration_ms).unwrap_or(0),
        )
    }
}

/// `open`: 启动时直接加载的音频 / `.limed`（`limelisten <文件>`）。
pub fn run_with(open: Option<PathBuf>) -> anyhow::Result<()> {
    let ui = MainWindow::new()?;
    let db_path = paths::data_dir().join("library.redb");
    let store = Rc::new(RefCell::new(open_store_friendly(&db_path)?));
    let state = Rc::new(RefCell::new(GuiState {
        speed: 1.0,
        auto_pause: false,
        ..Default::default()
    }));
    state.borrow_mut().progress_saver = Some(ProgressSaver::spawn(&store.borrow())?);

    std::thread::spawn(|| match paths::prune_cache() {
        Ok(removed) if removed > 0 => {
            eprintln!(
                "[limelisten] 已清理旧缓存 {:.1} MB",
                removed as f64 / 1_048_576.0
            );
        }
        Ok(_) => {}
        Err(e) => eprintln!("[limelisten] 缓存清理失败: {e}"),
    });
    let (tx, rx): (Sender<Msg>, Receiver<Msg>) = unbounded();
    let last_sentence = Rc::new(Cell::new(usize::MAX));

    ui.set_show_transcript(state.borrow().show_transcript);
    ui.set_app_version(env!("CARGO_PKG_VERSION").into());
    ui.set_github_url("https://github.com/zkz098/limelisten".into());
    ui.set_license_name("GPL-3.0-or-later".into());

    loader::refresh_media_list(&ui, &store.borrow(), &mut state.borrow_mut());
    bench::refresh_bench_models_ui(&ui, &state.borrow());
    bench::refresh_whisper_ui(&ui, &mut state.borrow_mut());

    if let Some(path) = open {
        loader::load_or_analyze_media(path, &ui, &state, &store, &tx, &last_sentence);
    }

    wire_playback::wire_library_and_pack(&ui, &state, &store, &tx, &last_sentence);
    wire_playback::wire_batch_pack(&ui, &state, &store, &tx, &last_sentence);
    wire_playback::wire_playback(&ui, &state, &store);
    wire_playback::wire_tts_and_dict(&ui, &state);
    wire_playback::wire_chapter_editing(&ui, &state, &store);
    bench::wire_bench(&ui, &state, &tx);
    wire_about_modal(&ui);
    crate::updater::wire_updater(&ui);
    wire_exercises::wire_exercises(&ui, &state, &store, &tx);
    timer::start_ui_timer(&ui, state.clone(), store.clone(), tx, rx, last_sentence);

    let run_result = crate::window_fit::show_and_fit(&ui).and_then(|()| {
        slint::run_event_loop().map(|()| {
            let _ = ui.hide();
        })
    });

    chapters::flush_and_cancel_current_track(&ui, &state.borrow(), &store.borrow());
    drop(state.borrow_mut().progress_saver.take());
    run_result?;
    Ok(())
}

fn open_store_friendly(db_path: &Path) -> anyhow::Result<Store> {
    Store::open(db_path).map_err(|e| {
        let msg = e.to_string();
        if msg.contains("already open")
            || msg.contains("DatabaseAlreadyOpen")
            || msg.contains("lock")
        {
            anyhow::anyhow!(
                "limelisten 已在运行中（本地数据库被另一实例占用），请切换到已打开的窗口。"
            )
        } else {
            anyhow::anyhow!("打开本地数据库失败: {msg}")
        }
    })
}

pub fn file_label(p: &Path) -> String {
    let (base, track_id) = lime_core::split_pack_track_path(p);
    if let Some(tid) = track_id {
        if let Ok(manifest) = lime_core::LimePack::inspect_manifest(&base) {
            if let Ok(track) = manifest.find_track(Some(&tid)) {
                return format!("{} · {}", manifest.title, track.title);
            }
        }
        let stem = base
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        return format!("{stem} · #{tid}");
    }
    p.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

pub fn tool_info() -> String {
    match (paths::find_whisper_exe(), paths::default_model()) {
        (Some(e), Some(m)) => format!("whisper: {}\nmodel:   {}", e.display(), m.display()),
        (None, _) => "未找到 whisper-cli.exe".into(),
        (_, None) => "未找到 ggml 模型".into(),
    }
}

fn wire_about_modal(ui: &MainWindow) {
    let w = ui.as_weak();
    ui.on_open_about_modal(move || {
        if let Some(u) = w.upgrade() {
            u.set_show_about_modal(true);
        }
    });
    let w = ui.as_weak();
    ui.on_close_about_modal(move || {
        if let Some(u) = w.upgrade() {
            u.set_show_about_modal(false);
        }
    });
    ui.on_open_url(|url| open_url_in_browser(url.as_str()));
}

pub fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        if std::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", url])
            .spawn()
            .is_err()
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            let _ = std::process::Command::new("cmd")
                .args(["/c", "start", "", url])
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

#[cfg(test)]
#[path = "../gui_tests.rs"]
mod tests;
