//! GUI 装配：Slint 界面 ↔ 后台分析线程 ↔ 播放引擎 ↔ SQLite 本地库与缓存。
//!
//! 核心设计（P1）：
//! - 库管理与秒开：打开文件或从媒体库选择时，优先查 `library.db`，已分析内容 <100ms 瞬间秒开出章节和字幕；
//! - 后台线程：切分与 Whisper 转写异步进行，完成后自动落库；
//! - 题级微调：支持起止点微调（±0.1s / ±0.5s）、边界试听、光标处拆分、合并下节，修改持久化并锁定（`locked=1`）；
//! - 字幕导出：支持 SRT、LRC、TXT 导出；
//! - 断点续播与统计：自动存取进度，播放/循环写入统计。

use crate::cli::{analyze_and_export_wav, assign_sentences_to_chapters, transcribe, AnalysisCore};
use crate::paths;
use crate::{
    ChapterRow, ExerciseQuestionRow, MainWindow, MediaRow, ModelBenchmarkRow, QuestionOptionItem,
    WhisperBuildRow, WordCell,
};
use crossbeam_channel::{unbounded, Receiver, Sender};
use lime_audio::Engine;
use lime_core::{
    find_accompanying_audio, normalize_chapters, Chapter, ChapterSource, ExerciseMode,
    ExerciseQuestion, MaterialExercise, Sentence, Word,
};
#[cfg(test)]
use lime_core::{LimedFile, LimedMeta};
use lime_store::{MediaItem, MediaUpsert, ProgressSaver, Store};
use slint::{ComponentHandle, ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
    FolderScanned(Vec<ScannedAudio>),
    PdfEvent(crate::pdf_import::PdfUiEvent),
    BatchPack(crate::batch_pack::BatchPackEvent),
    ExerciseImportPrepared {
        req_id: u64,
        media_id: Option<i64>,
        outcome: Option<crate::tianjin_merge::ImportOutcome>,
    },
}

/// 文件夹扫描结果（后台线程产出；入库由 UI 线程单事务完成）。
struct ScannedAudio {
    path: PathBuf,
    title: Option<String>,
    size: i64,
    mtime: i64,
    duration_ms: i64,
    sample_rate: i64,
    channels: i64,
}

struct GuiState {
    media_id: Option<i64>,
    path: Option<PathBuf>,
    core: Option<AnalysisCore>,
    sentences: Vec<Sentence>,
    /// 当前句的词（点击跳转用）
    current_words: Vec<Word>,
    engine: Option<Engine>,
    speed: f32,
    loop_count: u32,
    auto_pause: bool,
    /// 听力原文是否可见（关掉 = 盲听模式；会话内保持，切歌不重置）
    show_transcript: bool,
    busy: Arc<AtomicBool>,
    media_list: Vec<MediaItem>,
    last_progress_save: std::time::Instant,
    bench_results: HashMap<String, (String, bool)>,
    downloading_spec: Option<(String, f32, String)>,
    /// whisper-cli 引擎包下载中（id, 进度, 状态文本）
    whisper_downloading: Option<(String, f32, String)>,
    /// 左侧导航中材料折叠状态：材料 seq -> 是否折叠；未记录的按默认（首份材料/引言折叠）
    collapsed_materials: HashMap<u32, bool>,
    is_downloading: Arc<AtomicBool>,
    is_downloading_cli: Arc<AtomicBool>,
    is_benchmarking: Arc<AtomicBool>,
    /// 当前媒体的题目列表
    exercises: Vec<MaterialExercise>,
    /// 用户作答（题号 -> 选项 key，如 "A"）
    user_answers: HashMap<u32, String>,
    /// 自测交卷状态：true 表示已查看答案与解析
    exercise_submitted: bool,
    /// 当前播放处于的材料序号（1-based）
    active_material_ordinal: u32,
    /// 当前播放处于的小题题号
    active_question_num: Option<u32>,
    /// 演示模式手动翻页时记录的音频材料序号，防止定时器弹回
    manual_exercise_sync_mat: Option<u32>,
    /// 播放进度异步写线程
    progress_saver: Option<ProgressSaver>,
    /// whisper-cli 可用性检查缓存（路径 + mtime + 结果），避免下载进度回调反复起子进程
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

fn get_bench_model_rows(
    downloading_spec: Option<(&str, f32, &str)>,
    bench_results: &HashMap<String, (String, bool)>,
) -> Vec<ModelBenchmarkRow> {
    let mut rows = Vec::new();
    for meta in paths::MODEL_SPECS {
        let found = paths::find_model_by_spec(meta.spec);
        let installed = found.is_some();
        let (file_size, actual_filename) = if let Some(ref p) = found {
            let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(meta.filename)
                .to_string();
            (format!("{:.1} MB", sz as f64 / 1_048_576.0), fname)
        } else {
            (
                format!("~{} MB", meta.approx_size_mb),
                meta.filename.to_string(),
            )
        };

        let is_dl = downloading_spec
            .map(|(s, _, _)| s == meta.spec)
            .unwrap_or(false);
        let (dl_prog, dl_stat) = if is_dl {
            let (_, p, text) = downloading_spec.unwrap();
            (p, text.to_string())
        } else if installed {
            (1.0, "已就绪".to_string())
        } else {
            (0.0, "未安装".to_string())
        };

        let (b_stat, is_rec) = if let Some((res_text, rec)) = bench_results.get(meta.spec) {
            (res_text.clone(), *rec)
        } else if !installed {
            ("未安装模型".to_string(), false)
        } else {
            ("未测速".to_string(), false)
        };

        rows.push(ModelBenchmarkRow {
            spec: meta.spec.into(),
            name: meta.name.into(),
            filename: actual_filename.into(),
            desc: meta.desc.into(),
            installed,
            file_size: file_size.into(),
            downloading: is_dl,
            download_progress: dl_prog,
            download_status: dl_stat.into(),
            bench_status: b_stat.into(),
            is_recommended: is_rec,
        });
    }
    rows
}

fn refresh_bench_models_ui(ui: &MainWindow, state: &GuiState) {
    let dl = state
        .downloading_spec
        .as_ref()
        .map(|(s, p, t)| (s.as_str(), *p, t.as_str()));
    let rows = get_bench_model_rows(dl, &state.bench_results);
    ui.set_bench_models(ModelRc::new(VecModel::from(rows)));
}

// ---------------------------------------------------------------------------
// whisper-cli 转写引擎：状态展示 + 软件内下载（官方 zip 解压到 tools/whisper/<id>/）
// ---------------------------------------------------------------------------

fn get_whisper_build_rows(state: &GuiState) -> Vec<WhisperBuildRow> {
    paths::WHISPER_BUILDS
        .iter()
        .map(|meta| {
            let installed = paths::whisper_build_installed(meta.id);
            let is_dl = state
                .whisper_downloading
                .as_ref()
                .map(|(id, _, _)| id == meta.id)
                .unwrap_or(false);
            let (prog, status) = if is_dl {
                let (_, p, text) = state.whisper_downloading.as_ref().unwrap();
                (*p, text.clone())
            } else if installed {
                (1.0, "已就绪".to_string())
            } else {
                (0.0, "未安装".to_string())
            };
            WhisperBuildRow {
                id: meta.id.into(),
                name: meta.name.into(),
                desc: meta.desc.into(),
                size_str: format!("{:.1} MB", meta.size_bytes as f64 / 1_048_576.0).into(),
                installed,
                downloading: is_dl,
                download_progress: prog,
                download_status: status.into(),
            }
        })
        .collect()
}

#[cfg(windows)]
fn check_whisper_runnable(exe: &Path) -> Result<(), &'static str> {
    use std::os::windows::process::CommandExt;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("-h")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(0x0800_0000);
    match cmd.status() {
        Ok(status) => {
            if status.code().is_some_and(lime_asr::is_dll_load_error) {
                return Err("缺少 VC++ 运行库 (x64)");
            }
            Ok(())
        }
        Err(_) => Err("无法启动转写引擎"),
    }
}

fn whisper_runnable_cached(state: &mut GuiState, exe: &Path) -> Result<(), String> {
    let mtime = std::fs::metadata(exe).and_then(|m| m.modified()).ok();
    if let Some((cached_exe, cached_mtime, result)) = &state.whisper_check {
        if cached_exe == exe && *cached_mtime == mtime {
            return result.clone();
        }
    }
    #[cfg(windows)]
    let result = check_whisper_runnable(exe).map_err(|m| m.to_string());
    #[cfg(not(windows))]
    let result: Result<(), String> = Ok(());
    state.whisper_check = Some((exe.to_path_buf(), mtime, result.clone()));
    result
}

fn finish_whisper_download(ui: &MainWindow, st: &mut GuiState, success: bool, msg: String) {
    st.whisper_downloading = None;
    st.is_downloading_cli.store(false, Ordering::Relaxed);
    refresh_whisper_ui(ui, st);
    ui.set_status(msg.into());
    if success {
        ui.set_bench_summary(if ui.get_whisper_installed() {
            "转写引擎已就绪".into()
        } else {
            ui.get_whisper_status()
        });
    }
}

fn refresh_whisper_ui(ui: &MainWindow, state: &mut GuiState) {
    let rows = get_whisper_build_rows(state);
    ui.set_whisper_builds(ModelRc::new(VecModel::from(rows)));
    match paths::find_whisper_exe() {
        Some(p) => match whisper_runnable_cached(state, &p) {
            Err(msg) => {
                ui.set_whisper_installed(false);
                ui.set_whisper_status(format!("{msg} · 需安装 VC_redist.x64").into());
            }
            Ok(()) => {
                ui.set_whisper_installed(true);
                ui.set_whisper_status(format!("已就绪 · {}", p.display()).into());
            }
        },
        None => {
            state.whisper_check = None;
            ui.set_whisper_installed(false);
            ui.set_whisper_status("未安装".into());
        }
    }
}

fn run_model_download(tx: Sender<Msg>, spec: String) {
    let Some(meta) = paths::get_spec_meta(&spec) else {
        let _ = tx.send(Msg::DownloadDone {
            spec,
            success: false,
            msg: "未知模型规格".into(),
        });
        return;
    };

    let models_dir = paths::models_dir();
    let dest_path = models_dir.join(meta.filename);
    let temp_path = models_dir.join(format!("{}.downloading", meta.filename));
    let _ = std::fs::remove_file(&temp_path);

    let urls = [meta.primary_url, meta.fallback_url];
    let mut success = false;
    let mut last_err = String::new();

    for url in urls {
        let _ = tx.send(Msg::DownloadProgress {
            spec: spec.clone(),
            progress: 0.02,
            status_text: "正在连接…".into(),
        });

        let spec_for_cb = spec.clone();
        let tx_cb = tx.clone();
        let result = crate::download::curl_download(
            url,
            &temp_path,
            meta.size_bytes,
            |progress, status_text| {
                let _ = tx_cb.send(Msg::DownloadProgress {
                    spec: spec_for_cb.clone(),
                    progress,
                    status_text,
                });
            },
        );

        match result {
            Ok(()) => {
                let _ = std::fs::rename(&temp_path, &dest_path);
                success = true;
                break;
            }
            Err(e) => {
                last_err = e;
                let _ = std::fs::remove_file(&temp_path);
            }
        }
    }

    let _ = tx.send(Msg::DownloadDone {
        spec,
        success,
        msg: if success {
            format!("{} 下载完成", meta.name)
        } else {
            format!("{} 下载失败: {}", meta.name, last_err)
        },
    });
}

/// 下载并解压 whisper-cli 运行包到 `tools/whisper/<id>/Release/`。
///
/// 只解压 `whisper-cli.exe` 与全部 DLL（`--include`），避免把 bench/server 等
/// 无关 exe 也铺一地；解 zip 用系统自带 bsdtar（Win10 1803+）。
fn run_whisper_download(tx: Sender<Msg>, id: String) {
    let Some(meta) = paths::get_whisper_build(&id) else {
        let _ = tx.send(Msg::WhisperDownloadDone {
            id,
            success: false,
            msg: "未知 whisper 引擎规格".into(),
        });
        return;
    };

    let root = paths::whisper_dir();
    let dl_dir = root.join("_download");
    let _ = std::fs::create_dir_all(&dl_dir);
    let zip_path = dl_dir.join(meta.asset);
    let _ = std::fs::remove_file(&zip_path);

    let mut ok = false;
    let mut last_err = String::new();
    for url in meta.urls {
        let id_for_cb = id.clone();
        let tx_cb = tx.clone();
        let result = crate::download::curl_download(
            url,
            &zip_path,
            meta.size_bytes,
            |progress, status_text| {
                let _ = tx_cb.send(Msg::WhisperDownloadProgress {
                    id: id_for_cb.clone(),
                    progress,
                    status_text,
                });
            },
        );
        match result {
            Ok(()) => {
                ok = true;
                break;
            }
            Err(e) => {
                last_err = e;
                let _ = std::fs::remove_file(&zip_path);
                let _ = tx.send(Msg::WhisperDownloadProgress {
                    id: id.clone(),
                    progress: 0.02,
                    status_text: "重试中…".into(),
                });
            }
        }
    }

    if !ok {
        let _ = tx.send(Msg::WhisperDownloadDone {
            id,
            success: false,
            msg: format!("{} 下载失败: {last_err}", meta.name),
        });
        return;
    }

    let _ = tx.send(Msg::WhisperDownloadProgress {
        id: id.clone(),
        progress: 0.99,
        status_text: "正在解压…".into(),
    });

    let dest = root.join(meta.id);
    let _ = std::fs::create_dir_all(&dest);
    let (ok_extract, detail) = crate::download::extract_whisper_zip(&zip_path, &dest);
    let _ = std::fs::remove_file(&zip_path);
    let _ = std::fs::remove_dir(&dl_dir); // 目录非空时忽略失败

    if ok_extract && crate::download::whisper_runtime_complete(meta.id) {
        let _ = tx.send(Msg::WhisperDownloadDone {
            id,
            success: true,
            msg: format!("{} 已就绪", meta.name),
        });
    } else {
        let _ = tx.send(Msg::WhisperDownloadDone {
            id,
            success: false,
            msg: format!("{} 解压失败: {detail}", meta.name),
        });
    }
}

fn run_gui_benchmark(tx: Sender<Msg>, audio_path: Option<PathBuf>) {
    // 测速与转写同口径：留一个核给 UI，线程降到 Below Normal
    lime_asr::set_current_thread_below_normal();
    let _ = tx.send(Msg::Status("准备测速…".into()));
    let sample_str = audio_path.as_deref().and_then(|p| p.to_str());
    let (test_wav, audio_dur_s) = match crate::cli::prepare_benchmark_wav(sample_str) {
        Ok(res) => res,
        Err(e) => {
            let _ = tx.send(Msg::BenchDone {
                summary: format!("测速失败: {e}"),
            });
            return;
        }
    };

    let exe = match paths::find_whisper_exe() {
        Some(e) => e,
        None => {
            let _ = tx.send(Msg::BenchDone {
                summary: "未找到 whisper-cli.exe".into(),
            });
            return;
        }
    };

    let threads = lime_asr::default_threads();
    let mut best_model: Option<(&'static str, f64, bool)> = None;

    for meta in paths::MODEL_SPECS {
        let model_path = match paths::find_model_by_spec(meta.spec) {
            Some(p) => p,
            None => {
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: "未安装模型".into(),
                    is_recommended: false,
                });
                continue;
            }
        };

        let _ = tx.send(Msg::BenchModelUpdate {
            spec: meta.spec.into(),
            bench_status: "测速中...".into(),
            is_recommended: false,
        });

        let out_base = paths::cache_dir().join(format!("gui_bench_{}", meta.spec));
        let start = std::time::Instant::now();

        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("-m")
            .arg(&model_path)
            .arg("-f")
            .arg(&test_wav)
            .arg("-l")
            .arg("en")
            .arg("-t")
            .arg(threads.to_string())
            .arg("-oj")
            .arg("-ml")
            .arg("1")
            .arg("-sow")
            .arg("-mc")
            .arg("0")
            .arg("-pp")
            .arg("-of")
            .arg(&out_base)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
            cmd.creation_flags(0x0800_0000 | 0x0000_4000);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: format!("启动失败: {e}"),
                    is_recommended: false,
                });
                continue;
            }
        };

        let mut timed_out = false;
        let mut child_err = None;

        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if !status.success() {
                        #[cfg(windows)]
                        if let Some(code) = status.code() {
                            if lime_asr::is_dll_load_error(code) {
                                child_err = Some("缺少 VC++ 运行库".into());
                            } else {
                                child_err = Some(format!("exit: {status}"));
                            }
                        }
                        #[cfg(not(windows))]
                        {
                            child_err = Some(format!("exit: {status}"));
                        }
                    }
                    break;
                }
                Ok(None) => {
                    if start.elapsed().as_secs_f64() > audio_dur_s {
                        let _ = child.kill();
                        let _ = child.wait();
                        timed_out = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => {
                    child_err = Some(e.to_string());
                    break;
                }
            }
        }

        if timed_out {
            let _ = tx.send(Msg::BenchModelUpdate {
                spec: meta.spec.into(),
                bench_status: "超时".into(),
                is_recommended: false,
            });
        } else if let Some(e) = child_err {
            let _ = tx.send(Msg::BenchModelUpdate {
                spec: meta.spec.into(),
                bench_status: format!("错误: {e}"),
                is_recommended: false,
            });
        } else {
            let elapsed = start.elapsed().as_secs_f64();
            let speedup = audio_dur_s / elapsed;
            let is_rec = speedup >= 3.0;
            let status = format!("{speedup:.1}x ({elapsed:.2}s)");
            let _ = tx.send(Msg::BenchModelUpdate {
                spec: meta.spec.into(),
                bench_status: status,
                is_recommended: is_rec,
            });

            if is_rec {
                if best_model.is_none() || meta.spec == "turbo" {
                    best_model = Some((meta.name, speedup, true));
                }
            } else if best_model.is_none() {
                best_model = Some((meta.name, speedup, false));
            }
        }
    }

    let summary = if let Some((name, speedup, true)) = best_model {
        format!("推荐: {name} ({speedup:.1}x)")
    } else if let Some((_name, speedup, false)) = best_model {
        format!("最高倍速: {speedup:.1}x")
    } else {
        "测速未完成".to_string()
    };

    let _ = tx.send(Msg::BenchDone { summary });
}

/// `open`: 启动时直接加载的音频 / `.limed`（`limelisten <文件>`，便于“打开方式”与验收）。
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

    // 启动后在后台按 LRU 清理过大的转写中间缓存，不阻塞首屏。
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

    // 启动时刷新媒体库列表、模型列表与转写引擎状态
    refresh_media_list(&ui, &store.borrow(), &mut state.borrow_mut());
    refresh_bench_models_ui(&ui, &state.borrow());
    refresh_whisper_ui(&ui, &mut state.borrow_mut());

    if let Some(path) = open {
        load_or_analyze_media(path, &ui, &state, &store, &tx, &last_sentence);
    }

    // ---------------- 打开单个音频文件 / .limed 缓存 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        let last_sentence = Rc::clone(&last_sentence);
        ui.on_open_file(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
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
            load_or_analyze_media(path, &ui, &state, &store, &tx, &last_sentence);
        });
    }

    // ---------------- 扫描文件夹批量入库 ----------------
    {
        let ui_weak = ui.as_weak();
        let tx = tx.clone();
        ui.on_open_folder(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let Some(dir) = rfd::FileDialog::new().pick_folder() else {
                return;
            };

            // 文件探测（每个文件要开一次）和 UI 线程无关，放到后台；
            // 扫完回到 UI 线程用单事务入库，避免 N 个文件 N 次 fsync。
            ui.set_status("正在扫描文件夹…".into());
            let tx = tx.clone();
            std::thread::spawn(move || {
                lime_asr::set_current_thread_below_normal();
                let files = scan_audio_folder(&dir);
                let _ = tx.send(Msg::FolderScanned(files));
            });
        });
    }

    // ---------------- 从媒体库列表选择文件 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        let last_sentence = Rc::clone(&last_sentence);
        ui.on_select_media(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            if idx < 0 {
                return;
            };
            let item = {
                let st = state.borrow();
                st.media_list.get(idx as usize).cloned()
            };
            let Some(item) = item else { return };
            ui.set_current_media_idx(idx);
            load_or_analyze_media(
                PathBuf::from(item.path),
                &ui,
                &state,
                &store,
                &tx,
                &last_sentence,
            );
        });
    }

    // ---------------- ① 手动触发切分 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        ui.on_analyze(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let Some(path) = state.borrow().path.clone() else {
                ui.set_status("未打开音频".into());
                return;
            };
            spawn_analyze(
                path,
                ui_weak.clone(),
                tx.clone(),
                state.clone(),
                store.clone(),
            );
        });
    }

    // ---------------- 转写字幕（转写中可再次点击取消） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_transcribe(move || {
            if let Some(ui) = ui_weak.upgrade() {
                handle_transcribe_click(&ui, &mut state.borrow_mut(), &tx);
            }
        });
    }

    // ---------------- 保存 .limed（若当前是 .limepack 则原地更新课包） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_save_limed(move || {
            if let Some(ui) = ui_weak.upgrade() {
                handle_save_project(&ui, &mut state.borrow_mut());
            }
        });
    }

    // ---------------- 导出单文件便携课包 (.limepack) ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_export_pack(move || {
            if let Some(ui) = ui_weak.upgrade() {
                handle_export_pack(&ui, &state.borrow());
            }
        });
    }

    // ---------------- 导出多音频合集课包 (.limepack) ----------------
    {
        let ui_weak = ui.as_weak();
        let store = store.clone();
        ui.on_export_multi_pack(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::pack_io::export_multi_pack_ui(&ui, &store.borrow());
            }
        });
    }

    // ---------------- 批量配对导出向导 (PDF + 音频文件夹 → 多轨 .limepack) ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_open_batch_pack_modal(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::open_modal(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_close(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::close_modal(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        ui.on_bp_pick_folder(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let emit = crate::batch_pack::make_emitter(&tx, Msg::BatchPack);
                crate::batch_pack::pick_folder(
                    &ui,
                    &mut state.borrow_mut().batch_pack,
                    &store.borrow(),
                    emit,
                );
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        ui.on_bp_toggle_subdirs(move |include| {
            if let Some(ui) = ui_weak.upgrade() {
                let emit = crate::batch_pack::make_emitter(&tx, Msg::BatchPack);
                crate::batch_pack::toggle_subdirs(
                    &ui,
                    &mut state.borrow_mut().batch_pack,
                    &store.borrow(),
                    include,
                    emit,
                );
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_bp_pick_pdf(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let emit = crate::batch_pack::make_emitter(&tx, Msg::BatchPack);
                crate::batch_pack::pick_pdf(&ui, &mut state.borrow_mut().batch_pack, emit);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_go_to_pairing(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::go_to_pairing(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_back_to_setup(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::back_to_setup(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_toggle_only_anomalies(move |only| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::toggle_only_anomalies(
                    &ui,
                    &mut state.borrow_mut().batch_pack,
                    only,
                );
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_auto_pair(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::run_auto_pair(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_sequential_pair(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::run_sequential_pair(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_toggle_row_enabled(move |idx| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::toggle_row_enabled(&ui, &mut state.borrow_mut().batch_pack, idx);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_move_row(move |idx, delta| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::move_row(&ui, &mut state.borrow_mut().batch_pack, idx, delta);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_open_paper_picker(move |idx| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::open_paper_picker(&ui, &mut state.borrow_mut().batch_pack, idx);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_close_paper_picker(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::close_paper_picker(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_select_paper(move |ri, pi| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::select_paper(&ui, &mut state.borrow_mut().batch_pack, ri, pi);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_rename_row(move |ri, title| {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::rename_row(
                    &ui,
                    &mut state.borrow_mut().batch_pack,
                    ri,
                    title.to_string(),
                );
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_bp_preview_paper(move |ri| {
            if let Some(ui) = ui_weak.upgrade() {
                let emit = crate::batch_pack::make_emitter(&tx, Msg::BatchPack);
                crate::batch_pack::preview_paper(&ui, &mut state.borrow_mut().batch_pack, ri, emit);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        ui.on_bp_close_preview(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::close_preview(&ui);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        ui.on_bp_start_export(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let emit = crate::batch_pack::make_emitter(&tx, Msg::BatchPack);
                crate::batch_pack::start_export(
                    &ui,
                    &mut state.borrow_mut().batch_pack,
                    &store.borrow(),
                    emit,
                );
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_bp_cancel_export(move || {
            if let Some(ui) = ui_weak.upgrade() {
                crate::batch_pack::cancel_export(&ui, &mut state.borrow_mut().batch_pack);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        let last_sentence = Rc::clone(&last_sentence);
        ui.on_bp_open_exported_pack(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let path = {
                let mut st = state.borrow_mut();
                crate::batch_pack::take_exported_pack_path(&ui, &mut st.batch_pack)
            };
            if let Some(pack_path) = path {
                load_or_analyze_media(pack_path, &ui, &state, &store, &tx, &last_sentence);
            }
        });
    }

    // ---------------- 播放 / 暂停（懒建引擎） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_play_pause(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let need_engine = state.borrow().engine.is_none();
            if need_engine {
                let Some(path) = state.borrow().path.clone() else {
                    ui.set_status("未打开音频".into());
                    return;
                };
                let pos = ui.get_position().max(0.0).round() as u64;
                match Engine::new_at(&path, pos) {
                    Ok(eng) => {
                        state.borrow_mut().engine = Some(eng);
                        ui.set_status("就绪".into());
                    }
                    Err(e) => {
                        ui.set_status(format!("播放失败: {e}").into());
                        return;
                    }
                }
            }
            let st = state.borrow();
            if let Some(eng) = st.engine.as_ref() {
                let cur = ui.get_current();
                let (a, b) = if cur >= 0 {
                    st.range(cur as usize).unwrap_or_else(|| st.whole_range())
                } else {
                    st.whole_range()
                };
                eng.set_speed(st.speed);
                eng.set_loop(a, b, st.loop_count);
                eng.set_stop_at(if st.auto_pause && cur >= 0 { b } else { 0 });
                let was_playing = eng.shared().playing();
                eng.toggle();
                // toggle 只是投递命令，shared.playing 要等 worker 处理后才翻转；
                // 这里按“切换前是否在播”判断，避免暂停时漏存进度/按钮状态闪回。
                if was_playing {
                    queue_current_progress(&ui, &st, &store.borrow(), eng.shared().pos_ms());
                } else if ui.get_wr_is_playing() {
                    ui.invoke_wr_pause();
                }
                ui.set_playing(!was_playing);
            }
        });
    }

    // ---------------- 章节跳转（折叠材料的题不参与步进） ----------------
    for (dir, cb_name) in [(-1i32, "prev"), (1, "next")] {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let cb = move || {
            if let Some(ui) = ui_weak.upgrade() {
                step_chapter(&ui, &mut state.borrow_mut(), dir);
            }
        };
        if cb_name == "prev" {
            ui.on_prev_chapter(cb);
        } else {
            ui.on_next_chapter(cb);
        }
    }

    // ---------------- 选中章节 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_select_chapter(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            select_chapter_row(&ui, &mut state.borrow_mut(), idx);
        });
    }

    // ---------------- 材料折叠 / 展开（首份材料「引言」默认折叠） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_toggle_chapter_collapse(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let idx = idx.max(0) as usize;
            let mut st = state.borrow_mut();
            let Some(core) = st.core.as_ref() else { return };
            let Some(ch) = core.chapters.get(idx) else {
                return;
            };
            if !ch.is_material() {
                return;
            }
            let seq = ch.seq;
            let title = ch.title.clone();
            let chapters = core.chapters.clone();
            let was_collapsed = material_collapsed(&chapters, &st.collapsed_materials, idx);
            st.collapsed_materials.insert(seq, !was_collapsed);

            // 折叠后当前选中项若藏在里面（题行），退回到材料本身
            let cur = ui.get_current();
            let hidden = hidden_rows(&chapters, &st.collapsed_materials);
            let cur_visible = uncloak_current(&chapters, &hidden, cur);
            set_chapter_rows(&ui, &chapters, &st.collapsed_materials);
            if cur_visible != cur {
                ui.set_current(cur_visible);
                if let Some((a, b)) = st.range(cur_visible.max(0) as usize) {
                    apply_range(&st, &ui, a, b);
                }
            }
            ui.set_status(
                format!("{} [{title}]", if was_collapsed { "展开" } else { "折叠" }).into(),
            );
        });
    }

    // ---------------- 拖动进度 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_seek_to(move |v| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            if let Some(eng) = st.engine.as_ref() {
                eng.seek_ms(v.max(0.0) as u64);
            }
            ui.set_position(v);
        });
    }

    // ---------------- 速度 ----------------
    for (delta, name) in [(0.25f32, "up"), (-0.25, "down")] {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let cb = move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.speed = (st.speed + delta).clamp(0.5, 2.0);
            let s = st.speed;
            if let Some(eng) = st.engine.as_ref() {
                eng.set_speed(s);
            }
            ui.set_info(format!("{s:.2}x").into());
        };
        if name == "up" {
            ui.on_speed_up(cb);
        } else {
            ui.on_speed_down(cb);
        }
    }

    // ---------------- 循环次数 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_loop_cycle(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.loop_count = if st.loop_count >= 3 {
                0
            } else {
                st.loop_count + 1
            };
            let n = st.loop_count;
            if let Some((a, b)) = st.range(ui.get_current().max(0) as usize) {
                if let Some(eng) = st.engine.as_ref() {
                    eng.set_loop(a, b, n);
                }
            }
            ui.set_loop_count(n as i32);
        });
    }

    // ---------------- 题间自动暂停开关 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_toggle_auto_pause(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.auto_pause = !st.auto_pause;
            let ap = st.auto_pause;
            if let Some(eng) = st.engine.as_ref() {
                let stop = if ap {
                    st.range(ui.get_current().max(0) as usize)
                        .map(|(_, b)| b)
                        .unwrap_or(0)
                } else {
                    0
                };
                eng.set_stop_at(stop);
            }
            ui.set_auto_pause(ap);
        });
    }

    // ---------------- 隐藏 / 显示听力原文（盲听模式） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_toggle_transcript(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let show = {
                let mut st = state.borrow_mut();
                st.show_transcript = !st.show_transcript;
                st.show_transcript
            };
            ui.set_show_transcript(show);
            ui.set_status(if show { "显示原文" } else { "隐藏原文" }.into());
        });
    }

    // ---------------- 点击字幕词跳转 / 单词带读 ----------------
    let tts_ctrl = crate::tts::TtsController::spawn(ui.as_weak());
    crate::tts::wire_tts(&ui, &tts_ctrl);
    {
        let state_wr = state.clone();
        crate::word_read::wire_word_read(&ui, &tts_ctrl, move || {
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
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tts_ctrl_exp = tts_ctrl.clone();
        ui.on_export_limeword(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let (words, stem) = {
                let st = state.borrow();
                let stem = st
                    .core
                    .as_ref()
                    .and_then(|c| c.path.file_stem())
                    .and_then(|s| s.to_str())
                    .unwrap_or("vocab")
                    .to_string();
                let all_words: Vec<Word> = st
                    .sentences
                    .iter()
                    .flat_map(|s| s.words.iter().cloned())
                    .collect();
                (all_words, stem)
            };
            tts_ctrl_exp.export_limeword_from_words(&ui, &words, &stem);
        });
    }
    {
        let state = state.clone();
        crate::dict::wire_dict(&ui, &tts_ctrl, move |idx| {
            let st = state.borrow();
            st.current_words
                .get(idx.max(0) as usize)
                .map(|w| w.text.clone())
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tts_ctrl = tts_ctrl.clone();
        ui.on_click_word(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            if let Some(w) = st.current_words.get(idx.max(0) as usize) {
                crate::tts::handle_word_click(
                    &ui,
                    st.engine.as_ref(),
                    &tts_ctrl,
                    w.start_ms,
                    &w.text,
                );
            }
        });
    }

    // ---------------- 题级微调命令 (P1-3) ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_adjust_chapter(move |delta_s, is_start| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let cur_idx = ui.get_current();
            if cur_idx < 0 {
                return;
            }
            let delta_ms = (delta_s as f64 * 1000.0).round() as i64;
            let mut st = state.borrow_mut();
            let mid = st.media_id;
            let loop_count = st.loop_count;
            let auto_pause = st.auto_pause;
            let collapsed = st.collapsed_materials.clone();

            let (seq, s, e, title, rows) = {
                let Some(core) = st.core.as_mut() else { return };
                let Some(ch) = core.chapters.get_mut(cur_idx as usize) else {
                    return;
                };

                if is_start {
                    let new_start = (ch.start_ms as i64 + delta_ms)
                        .clamp(0, ch.end_ms.saturating_sub(100) as i64)
                        as u64;
                    ch.start_ms = new_start;
                } else {
                    let max_d = core.info.duration_ms;
                    let new_end = (ch.end_ms as i64 + delta_ms)
                        .clamp((ch.start_ms + 100) as i64, max_d as i64)
                        as u64;
                    ch.end_ms = new_end;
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
                    "微调 [{}]：{} – {}",
                    title,
                    crate::cli::fmt_ms(s),
                    crate::cli::fmt_ms(e)
                )
                .into(),
            );
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_split_current_chapter(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let cur_idx = ui.get_current();
            if cur_idx < 0 {
                return;
            }
            let pos = ui.get_position() as u64;

            let mut st = state.borrow_mut();
            let Some(mid) = st.media_id else {
                ui.set_status("无法拆分".into());
                return;
            };
            let Some(seq) = st
                .core
                .as_ref()
                .and_then(|core| core.chapters.get(cur_idx as usize))
                .map(|c| c.seq)
            else {
                return;
            };

            if !store.borrow().split_chapter(mid, seq, pos).unwrap_or(false) {
                ui.set_status("光标超出章节范围".into());
                return;
            }
            let Ok(updated) = store.borrow().load_chapters(mid) else {
                return;
            };
            reload_chapters(&ui, &mut st, updated, seq);
            ui.set_status(format!("已在 {} 处拆分", crate::cli::fmt_ms(pos)).into());
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_merge_next_chapter(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let cur_idx = ui.get_current();
            if cur_idx < 0 {
                return;
            }

            let mut st = state.borrow_mut();
            let Some(mid) = st.media_id else {
                ui.set_status("无法合并".into());
                return;
            };
            let Some((seq, title)) = st
                .core
                .as_ref()
                .and_then(|core| core.chapters.get(cur_idx as usize))
                .map(|c| (c.seq, c.title.clone()))
            else {
                return;
            };

            if !store.borrow().merge_next_chapter(mid, seq).unwrap_or(false) {
                ui.set_status(format!("[{title}] 无下一节可合并").into());
                return;
            }
            let Ok(updated) = store.borrow().load_chapters(mid) else {
                return;
            };
            reload_chapters(&ui, &mut st, updated, seq);
            ui.set_status(format!("已合并 [{title}] 与下一节").into());
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_preview_boundary(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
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
                if let Ok(eng) = Engine::new_at(&path, start) {
                    state.borrow_mut().engine = Some(eng);
                }
            }
            let st = state.borrow();
            if let Some(eng) = st.engine.as_ref() {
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
        });
    }

    // ---------------- 字幕导出 (P1-4: SRT / LRC / TXT) ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_export_subtitles(move |fmt| {
            if let Some(ui) = ui_weak.upgrade() {
                export_subtitles_dialog(&ui, &state, fmt.as_str());
            }
        });
    }

    // ---------------- 测速与模型管理模态框回调 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_open_bench_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            refresh_bench_models_ui(&ui, &st);
            refresh_whisper_ui(&ui, &mut st);
            crate::tts::refresh_tts_ui(&ui);
            ui.set_show_bench_modal(true);
        });
    }

    {
        let ui_weak = ui.as_weak();
        ui.on_close_bench_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            ui.set_show_bench_modal(false);
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_start_bench(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            if paths::find_whisper_exe().is_none() {
                ui.set_bench_summary("未检测到 whisper-cli.exe".into());
                return;
            }
            if st.is_benchmarking.swap(true, Ordering::SeqCst) {
                return;
            }
            ui.set_is_benchmarking(true);
            ui.set_bench_summary("正在测速…".into());
            let audio_path = st.path.clone();
            let tx = tx.clone();
            std::thread::spawn(move || {
                run_gui_benchmark(tx, audio_path);
            });
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_download_model(move |spec_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let spec = spec_slint.to_string();
            let st = state.borrow();
            if st.is_downloading.swap(true, Ordering::SeqCst) {
                ui.set_status("模型下载中…".into());
                return;
            }
            let tx = tx.clone();
            std::thread::spawn(move || {
                run_model_download(tx, spec);
            });
        });
    }

    // ---------------- 软件内下载 whisper-cli 转写引擎 ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_download_whisper(move |id_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let id = id_slint.to_string();
            let st = state.borrow();
            if st.is_downloading_cli.swap(true, Ordering::SeqCst) {
                ui.set_status("引擎下载中…".into());
                return;
            }
            ui.set_bench_summary(format!("正在下载 whisper-cli ({id})…").into());
            let tx = tx.clone();
            std::thread::spawn(move || {
                run_whisper_download(tx, id);
            });
        });
    }

    // ---------------- 关于模态框、外部链接与自更新 ----------------
    wire_about_modal(&ui);
    crate::updater::wire_updater(&ui);

    // ---------------- 听力试题命令 ----------------
    {
        let ui_weak = ui.as_weak();
        ui.on_open_exercise_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            ui.set_exercise_modal_tab(0);
            ui.set_exercise_import_error("".into());
            ui.set_exercise_import_notice("".into());
            ui.set_exercise_import_loading(false);
            ui.set_edit_q_is_editing(false);
            ui.set_edit_q_original_num(0);
            ui.set_edit_q_error("".into());
            ui.set_show_exercise_modal(true);
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_open_manual_exercise_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            init_manual_exercise_modal(&ui, &st);
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_close_exercise_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.ocr_req_gen = st.ocr_req_gen.wrapping_add(1);
            cancel_pdf_bg(&mut st);
            ui.set_show_exercise_modal(false);
            ui.set_exercise_import_error("".into());
            ui.set_exercise_import_notice("".into());
            ui.set_exercise_import_loading(false);
            ui.set_edit_q_is_editing(false);
            ui.set_edit_q_original_num(0);
            ui.set_edit_q_error("".into());
        });
    }

    {
        let w = ui.as_weak();
        ui.on_dismiss_exercise_warning(move || {
            if let Some(ui) = w.upgrade() {
                ui.set_exercise_import_warning("".into());
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_edit_exercise_question(move |num| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            let mut target = None;
            for m in &st.exercises {
                if let Some(q) = m.questions.iter().find(|q| q.num == num as u32) {
                    target = Some((m.material_ordinal, m.title.clone(), q.clone()));
                    break;
                }
            }

            if let Some((mat_ord, mat_title, q)) = target {
                ui.set_exercise_modal_tab(1);
                ui.set_edit_q_is_editing(true);
                ui.set_edit_q_original_num(q.num as i32);
                ui.set_edit_q_mat_ordinal_text(mat_ord.to_string().into());
                ui.set_edit_q_mat_title_text(mat_title.into());
                ui.set_edit_q_num_text(q.num.to_string().into());
                ui.set_edit_q_stem(q.stem.into());

                ui.set_edit_q_opt_a(
                    strip_option_prefix(q.options.first().map(|s| s.as_str()).unwrap_or("")).into(),
                );
                ui.set_edit_q_opt_b(
                    strip_option_prefix(q.options.get(1).map(|s| s.as_str()).unwrap_or("")).into(),
                );
                ui.set_edit_q_opt_c(
                    strip_option_prefix(q.options.get(2).map(|s| s.as_str()).unwrap_or("")).into(),
                );
                ui.set_edit_q_opt_d(
                    strip_option_prefix(q.options.get(3).map(|s| s.as_str()).unwrap_or("")).into(),
                );

                ui.set_edit_q_answer(q.answer.unwrap_or_default().into());
                ui.set_edit_q_explanation(q.explanation.unwrap_or_default().into());
                ui.set_edit_q_error("".into());
                ui.set_show_exercise_modal(true);
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_delete_exercise_question(move |num| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let q_num = num as u32;
            let existed = {
                let mut st = state.borrow_mut();
                let mut removed = false;
                for m in st.exercises.iter_mut() {
                    let before = m.questions.len();
                    m.questions.retain(|q| q.num != q_num);
                    if m.questions.len() < before {
                        removed = true;
                    }
                }
                if removed {
                    st.exercises.retain(|m| !m.questions.is_empty());
                    st.user_answers.remove(&q_num);
                    if let Some(mid) = st.media_id {
                        let _ = store.borrow().save_exercises(mid, &st.exercises);
                    }
                    refresh_exercise_ui(&ui, &st);
                    true
                } else {
                    false
                }
            };
            if existed {
                ui.set_status(format!("已删除第 {q_num} 题").into());
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        ui.on_save_exercise_question(move |keep_open| {
            let Some(ui) = ui_weak.upgrade() else { return };

            let mat_ord_str = ui.get_edit_q_mat_ordinal_text().trim().to_string();
            let Ok(mat_ord) = mat_ord_str.parse::<u32>() else {
                ui.set_edit_q_error("所属材料序号必须为正整数（如 1、2）".into());
                return;
            };
            if mat_ord == 0 {
                ui.set_edit_q_error("所属材料序号必须大于 0".into());
                return;
            }

            let mut mat_title = ui.get_edit_q_mat_title_text().trim().to_string();
            if mat_title.is_empty() {
                mat_title = format!("材料 {mat_ord}");
            }

            let q_num_str = ui.get_edit_q_num_text().trim().to_string();
            let Ok(q_num) = q_num_str.parse::<u32>() else {
                ui.set_edit_q_error("题号必须为正整数（如 1、2、3）".into());
                return;
            };
            if q_num == 0 {
                ui.set_edit_q_error("题号必须大于 0".into());
                return;
            }

            let stem = ui.get_edit_q_stem().trim().to_string();
            if stem.is_empty() {
                ui.set_edit_q_error("题干内容不能为空".into());
                return;
            }

            let opt_a = ui.get_edit_q_opt_a().trim().to_string();
            let opt_b = ui.get_edit_q_opt_b().trim().to_string();
            let opt_c = ui.get_edit_q_opt_c().trim().to_string();
            let opt_d = ui.get_edit_q_opt_d().trim().to_string();

            if opt_a.is_empty() || opt_b.is_empty() {
                ui.set_edit_q_error("选项 A 和 选项 B 均为必填项".into());
                return;
            }

            let mut options = vec![format_option('A', &opt_a), format_option('B', &opt_b)];
            if !opt_c.is_empty() {
                options.push(format_option('C', &opt_c));
            }
            if !opt_d.is_empty() {
                options.push(format_option('D', &opt_d));
            }

            let ans_str = ui.get_edit_q_answer().trim().to_ascii_uppercase();
            let answer = if ans_str.is_empty() {
                None
            } else {
                match ans_str.as_str() {
                    "A" => Some("A".to_string()),
                    "B" => Some("B".to_string()),
                    "C" => {
                        if opt_c.is_empty() {
                            ui.set_edit_q_error("标准答案选择了 C，但选项 C 未填写内容".into());
                            return;
                        }
                        Some("C".to_string())
                    }
                    "D" => {
                        if opt_d.is_empty() {
                            ui.set_edit_q_error("标准答案选择了 D，但选项 D 未填写内容".into());
                            return;
                        }
                        Some("D".to_string())
                    }
                    _ => None,
                }
            };

            let expl_str = ui.get_edit_q_explanation().trim().to_string();
            let explanation = if expl_str.is_empty() {
                None
            } else {
                Some(expl_str)
            };

            let orig_num = ui.get_edit_q_original_num() as u32;

            let mut q = ExerciseQuestion::new(q_num, stem, options);
            q.answer = answer;
            q.explanation = explanation;

            {
                let mut st = state.borrow_mut();

                for m in st.exercises.iter_mut() {
                    m.questions.retain(|item| {
                        if orig_num > 0 && item.num == orig_num {
                            return false;
                        }
                        if item.num == q_num {
                            return false;
                        }
                        true
                    });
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

                refresh_exercise_ui(&ui, &st);
            }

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
                ui.set_status(
                    format!("已保存试题 第 {q_num} 题，可继续录入第 {next_num} 题").into(),
                );
            } else {
                ui.set_show_exercise_modal(false);
                if ui.get_main_tab() == 0 {
                    ui.set_main_tab(1);
                }
                ui.set_status(format!("已成功保存试题 第 {q_num} 题").into());
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_pick_exercise_file(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            handle_pick_exercise_file(&ui, &state, &tx);
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_select_ocr_paper(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            handle_select_ocr_paper(&ui, &state, &tx, idx);
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_submit_exercise_import(move |text_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            handle_submit_exercise_import(&ui, &state, &tx, text_slint.to_string());
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_select_question_option(move |num, opt_key_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let opt_key = opt_key_slint.to_string();
            let mut st = state.borrow_mut();
            if !st.exercise_submitted {
                st.user_answers.insert(num as u32, opt_key);
                refresh_exercise_ui(&ui, &st);
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_toggle_exercise_submitted(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.exercise_submitted = !st.exercise_submitted;
            refresh_exercise_ui(&ui, &st);
            let pres = ui.get_exercise_presentation_mode();
            let msg = match (pres, st.exercise_submitted) {
                (true, true) => "演示模式：已显示答案与解析",
                (true, false) => "演示模式：已隐藏答案",
                (false, true) => "已交卷：正在核对答案与解析",
                (false, false) => "重新作答模式",
            };
            ui.set_status(msg.into());
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_step_exercise_material(move |dir| {
            if let Some(ui) = ui_weak.upgrade() {
                step_exercise_material(&ui, &mut state.borrow_mut(), dir);
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_reset_exercise_exam(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut st = state.borrow_mut();
            st.user_answers.clear();
            st.exercise_submitted = false;
            refresh_exercise_ui(&ui, &st);
            ui.set_status("已清空作答记录".into());
        });
    }

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_seek_to_question(move |num| {
            if let Some(ui) = ui_weak.upgrade() {
                seek_to_question(&ui, &mut state.borrow_mut(), num);
            }
        });
    }

    {
        let ui_weak = ui.as_weak();
        ui.on_switch_main_tab(move |tab| {
            let Some(ui) = ui_weak.upgrade() else { return };
            ui.set_main_tab(tab);
        });
    }

    // ---------------- UI 定时器（播放中 50ms，空闲 200ms） ----------------
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let store = store.clone();
        let tx = tx.clone();
        let last_sentence = Rc::clone(&last_sentence);
        let last_underruns = Rc::new(Cell::new(u64::MAX));
        let interval_ms = Rc::new(Cell::new(200u64));
        let timer = Rc::new(slint::Timer::default());
        let timer_weak = Rc::downgrade(&timer);
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(200),
            move || {
                let Some(ui) = ui_weak.upgrade() else { return };

                while let Ok(m) = rx.try_recv() {
                    match m {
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
                            refresh_bench_models_ui(&ui, &st);
                        }
                        Msg::BenchDone { summary } => {
                            ui.set_is_benchmarking(false);
                            ui.set_bench_summary(summary.into());
                            let st = state.borrow();
                            st.is_benchmarking.store(false, Ordering::Relaxed);
                            refresh_bench_models_ui(&ui, &st);
                        }
                        Msg::DownloadProgress {
                            spec,
                            progress,
                            status_text,
                        } => {
                            let mut st = state.borrow_mut();
                            st.downloading_spec = Some((spec, progress, status_text));
                            refresh_bench_models_ui(&ui, &st);
                        }
                        Msg::DownloadDone {
                            spec: _,
                            success,
                            msg,
                        } => {
                            let mut st = state.borrow_mut();
                            st.downloading_spec = None;
                            st.is_downloading.store(false, Ordering::Relaxed);
                            refresh_bench_models_ui(&ui, &st);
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
                            refresh_whisper_ui(&ui, &mut st);
                        }
                        Msg::WhisperDownloadDone { success, msg, .. } => {
                            finish_whisper_download(&ui, &mut state.borrow_mut(), success, msg)
                        }
                        Msg::FolderScanned(files) => {
                            if files.is_empty() {
                                ui.set_status("未找到音频文件".into());
                            } else {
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
                                    })
                                    .collect();
                                match store.borrow().upsert_media_batch(&items) {
                                    Ok(()) => {
                                        {
                                            let st_ref = store.borrow();
                                            for f in &files {
                                                if let Some(title) = f.title.as_deref() {
                                                    if let Ok(Some(m)) = st_ref.get_media_by_path(
                                                        &f.path.to_string_lossy(),
                                                    ) {
                                                        let _ = st_ref
                                                            .set_media_title(m.id, Some(title));
                                                    }
                                                }
                                            }
                                        }
                                        refresh_media_list(
                                            &ui,
                                            &store.borrow(),
                                            &mut state.borrow_mut(),
                                        );
                                        ui.set_sidebar_tab(1);
                                        ui.set_status(format!("已导入 {count} 个音频").into());
                                        if state.borrow().path.is_none() {
                                            if let Some(first) = files.into_iter().next() {
                                                load_or_analyze_media(
                                                    first.path,
                                                    &ui,
                                                    &state,
                                                    &store,
                                                    &tx,
                                                    &last_sentence,
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        ui.set_status(format!("入库失败: {e}").into());
                                    }
                                }
                            }
                        }
                        Msg::PdfEvent(ev) => handle_pdf_event(&ui, &state, ev),
                        Msg::BatchPack(ev) => {
                            let store_updated = {
                                let mut st = state.borrow_mut();
                                crate::batch_pack::handle_event(
                                    &ui,
                                    &mut st.batch_pack,
                                    &store.borrow(),
                                    ev,
                                )
                            };
                            if store_updated {
                                refresh_media_list(&ui, &store.borrow(), &mut state.borrow_mut());
                            }
                        }
                        Msg::ExerciseImportPrepared {
                            req_id,
                            media_id,
                            outcome,
                        } => {
                            finish_exercise_import(&ui, &state, &store, req_id, media_id, outcome);
                        }
                        Msg::TranscribeDone {
                            path,
                            sentences,
                            chapters,
                        } => {
                            handle_transcribe_done(
                                Some(&ui),
                                &mut state.borrow_mut(),
                                &store,
                                &last_sentence,
                                path,
                                sentences,
                                chapters,
                            );
                        }
                        Msg::AnalyzeDone(core) => {
                            handle_analyze_done(Some(&ui), &mut state.borrow_mut(), &store, *core);
                        }
                    }
                }

                // 只有播放中才需要 20fps 的位置/字幕刷新；空闲 5fps 足够，
                // 低端机上空闲唤醒次数直接降到原来的 1/4。
                let playing_now = {
                    let st = state.borrow();
                    st.engine
                        .as_ref()
                        .map(|e| e.shared().playing())
                        .unwrap_or(false)
                };
                let desired_ms = if playing_now { 50u64 } else { 200u64 };
                if interval_ms.get() != desired_ms {
                    interval_ms.set(desired_ms);
                    if let Some(t) = timer_weak.upgrade() {
                        t.set_interval(std::time::Duration::from_millis(desired_ms));
                    }
                }

                // 引擎进度
                let mut pos = ui.get_position() as u64;
                let mut stream_dead = false;
                {
                    let st = state.borrow();
                    if let Some(eng) = st.engine.as_ref() {
                        let sh = eng.shared();
                        if sh.stream_failed() {
                            stream_dead = true;
                        } else {
                            pos = sh.pos_ms();
                            ui.set_position(pos as f32);
                            ui.set_playing(sh.playing());
                            let underruns = sh.underruns();
                            if last_underruns.get() != underruns {
                                last_underruns.set(underruns);
                                ui.set_underruns(format!("underrun {underruns}").into());
                            }
                            if sh.take_reached_stop() {
                                let cur = ui.get_current();
                                let next = match st.core.as_ref() {
                                    Some(core) if !core.chapters.is_empty() => {
                                        let hidden =
                                            hidden_rows(&core.chapters, &st.collapsed_materials);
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
                                        let _ =
                                            store.borrow().bump_stat(mid, (cur + 1) as i64, false);
                                    }
                                    // 自动暂停点直接落一次进度，避免等下一次周期保存
                                    queue_progress(
                                        &st,
                                        &store.borrow(),
                                        mid,
                                        pos,
                                        (cur.max(0) + 1) as u32,
                                    );
                                }
                            }
                        }
                    }
                }
                if stream_dead {
                    state.borrow_mut().engine = None;
                    ui.set_playing(false);
                    ui.set_status("音频输出设备已断开，请重新点击播放恢复".into());
                }

                // 时间显示
                let dur = ui.get_duration() as u64;
                ui.set_time_display(
                    format!("{} / {}", crate::cli::fmt_ms(pos), crate::cli::fmt_ms(dur)).into(),
                );

                // 播放中每 3 秒保存一次断点；暂停/切歌/退出时另有即时保存。
                // 不播放时完全不写盘，避免待机状态下每 1.5 秒一次无意义落盘。
                if playing_now {
                    let mut st = state.borrow_mut();
                    if let Some(mid) = st.media_id {
                        if st.last_progress_save.elapsed() >= std::time::Duration::from_secs(3) {
                            st.last_progress_save = std::time::Instant::now();
                            let cur_ord = (ui.get_current().max(0) + 1) as u32;
                            queue_progress(&st, &store.borrow(), mid, pos, cur_ord);
                        }
                    }
                }

                // 字幕
                if ui.get_has_subtitles() {
                    let mut st = state.borrow_mut();
                    update_subtitle(&ui, &mut st, pos, &last_sentence);
                }

                // 试题联动
                if ui.get_has_exercises() {
                    let mut st = state.borrow_mut();
                    update_exercise_sync(&ui, &mut st, pos);
                }
            },
        );
        std::mem::forget(timer);
    }

    let run_result = crate::window_fit::show_and_fit(&ui).and_then(|()| {
        slint::run_event_loop().map(|()| {
            let _ = ui.hide();
        })
    });

    // 退出前取消在途转写、保存最后一次进度，并等后台写线程把队列刷完（Drop 里 join）。
    flush_and_cancel_current_track(&ui, &state.borrow(), &store.borrow());
    drop(state.borrow_mut().progress_saver.take());

    run_result?;
    Ok(())
}

fn apply_range(st: &GuiState, ui: &MainWindow, a: u64, b: u64) {
    if let Some(eng) = st.engine.as_ref() {
        eng.set_loop(a, b, st.loop_count);
        eng.set_stop_at(if st.auto_pause { b } else { 0 });
        eng.seek_ms(a);
    }
    ui.set_position(a as f32);
}

/// 投递一次进度保存：优先走后台写线程，绝不阻塞 UI。
fn queue_progress(st: &GuiState, store: &Store, media_id: i64, pos_ms: u64, ord: u32) {
    if let Some(saver) = st.progress_saver.as_ref() {
        saver.save(media_id, pos_ms, ord);
    } else {
        let _ = store.save_progress(media_id, pos_ms, ord);
    }
}

fn queue_current_progress(ui: &MainWindow, st: &GuiState, store: &Store, pos_ms: u64) {
    if let Some(mid) = st.media_id {
        let ord = (ui.get_current().max(0) + 1) as u32;
        queue_progress(st, store, mid, pos_ms, ord);
    }
}

fn flush_and_cancel_current_track(ui: &MainWindow, st: &GuiState, store: &Store) {
    if let Some(cancel) = st.transcribe_cancel.as_ref() {
        cancel.store(true, Ordering::SeqCst);
    }
    let pos = st
        .engine
        .as_ref()
        .map(|e| e.shared().pos_ms())
        .unwrap_or_else(|| ui.get_position().max(0.0).round() as u64);
    queue_current_progress(ui, st, store, pos);
}

fn load_or_analyze_media(
    path: PathBuf,
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    tx: &Sender<Msg>,
    last_sentence: &Rc<Cell<usize>>,
) {
    let path = if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("limed"))
        .unwrap_or(false)
    {
        match find_accompanying_audio(&path) {
            Some(audio) => audio,
            None => {
                ui.set_status("未找到对应音频文件".into());
                return;
            }
        }
    } else {
        path
    };

    // 多轨合集 .limepack：直接打开课包文件时，自动展开全部轨注册进媒体库并载入第 1 轨
    let mut expanded_pack_tracks = 0usize;
    let path = if lime_core::is_pack_path(&path) {
        if let Ok(manifest) = lime_core::LimePack::inspect_manifest(&path) {
            let tracks = manifest.resolved_tracks();
            if tracks.len() > 1 {
                expanded_pack_tracks = tracks.len();
                let pack_size = std::fs::metadata(&path)
                    .map(|m| m.len() as i64)
                    .unwrap_or(0);
                let pack_mtime = std::fs::metadata(&path)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                {
                    let st_ref = store.borrow();
                    for tr in &tracks {
                        let vpath = lime_core::format_pack_track_path(&path, &tr.id);
                        if let Ok(mid) = st_ref.upsert_media(
                            &vpath.to_string_lossy(),
                            pack_size,
                            pack_mtime,
                            tr.duration_ms as i64,
                            tr.sample_rate as i64,
                            tr.channels as i64,
                        ) {
                            let label = format!("{} · {}", manifest.title, tr.title);
                            let _ = st_ref.set_media_title(mid, Some(&label));
                        }
                    }
                }
                ui.set_sidebar_tab(1);
                lime_core::format_pack_track_path(&path, &tracks[0].id)
            } else {
                path
            }
        } else {
            path
        }
    } else {
        path
    };

    // 切歌前把上一首的进度落盘，并取消旧音频仍在运行的转写任务
    flush_and_cancel_current_track(ui, &state.borrow(), &store.borrow());

    let filename = file_label(&path);
    last_sentence.set(usize::MAX);
    crate::window_fit::reset_track_ui(ui, &filename);

    let Ok(info) = lime_audio::probe(&path) else {
        ui.set_status(format!("解析失败: {}", path.display()).into());
        return;
    };
    ui.set_duration(info.duration_ms as f32);

    let (real_path, _) = lime_core::split_pack_track_path(&path);
    let size = std::fs::metadata(&real_path)
        .map(|m| m.len() as i64)
        .unwrap_or(0);
    let mtime = std::fs::metadata(&real_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let media_id = {
        let st_ref = store.borrow();
        st_ref
            .upsert_media(
                &path.to_string_lossy(),
                size,
                mtime,
                info.duration_ms as i64,
                info.sample_rate as i64,
                info.channels as i64,
            )
            .ok()
    };

    {
        let mut st = state.borrow_mut();
        st.path = Some(path.clone());
        // 换文件后折叠状态回到默认（新文件的引言重新默认折叠），避免上一首的展开状态串门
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

    // ① 优先检查 .limepack 内嵌数据或同目录 .limed 预切分转译缓存
    let mut cache_hit = false;
    if let Some(limed) =
        crate::pack_io::load_cached_limed(ui, &path, info.duration_ms, Some(size as u64))
    {
        cache_hit = true;
        // 外部工具改过的 `.limed` 也可能顺序错乱，统一规范化；字幕要过转写指纹：
        // 旧解码参数（如 -mc -1 的重复幻觉）产生的字幕不再展示；章节照常可用
        let limed_stale = subtitle_cache_stale(Some(limed.meta.asr_fp.as_str()), false);
        // 旧 `.limed` 字幕失效时，优先用 SQLite 里已用新管线转写好的字幕：
        // 否则用户重新转写后，一重开文件又会被过期的 `.limed` 盖住。
        let db_sents = if limed_stale {
            media_id.and_then(|mid| {
                let st_ref = store.borrow();
                let fp = st_ref.load_analysis(mid).ok().flatten().map(|(_, fp)| fp);
                let sents = st_ref.load_sentences(mid).unwrap_or_default();
                (!sents.is_empty() && !subtitle_cache_stale(fp.as_deref(), true)).then_some(sents)
            })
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
        let limed_exercises = limed.exercises;
        let existing_exercises = media_id
            .and_then(|mid| store.borrow().load_exercises(mid).ok())
            .unwrap_or_default();
        if let Some(mid) = media_id {
            if stale_subtitles {
                let _ = store.borrow().clear_sentences(mid);
            } else if !from_db {
                // 先比较：内容不变就不重写整份句/词表（长素材可能是上万行 INSERT）
                let existing = store.borrow().load_sentences(mid).unwrap_or_default();
                if existing != sents {
                    let _ = store.borrow().save_sentences(mid, &sents);
                }
            }
            if !limed_exercises.is_empty() && existing_exercises != limed_exercises {
                let _ = store.borrow().save_exercises(mid, &limed_exercises);
            }
        }
        let exercises = if !limed_exercises.is_empty() {
            limed_exercises
        } else {
            existing_exercises
        };
        let collapsed = state.borrow().collapsed_materials.clone();
        set_chapter_rows(ui, &chapters, &collapsed);
        ui.set_has_chapters(!chapters.is_empty());
        ui.set_duration(info.duration_ms as f32);

        ui.set_chime_info(chapters_summary(&chapters).into());

        if !sents.is_empty() {
            ui.set_has_subtitles(true);
            ui.set_status(
                format!("已加载：{} 章节 · {} 句字幕", chapters.len(), sents.len()).into(),
            );
        } else {
            ui.set_status(format!("已加载：{} 章节", chapters.len()).into());
        }

        let (saved_pos, saved_ord) = if let Some(mid) = media_id {
            store
                .borrow()
                .get_progress(mid)
                .unwrap_or(None)
                .unwrap_or((0, 0))
        } else {
            (0, 0)
        };

        let mut st = state.borrow_mut();
        st.core = Some(AnalysisCore {
            path: path.clone(),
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
        st.user_answers.clear();
        st.exercise_submitted = false;
        st.active_material_ordinal = 1;
        st.active_question_num = None;
        refresh_exercise_ui(ui, &st);

        if saved_ord > 0 && (saved_ord as usize) <= chapters.len() {
            let hidden = hidden_rows(&chapters, &collapsed);
            ui.set_current(uncloak_current(&chapters, &hidden, (saved_ord as i32) - 1));
        }
        if saved_pos > 0 {
            ui.set_position(saved_pos as f32);
        }
    }

    // ② 若无 .limed 文件，再检查本地 SQLite 数据库缓存
    if !cache_hit {
        if let Some(mid) = media_id {
            let st_ref = store.borrow();
            if let Ok(chapters) = st_ref.load_chapters(mid) {
                if !chapters.is_empty() {
                    cache_hit = true;
                    // 本地字幕缓存也要过转写指纹：换了模型/参数后不再展示旧字幕
                    let cached_fp = st_ref.load_analysis(mid).ok().flatten().map(|(_, fp)| fp);
                    let cached_sents = st_ref.load_sentences(mid).unwrap_or_default();
                    let stale_subtitles = !cached_sents.is_empty()
                        && subtitle_cache_stale(cached_fp.as_deref(), true);
                    let sents = if stale_subtitles {
                        // 旧参数（如 -mc -1 的重复幻觉）产生的字幕直接清除，等重新转写
                        let _ = st_ref.clear_sentences(mid);
                        Vec::new()
                    } else {
                        cached_sents
                    };
                    // 语义兜底：同一材料朗读两遍时合并，并把修复写回本地库
                    let chapters = if sents.is_empty() {
                        chapters
                    } else {
                        let merged = lime_analyze::merge_repeated_materials(&chapters, &sents);
                        if merged != chapters {
                            let _ = store.borrow().replace_chapters(mid, &merged);
                        }
                        merged
                    };
                    let collapsed = state.borrow().collapsed_materials.clone();
                    set_chapter_rows(ui, &chapters, &collapsed);
                    ui.set_has_chapters(!chapters.is_empty());
                    ui.set_duration(info.duration_ms as f32);

                    ui.set_chime_info(chapters_summary(&chapters).into());

                    if !sents.is_empty() {
                        ui.set_has_subtitles(true);
                        ui.set_status(
                            format!("已加载：{} 章节 · {} 句字幕", chapters.len(), sents.len())
                                .into(),
                        );
                    } else {
                        ui.set_status(format!("已加载：{} 章节", chapters.len()).into());
                    }

                    let (saved_pos, saved_ord) =
                        st_ref.get_progress(mid).unwrap_or(None).unwrap_or((0, 0));
                    let exercises = store.borrow().load_exercises(mid).unwrap_or_default();

                    let mut st = state.borrow_mut();
                    st.core = Some(AnalysisCore {
                        path: path.clone(),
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
            }
        }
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

fn reset_exercise_session_ui(ui: &MainWindow, st: &mut GuiState) {
    st.user_answers.clear();
    st.exercise_submitted = false;
    st.active_material_ordinal = 1;
    st.active_question_num = None;
    refresh_exercise_ui(ui, st);
}

/// 缓存字幕是否过期（需要重新转写）。
///
/// - `full = true`：本机 SQLite 缓存，比对完整指纹（解码参数 + 语言 + 模型）；
/// - `full = false`：可拷贝分享的 `.limed`，只比对解码参数 + 语言，换机器/换模型播放不失效；
/// - 缓存里没指纹（老文件 / 外部工具生成）→ 视为过期：那些正是 `-mc -1` 时代
///   整句重复幻觉字幕的载体。
fn subtitle_cache_stale(cached_fp: Option<&str>, full: bool) -> bool {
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

fn handle_save_project(ui: &MainWindow, st: &mut GuiState) {
    // Windows 上原地覆盖 .limepack 前需先释放正在读取该文件的播放引擎句柄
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

fn handle_export_pack(ui: &MainWindow, st: &GuiState) {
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

/// 扫描文件夹里的音频并读取时长（后台线程执行，避免卡 UI）。
fn scan_audio_folder(dir: &Path) -> Vec<ScannedAudio> {
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(
                ext.as_str(),
                "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" | "opus" | "limepack"
            ) {
                continue;
            }
            let size = std::fs::metadata(&p).map(|m| m.len() as i64).unwrap_or(0);
            let mtime = std::fs::metadata(&p)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            if ext == "limepack" {
                if let Ok(manifest) = lime_core::LimePack::inspect_manifest(&p) {
                    let tracks = manifest.resolved_tracks();
                    if tracks.len() > 1 {
                        for tr in tracks {
                            found.push(ScannedAudio {
                                path: lime_core::format_pack_track_path(&p, &tr.id),
                                title: Some(format!("{} · {}", manifest.title, tr.title)),
                                size,
                                mtime,
                                duration_ms: tr.duration_ms as i64,
                                sample_rate: tr.sample_rate as i64,
                                channels: tr.channels as i64,
                            });
                        }
                        continue;
                    }
                }
            }
            let info = lime_audio::probe(&p).ok();
            found.push(ScannedAudio {
                path: p,
                title: None,
                size,
                mtime,
                duration_ms: info.map(|i| i.duration_ms as i64).unwrap_or(0),
                sample_rate: info.map(|i| i.sample_rate as i64).unwrap_or(44_100),
                channels: info.map(|i| i.channels as i64).unwrap_or(2),
            });
        }
    }
    found.sort_by(|a, b| a.path.cmp(&b.path));
    found
}

fn refresh_media_list(ui: &MainWindow, store: &Store, state: &mut GuiState) {
    if let Ok(items) = store.list_media() {
        let rows: Vec<MediaRow> = items
            .iter()
            .map(|item| {
                let ratio = if item.duration_ms > 0 {
                    (item.pos_ms as f32 / item.duration_ms as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                MediaRow {
                    id: item.id as i32,
                    title: item.filename.clone().into(),
                    duration_str: crate::cli::fmt_ms(item.duration_ms).into(),
                    progress_ratio: ratio,
                    is_analyzed: item.is_analyzed,
                }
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
}

fn spawn_analyze(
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
        // 长任务（解码 + DSP）：降优先级，别把 UI / 音频回调抢卡
        lime_asr::set_current_thread_below_normal();
        // 单次解码：顺带把 16 kHz 转写输入写进缓存，转写阶段无需二次解码。
        // 整段单声道只在 analyze_and_export_wav 内部存活，返回前即释放，不常驻内存。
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

/// 章节列表规范化：「材料 → 其题」顺序（幂等）。
///
/// 左侧导航是扁平列表 + `level` 缩进渲染的，`current` / 上一题 / 下一题 / 题级微调
/// 全部按列表下标定位；三条入口（重新切分 / `.limed` / 本地库）都要过这里，
/// 并保证**内存列表与落库内容一致**，否则题会挂到错误的材料下面、微调也会打偏。
fn canonical_chapters(list: &[Chapter]) -> Vec<Chapter> {
    normalize_chapters(list)
}

/// 落库后回读权威列表（人工锁定的章节会原地保留），失败则退回本次结果。
///
/// 先与库里现有章节比较：内容一致（常见于重复打开同一缓存）时直接复用，
/// 不再 DELETE + 重新 INSERT + 回读，避免每次打开都写一遍库。
fn save_and_reload_chapters(
    store: &Rc<RefCell<Store>>,
    media_id: Option<i64>,
    fresh: Vec<Chapter>,
) -> Vec<Chapter> {
    let Some(mid) = media_id else {
        return fresh;
    };
    let fresh = canonical_chapters(&fresh);
    match store.borrow().load_chapters(mid) {
        Ok(existing) if !existing.is_empty() && existing == fresh => return existing,
        _ => {}
    }
    if let Err(e) = store.borrow().replace_chapters(mid, &fresh) {
        eprintln!("[limelisten] 章节落库失败: {e}");
    }
    match store.borrow().load_chapters(mid) {
        Ok(saved) if !saved.is_empty() => saved,
        _ => fresh,
    }
}

/// 用库里的权威列表刷新左侧导航，并尽量保持当前选中的章节不变（按 `seq` 认人）。
fn reload_chapters(ui: &MainWindow, st: &mut GuiState, chapters: Vec<Chapter>, keep_seq: u32) {
    let hidden = hidden_rows(&chapters, &st.collapsed_materials);
    let current = chapters
        .iter()
        .position(|c| c.seq == keep_seq)
        .map(|p| uncloak_current(&chapters, &hidden, p as i32))
        .unwrap_or(-1);
    let rows = chapter_rows_from_list(&chapters, &st.collapsed_materials);
    let total = chapters.len() as i32;
    let range = chapters
        .get(current.max(0) as usize)
        .map(|c| (c.start_ms, c.end_ms));

    if let Some(core) = st.core.as_mut() {
        core.chapters = chapters;
    }
    ui.set_chapter_total(total);
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
    ui.set_current(current);
    if let Some((a, b)) = range {
        apply_range(st, ui, a, b);
    }
}

/// 刷新左侧导航（只含可见行）与章节总数。
fn set_chapter_rows(ui: &MainWindow, chapters: &[Chapter], collapsed: &HashMap<u32, bool>) {
    let rows = chapter_rows_from_list(chapters, collapsed);
    ui.set_chapter_total(chapters.len() as i32);
    ui.set_chapters(ModelRc::new(VecModel::from(rows)));
}

/// 材料折叠判定：显式记录优先；首份材料（引言）默认折叠。
fn material_collapsed(chapters: &[Chapter], collapsed: &HashMap<u32, bool>, idx: usize) -> bool {
    let Some(c) = chapters.get(idx) else {
        return false;
    };
    if !c.is_material() {
        return false;
    }
    let intro_seq = chapters.iter().find(|c| c.is_material()).map(|c| c.seq);
    collapsed
        .get(&c.seq)
        .copied()
        .unwrap_or(Some(c.seq) == intro_seq)
}

/// 每行是否被折叠隐藏（题行随父材料整体折叠；材料行始终可见）。
fn hidden_rows(chapters: &[Chapter], collapsed: &HashMap<u32, bool>) -> Vec<bool> {
    let mut hidden = vec![false; chapters.len()];
    for (i, c) in chapters.iter().enumerate() {
        if let Some(p) = c.parent {
            if p < chapters.len() {
                hidden[i] = material_collapsed(chapters, collapsed, p);
            }
        }
    }
    hidden
}

/// 「上一节/下一节」按可见行移动：被折叠材料的题不参与步进。
fn step_visible(chapters: &[Chapter], hidden: &[bool], cur: i32, dir: i32) -> i32 {
    let n = chapters.len() as i32;
    if n == 0 {
        return cur;
    }
    let mut i = cur + dir;
    while i >= 0 && i < n {
        if !hidden[i as usize] {
            return i;
        }
        i += dir;
    }
    cur.clamp(0, n - 1)
}

/// 当前行若被折叠隐藏（如恢复的进度落在引言的题上），回退到其父材料。
fn uncloak_current(chapters: &[Chapter], hidden: &[bool], cur: i32) -> i32 {
    let idx = cur as usize;
    if cur < 0 || idx >= chapters.len() || !hidden[idx] {
        return cur;
    }
    chapters[idx].parent.map(|p| p as i32).unwrap_or(cur)
}

/// 面向状态栏的规模描述：首份材料叫「引言」时单独计数（`引言 + N 材料 / M 遍`）。
fn chapters_summary(chapters: &[Chapter]) -> String {
    let n_mat = chapters.iter().filter(|c| c.is_material()).count();
    let n_q = chapters.len() - n_mat;
    let has_intro = chapters
        .iter()
        .find(|c| c.is_material())
        .is_some_and(|c| c.title.trim() == lime_core::INTRO_TITLE);
    if has_intro && n_mat > 1 {
        format!("引言 + {} 材料 / {} 遍", n_mat - 1, n_q)
    } else {
        format!("{n_mat} 材料 / {n_q} 遍")
    }
}

fn chapter_rows_from_list(chapters: &[Chapter], collapsed: &HashMap<u32, bool>) -> Vec<ChapterRow> {
    debug_assert!(
        lime_core::chapters_are_canonical(chapters),
        "章节列表必须先是「材料 → 其题」规范顺序，否则左侧导航会错位: {chapters:?}"
    );
    let hidden = hidden_rows(chapters, collapsed);
    // 材料行带上「下面有几道题」的小徒章
    let mut sub_counts = vec![0i32; chapters.len()];
    for c in chapters.iter() {
        if let Some(p) = c.parent {
            if p < chapters.len() {
                sub_counts[p] += 1;
            }
        }
    }
    chapters
        .iter()
        .enumerate()
        .filter(|(i, _)| !hidden[*i])
        .map(|(i, c)| ChapterRow {
            chapter_index: i as i32,
            title: c.title.clone().into(),
            time_range: format!(
                "{} – {}",
                crate::cli::fmt_ms(c.start_ms),
                crate::cli::fmt_ms(c.end_ms)
            )
            .into(),
            level: if c.is_material() { 0 } else { 1 },
            sub_count: sub_counts[i],
            confidence: c.confidence,
            low_confidence: c.confidence < 0.8,
            locked: c.locked,
            collapsed: c.is_material() && material_collapsed(chapters, collapsed, i),
        })
        .collect()
}

/// 把一句词折成多行（Slint 1.17 没有自动换行布局，按估算宽度折行）。
fn build_lines(words: &[Word]) -> ModelRc<ModelRc<WordCell>> {
    const MAX_PX: f32 = 600.0;
    fn width_of(s: &str) -> f32 {
        s.chars().count() as f32 * 12.5 + 24.0
    }
    let mut lines: Vec<Vec<WordCell>> = Vec::new();
    let mut cur: Vec<WordCell> = Vec::new();
    let mut cur_px = 0.0f32;
    for (i, w) in words.iter().enumerate() {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        let px = width_of(t);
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

/// 更新逐词字幕（只有换句才重建模型，避免 20 fps 抖动）
fn update_subtitle(ui: &MainWindow, st: &mut GuiState, pos_ms: u64, last: &Cell<usize>) {
    if st.sentences.is_empty() {
        return;
    }
    let Some(i) = st
        .sentences
        .iter()
        .position(|s| pos_ms >= s.start_ms && pos_ms < s.end_ms + 400)
    else {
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

fn format_option(key: char, raw: &str) -> String {
    let trimmed = raw.trim();
    let prefix_dot = format!("{key}.");
    let prefix_cn = format!("{key}、");
    let prefix_colon = format!("{key}:");
    let prefix_space = format!("{key} ");
    let mut clean = trimmed;
    if clean.to_ascii_uppercase().starts_with(&prefix_dot) {
        clean = clean[prefix_dot.len()..].trim();
    } else if clean.to_ascii_uppercase().starts_with(&prefix_cn) {
        clean = clean[prefix_cn.len()..].trim();
    } else if clean.to_ascii_uppercase().starts_with(&prefix_colon) {
        clean = clean[prefix_colon.len()..].trim();
    } else if clean.to_ascii_uppercase().starts_with(&prefix_space) {
        clean = clean[prefix_space.len()..].trim();
    }
    format!("{key}. {clean}")
}

fn strip_option_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((prefix, rest)) = trimmed.split_once(['.', '、', ':', ' ']) {
        if prefix.len() == 1 && prefix.chars().next().unwrap_or(' ').is_ascii_alphabetic() {
            return rest.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn init_manual_exercise_modal(ui: &MainWindow, st: &GuiState) {
    ui.set_exercise_modal_tab(1);
    ui.set_edit_q_is_editing(false);
    ui.set_edit_q_original_num(0);

    let mat_ord = if st.active_material_ordinal > 0 {
        st.active_material_ordinal
    } else {
        1
    };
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

fn refresh_exercise_ui(ui: &MainWindow, st: &GuiState) {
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
            let is_current = st.active_question_num == Some(q.num);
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
                is_current,
            }
        })
        .collect();

    ui.set_current_exercises(ModelRc::new(VecModel::from(rows)));
}

fn select_chapter_row(ui: &MainWindow, st: &mut GuiState, idx: i32) {
    if idx < 0 {
        return;
    }
    st.manual_exercise_sync_mat = None;
    ui.set_current(idx);
    if let Some((a, b)) = st.range(idx as usize) {
        apply_range(st, ui, a, b);
        update_exercise_sync(ui, st, a);
    }
}

fn handle_pick_exercise_file(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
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

fn handle_select_ocr_paper(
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

fn cancel_pdf_bg(st: &mut GuiState) {
    if let Some(cancel) = st.pdf_bg_cancel.take() {
        cancel.store(true, Ordering::Relaxed);
    }
}

fn handle_pdf_event(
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

fn handle_submit_exercise_import(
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

fn finish_exercise_import(
    ui: &MainWindow,
    state: &Rc<RefCell<GuiState>>,
    store: &Rc<RefCell<Store>>,
    req_id: u64,
    media_id: Option<i64>,
    outcome: Option<crate::tianjin_merge::ImportOutcome>,
) {
    {
        let st = state.borrow();
        if st.ocr_req_gen != req_id || st.media_id != media_id {
            return;
        }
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

fn update_exercise_sync(ui: &MainWindow, st: &mut GuiState, pos_ms: u64) {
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

fn step_exercise_material(ui: &MainWindow, st: &mut GuiState, dir: i32) {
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

fn seek_to_question(ui: &MainWindow, st: &mut GuiState, num: i32) {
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
        match Engine::new_at(path, ms) {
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

fn export_subtitles_dialog(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, ext: &str) {
    let (base_name, content) = {
        let st = state.borrow();
        if st.sentences.is_empty() {
            ui.set_status("无字幕数据".into());
            return;
        }
        let base = st
            .path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "subtitles".into());
        (base, format_subtitles_content(&st.sentences, ext))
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

fn format_subtitles_content(sentences: &[Sentence], ext: &str) -> String {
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

fn step_chapter(ui: &MainWindow, st: &mut GuiState, dir: i32) {
    let Some(core) = st.core.as_ref() else { return };
    if core.chapters.is_empty() {
        return;
    }
    let hidden = hidden_rows(&core.chapters, &st.collapsed_materials);
    let next = step_visible(&core.chapters, &hidden, ui.get_current(), dir);
    let Some((a, b)) = st.range(next.max(0) as usize) else {
        return;
    };
    st.manual_exercise_sync_mat = None;
    ui.set_current(next);
    if st.engine.is_none() {
        if let Some(path) = st.path.as_ref() {
            match Engine::new_at(path, a) {
                Ok(eng) => {
                    eng.set_speed(st.speed);
                    eng.set_loop(a, b, st.loop_count);
                    eng.set_stop_at(if st.auto_pause { b } else { 0 });
                    eng.play();
                    st.engine = Some(eng);
                    ui.set_playing(true);
                }
                Err(e) => ui.set_status(format!("播放失败: {e}").into()),
            }
        }
        ui.set_position(a as f32);
    } else {
        apply_range(st, ui, a, b);
    }
    update_exercise_sync(ui, st, a);
}

fn handle_transcribe_click(ui: &MainWindow, st: &mut GuiState, tx: &Sender<Msg>) {
    if let Some(cancel) = st.transcribe_cancel.as_ref() {
        cancel.store(true, Ordering::SeqCst);
        ui.set_status("正在取消转写…".into());
        return;
    }
    let Some(c) = st.core.as_ref() else {
        ui.set_status("请先切分音频".into());
        return;
    };
    if paths::find_whisper_exe().is_none() {
        ui.set_status("请先下载 whisper-cli 转写引擎".into());
        ui.set_settings_tab(0);
        ui.set_show_bench_modal(true);
        return;
    }
    if paths::default_model().is_none() {
        ui.set_status("请先下载 Whisper 语音模型".into());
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

fn handle_transcribe_done(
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
    let changed = st
        .core
        .as_ref()
        .map(|c| c.chapters != chapters)
        .unwrap_or(false);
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

fn handle_analyze_done(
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

fn fmt_srt_time(ms: u64) -> String {
    let total_s = ms / 1000;
    let h = total_s / 3600;
    let m = (total_s / 60) % 60;
    let s = total_s % 60;
    let rem = ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{rem:03}")
}

fn fmt_lrc_time(ms: u64) -> String {
    let total_s = ms / 1000;
    let m = total_s / 60;
    let s = total_s % 60;
    let cs = (ms % 1000) / 10;
    format!("[{m:02}:{s:02}.{cs:02}]")
}

/// 诊断：打印工具/模型定位结果
pub fn tool_info() -> String {
    match (paths::find_whisper_exe(), paths::default_model()) {
        (Some(e), Some(m)) => format!("whisper: {}\nmodel:   {}", e.display(), m.display()),
        (None, _) => "未找到 whisper-cli.exe".into(),
        (_, None) => "未找到 ggml 模型".into(),
    }
}

/// 在系统默认浏览器中打开指定 URL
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
#[path = "gui_tests.rs"]
mod tests;
