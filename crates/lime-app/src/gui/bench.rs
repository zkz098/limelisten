//! Whisper 模型与引擎管理：测速、下载与状态展示。

use super::{GuiState, Msg};
use crate::paths;
use crate::{MainWindow, ModelBenchmarkRow, WhisperBuildRow};
use crossbeam_channel::Sender;
use slint::{ComponentHandle, ModelRc, VecModel};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::Ordering;

pub(super) fn wire_bench(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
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
            if let Some(ui) = ui_weak.upgrade() {
                ui.set_show_bench_modal(false);
            }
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
            std::thread::spawn(move || run_gui_benchmark(tx, audio_path));
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_download_model(move |spec_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let spec = spec_slint.to_string();
            if state.borrow().is_downloading.swap(true, Ordering::SeqCst) {
                ui.set_status("模型下载中…".into());
                return;
            }
            let tx = tx.clone();
            std::thread::spawn(move || run_model_download(tx, spec));
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        let tx = tx.clone();
        ui.on_download_whisper(move |id_slint| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let id = id_slint.to_string();
            if state
                .borrow()
                .is_downloading_cli
                .swap(true, Ordering::SeqCst)
            {
                ui.set_status("引擎下载中…".into());
                return;
            }
            ui.set_bench_summary(format!("正在下载 whisper-cli ({id})…").into());
            let tx = tx.clone();
            std::thread::spawn(move || run_whisper_download(tx, id));
        });
    }
}

fn get_bench_model_rows(
    downloading_spec: Option<(&str, f32, &str)>,
    bench_results: &HashMap<String, (String, bool)>,
) -> Vec<ModelBenchmarkRow> {
    paths::MODEL_SPECS
        .iter()
        .map(|meta| build_model_row(meta, downloading_spec, bench_results))
        .collect()
}

fn build_model_row(
    meta: &paths::ModelSpecMeta,
    downloading_spec: Option<(&str, f32, &str)>,
    bench_results: &HashMap<String, (String, bool)>,
) -> ModelBenchmarkRow {
    let found = paths::find_model_by_spec(meta.spec);
    let installed = found.is_some();
    let (file_size, actual_filename) = match found {
        Some(ref p) => {
            let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(meta.filename)
                .to_string();
            (format!("{:.1} MB", sz as f64 / 1_048_576.0), fname)
        }
        None => (
            format!("~{} MB", meta.approx_size_mb),
            meta.filename.to_string(),
        ),
    };
    let is_dl = downloading_spec.is_some_and(|(s, _, _)| s == meta.spec);
    let (dl_prog, dl_stat) = if is_dl {
        let (_, p, text) = downloading_spec.unwrap();
        (p, text.to_string())
    } else if installed {
        (1.0, "已就绪".to_string())
    } else {
        (0.0, "未安装".to_string())
    };
    let (b_stat, is_rec) = match bench_results.get(meta.spec) {
        Some((res_text, rec)) => (res_text.clone(), *rec),
        None if !installed => ("未安装模型".to_string(), false),
        None => ("未测速".to_string(), false),
    };
    ModelBenchmarkRow {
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
    }
}

pub(super) fn refresh_bench_models_ui(ui: &MainWindow, state: &GuiState) {
    let dl = state
        .downloading_spec
        .as_ref()
        .map(|(s, p, t)| (s.as_str(), *p, t.as_str()));
    ui.set_bench_models(ModelRc::new(VecModel::from(get_bench_model_rows(
        dl,
        &state.bench_results,
    ))));
}

fn get_whisper_build_rows(state: &GuiState) -> Vec<WhisperBuildRow> {
    paths::WHISPER_BUILDS
        .iter()
        .map(|meta| {
            let installed = paths::whisper_build_installed(meta.id);
            let is_dl = state
                .whisper_downloading
                .as_ref()
                .is_some_and(|(id, _, _)| id == meta.id);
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

pub(super) fn finish_whisper_download(
    ui: &MainWindow,
    st: &mut GuiState,
    success: bool,
    msg: String,
) {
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

pub(super) fn refresh_whisper_ui(ui: &MainWindow, state: &mut GuiState) {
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

    let mut success = false;
    let mut last_err = String::new();
    for url in [meta.primary_url, meta.fallback_url] {
        let _ = tx.send(Msg::DownloadProgress {
            spec: spec.clone(),
            progress: 0.02,
            status_text: "正在连接…".into(),
        });
        let spec_for_cb = spec.clone();
        let tx_cb = tx.clone();
        match crate::download::curl_download(url, &temp_path, meta.size_bytes, |progress, text| {
            let _ = tx_cb.send(Msg::DownloadProgress {
                spec: spec_for_cb.clone(),
                progress,
                status_text: text,
            });
        }) {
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
        match crate::download::curl_download(url, &zip_path, meta.size_bytes, |progress, text| {
            let _ = tx_cb.send(Msg::WhisperDownloadProgress {
                id: id_for_cb.clone(),
                progress,
                status_text: text,
            });
        }) {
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
    let _ = std::fs::remove_dir(&dl_dir);
    let ready = ok_extract && crate::download::whisper_runtime_complete(meta.id);
    let _ = tx.send(Msg::WhisperDownloadDone {
        id,
        success: ready,
        msg: if ready {
            format!("{} 已就绪", meta.name)
        } else {
            format!("{} 解压失败: {detail}", meta.name)
        },
    });
}

enum ModelBenchOutcome {
    Done(f64),
    Timeout,
    Failed(String),
}

fn format_bench_exit_err(status: std::process::ExitStatus) -> String {
    #[cfg(windows)]
    if let Some(code) = status.code() {
        if lime_asr::is_dll_load_error(code) {
            return "缺少 VC++ 运行库".into();
        }
    }
    format!("exit: {status}")
}

fn bench_single_gui_model(
    exe: &Path,
    model_path: &Path,
    spec: &str,
    test_wav: &Path,
    audio_dur_s: f64,
    threads: usize,
) -> ModelBenchOutcome {
    let out_base = paths::cache_dir().join(format!("gui_bench_{spec}"));
    let start = std::time::Instant::now();
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(test_wav)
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
        cmd.creation_flags(0x0800_0000 | 0x0000_4000);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ModelBenchOutcome::Failed(format!("启动失败: {e}")),
    };
    loop {
        match child.try_wait() {
            Ok(Some(st)) if st.success() => {
                return ModelBenchOutcome::Done(start.elapsed().as_secs_f64());
            }
            Ok(Some(st)) => return ModelBenchOutcome::Failed(format_bench_exit_err(st)),
            Ok(None) if start.elapsed().as_secs_f64() > audio_dur_s => {
                let _ = child.kill();
                let _ = child.wait();
                return ModelBenchOutcome::Timeout;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => return ModelBenchOutcome::Failed(e.to_string()),
        }
    }
}

fn run_gui_benchmark(tx: Sender<Msg>, audio_path: Option<std::path::PathBuf>) {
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
    let Some(exe) = paths::find_whisper_exe() else {
        let _ = tx.send(Msg::BenchDone {
            summary: "未找到 whisper-cli.exe".into(),
        });
        return;
    };
    let threads = lime_asr::default_threads();
    let mut best_model: Option<(&'static str, f64, bool)> = None;

    for meta in paths::MODEL_SPECS {
        let Some(model_path) = paths::find_model_by_spec(meta.spec) else {
            let _ = tx.send(Msg::BenchModelUpdate {
                spec: meta.spec.into(),
                bench_status: "未安装模型".into(),
                is_recommended: false,
            });
            continue;
        };
        let _ = tx.send(Msg::BenchModelUpdate {
            spec: meta.spec.into(),
            bench_status: "测速中...".into(),
            is_recommended: false,
        });
        match bench_single_gui_model(
            &exe,
            &model_path,
            meta.spec,
            &test_wav,
            audio_dur_s,
            threads,
        ) {
            ModelBenchOutcome::Timeout => {
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: "超时".into(),
                    is_recommended: false,
                });
            }
            ModelBenchOutcome::Failed(e) => {
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: format!("错误: {e}"),
                    is_recommended: false,
                });
            }
            ModelBenchOutcome::Done(elapsed) => {
                let speedup = audio_dur_s / elapsed;
                let is_rec = speedup >= 3.0;
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: format!("{speedup:.1}x ({elapsed:.2}s)"),
                    is_recommended: is_rec,
                });
                if is_rec && (best_model.is_none() || meta.spec == "turbo") {
                    best_model = Some((meta.name, speedup, true));
                } else if best_model.is_none() {
                    best_model = Some((meta.name, speedup, false));
                }
            }
        }
    }

    let summary = match best_model {
        Some((name, speedup, true)) => format!("推荐: {name} ({speedup:.1}x)"),
        Some((_, speedup, false)) => format!("最高倍速: {speedup:.1}x"),
        None => "测速未完成".to_string(),
    };
    let _ = tx.send(Msg::BenchDone { summary });
}
