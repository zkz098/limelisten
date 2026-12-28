//! Parakeet-TDT 模型与引擎管理：VC++ 运行库检测、多文件一键下载、测速与状态展示。

use super::{GuiState, Msg};
use crate::paths;
use crate::{MainWindow, ModelBenchmarkRow};
use crossbeam_channel::Sender;
use slint::{ComponentHandle, ModelRc, VecModel};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) fn wire_bench(ui: &MainWindow, state: &Rc<RefCell<GuiState>>, tx: &Sender<Msg>) {
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_open_bench_modal(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let st = state.borrow();
            refresh_bench_models_ui(&ui, &st);
            refresh_asr_engine_ui(&ui);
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
            if let Err(msg) = lime_asr::check_vc_redist_x64() {
                refresh_asr_engine_ui(&ui);
                ui.set_bench_summary(format!("{msg} · 请先在「转写引擎」标签页安装").into());
                ui.set_settings_tab(0);
                return;
            }
            let st = state.borrow();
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
    let (file_size, actual_dir) = match found {
        Some(ref dir) => {
            let sz = paths::dir_total_bytes(dir);
            let dname = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(meta.dir_name)
                .to_string();
            (format!("{:.1} MB", sz as f64 / 1_048_576.0), dname)
        }
        None => (
            format!("~{} MB", meta.approx_size_mb),
            meta.dir_name.to_string(),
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
        filename: actual_dir.into(),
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

/// 刷新内置 Parakeet-TDT (ONNX Runtime) 引擎状态与 VC++ 2015-2022 (x64) 运行库提示。
pub(super) fn refresh_asr_engine_ui(ui: &MainWindow) {
    match lime_asr::check_vc_redist_x64() {
        Err(msg) => {
            ui.set_asr_vc_missing(true);
            ui.set_asr_ready(false);
            ui.set_asr_status(format!("{msg} · 需安装 VC_redist.x64").into());
        }
        Ok(()) => {
            ui.set_asr_vc_missing(false);
            ui.set_asr_ready(true);
            ui.set_asr_status(
                "已就绪 · 内置 ONNX Runtime CPU（INT8 量化加速，无需额外下载引擎）".into(),
            );
        }
    }
}

fn download_single_file(
    meta: &paths::ModelSpecMeta,
    file: &paths::ModelFileSpec,
    dest: &std::path::Path,
    done_bytes: u64,
    total_bytes: u64,
    tx: &Sender<Msg>,
    spec: &str,
) -> Result<(), String> {
    let tmp = dest.with_extension(format!(
        "{}.downloading",
        dest.extension().and_then(|s| s.to_str()).unwrap_or("bin")
    ));
    let _ = std::fs::remove_file(&tmp);
    let mut last_err = String::new();
    for base in [meta.primary_base_url, meta.fallback_base_url] {
        let url = format!("{base}/{}", file.filename);
        let base_prog = (done_bytes as f64 / total_bytes.max(1) as f64) as f32;
        let _ = tx.send(Msg::DownloadProgress {
            spec: spec.to_string(),
            progress: base_prog.clamp(0.02, 0.99),
            status_text: format!("下载 {}…", file.filename),
        });
        let tx_cb = tx.clone();
        let spec_owned = spec.to_string();
        let res = crate::download::curl_download(&url, &tmp, file.size_bytes, |p, _| {
            let cur = done_bytes as f64 + (p as f64 * file.size_bytes as f64);
            let overall = (cur / total_bytes.max(1) as f64).clamp(0.02, 0.99) as f32;
            let _ = tx_cb.send(Msg::DownloadProgress {
                spec: spec_owned.clone(),
                progress: overall,
                status_text: format!(
                    "{:.0}% ({:.1}/{:.1}MB)",
                    overall * 100.0,
                    cur / 1_048_576.0,
                    total_bytes as f64 / 1_048_576.0
                ),
            });
        });
        if res.is_ok() {
            if dest.exists() {
                let _ = std::fs::remove_file(dest);
            }
            std::fs::rename(&tmp, dest).map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                format!("提交 {} 失败: {e}", file.filename)
            })?;
            return Ok(());
        }
        last_err = res.unwrap_err();
        let _ = std::fs::remove_file(&tmp);
    }
    Err(format!("{} 下载失败: {last_err}", file.filename))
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
    let model_dir = paths::models_dir().join(meta.dir_name);
    if let Err(e) = std::fs::create_dir_all(&model_dir) {
        let _ = tx.send(Msg::DownloadDone {
            spec,
            success: false,
            msg: format!("创建模型目录失败: {e}"),
        });
        return;
    }

    let total_bytes = meta.total_bytes();
    let mut done_bytes = 0u64;
    for file in meta.files {
        let dest = model_dir.join(file.filename);
        if dest.is_file()
            && std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0)
                >= crate::download::min_valid_download_bytes(file.size_bytes)
        {
            done_bytes += file.size_bytes;
            continue;
        }
        if let Err(e) = download_single_file(meta, file, &dest, done_bytes, total_bytes, &tx, &spec)
        {
            let _ = tx.send(Msg::DownloadDone {
                spec,
                success: false,
                msg: format!("{} {e}", meta.name),
            });
            return;
        }
        done_bytes += file.size_bytes;
    }

    let _ = tx.send(Msg::DownloadDone {
        spec,
        success: true,
        msg: format!("{} 下载完成", meta.name),
    });
}

fn run_gui_benchmark(tx: Sender<Msg>, audio_path: Option<std::path::PathBuf>) {
    lime_asr::set_current_thread_below_normal();
    if let Err(msg) = lime_asr::check_vc_redist_x64() {
        let _ = tx.send(Msg::BenchDone {
            summary: format!("{msg}，请先安装 VC_redist.x64"),
        });
        return;
    }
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
    let threads = lime_asr::default_threads();
    let mut best_model: Option<(&'static str, f64, bool)> = None;

    for meta in paths::MODEL_SPECS {
        let Some(model_dir) = paths::find_model_by_spec(meta.spec) else {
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
        let engine = lime_asr::ParakeetTdt::new(&model_dir).with_threads(threads);
        let start = std::time::Instant::now();
        match engine.transcribe_wav(&test_wav, Arc::new(AtomicBool::new(false)), |_| {}) {
            Err(e) => {
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: format!("错误: {e}"),
                    is_recommended: false,
                });
            }
            Ok(_) => {
                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                let speedup = audio_dur_s / elapsed;
                let is_rec = speedup >= 3.0;
                let _ = tx.send(Msg::BenchModelUpdate {
                    spec: meta.spec.into(),
                    bench_status: format!("{speedup:.1}x ({elapsed:.2}s)"),
                    is_recommended: is_rec,
                });
                if is_rec && (best_model.is_none() || meta.spec == "tdt-v2-int8") {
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
