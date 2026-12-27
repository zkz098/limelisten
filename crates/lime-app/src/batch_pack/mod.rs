//! GUI 批量配对向导：导入音频文件夹 + 扫描版多套试卷 PDF → 自动/人工配对 → 导出多轨合集 `.limepack`。

mod pairing;
mod pipeline;

use crate::{cli, pdf_import, BatchPairRow, BatchPaperOption, MainWindow};
use crossbeam_channel::Sender;
use lime_audio::AudioInfo;
use lime_core::exercise_ocr::{MatchConfidence, PdfPaperEntry};
use lime_core::ExerciseMode;
use lime_store::Store;
use pairing::{rebuild_auto_pairs, recompute_confidences, sync_pairing_ui};
use pipeline::{run_export_pipeline, scan_folder_audios, TrackExportSpec};
use slint::{ModelRc, VecModel};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct BatchAudioItem {
    pub path: PathBuf,
    pub filename: String,
    pub default_title: String,
    pub info: AudioInfo,
    pub size: u64,
    pub mtime: i64,
    pub has_chapters: bool,
    pub has_subtitles: bool,
    pub has_exercises: bool,
}

#[derive(Debug, Clone)]
pub(super) struct BatchPairItem {
    audio: BatchAudioItem,
    enabled: bool,
    title: String,
    paper_idx: Option<usize>,
    base_confidence: MatchConfidence,
    confidence: MatchConfidence,
}

pub struct ExportSuccess {
    pub out_path: PathBuf,
    pub track_count: usize,
    pub exercise_track_count: usize,
    pub total_questions: usize,
    pub file_size_bytes: u64,
    pub warnings: Vec<String>,
    pub store_updated: bool,
}

pub enum BatchPackEvent {
    FolderScanned {
        gen: u64,
        dir: PathBuf,
        items: Vec<BatchAudioItem>,
    },
    PdfProgress {
        gen: u64,
        progress: f32,
        status: String,
    },
    PdfCatalogDone {
        gen: u64,
        path: PathBuf,
        result: Result<(Vec<PdfPaperEntry>, usize), String>,
    },
    PreviewLoaded {
        gen: u64,
        paper_idx: usize,
        result: Result<String, String>,
    },
    ExportProgress {
        gen: u64,
        progress: f32,
        stage: String,
        status: String,
    },
    ExportDone {
        gen: u64,
        result: Result<ExportSuccess, String>,
    },
}

#[derive(Default)]
pub struct BatchPackState {
    folder_path: Option<PathBuf>,
    include_subdirs: bool,
    audios: Vec<BatchAudioItem>,

    pdf_path: Option<PathBuf>,
    papers: Vec<PdfPaperEntry>,
    pdf_total_pages: usize,
    preview_cache: HashMap<usize, String>,

    pairs: Vec<BatchPairItem>,
    rows_model: Option<Rc<VecModel<BatchPairRow>>>,
    only_anomalies: bool,
    picker_row_index: Option<usize>,

    folder_gen: u64,
    pdf_gen: u64,
    preview_gen: u64,
    export_gen: u64,

    pdf_cancel: Option<Arc<AtomicBool>>,
    export_cancel: Option<Arc<AtomicBool>>,
    exporting: bool,
    exported_path: Option<PathBuf>,
}

impl BatchPackState {
    fn cancel_pdf(&mut self) {
        if let Some(c) = self.pdf_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn cancel_export(&mut self) {
        if let Some(c) = self.export_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
    }
}

pub fn open_modal(ui: &MainWindow, st: &mut BatchPackState) {
    ui.set_bp_error_msg("".into());
    ui.set_bp_picker_row_index(-1);
    st.picker_row_index = None;
    ui.set_bp_show_preview(false);
    if !st.exporting && ui.get_bp_step() == 2 {
        ui.set_bp_step(if st.pairs.is_empty() { 0 } else { 1 });
    }
    ui.set_show_batch_pack_modal(true);
}

pub fn close_modal(ui: &MainWindow, st: &mut BatchPackState) {
    if st.exporting {
        return;
    }
    st.cancel_pdf();
    st.picker_row_index = None;
    ui.set_bp_picker_row_index(-1);
    ui.set_bp_show_preview(false);
    ui.set_show_batch_pack_modal(false);
}

pub fn pick_folder<F>(ui: &MainWindow, st: &mut BatchPackState, store: &Store, emit: F)
where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    let Some(dir) = rfd::FileDialog::new()
        .set_title("选择听力音频文件夹")
        .pick_folder()
    else {
        return;
    };
    start_folder_scan(ui, st, store, dir, emit);
}

pub fn toggle_subdirs<F>(
    ui: &MainWindow,
    st: &mut BatchPackState,
    store: &Store,
    include_subdirs: bool,
    emit: F,
) where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    st.include_subdirs = include_subdirs;
    if let Some(dir) = st.folder_path.clone() {
        start_folder_scan(ui, st, store, dir, emit);
    }
}

fn start_folder_scan<F>(
    ui: &MainWindow,
    st: &mut BatchPackState,
    store: &Store,
    dir: PathBuf,
    emit: F,
) where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    st.folder_gen = st.folder_gen.wrapping_add(1);
    let gen = st.folder_gen;
    let recursive = st.include_subdirs;
    st.folder_path = Some(dir.clone());
    st.audios.clear();
    st.pairs.clear();

    ui.set_bp_folder_path(dir.to_string_lossy().to_string().into());
    ui.set_bp_folder_summary("正在扫描音频文件夹…".into());
    ui.set_bp_folder_scanning(true);
    ui.set_bp_audio_count(0);
    ui.set_bp_error_msg("".into());

    if ui.get_bp_pack_title().trim().is_empty() {
        if let Some(name) = dir.file_name().and_then(|s| s.to_str()) {
            ui.set_bp_pack_title(name.into());
        }
    }

    // Store 基于 Arc<redb::Database>，直接移交后台线程做零反序列化查询
    let store = store.clone();
    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let items = scan_folder_audios(&dir, recursive, &store);
        emit(BatchPackEvent::FolderScanned { gen, dir, items });
    });
}

pub fn pick_pdf<F>(ui: &MainWindow, st: &mut BatchPackState, emit: F)
where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    let Some(path) = rfd::FileDialog::new()
        .set_title("选择扫描版试题 PDF")
        .add_filter("PDF 文档 (*.pdf)", &["pdf"])
        .pick_file()
    else {
        return;
    };
    st.cancel_pdf();
    st.pdf_gen = st.pdf_gen.wrapping_add(1);
    let gen = st.pdf_gen;
    let cancel = Arc::new(AtomicBool::new(false));
    st.pdf_cancel = Some(Arc::clone(&cancel));
    st.pdf_path = Some(path.clone());
    st.papers.clear();
    st.preview_cache.clear();
    st.pdf_total_pages = 0;

    ui.set_bp_pdf_path(path.to_string_lossy().to_string().into());
    ui.set_bp_pdf_summary("正在扫描 PDF 试卷目录…".into());
    ui.set_bp_pdf_scanning(true);
    ui.set_bp_pdf_progress(0.02);
    ui.set_bp_pdf_ready(false);
    ui.set_bp_paper_count(0);
    ui.set_bp_error_msg("".into());

    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let result = pdf_import::scan_pdf_catalog_for_batch(&path, &cancel, |progress, status| {
            emit(BatchPackEvent::PdfProgress {
                gen,
                progress,
                status: status.to_string(),
            });
        });
        emit(BatchPackEvent::PdfCatalogDone { gen, path, result });
    });
}

pub fn go_to_pairing(ui: &MainWindow, st: &mut BatchPackState) {
    if st.audios.is_empty() || st.papers.is_empty() {
        return;
    }
    if st.pairs.is_empty() {
        rebuild_auto_pairs(st);
    }
    st.picker_row_index = None;
    ui.set_bp_picker_row_index(-1);
    ui.set_bp_show_preview(false);
    sync_pairing_ui(ui, st);
    ui.set_bp_step(1);
}

pub fn back_to_setup(ui: &MainWindow, st: &mut BatchPackState) {
    st.picker_row_index = None;
    ui.set_bp_picker_row_index(-1);
    ui.set_bp_show_preview(false);
    ui.set_bp_step(0);
}

pub fn toggle_only_anomalies(ui: &MainWindow, st: &mut BatchPackState, only: bool) {
    st.only_anomalies = only;
    sync_pairing_ui(ui, st);
}

pub fn run_auto_pair(ui: &MainWindow, st: &mut BatchPackState) {
    rebuild_auto_pairs(st);
    sync_pairing_ui(ui, st);
}

pub fn run_sequential_pair(ui: &MainWindow, st: &mut BatchPackState) {
    let mut paper_cursor = 0usize;
    for item in &mut st.pairs {
        if !item.enabled {
            continue;
        }
        if paper_cursor < st.papers.len() {
            item.paper_idx = Some(paper_cursor);
            item.base_confidence = MatchConfidence::High;
            paper_cursor += 1;
        } else {
            item.paper_idx = None;
            item.base_confidence = MatchConfidence::Unmatched;
        }
    }
    recompute_confidences(&mut st.pairs);
    sync_pairing_ui(ui, st);
}

pub fn toggle_row_enabled(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32) {
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    if let Some(item) = st.pairs.get_mut(idx) {
        item.enabled = !item.enabled;
        recompute_confidences(&mut st.pairs);
        sync_pairing_ui(ui, st);
    }
}

pub fn move_row(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32, delta: i32) {
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    let target = idx as isize + delta as isize;
    if target < 0 || (target as usize) >= st.pairs.len() {
        return;
    }
    st.pairs.swap(idx, target as usize);
    sync_pairing_ui(ui, st);
}

pub fn open_paper_picker(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32) {
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    let Some(row) = st.pairs.get(idx) else {
        return;
    };
    st.picker_row_index = Some(idx);

    let mut usage: HashMap<usize, i32> = HashMap::new();
    for p in &st.pairs {
        if p.enabled {
            if let Some(pi) = p.paper_idx {
                *usage.entry(pi).or_insert(0) += 1;
            }
        }
    }

    let mut options = Vec::with_capacity(st.papers.len() + 1);
    options.push(BatchPaperOption {
        paper_idx: -1,
        title: "（不绑定试题 / 仅音频）".into(),
        used_count: 0,
        selected: row.paper_idx.is_none(),
    });
    for (pi, entry) in st.papers.iter().enumerate() {
        options.push(BatchPaperOption {
            paper_idx: pi as i32,
            title: entry.title.clone().into(),
            used_count: usage.get(&pi).copied().unwrap_or(0),
            selected: row.paper_idx == Some(pi),
        });
    }

    ui.set_bp_picker_audio_title(row.title.clone().into());
    ui.set_bp_picker_options(ModelRc::new(VecModel::from(options)));
    ui.set_bp_picker_row_index(row_idx);
}

pub fn close_paper_picker(ui: &MainWindow, st: &mut BatchPackState) {
    st.picker_row_index = None;
    ui.set_bp_picker_row_index(-1);
}

pub fn select_paper(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32, paper_idx: i32) {
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    if let Some(item) = st.pairs.get_mut(idx) {
        if paper_idx < 0 {
            item.paper_idx = None;
            item.base_confidence = MatchConfidence::Unmatched;
        } else if (paper_idx as usize) < st.papers.len() {
            item.paper_idx = Some(paper_idx as usize);
            item.base_confidence = MatchConfidence::High;
        }
        recompute_confidences(&mut st.pairs);
    }
    st.picker_row_index = None;
    ui.set_bp_picker_row_index(-1);
    sync_pairing_ui(ui, st);
}

pub fn rename_row(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32, new_title: String) {
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    let trimmed = new_title.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(item) = st.pairs.get_mut(idx) {
        item.title = trimmed.to_string();
        sync_pairing_ui(ui, st);
    }
}

pub fn preview_paper<F>(ui: &MainWindow, st: &mut BatchPackState, row_idx: i32, emit: F)
where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    let Ok(idx) = usize::try_from(row_idx) else {
        return;
    };
    let Some(paper_idx) = st.pairs.get(idx).and_then(|r| r.paper_idx) else {
        return;
    };
    let Some(entry) = st.papers.get(paper_idx).cloned() else {
        return;
    };
    let Some(pdf_path) = st.pdf_path.clone() else {
        return;
    };

    ui.set_bp_preview_title(entry.title.clone().into());
    ui.set_bp_show_preview(true);

    if let Some(cached) = st.preview_cache.get(&paper_idx) {
        ui.set_bp_preview_loading(false);
        ui.set_bp_preview_text(cached.clone().into());
        return;
    }

    st.preview_gen = st.preview_gen.wrapping_add(1);
    let gen = st.preview_gen;
    ui.set_bp_preview_loading(true);
    ui.set_bp_preview_text("".into());

    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let result = pdf_import::load_catalog_paper(&pdf_path, &entry, |_| {});
        emit(BatchPackEvent::PreviewLoaded {
            gen,
            paper_idx,
            result,
        });
    });
}

pub fn close_preview(ui: &MainWindow) {
    ui.set_bp_show_preview(false);
}

pub fn start_export<F>(ui: &MainWindow, st: &mut BatchPackState, store: &Store, emit: F)
where
    F: Fn(BatchPackEvent) + Send + 'static,
{
    if st.exporting {
        return;
    }
    let Some(pdf_path) = st.pdf_path.clone() else {
        return;
    };
    let specs: Vec<TrackExportSpec> = st
        .pairs
        .iter()
        .filter(|p| p.enabled)
        .map(|p| TrackExportSpec {
            audio: p.audio.clone(),
            title: p.title.clone(),
            paper_idx: p.paper_idx,
        })
        .collect();
    if specs.is_empty() {
        return;
    }

    let raw_title = ui.get_bp_pack_title().to_string();
    let pack_title = raw_title.trim().to_string();
    let default_name = if pack_title.is_empty() {
        "合集课包.limepack".to_string()
    } else if pack_title.ends_with(".limepack") {
        pack_title.clone()
    } else {
        format!("{pack_title}.limepack")
    };

    let Some(out_path) = rfd::FileDialog::new()
        .set_title("保存合集课程包")
        .set_file_name(&default_name)
        .add_filter("LimeListen 便携课程包", &["limepack"])
        .save_file()
    else {
        return;
    };

    let mode = ExerciseMode::from_index(ui.get_bp_exercise_mode());
    let auto_analyze = ui.get_bp_auto_analyze();
    let auto_transcribe = ui.get_bp_auto_transcribe();
    let write_back_store = ui.get_bp_write_back_store();
    let papers = st.papers.clone();
    let preview_cache = st.preview_cache.clone();
    let store = store.clone();

    st.cancel_export();
    st.export_gen = st.export_gen.wrapping_add(1);
    let gen = st.export_gen;
    let cancel = Arc::new(AtomicBool::new(false));
    st.export_cancel = Some(Arc::clone(&cancel));
    st.exporting = true;
    st.exported_path = None;

    ui.set_bp_step(2);
    ui.set_bp_exporting(true);
    ui.set_bp_export_progress(0.02);
    ui.set_bp_export_stage("准备导出流水线…".into());
    ui.set_bp_export_status("正在初始化任务…".into());
    ui.set_bp_export_success(false);
    ui.set_bp_export_summary("".into());
    ui.set_bp_export_warnings("".into());

    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let result = run_export_pipeline(
            &pdf_path,
            &papers,
            &preview_cache,
            specs,
            &store,
            &out_path,
            (!pack_title.is_empty()).then_some(pack_title.as_str()),
            mode,
            auto_analyze,
            auto_transcribe,
            write_back_store,
            cancel,
            |progress, stage, status| {
                emit(BatchPackEvent::ExportProgress {
                    gen,
                    progress,
                    stage: stage.to_string(),
                    status: status.to_string(),
                });
            },
        );
        emit(BatchPackEvent::ExportDone { gen, result });
    });
}

pub fn cancel_export(ui: &MainWindow, st: &mut BatchPackState) {
    st.cancel_export();
    ui.set_bp_export_status("正在取消导出…".into());
}

pub fn take_exported_pack_path(ui: &MainWindow, st: &mut BatchPackState) -> Option<PathBuf> {
    let path = st.exported_path.clone()?;
    close_modal(ui, st);
    Some(path)
}

pub fn handle_event(
    ui: &MainWindow,
    st: &mut BatchPackState,
    _store: &Store,
    ev: BatchPackEvent,
) -> bool {
    match ev {
        BatchPackEvent::FolderScanned { gen, dir, items } => {
            on_folder_scanned(ui, st, gen, dir, items);
            false
        }
        BatchPackEvent::PdfProgress {
            gen,
            progress,
            status,
        } => {
            if gen == st.pdf_gen {
                ui.set_bp_pdf_progress(progress);
                ui.set_bp_pdf_summary(status.into());
            }
            false
        }
        BatchPackEvent::PdfCatalogDone { gen, path, result } => {
            on_pdf_catalog_done(ui, st, gen, path, result);
            false
        }
        BatchPackEvent::PreviewLoaded {
            gen,
            paper_idx,
            result,
        } => {
            on_preview_loaded(ui, st, gen, paper_idx, result);
            false
        }
        BatchPackEvent::ExportProgress {
            gen,
            progress,
            stage,
            status,
        } => {
            if gen == st.export_gen {
                ui.set_bp_export_progress(progress);
                ui.set_bp_export_stage(stage.into());
                ui.set_bp_export_status(status.into());
            }
            false
        }
        BatchPackEvent::ExportDone { gen, result } => on_export_done(ui, st, gen, result),
    }
}

fn on_folder_scanned(
    ui: &MainWindow,
    st: &mut BatchPackState,
    gen: u64,
    dir: PathBuf,
    items: Vec<BatchAudioItem>,
) {
    if gen != st.folder_gen {
        return;
    }
    ui.set_bp_folder_scanning(false);
    let total_ms: u64 = items.iter().map(|i| i.info.duration_ms).sum();
    let count = items.len();
    st.folder_path = Some(dir);
    st.audios = items;
    st.pairs.clear();
    ui.set_bp_audio_count(count as i32);
    if count == 0 {
        ui.set_bp_folder_summary("该文件夹中未找到支持的音频文件".into());
    } else {
        ui.set_bp_folder_summary(
            format!(
                "共发现 {} 条音频 · 总时长 {}（已按自然顺序排列）",
                count,
                cli::fmt_ms(total_ms)
            )
            .into(),
        );
    }
}

fn on_pdf_catalog_done(
    ui: &MainWindow,
    st: &mut BatchPackState,
    gen: u64,
    path: PathBuf,
    result: Result<(Vec<PdfPaperEntry>, usize), String>,
) {
    if gen != st.pdf_gen {
        return;
    }
    ui.set_bp_pdf_scanning(false);
    st.pdf_cancel = None;
    match result {
        Ok((entries, total_pages)) => {
            st.pdf_path = Some(path);
            st.papers = entries;
            st.pdf_total_pages = total_pages;
            st.pairs.clear();
            ui.set_bp_pdf_progress(1.0);
            ui.set_bp_pdf_ready(true);
            ui.set_bp_paper_count(st.papers.len() as i32);
            ui.set_bp_pdf_summary(
                format!(
                    "已识别 {} 套试卷 · 共 {} 页（可进入下一步自动配对）",
                    st.papers.len(),
                    total_pages
                )
                .into(),
            );
        }
        Err(err) => {
            st.papers.clear();
            ui.set_bp_pdf_ready(false);
            ui.set_bp_paper_count(0);
            ui.set_bp_pdf_summary(format!("扫描失败：{err}").into());
            ui.set_bp_error_msg(err.into());
        }
    }
}

fn on_preview_loaded(
    ui: &MainWindow,
    st: &mut BatchPackState,
    gen: u64,
    paper_idx: usize,
    result: Result<String, String>,
) {
    if gen != st.preview_gen {
        return;
    }
    ui.set_bp_preview_loading(false);
    match result {
        Ok(text) => {
            st.preview_cache.insert(paper_idx, text.clone());
            ui.set_bp_preview_text(text.into());
        }
        Err(err) => {
            ui.set_bp_preview_text(format!("预览失败：{err}").into());
        }
    }
}

fn on_export_done(
    ui: &MainWindow,
    st: &mut BatchPackState,
    gen: u64,
    result: Result<ExportSuccess, String>,
) -> bool {
    if gen != st.export_gen {
        return false;
    }
    st.exporting = false;
    st.export_cancel = None;
    ui.set_bp_exporting(false);
    match result {
        Ok(ok) => {
            let mb = ok.file_size_bytes as f64 / (1024.0 * 1024.0);
            let fname = ok
                .out_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            let summary = format!(
                "已保存至：{}\n共打包 {} 轨音频（其中 {} 轨绑定了听力试题，合计 {} 题）· 文件大小 {:.2} MB",
                ok.out_path.display(),
                ok.track_count,
                ok.exercise_track_count,
                ok.total_questions,
                mb
            );
            st.exported_path = Some(ok.out_path);
            ui.set_bp_export_progress(1.0);
            ui.set_bp_export_success(true);
            ui.set_bp_export_summary(summary.into());
            ui.set_bp_export_warnings(ok.warnings.join("\n").into());
            ui.set_status(
                format!(
                    "已导出合集课包 {}（{} 轨 · {} 题 · {:.1} MB）",
                    fname, ok.track_count, ok.total_questions, mb
                )
                .into(),
            );
            ok.store_updated
        }
        Err(err) => {
            ui.set_bp_export_success(false);
            ui.set_bp_export_summary(err.into());
            false
        }
    }
}

/// 供 `gui.rs` 构造发送闭包的小工具，减少样板代码。
pub fn make_emitter<M: Send + 'static>(
    tx: &Sender<M>,
    wrap: fn(BatchPackEvent) -> M,
) -> impl Fn(BatchPackEvent) + Send + 'static {
    let tx = tx.clone();
    move |ev| {
        let _ = tx.send(wrap(ev));
    }
}
