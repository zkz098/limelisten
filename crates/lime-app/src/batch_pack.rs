//! GUI 批量配对向导：导入音频文件夹 + 扫描版多套试卷 PDF → 自动/人工配对 → 导出多轨合集 `.limepack`。

use crate::{cli, pack_io, pdf_import, tianjin_merge, BatchPairRow, BatchPaperOption, MainWindow};
use crossbeam_channel::Sender;
use lime_audio::AudioInfo;
use lime_core::exercise_ocr::{
    match_audios_to_papers, natural_cmp, MatchConfidence, PdfPaperEntry,
};
use lime_core::{
    find_matching_limed, Chapter, ExerciseMode, LimePack, LimedFile, MaterialExercise,
    PackAudioSource, PackTrackInput, Sentence,
};
use lime_store::Store;
use slint::{ModelRc, VecModel};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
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
struct BatchPairItem {
    audio: BatchAudioItem,
    enabled: bool,
    title: String,
    paper_idx: Option<usize>,
    base_confidence: MatchConfidence,
    confidence: MatchConfidence,
}

pub struct WriteBackTrack {
    pub path: PathBuf,
    pub size: i64,
    pub mtime: i64,
    pub info: AudioInfo,
    pub chapters: Vec<Chapter>,
    pub sentences: Vec<Sentence>,
    pub exercises: Vec<MaterialExercise>,
}

pub struct ExportSuccess {
    pub out_path: PathBuf,
    pub track_count: usize,
    pub exercise_track_count: usize,
    pub total_questions: usize,
    pub file_size_bytes: u64,
    pub warnings: Vec<String>,
    pub write_back: Vec<WriteBackTrack>,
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

    // 预取本地库中已有路径的缓存标记，避免后台线程访问 Store
    let store_cache = build_store_cache_map(store);

    std::thread::spawn(move || {
        lime_asr::set_current_thread_below_normal();
        let items = scan_folder_audios(&dir, recursive, &store_cache);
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

struct TrackExportJob {
    audio: BatchAudioItem,
    title: String,
    paper_idx: Option<usize>,
    existing_chapters: Vec<Chapter>,
    existing_sentences: Vec<Sentence>,
    existing_exercises: Vec<MaterialExercise>,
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
    let enabled_pairs: Vec<&BatchPairItem> = st.pairs.iter().filter(|p| p.enabled).collect();
    if enabled_pairs.is_empty() {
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

    // 在 UI 线程预读 Store 已有数据，避免跨线程访问 Store
    let jobs: Vec<TrackExportJob> = enabled_pairs
        .into_iter()
        .map(|p| {
            let (ch, se, ex) = preload_track_data(&p.audio, store);
            TrackExportJob {
                audio: p.audio.clone(),
                title: p.title.clone(),
                paper_idx: p.paper_idx,
                existing_chapters: ch,
                existing_sentences: se,
                existing_exercises: ex,
            }
        })
        .collect();

    let papers = st.papers.clone();
    let preview_cache = st.preview_cache.clone();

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
            jobs,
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
    store: &Store,
    ev: BatchPackEvent,
) -> bool {
    match ev {
        BatchPackEvent::FolderScanned { gen, dir, items } => {
            if gen != st.folder_gen {
                return false;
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
            false
        }
        BatchPackEvent::PdfProgress {
            gen,
            progress,
            status,
        } => {
            if gen != st.pdf_gen {
                return false;
            }
            ui.set_bp_pdf_progress(progress);
            ui.set_bp_pdf_summary(status.into());
            false
        }
        BatchPackEvent::PdfCatalogDone { gen, path, result } => {
            if gen != st.pdf_gen {
                return false;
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
            false
        }
        BatchPackEvent::PreviewLoaded {
            gen,
            paper_idx,
            result,
        } => {
            if gen != st.preview_gen {
                return false;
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
            false
        }
        BatchPackEvent::ExportProgress {
            gen,
            progress,
            stage,
            status,
        } => {
            if gen != st.export_gen {
                return false;
            }
            ui.set_bp_export_progress(progress);
            ui.set_bp_export_stage(stage.into());
            ui.set_bp_export_status(status.into());
            false
        }
        BatchPackEvent::ExportDone { gen, result } => {
            if gen != st.export_gen {
                return false;
            }
            st.exporting = false;
            st.export_cancel = None;
            ui.set_bp_exporting(false);
            match result {
                Ok(ok) => {
                    let mut store_updated = false;
                    for wb in ok.write_back {
                        if let Ok(mid) = store.upsert_media(
                            &wb.path.to_string_lossy(),
                            wb.size,
                            wb.mtime,
                            wb.info.duration_ms as i64,
                            wb.info.sample_rate as i64,
                            wb.info.channels as i64,
                        ) {
                            if !wb.chapters.is_empty() {
                                let _ = store.replace_chapters(mid, &wb.chapters);
                            }
                            if !wb.sentences.is_empty() {
                                let _ = store.save_sentences(mid, &wb.sentences);
                            }
                            if !wb.exercises.is_empty() {
                                let _ = store.save_exercises(mid, &wb.exercises);
                            }
                            store_updated = true;
                        }
                    }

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
                    store_updated
                }
                Err(err) => {
                    ui.set_bp_export_success(false);
                    ui.set_bp_export_summary(err.into());
                    false
                }
            }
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

// ============================================================================
// 内部辅助函数
// ============================================================================

fn build_store_cache_map(store: &Store) -> HashMap<String, (bool, bool, bool)> {
    let mut map = HashMap::new();
    if let Ok(items) = store.list_media() {
        for item in items {
            let has_ch = store.has_analysis(item.id).unwrap_or(false)
                || !store.load_chapters(item.id).unwrap_or_default().is_empty();
            let has_sub = !store.load_sentences(item.id).unwrap_or_default().is_empty();
            let has_ex = !store.load_exercises(item.id).unwrap_or_default().is_empty();
            map.insert(item.path, (has_ch, has_sub, has_ex));
        }
    }
    map
}

fn scan_folder_audios(
    dir: &Path,
    recursive: bool,
    store_cache: &HashMap<String, (bool, bool, bool)>,
) -> Vec<BatchAudioItem> {
    let mut paths = Vec::new();
    collect_audio_paths(dir, recursive, &mut paths);
    paths.sort_by(|a, b| {
        let fa = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let fb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(fa, fb).then_with(|| a.cmp(b))
    });

    let mut items = Vec::with_capacity(paths.len());
    for p in paths {
        let Ok(info) = lime_audio::probe(&p) else {
            continue;
        };
        let meta = std::fs::metadata(&p).ok();
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let filename = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let default_title = p
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| filename.clone());

        let (mut has_ch, mut has_sub, mut has_ex) = store_cache
            .get(&p.to_string_lossy().to_string())
            .copied()
            .unwrap_or((false, false, false));

        if (!has_ch || !has_sub || !has_ex)
            && find_matching_limed(&p, info.duration_ms, Some(size)).is_some()
        {
            if let Some((_, limed)) = find_matching_limed(&p, info.duration_ms, Some(size)) {
                has_ch |= !limed.chapters.is_empty();
                has_sub |= !limed.sentences.is_empty();
                has_ex |= !limed.exercises.is_empty();
            }
        }

        items.push(BatchAudioItem {
            path: p,
            filename,
            default_title,
            info,
            size,
            mtime,
            has_chapters: has_ch,
            has_subtitles: has_sub,
            has_exercises: has_ex,
        });
    }
    items
}

fn collect_audio_paths(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if recursive {
                collect_audio_paths(&p, true, out);
            }
            continue;
        }
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(
            ext.as_str(),
            "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" | "opus"
        ) {
            out.push(p);
        }
    }
}

fn rebuild_auto_pairs(st: &mut BatchPackState) {
    let audio_names: Vec<&str> = st.audios.iter().map(|a| a.filename.as_str()).collect();
    let paper_keys: Vec<&str> = st.papers.iter().map(|p| p.match_key.as_str()).collect();
    let matches = match_audios_to_papers(&audio_names, &paper_keys);

    st.pairs = st
        .audios
        .iter()
        .enumerate()
        .map(|(idx, audio)| {
            let m = &matches[idx];
            BatchPairItem {
                audio: audio.clone(),
                enabled: true,
                title: audio.default_title.clone(),
                paper_idx: m.paper_idx,
                base_confidence: m.confidence,
                confidence: m.confidence,
            }
        })
        .collect();
    recompute_confidences(&mut st.pairs);
}

fn recompute_confidences(pairs: &mut [BatchPairItem]) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for p in pairs.iter() {
        if p.enabled {
            if let Some(pi) = p.paper_idx {
                *counts.entry(pi).or_insert(0) += 1;
            }
        }
    }
    for p in pairs.iter_mut() {
        p.confidence = match p.paper_idx {
            None => MatchConfidence::Unmatched,
            Some(pi) => {
                if p.enabled && counts.get(&pi).copied().unwrap_or(0) > 1 {
                    MatchConfidence::Conflict
                } else if p.base_confidence == MatchConfidence::Medium {
                    MatchConfidence::Medium
                } else {
                    MatchConfidence::High
                }
            }
        };
    }
}

fn sync_pairing_ui(ui: &MainWindow, st: &BatchPackState) {
    let mut matched = 0i32;
    let mut review = 0i32;
    let mut conflict = 0i32;
    let mut unmatched = 0i32;
    let mut enabled_count = 0i32;
    let mut enabled_with_paper = 0i32;
    let mut rows = Vec::with_capacity(st.pairs.len());

    for (idx, item) in st.pairs.iter().enumerate() {
        if item.enabled {
            enabled_count += 1;
            if item.paper_idx.is_some() {
                enabled_with_paper += 1;
            }
        }
        match item.confidence {
            MatchConfidence::High => matched += 1,
            MatchConfidence::Medium => review += 1,
            MatchConfidence::Conflict => conflict += 1,
            MatchConfidence::Unmatched => unmatched += 1,
        }

        if st.only_anomalies && item.confidence == MatchConfidence::High {
            continue;
        }

        let (conf_code, conf_label) = match item.confidence {
            MatchConfidence::High => (0, "高置信"),
            MatchConfidence::Medium => (1, "需确认"),
            MatchConfidence::Conflict => (2, "冲突"),
            MatchConfidence::Unmatched => (3, "未匹配"),
        };

        let paper_title = item
            .paper_idx
            .and_then(|pi| st.papers.get(pi))
            .map(|e| e.title.clone())
            .unwrap_or_else(|| "（不绑定试题 / 仅音频）".to_string());

        let cache_badge = match (
            item.audio.has_subtitles,
            item.audio.has_chapters,
            item.audio.has_exercises,
        ) {
            (true, _, true) => "已有字幕/章节/试题",
            (true, _, false) => "已有字幕与章节",
            (false, true, true) => "已有章节与试题",
            (false, true, false) => "已有章节缓存",
            (false, false, true) => "已有试题 · 待切分",
            (false, false, false) => "待自动切分",
        };

        rows.push(BatchPairRow {
            row_index: idx as i32,
            enabled: item.enabled,
            title: item.title.clone().into(),
            filename: item.audio.filename.clone().into(),
            duration_str: cli::fmt_ms(item.audio.info.duration_ms).into(),
            cache_badge: cache_badge.into(),
            paper_idx: item.paper_idx.map(|i| i as i32).unwrap_or(-1),
            paper_title: paper_title.into(),
            confidence: conf_code,
            confidence_label: conf_label.into(),
        });
    }

    ui.set_bp_matched_count(matched);
    ui.set_bp_review_count(review);
    ui.set_bp_conflict_count(conflict);
    ui.set_bp_unmatched_count(unmatched);
    ui.set_bp_enabled_count(enabled_count);
    ui.set_bp_enabled_with_paper_count(enabled_with_paper);
    ui.set_bp_rows(ModelRc::new(VecModel::from(rows)));
}

fn preload_track_data(
    audio: &BatchAudioItem,
    store: &Store,
) -> (Vec<Chapter>, Vec<Sentence>, Vec<MaterialExercise>) {
    let disk_limed =
        find_matching_limed(&audio.path, audio.info.duration_ms, Some(audio.size)).map(|(_, l)| l);
    let mut chapters = disk_limed
        .as_ref()
        .map(|l| l.chapters.clone())
        .unwrap_or_default();
    let mut sentences = disk_limed
        .as_ref()
        .map(|l| l.sentences.clone())
        .unwrap_or_default();
    let mut exercises = disk_limed
        .as_ref()
        .map(|l| l.exercises.clone())
        .unwrap_or_default();

    if let Ok(Some(media)) = store.get_media_by_path(&audio.path.to_string_lossy()) {
        let st_ch = store.load_chapters(media.id).unwrap_or_default();
        let st_se = store.load_sentences(media.id).unwrap_or_default();
        let st_ex = store.load_exercises(media.id).unwrap_or_default();
        if !st_ch.is_empty() {
            chapters = st_ch;
        }
        if !st_se.is_empty() {
            sentences = st_se;
        }
        if !st_ex.is_empty() {
            exercises = st_ex;
        }
    }
    (chapters, sentences, exercises)
}

#[allow(clippy::too_many_arguments)]
fn run_export_pipeline(
    pdf_path: &Path,
    papers: &[PdfPaperEntry],
    preview_cache: &HashMap<usize, String>,
    jobs: Vec<TrackExportJob>,
    out_path: &Path,
    pack_title: Option<&str>,
    mode: ExerciseMode,
    auto_analyze: bool,
    auto_transcribe: bool,
    write_back_store: bool,
    cancel: Arc<AtomicBool>,
    mut on_progress: impl FnMut(f32, &str, &str),
) -> Result<ExportSuccess, String> {
    let mut warnings: Vec<String> = Vec::new();

    // ---------------- 阶段 1：去重 OCR 识别被选中的试卷 (0% -> 40%) ----------------
    let unique_papers: Vec<usize> = jobs
        .iter()
        .filter_map(|j| j.paper_idx)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut ocr_texts: HashMap<usize, String> = HashMap::new();

    for (idx, &paper_idx) in unique_papers.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("导出已取消".into());
        }
        let Some(entry) = papers.get(paper_idx) else {
            continue;
        };
        let ratio = if unique_papers.is_empty() {
            0.4
        } else {
            (idx as f32 / unique_papers.len() as f32) * 0.4
        };
        on_progress(
            ratio.clamp(0.02, 0.40),
            &format!(
                "阶段 1/3 · OCR 识别试卷 ({}/{})",
                idx + 1,
                unique_papers.len()
            ),
            &format!("正在识别「{}」…", entry.title),
        );

        if let Some(cached) = preview_cache.get(&paper_idx) {
            ocr_texts.insert(paper_idx, cached.clone());
            continue;
        }
        match pdf_import::load_catalog_paper(pdf_path, entry, |_| {}) {
            Ok(text) => {
                ocr_texts.insert(paper_idx, text);
            }
            Err(e) => {
                warnings.push(format!(
                    "试卷「{}」OCR 失败（已跳过绑定）：{e}",
                    entry.title
                ));
            }
        }
    }

    // ---------------- 阶段 2：逐轨组装章节 / 字幕 / 试题 (40% -> 85%) ----------------
    struct BuiltTrack {
        title: String,
        audio_path: PathBuf,
        limed: LimedFile,
    }

    let total_jobs = jobs.len().max(1);
    let mut built_tracks: Vec<BuiltTrack> = Vec::with_capacity(jobs.len());
    let mut write_back: Vec<WriteBackTrack> = Vec::new();
    let mut first_lw: Option<PathBuf> = None;
    let mut exercise_track_count = 0usize;
    let mut total_questions = 0usize;

    for (idx, job) in jobs.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("导出已取消".into());
        }
        let ratio = 0.40 + (idx as f32 / total_jobs as f32) * 0.45;
        on_progress(
            ratio,
            &format!("阶段 2/3 · 处理音频与试题 ({}/{})", idx + 1, total_jobs),
            &format!("正在处理「{}」…", job.title),
        );

        if first_lw.is_none() {
            first_lw = pack_io::find_matching_limeword(&job.audio.path);
        }

        let mut chapters = job.existing_chapters;
        let mut sentences = job.existing_sentences;
        let mut exercises = job.existing_exercises;
        let mut core_opt = None;

        if chapters.is_empty() && (auto_analyze || auto_transcribe) {
            match cli::analyze(&job.audio.path, |_| {}) {
                Ok(core) => {
                    chapters = core.chapters.clone();
                    core_opt = Some(core);
                }
                Err(e) => {
                    warnings.push(format!("「{}」自动切分章节失败：{e}", job.title));
                }
            }
        }

        if sentences.is_empty() && auto_transcribe {
            let core_res = match core_opt.take() {
                Some(c) => Ok(c),
                None => cli::analyze(&job.audio.path, |_| {}),
            };
            match core_res {
                Ok(core) => {
                    if chapters.is_empty() {
                        chapters = core.chapters.clone();
                    }
                    match cli::transcribe(&core, Arc::clone(&cancel), |_, _| {}) {
                        Ok(mut tr) => {
                            if !chapters.is_empty() {
                                cli::assign_sentences_to_chapters(&mut tr.sentences, &chapters);
                            }
                            sentences = tr.sentences;
                        }
                        Err(e) => {
                            if cancel.load(Ordering::Relaxed) {
                                return Err("导出已取消".into());
                            }
                            warnings.push(format!(
                                "「{}」ASR 转写失败（已保留无字幕轨）：{e}",
                                job.title
                            ));
                        }
                    }
                }
                Err(e) => {
                    warnings.push(format!("「{}」准备转写失败：{e}", job.title));
                }
            }
        }

        if let Some(pi) = job.paper_idx {
            if let Some(ocr_text) = ocr_texts.get(&pi) {
                if let Some(outcome) = tianjin_merge::prepare_exercise_import(
                    ocr_text,
                    (!chapters.is_empty()).then_some(chapters.as_slice()),
                    Some(&job.audio.path),
                    mode,
                ) {
                    if let Some(merged_ch) = outcome.merged_chapters {
                        chapters = merged_ch;
                    }
                    if !outcome.warning.is_empty() {
                        warnings.push(format!("「{}」：{}", job.title, outcome.warning));
                    }
                    exercises = outcome.parsed;
                } else {
                    warnings.push(format!(
                        "「{}」未能从试卷中解析出有效题目，保留原试题状态",
                        job.title
                    ));
                }
            }
        }

        let q_count: usize = exercises.iter().map(|m| m.questions.len()).sum();
        if q_count > 0 {
            exercise_track_count += 1;
            total_questions += q_count;
        }

        let meta = pack_io::build_limed_meta(&job.audio.path, job.audio.info);
        let limed = LimedFile::new(meta, chapters.clone(), sentences.clone())
            .with_exercises(exercises.clone());

        if write_back_store {
            write_back.push(WriteBackTrack {
                path: job.audio.path.clone(),
                size: job.audio.size as i64,
                mtime: job.audio.mtime,
                info: job.audio.info,
                chapters,
                sentences,
                exercises,
            });
        }

        built_tracks.push(BuiltTrack {
            title: job.title,
            audio_path: job.audio.path,
            limed,
        });
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("导出已取消".into());
    }

    // ---------------- 阶段 3：流式写入多轨 .limepack (85% -> 100%) ----------------
    on_progress(
        0.88,
        "阶段 3/3 · 打包写入 .limepack",
        &format!(
            "正在将 {} 条音轨写入 {}…",
            built_tracks.len(),
            out_path.display()
        ),
    );

    let track_inputs: Vec<PackTrackInput<'_>> = built_tracks
        .iter()
        .map(|t| PackTrackInput {
            id: None,
            title: Some(t.title.clone()),
            audio: PackAudioSource::File(t.audio_path.as_path()),
            limed: &t.limed,
        })
        .collect();

    let manifest = LimePack::create_multi(out_path, pack_title, &track_inputs, first_lw.as_deref())
        .map_err(|e| format!("写入 .limepack 失败：{e}"))?;

    let file_size_bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);

    Ok(ExportSuccess {
        out_path: out_path.to_path_buf(),
        track_count: manifest.tracks.len(),
        exercise_track_count,
        total_questions,
        file_size_bytes,
        warnings,
        write_back,
    })
}
