//! 批量配对向导的后台流水线：并行扫描音频、批量 OCR、并行切分与单事务写回。

use super::{BatchAudioItem, ExportSuccess};
use crate::{cli, pack_io, pdf_import, tianjin_merge};
use lime_core::exercise_ocr::{natural_cmp, PdfPaperEntry};
use lime_core::{
    find_matching_limed, Chapter, ExerciseMode, LimePack, LimedFile, MaterialExercise,
    PackAudioSource, PackTrackInput, Sentence,
};
use lime_store::{MediaUpsert, Store, TrackWriteBack};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) struct TrackExportSpec {
    pub audio: BatchAudioItem,
    pub title: String,
    pub paper_idx: Option<usize>,
}

struct PreparedTrack {
    audio: BatchAudioItem,
    title: String,
    paper_idx: Option<usize>,
    chapters: Vec<Chapter>,
    sentences: Vec<Sentence>,
    exercises: Vec<MaterialExercise>,
    exercises_done: bool,
    warnings: Vec<String>,
}

struct BuiltTrack {
    title: String,
    audio_path: PathBuf,
    limed: LimedFile,
}

/// 并发探测文件夹下的音频文件，返回按自然序排列的列表。
pub(super) fn scan_folder_audios(
    dir: &Path,
    recursive: bool,
    store: &Store,
) -> Vec<BatchAudioItem> {
    let store_cache = store.load_cache_flags().unwrap_or_default();
    let mut paths = Vec::new();
    collect_audio_paths(dir, recursive, &mut paths);
    paths.sort_by(|a, b| {
        let fa = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let fb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(fa, fb).then_with(|| a.cmp(b))
    });

    if paths.is_empty() {
        return Vec::new();
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let workers = cores.clamp(2, 6).min(paths.len());
    let (job_tx, job_rx) = crossbeam_channel::unbounded::<(usize, PathBuf)>();
    for (idx, p) in paths.into_iter().enumerate() {
        let _ = job_tx.send((idx, p));
    }
    drop(job_tx);

    let (res_tx, res_rx) = crossbeam_channel::unbounded::<(usize, Option<BatchAudioItem>)>();
    std::thread::scope(|s| {
        for _ in 0..workers {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            let cache_ref = &store_cache;
            s.spawn(move || {
                while let Ok((idx, p)) = rx.recv() {
                    let _ = tx.send((idx, probe_batch_audio(p, cache_ref)));
                }
            });
        }
        drop(res_tx);
        let mut results: Vec<(usize, BatchAudioItem)> = Vec::new();
        while let Ok((idx, maybe_item)) = res_rx.recv() {
            if let Some(item) = maybe_item {
                results.push((idx, item));
            }
        }
        results.sort_by_key(|(idx, _)| *idx);
        results.into_iter().map(|(_, item)| item).collect()
    })
}

fn probe_batch_audio(
    p: PathBuf,
    store_cache: &HashMap<String, (bool, bool, bool)>,
) -> Option<BatchAudioItem> {
    let info = lime_audio::probe(&p).ok()?;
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

    if !has_ch || !has_sub || !has_ex {
        if let Some((_, limed)) = find_matching_limed(&p, info.duration_ms, Some(size)) {
            has_ch |= !limed.chapters.is_empty();
            has_sub |= !limed.sentences.is_empty();
            has_ex |= !limed.exercises.is_empty();
        }
    }

    Some(BatchAudioItem {
        path: p,
        filename,
        default_title,
        info,
        size,
        mtime,
        has_chapters: has_ch,
        has_subtitles: has_sub,
        has_exercises: has_ex,
    })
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
pub(super) fn run_export_pipeline(
    pdf_path: &Path,
    papers: &[PdfPaperEntry],
    preview_cache: &HashMap<usize, String>,
    specs: Vec<TrackExportSpec>,
    store: &Store,
    out_path: &Path,
    pack_title: Option<&str>,
    mode: ExerciseMode,
    auto_analyze: bool,
    auto_transcribe: bool,
    write_back_store: bool,
    cancel: Arc<AtomicBool>,
    mut on_progress: impl FnMut(f32, &str, &str),
) -> Result<ExportSuccess, String> {
    let mut warnings = Vec::new();
    let ocr_texts = run_stage1_batch_ocr(
        pdf_path,
        papers,
        preview_cache,
        &specs,
        &cancel,
        &mut warnings,
        &mut on_progress,
    )?;

    if cancel.load(Ordering::Relaxed) {
        return Err("导出已取消".into());
    }

    let prepared = run_stage2_parallel_prepare(
        specs,
        store,
        &ocr_texts,
        mode,
        auto_analyze,
        auto_transcribe,
        &cancel,
        &mut on_progress,
    )?;

    let (built_tracks, write_back, exercise_track_count, total_questions) =
        finalize_tracks_with_asr(
            prepared,
            &ocr_texts,
            mode,
            auto_transcribe,
            write_back_store,
            &cancel,
            &mut warnings,
            &mut on_progress,
        )?;

    if cancel.load(Ordering::Relaxed) {
        return Err("导出已取消".into());
    }

    run_stage3_pack_and_writeback(
        built_tracks,
        write_back,
        store,
        out_path,
        pack_title,
        exercise_track_count,
        total_questions,
        warnings,
        &mut on_progress,
    )
}

fn run_stage1_batch_ocr(
    pdf_path: &Path,
    papers: &[PdfPaperEntry],
    preview_cache: &HashMap<usize, String>,
    specs: &[TrackExportSpec],
    cancel: &AtomicBool,
    warnings: &mut Vec<String>,
    on_progress: &mut impl FnMut(f32, &str, &str),
) -> Result<HashMap<usize, String>, String> {
    let unique_papers: Vec<usize> = specs
        .iter()
        .filter_map(|j| j.paper_idx)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut ocr_texts = HashMap::new();
    let mut to_ocr = Vec::new();
    for paper_idx in unique_papers {
        if let Some(cached) = preview_cache.get(&paper_idx) {
            ocr_texts.insert(paper_idx, cached.clone());
        } else if let Some(entry) = papers.get(paper_idx) {
            to_ocr.push((paper_idx, entry.clone()));
        }
    }

    if to_ocr.is_empty() {
        on_progress(0.40, "阶段 1/3 · OCR 识别试卷", "全部试卷已命中预览缓存");
        return Ok(ocr_texts);
    }

    let stage_label = format!("阶段 1/3 · 批量 OCR 识别（{} 套试卷）", to_ocr.len());
    on_progress(0.02, &stage_label, "正在汇总待识别页面…");
    let batch_res =
        pdf_import::load_catalog_papers_batch(pdf_path, &to_ocr, cancel, |ratio, msg| {
            on_progress((0.02 + ratio * 0.38).clamp(0.02, 0.40), &stage_label, msg);
        })?;

    for (paper_idx, entry) in to_ocr {
        match batch_res.get(&paper_idx) {
            Some(Ok(text)) => {
                ocr_texts.insert(paper_idx, text.clone());
            }
            Some(Err(e)) => {
                warnings.push(format!(
                    "试卷「{}」OCR 失败（已跳过绑定）：{e}",
                    entry.title
                ));
            }
            None => {
                warnings.push(format!("试卷「{}」未返回识别结果（已跳过）", entry.title));
            }
        }
    }
    Ok(ocr_texts)
}

#[allow(clippy::too_many_arguments)]
fn run_stage2_parallel_prepare(
    specs: Vec<TrackExportSpec>,
    store: &Store,
    ocr_texts: &HashMap<usize, String>,
    mode: ExerciseMode,
    auto_analyze: bool,
    auto_transcribe: bool,
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(f32, &str, &str),
) -> Result<Vec<PreparedTrack>, String> {
    let total = specs.len().max(1);
    if specs.is_empty() {
        return Ok(Vec::new());
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let workers = (cores / 2).clamp(2, 4).min(specs.len());
    let (job_tx, job_rx) = crossbeam_channel::unbounded::<(usize, TrackExportSpec)>();
    for (idx, spec) in specs.into_iter().enumerate() {
        let _ = job_tx.send((idx, spec));
    }
    drop(job_tx);

    let need_wav = auto_transcribe || mode == ExerciseMode::TianjinGaokao;
    let (res_tx, res_rx) = crossbeam_channel::unbounded::<(usize, PreparedTrack)>();

    std::thread::scope(|s| {
        for _ in 0..workers {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            s.spawn(move || {
                lime_asr::set_current_thread_below_normal();
                while let Ok((idx, spec)) = rx.recv() {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let prepared = prepare_single_track(
                        spec,
                        store,
                        ocr_texts,
                        mode,
                        auto_analyze,
                        auto_transcribe,
                        need_wav,
                    );
                    let _ = tx.send((idx, prepared));
                }
            });
        }
        drop(res_tx);

        let mut results = Vec::with_capacity(total);
        let mut done = 0usize;
        while let Ok((idx, item)) = res_rx.recv() {
            done += 1;
            let span = if auto_transcribe { 0.25 } else { 0.45 };
            let ratio = 0.40 + (done as f32 / total as f32) * span;
            on_progress(
                ratio,
                &format!("阶段 2/3 · 并行切分与预解析 ({done}/{total})"),
                &format!("已完成「{}」", item.title),
            );
            results.push((idx, item));
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("导出已取消".into());
        }
        results.sort_by_key(|(idx, _)| *idx);
        Ok(results.into_iter().map(|(_, item)| item).collect())
    })
}

fn prepare_single_track(
    spec: TrackExportSpec,
    store: &Store,
    ocr_texts: &HashMap<usize, String>,
    mode: ExerciseMode,
    auto_analyze: bool,
    auto_transcribe: bool,
    need_wav: bool,
) -> PreparedTrack {
    let (mut chapters, sentences, mut exercises) = preload_track_data(&spec.audio, store);
    let mut warnings = Vec::new();

    if chapters.is_empty() && (auto_analyze || auto_transcribe) {
        let res = if need_wav {
            cli::analyze_and_export_wav(&spec.audio.path, |_| {})
        } else {
            cli::analyze(&spec.audio.path, |_| {})
        };
        match res {
            Ok(core) => chapters = core.chapters,
            Err(e) => warnings.push(format!("「{}」自动切分章节失败：{e}", spec.title)),
        }
    }

    let mut exercises_done = false;
    if !auto_transcribe || !sentences.is_empty() {
        apply_exercise_merge(
            &spec.title,
            &spec.audio.path,
            spec.paper_idx,
            ocr_texts,
            mode,
            &mut chapters,
            &mut exercises,
            &mut warnings,
        );
        exercises_done = true;
    }

    PreparedTrack {
        audio: spec.audio,
        title: spec.title,
        paper_idx: spec.paper_idx,
        chapters,
        sentences,
        exercises,
        exercises_done,
        warnings,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_exercise_merge(
    title: &str,
    audio_path: &Path,
    paper_idx: Option<usize>,
    ocr_texts: &HashMap<usize, String>,
    mode: ExerciseMode,
    chapters: &mut Vec<Chapter>,
    exercises: &mut Vec<MaterialExercise>,
    warnings: &mut Vec<String>,
) {
    let Some(pi) = paper_idx else { return };
    let Some(ocr_text) = ocr_texts.get(&pi) else {
        return;
    };
    if let Some(outcome) = tianjin_merge::prepare_exercise_import(
        ocr_text,
        (!chapters.is_empty()).then_some(chapters.as_slice()),
        Some(audio_path),
        mode,
    ) {
        if let Some(merged_ch) = outcome.merged_chapters {
            *chapters = merged_ch;
        }
        if !outcome.warning.is_empty() {
            warnings.push(format!("「{title}」：{}", outcome.warning));
        }
        *exercises = outcome.parsed;
    } else {
        warnings.push(format!(
            "「{title}」未能从试卷中解析出有效题目，保留原试题状态"
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_tracks_with_asr(
    prepared: Vec<PreparedTrack>,
    ocr_texts: &HashMap<usize, String>,
    mode: ExerciseMode,
    auto_transcribe: bool,
    write_back_store: bool,
    cancel: &Arc<AtomicBool>,
    warnings: &mut Vec<String>,
    on_progress: &mut impl FnMut(f32, &str, &str),
) -> Result<(Vec<BuiltTrack>, Vec<TrackWriteBack>, usize, usize), String> {
    let total = prepared.len().max(1);
    let mut built_tracks = Vec::with_capacity(prepared.len());
    let mut write_back = Vec::new();
    let mut exercise_track_count = 0usize;
    let mut total_questions = 0usize;

    for (idx, mut item) in prepared.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("导出已取消".into());
        }
        warnings.append(&mut item.warnings);

        if item.sentences.is_empty() && auto_transcribe {
            let ratio = 0.65 + (idx as f32 / total as f32) * 0.20;
            on_progress(
                ratio,
                &format!("阶段 2/3 · ASR 转写字幕 ({}/{total})", idx + 1),
                &format!("正在转写「{}」…", item.title),
            );
            run_track_transcribe(&mut item, cancel, warnings)?;
        }

        if !item.exercises_done {
            apply_exercise_merge(
                &item.title,
                &item.audio.path,
                item.paper_idx,
                ocr_texts,
                mode,
                &mut item.chapters,
                &mut item.exercises,
                warnings,
            );
        }

        let q_count: usize = item.exercises.iter().map(|m| m.questions.len()).sum();
        if q_count > 0 {
            exercise_track_count += 1;
            total_questions += q_count;
        }

        let meta = pack_io::build_limed_meta(&item.audio.path, item.audio.info);
        let limed = LimedFile::new(meta, item.chapters.clone(), item.sentences.clone())
            .with_exercises(item.exercises.clone());

        if write_back_store {
            write_back.push(TrackWriteBack {
                media: MediaUpsert {
                    path: item.audio.path.to_string_lossy().into_owned(),
                    size: item.audio.size as i64,
                    mtime: item.audio.mtime,
                    duration_ms: item.audio.info.duration_ms as i64,
                    sample_rate: item.audio.info.sample_rate as i64,
                    channels: item.audio.info.channels as i64,
                    title: None,
                },
                chapters: item.chapters,
                sentences: item.sentences,
                exercises: item.exercises,
            });
        }

        built_tracks.push(BuiltTrack {
            title: item.title,
            audio_path: item.audio.path,
            limed,
        });
    }

    Ok((
        built_tracks,
        write_back,
        exercise_track_count,
        total_questions,
    ))
}

fn run_track_transcribe(
    item: &mut PreparedTrack,
    cancel: &Arc<AtomicBool>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let core_res = cli::analyze_and_export_wav(&item.audio.path, |_| {});
    let core = match core_res {
        Ok(c) => c,
        Err(e) => {
            warnings.push(format!("「{}」准备转写失败：{e}", item.title));
            return Ok(());
        }
    };
    if item.chapters.is_empty() {
        item.chapters = core.chapters.clone();
    }
    match cli::transcribe(&core, Arc::clone(cancel), |_, _| {}) {
        Ok(mut tr) => {
            if !item.chapters.is_empty() {
                cli::assign_sentences_to_chapters(&mut tr.sentences, &item.chapters);
            }
            item.sentences = tr.sentences;
        }
        Err(e) => {
            if cancel.load(Ordering::Relaxed) {
                return Err("导出已取消".into());
            }
            warnings.push(format!(
                "「{}」ASR 转写失败（已保留无字幕轨）：{e}",
                item.title
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_stage3_pack_and_writeback(
    built_tracks: Vec<BuiltTrack>,
    write_back: Vec<TrackWriteBack>,
    store: &Store,
    out_path: &Path,
    pack_title: Option<&str>,
    exercise_track_count: usize,
    total_questions: usize,
    mut warnings: Vec<String>,
    on_progress: &mut impl FnMut(f32, &str, &str),
) -> Result<ExportSuccess, String> {
    on_progress(
        0.88,
        "阶段 3/3 · 打包写入 .limepack",
        &format!(
            "正在将 {} 条音轨写入 {}…",
            built_tracks.len(),
            out_path.display()
        ),
    );
    let first_lw = built_tracks
        .iter()
        .find_map(|t| pack_io::find_matching_limeword(&t.audio_path));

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

    let mut store_updated = false;
    if !write_back.is_empty() {
        match store.write_back_tracks_batch(&write_back) {
            Ok(()) => store_updated = true,
            Err(e) => warnings.push(format!("写回本地媒体库失败：{e}")),
        }
    }

    let file_size_bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportSuccess {
        out_path: out_path.to_path_buf(),
        track_count: manifest.tracks.len(),
        exercise_track_count,
        total_questions,
        file_size_bytes,
        warnings,
        store_updated,
    })
}
