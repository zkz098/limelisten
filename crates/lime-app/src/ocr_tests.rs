use super::*;
use lime_core::{ExerciseMode, INTRO_TITLE};

#[test]
fn build_bgr_nchw_normalizes_and_orders_bgr() {
    let mut rgb = RgbImage::new(2, 2);
    rgb.put_pixel(0, 0, image::Rgb([255, 0, 128]));
    rgb.put_pixel(1, 0, image::Rgb([255, 0, 128]));
    rgb.put_pixel(0, 1, image::Rgb([255, 0, 128]));
    rgb.put_pixel(1, 1, image::Rgb([255, 0, 128]));
    let arr = build_bgr_nchw(
        &rgb,
        TextBox {
            x0: 0,
            y0: 0,
            x1: 2,
            y1: 2,
        },
        2,
        2,
    );
    assert_eq!(arr.len(), 3 * 2 * 2);
    assert!((arr[0] - (128.0 * 2.0 / 255.0 - 1.0)).abs() < 1e-5);
    assert!((arr[4] + 1.0).abs() < 1e-5);
    assert!((arr[8] - 1.0).abs() < 1e-5);
}

#[test]
fn real_pdf_and_audio_end_to_end_when_present() {
    let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
    let audio_path = Path::new(
        "../../听力宝典音频1-12/008 2026版高考英语听力宝典强化训练 天津版-模拟试题1 试卷A 英美.mp3",
    );
    if !pdf_path.is_file() || !audio_path.is_file() {
        return;
    }

    let pdf_bytes = std::fs::read(pdf_path).expect("read pdf");
    let ocr_text = crate::pdf_import::extract_pdf_text_with_ocr(&pdf_bytes, Some("1-2"), |_| {})
        .expect("ocr pages 1-2");
    let papers = lime_core::exercise_ocr::split_ocr_papers(&ocr_text);
    assert!(
        papers.len() >= 2,
        "expected 试卷A and 试卷B, got {}",
        papers.len()
    );

    let idx = crate::pdf_import::pick_initial_paper_index(&papers, Some(audio_path));
    assert_eq!(papers[idx].0, "模拟试题1 试卷A");

    let core = crate::cli::analyze_and_export_wav(audio_path, |_| {}).expect("analyze audio");
    let raw_mat_count = crate::tianjin_merge::count_non_intro_materials(&core.chapters);
    let parsed = crate::tianjin_merge::parse_exercises_for_mode(
        &papers[idx].1,
        raw_mat_count,
        ExerciseMode::TianjinGaokao,
    );
    assert_eq!(parsed.len(), 8, "试卷A should parse into 8 material groups");
    let total_q: usize = parsed.iter().map(|m| m.questions.len()).sum();
    assert_eq!(total_q, 15, "试卷A should have 15 questions");
    for m in &parsed {
        for q in &m.questions {
            assert_eq!(q.options.len(), 3, "Q{} options: {:?}", q.num, q.options);
        }
    }

    let merged = crate::tianjin_merge::maybe_merge_tianjin_chapters(
        &core.chapters,
        parsed.len(),
        Some(audio_path),
        ExerciseMode::TianjinGaokao,
        raw_mat_count,
    )
    .expect("should merge excess materials");
    assert_eq!(merged.merged, 4);
    let final_mats: Vec<_> = merged
        .chapters
        .iter()
        .filter(|c| c.is_material() && c.title != INTRO_TITLE)
        .collect();
    assert_eq!(final_mats.len(), 8);
}

#[test]
fn real_pdf_two_stage_catalog_and_ondemand_when_present() {
    let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
    let audio_path = Path::new(
        "../../听力宝典音频1-12/008 2026版高考英语听力宝典强化训练 天津版-模拟试题1 试卷A 英美.mp3",
    );
    if !pdf_path.is_file() || !audio_path.is_file() {
        return;
    }

    let loaded =
        crate::pdf_import::load_exercise_source(pdf_path, "", true, Some(audio_path), |_| {})
            .expect("two-stage catalog load");
    let crate::pdf_import::LoadedExerciseSource::PdfCatalog {
        entries,
        initial_idx,
        initial_text,
        ..
    } = loaded
    else {
        panic!("expected PdfCatalog for 36-page PDF");
    };

    assert_eq!(entries.len(), 24, "entries: {entries:?}");
    assert_eq!(entries[initial_idx].match_key, "模拟试题1 试卷A");
    assert_eq!(
        (
            entries[initial_idx].start_page,
            entries[initial_idx].end_page
        ),
        (0, 1)
    );
    assert_eq!(entries[22].match_key, "模拟试题12 试卷A");
    assert_eq!((entries[22].start_page, entries[22].end_page), (33, 34));

    let check_15_questions = |text: &str, label: &str| {
        let parsed =
            crate::tianjin_merge::parse_exercises_for_mode(text, 8, ExerciseMode::TianjinGaokao);
        let total_q: usize = parsed.iter().map(|m| m.questions.len()).sum();
        assert_eq!(
            total_q, 15,
            "{label} should have 15 questions, got {total_q}:\n{text}"
        );
        for m in &parsed {
            for q in &m.questions {
                assert_eq!(
                    q.options.len(),
                    3,
                    "{label} Q{} options: {:?}",
                    q.num,
                    q.options
                );
            }
        }
    };

    check_15_questions(&initial_text, "模拟试题1 试卷A");
    let paper_1b = crate::pdf_import::load_catalog_paper(pdf_path, &entries[1], |_| {})
        .expect("load 模拟试题1 试卷B");
    check_15_questions(&paper_1b, "模拟试题1 试卷B");
    let paper_12a = crate::pdf_import::load_catalog_paper(pdf_path, &entries[22], |_| {})
        .expect("load 模拟试题12 试卷A");
    check_15_questions(&paper_12a, "模拟试题12 试卷A");
}

#[test]
fn dynamic_rec_chunking_respects_ratio_and_max_batch() {
    let mk = |rec_w: u32| RecItem {
        page_idx: 0,
        row_idx: 0,
        col_idx: 0,
        bbox: TextBox {
            x0: 0,
            y0: 0,
            x1: 10,
            y1: 10,
        },
        rec_w,
    };
    let mut widths = vec![92, 92, 96, 120, 150, 180];
    widths.extend(std::iter::repeat_n(180, 15));
    let items: Vec<RecItem> = widths.into_iter().map(mk).collect();

    assert_eq!(next_rec_chunk_end(&items, 0, REC_BATCH_SIZE), 2);
    assert_eq!(next_rec_chunk_end(&items, 2, REC_BATCH_SIZE), 3);
    assert_eq!(next_rec_chunk_end(&items, 3, REC_BATCH_SIZE), 5);
    assert_eq!(
        next_rec_chunk_end(&items, 5, REC_BATCH_SIZE),
        5 + REC_BATCH_SIZE
    );
}

#[test]
fn rec_batch_align_width_preserves_short_headers_and_aligns_8px() {
    assert_eq!(rec_batch_align_width(92, true, 92), 92);
    assert_eq!(rec_batch_align_width(130, true, 120), 136);
    assert_eq!(rec_batch_align_width(130, false, 92), 136);
}

#[test]
fn argmax_f32_matches_scalar_across_lengths_ties_and_negatives() {
    let scalar = |row: &[f32]| -> (usize, f32) {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        (best_idx, best_val)
    };

    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 100] {
        let neg: Vec<f32> = (0..len).map(|i| -100.0 + (i as f32) * 0.5).collect();
        assert_eq!(preprocess::argmax_f32(&neg), scalar(&neg), "neg len={len}");

        if len > 0 {
            for pos in [0, len / 2, len - 1] {
                let mut v = vec![-5.0f32; len];
                v[pos] = 3.25;
                if pos + 3 < len {
                    v[pos + 3] = 3.25; // tie: must return earliest index
                }
                assert_eq!(
                    preprocess::argmax_f32(&v),
                    scalar(&v),
                    "tie len={len} pos={pos}"
                );
            }
        }
    }
}

#[test]
fn ocr_model_tier_and_hybrid_resolution() {
    use crate::paths::OcrModelTier;
    use crate::pdf_import::resolve_ocr_tiers_from_spec;

    assert_eq!(OcrModelTier::V6TinyRec.id(), "v6-tiny-rec");
    assert_eq!(OcrModelTier::V6Small.id(), "v6-small");
    assert_eq!(OcrModelTier::V6Medium.id(), "v6-medium");
    assert_eq!(OcrModelTier::V4Mobile.id(), "v4-mobile");
    assert_eq!(
        OcrModelTier::V6TinyRec.det_filename(),
        "PP-OCRv6_det_small.onnx"
    );
    assert_eq!(
        OcrModelTier::V6TinyRec.rec_filename(),
        "PP-OCRv6_rec_tiny.onnx"
    );
    assert_eq!(
        OcrModelTier::V6Small.det_filename(),
        "PP-OCRv6_det_small.onnx"
    );
    assert_eq!(
        OcrModelTier::V6Small.rec_filename(),
        "PP-OCRv6_rec_small.onnx"
    );
    assert_eq!(
        OcrModelTier::V6Medium.det_filename(),
        "PP-OCRv6_det_medium.onnx"
    );
    assert_eq!(
        OcrModelTier::V6Medium.rec_filename(),
        "PP-OCRv6_rec_medium.onnx"
    );

    assert_eq!(
        resolve_ocr_tiers_from_spec(Some("v4-mobile")),
        (OcrModelTier::V4Mobile, OcrModelTier::V4Mobile)
    );
    assert_eq!(
        resolve_ocr_tiers_from_spec(Some("v6-tiny")),
        (OcrModelTier::V6TinyRec, OcrModelTier::V6TinyRec)
    );
    assert_eq!(
        resolve_ocr_tiers_from_spec(Some("v6-small")),
        (OcrModelTier::V6Small, OcrModelTier::V6Small)
    );
    assert_eq!(
        resolve_ocr_tiers_from_spec(Some("v6-medium")),
        (OcrModelTier::V6Medium, OcrModelTier::V6Medium)
    );
    assert_eq!(
        resolve_ocr_tiers_from_spec(Some("hybrid")),
        (OcrModelTier::V6TinyRec, OcrModelTier::V6Medium)
    );
    assert_eq!(
        resolve_ocr_tiers_from_spec(None),
        (OcrModelTier::V6TinyRec, OcrModelTier::V6Small)
    );
}

#[test]
fn real_pdf_progressive_catalog_when_present() {
    let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
    if !pdf_path.is_file() {
        return;
    }
    let pdf_cache_dir = crate::paths::cache_dir().join("pdf_ocr");
    if let Ok(rd) = std::fs::read_dir(&pdf_cache_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("catalog_v") || s.starts_with("page_v") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    let synth_audio =
        Path::new("008 2026版高考英语听力宝典强化训练 天津版-模拟试题1 试卷A 英美.mp3");
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let t0 = std::time::Instant::now();
    let mut ttfb = None;
    let mut initial_res = None;
    let mut completed_entries = None;

    crate::pdf_import::load_exercise_source_progressive(
        pdf_path,
        "",
        true,
        Some(synth_audio),
        &cancel,
        |_| {},
        |src| {
            ttfb = Some(t0.elapsed());
            initial_res = Some(src);
        },
        |_path, entries| {
            completed_entries = Some(entries);
        },
    )
    .expect("progressive catalog load");
    let total_elapsed = t0.elapsed();

    let Some(crate::pdf_import::LoadedExerciseSource::PdfCatalog {
        entries: partial_entries,
        initial_idx,
        initial_text,
        catalog_complete,
        ..
    }) = initial_res
    else {
        panic!("expected PdfCatalog for 36-page PDF");
    };
    assert!(!catalog_complete, "expected early-stop partial catalog");
    assert_eq!(initial_idx, 0);
    assert_eq!(partial_entries[initial_idx].match_key, "模拟试题1 试卷A");

    let parsed = crate::tianjin_merge::parse_exercises_for_mode(
        &initial_text,
        8,
        ExerciseMode::TianjinGaokao,
    );
    let total_q: usize = parsed.iter().map(|m| m.questions.len()).sum();
    assert_eq!(total_q, 15, "模拟试题1 试卷A should have 15 questions");
    for m in &parsed {
        for q in &m.questions {
            assert_eq!(q.options.len(), 3, "Q{} options: {:?}", q.num, q.options);
        }
    }

    let full_entries = completed_entries.expect("expected background catalog completion");
    assert_eq!(full_entries.len(), 24, "entries: {full_entries:?}");
    assert_eq!(full_entries[0].match_key, "模拟试题1 试卷A");
    assert_eq!(full_entries[23].match_key, "模拟试题12 试卷B");
    eprintln!(
        "[bench] progressive PDF catalog: TTFB={:.3}s, full_catalog={:.3}s (partial_entries={})",
        ttfb.unwrap().as_secs_f64(),
        total_elapsed.as_secs_f64(),
        partial_entries.len()
    );
}

#[test]
#[ignore = "full 24-paper x 15-question x 3-option OCR audit against local PDF"]
fn audit_all_24_papers_when_present() {
    let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
    assert!(pdf_path.is_file(), "missing test PDF at {:?}", pdf_path);

    let pdf_cache_dir = crate::paths::cache_dir().join("pdf_ocr");
    if let Ok(rd) = std::fs::read_dir(&pdf_cache_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("catalog_v") || s.starts_with("page_v") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    let tier_label =
        std::env::var("LIMELISTEN_OCR_TIER").unwrap_or_else(|_| "default(hybrid)".to_string());
    let t0 = std::time::Instant::now();
    let loaded = crate::pdf_import::load_exercise_source(pdf_path, "", true, None, |_| {})
        .expect("full catalog load");
    let catalog_elapsed = t0.elapsed();
    let crate::pdf_import::LoadedExerciseSource::PdfCatalog { entries, .. } = loaded else {
        panic!("[{tier_label}] expected PdfCatalog for 36-page PDF");
    };
    assert_eq!(
        entries.len(),
        24,
        "[{tier_label}] expected 24 catalog entries, got {}",
        entries.len()
    );

    let t_body = std::time::Instant::now();
    let mut failures = Vec::new();
    let mut ok_papers = 0usize;
    let mut total_questions = 0usize;
    let mut total_options = 0usize;
    for entry in &entries {
        let text = match crate::pdf_import::load_catalog_paper(pdf_path, entry, |_| {}) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{}: load error {e}", entry.match_key));
                continue;
            }
        };
        let parsed =
            crate::tianjin_merge::parse_exercises_for_mode(&text, 8, ExerciseMode::TianjinGaokao);
        let q_count: usize = parsed.iter().map(|m| m.questions.len()).sum();
        let mut opt_count = 0usize;
        let mut bad_qs = Vec::new();
        for m in &parsed {
            for q in &m.questions {
                opt_count += q.options.len();
                if q.options.len() != 3 || q.options.iter().any(|o| o.trim().is_empty()) {
                    bad_qs.push(format!(
                        "Q{}(opts={}, {:?})",
                        q.num,
                        q.options.len(),
                        q.options
                    ));
                }
            }
        }
        total_questions += q_count;
        total_options += opt_count;
        if q_count == 15 && bad_qs.is_empty() {
            ok_papers += 1;
        } else {
            failures.push(format!(
                "{} (p.{}-{}): qs={q_count}/15 bad={bad_qs:?}",
                entry.match_key, entry.start_page, entry.end_page
            ));
        }
    }
    let body_elapsed = t_body.elapsed();
    eprintln!(
        "[audit:{tier_label}] catalog={:.3}s body_24={:.3}s ok={ok_papers}/24 qs={total_questions}/360 opts={total_options}/1080 failures={}",
        catalog_elapsed.as_secs_f64(),
        body_elapsed.as_secs_f64(),
        failures.len()
    );
    for f in &failures {
        eprintln!("[audit:{tier_label} FAIL] {f}");
    }
    assert!(
        failures.is_empty(),
        "[{tier_label}] {} paper(s) failed audit:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "detailed OCR stage breakdown and 36-page batch benchmark against local PDF"]
fn bench_ocr_pipeline_breakdown_when_present() {
    use std::time::Instant;

    let pdf_path = Path::new("../../听力宝典题目1-12.pdf");
    assert!(pdf_path.is_file(), "missing test PDF at {:?}", pdf_path);

    let clear_cache = || {
        let dir = crate::paths::cache_dir().join("pdf_ocr");
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let s = entry.file_name().to_string_lossy().to_string();
                if s.starts_with("catalog_v") || s.starts_with("page_v") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    };

    let pdf_bytes = std::fs::read(pdf_path).expect("read pdf");
    let spans = lime_core::pdf::extract_pdf_jpeg_spans(&pdf_bytes).expect("extract spans");
    assert!(spans.len() >= 8, "expected >= 8 pages, got {}", spans.len());

    let tier = crate::paths::OcrModelTier::V6Small;
    let t_load = Instant::now();
    let mut engine = OcrEngine::load_or_download_tier(tier, |_| {}).expect("load ocr");
    let load_s = t_load.elapsed().as_secs_f64();

    // 1) Single-worker breakdown on first 8 pages (body mode)
    let first8: Vec<&[u8]> = spans[..8]
        .iter()
        .map(|sp| &pdf_bytes[sp.range.clone()])
        .collect();
    let t_dec = Instant::now();
    let mut rgbs = Vec::with_capacity(8);
    for &b in &first8 {
        rgbs.push(preprocess::decode_jpeg_rgb(b).expect("decode jpeg"));
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let refs: Vec<&RgbImage> = rgbs.iter().collect();

    let t_det = Instant::now();
    let mut all_rows = Vec::with_capacity(8);
    let mut total_boxes = 0usize;
    for r in &refs {
        let boxes = engine
            .primary
            .detect_boxes_with_max_side(r, DET_MAX_SIDE)
            .expect("det");
        total_boxes += boxes.len();
        all_rows.push(preprocess::group_boxes_into_rows(boxes));
    }
    let det_ms = t_det.elapsed().as_secs_f64() * 1000.0;

    let t_rec_single = Instant::now();
    let mut box_count_single = 0usize;
    for (r, rows) in refs.iter().zip(all_rows.iter()) {
        let res = engine
            .primary
            .recognize_rows_across_pages(
                &[*r],
                std::slice::from_ref(rows),
                &engine.vocab,
                REC_BATCH_SIZE,
                false,
            )
            .expect("rec single");
        box_count_single += res[0].iter().map(|row| row.len()).sum::<usize>();
    }
    let rec_single_ms = t_rec_single.elapsed().as_secs_f64() * 1000.0;

    let t_rec_dyn = Instant::now();
    let _res_dyn = engine
        .primary
        .recognize_rows_across_pages(&refs, &all_rows, &engine.vocab, REC_BATCH_SIZE, true)
        .expect("rec dyn");
    let rec_dyn_ms = t_rec_dyn.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[bench:8p] load={load_s:.3}s decode={dec_ms:.1}ms det={det_ms:.1}ms ({total_boxes} boxes) rec_single_fixed={rec_single_ms:.1}ms ({box_count_single} boxes) rec_pooled_dyn={rec_dyn_ms:.1}ms"
    );

    // 2) Full 36-page catalog scan (matching production V6TinyRec default)
    let all_jpegs: Vec<&[u8]> = spans
        .iter()
        .map(|sp| &pdf_bytes[sp.range.clone()])
        .collect();
    let mut cat_engine =
        OcrEngine::load_or_download_tier(crate::paths::OcrModelTier::V6TinyRec, |_| {})
            .expect("load tiny rec ocr");
    let t_cat_raw = Instant::now();
    let hits = cat_engine
        .scan_headers_pipelined(&all_jpegs, |_, _| {})
        .expect("scan headers");
    let cat_raw_s = t_cat_raw.elapsed().as_secs_f64();
    let cat_entries = lime_core::exercise_ocr::build_pdf_catalog(&hits);
    eprintln!(
        "[bench:catalog_36p] raw_scan={cat_raw_s:.3}s entries={}",
        cat_entries.len()
    );
    assert_eq!(cat_entries.len(), 24);

    // 3) Full 36-page batch body OCR (load_catalog_papers_batch)
    clear_cache();
    let indexed: Vec<(usize, lime_core::exercise_ocr::PdfPaperEntry)> =
        cat_entries.iter().cloned().enumerate().collect();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let t_batch = Instant::now();
    let batch_out =
        crate::pdf_import::load_catalog_papers_batch(pdf_path, &indexed, &cancel, |_, _| {})
            .expect("batch load");
    let batch_s = t_batch.elapsed().as_secs_f64();
    let mut ok = 0usize;
    let mut qs = 0usize;
    let mut opts = 0usize;
    for (i, entry) in cat_entries.iter().enumerate() {
        let txt = batch_out
            .get(&i)
            .and_then(|r| r.as_ref().ok())
            .unwrap_or_else(|| panic!("missing paper {}", entry.match_key));
        let parsed =
            crate::tianjin_merge::parse_exercises_for_mode(txt, 8, ExerciseMode::TianjinGaokao);
        let q_c: usize = parsed.iter().map(|m| m.questions.len()).sum();
        let o_c: usize = parsed
            .iter()
            .flat_map(|m| &m.questions)
            .map(|q| q.options.len())
            .sum();
        qs += q_c;
        opts += o_c;
        if q_c == 15
            && parsed
                .iter()
                .flat_map(|m| &m.questions)
                .all(|q| q.options.len() == 3 && q.options.iter().all(|o| !o.trim().is_empty()))
        {
            ok += 1;
        }
    }
    eprintln!("[bench:batch_36p] elapsed={batch_s:.3}s ok={ok}/24 qs={qs}/360 opts={opts}/1080");
    assert_eq!(ok, 24);
    assert_eq!(qs, 360);
    assert_eq!(opts, 1080);

    // 4) Direct pipelined body OCR (no model reload / no disk cache overhead)
    let t_pipe = Instant::now();
    let _texts = engine
        .recognize_jpegs_pipelined(&all_jpegs, |_, _| {})
        .expect("pipe body");
    let pipe_s = t_pipe.elapsed().as_secs_f64();
    eprintln!("[bench:pipe_36p] elapsed={pipe_s:.3}s");
}

#[test]
fn real_pdf_10_to_18_catalog_when_present() {
    use lime_core::exercise_ocr::{match_audios_to_papers, MatchConfidence};

    let pdf_path = Path::new("../../听力宝典10-18 试题.pdf");
    if !pdf_path.is_file() {
        return;
    }

    let pdf_cache_dir = crate::paths::cache_dir().join("pdf_ocr");
    if let Ok(rd) = std::fs::read_dir(&pdf_cache_dir) {
        for entry in rd.flatten() {
            let s = entry.file_name().to_string_lossy().to_string();
            if s.starts_with("catalog_v") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (entries, total_pages) =
        crate::pdf_import::scan_pdf_catalog_for_batch(pdf_path, &cancel, |_, _| {})
            .expect("scan 10-18 catalog");
    assert_eq!(total_pages, 27);
    assert_eq!(entries.len(), 18, "entries: {entries:?}");
    assert_eq!(entries[0].match_key, "模拟试题10 试卷A");
    assert_eq!((entries[0].start_page, entries[0].end_page), (0, 1));
    assert_eq!(entries[1].match_key, "模拟试题10 试卷B");
    assert_eq!(entries[16].match_key, "模拟试题18 试卷A");
    assert_eq!(entries[17].match_key, "模拟试题18 试卷B");

    let audio_names: Vec<String> = (10..=18)
        .flat_map(|n| {
            [
                format!("模拟试题{n} 试卷A.mp3"),
                format!("模拟试题{n} 试卷B.mp3"),
            ]
        })
        .collect();
    let audio_refs: Vec<&str> = audio_names.iter().map(|s| s.as_str()).collect();
    let paper_keys: Vec<&str> = entries.iter().map(|e| e.match_key.as_str()).collect();
    let matches = match_audios_to_papers(&audio_refs, &paper_keys);
    assert_eq!(matches.len(), 18);
    for (i, m) in matches.iter().enumerate() {
        assert_eq!(m.paper_idx, Some(i), "audio {}", audio_names[i]);
        assert_eq!(
            m.confidence,
            MatchConfidence::High,
            "audio {} match={m:?}",
            audio_names[i]
        );
    }
}
