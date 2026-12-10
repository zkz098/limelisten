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
    assert!((arr[[0, 0, 0, 0]] - (128.0 * 2.0 / 255.0 - 1.0)).abs() < 1e-5);
    assert!((arr[[0, 1, 0, 0]] + 1.0).abs() < 1e-5);
    assert!((arr[[0, 2, 0, 0]] - 1.0).abs() < 1e-5);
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
