use lime_core::docx::extract_docx_text;
use lime_core::exercise_ocr::{
    match_audios_to_papers, natural_cmp, normalize_ocr_exercise_text, MatchConfidence,
};
use lime_core::pdf::extract_pdf_jpeg_spans;
use lime_core::{
    chapters_are_canonical, format_pack_track_path, is_pack_or_track_path, normalize_chapters,
    split_pack_track_path, Chapter, ChapterLevel, ChapterSource, ExerciseMode, ExerciseParser,
    LimedFile, LimedMeta, Sentence, Word,
};
use proptest::prelude::*;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::Path;

fn arb_chapter() -> impl Strategy<Value = Chapter> {
    (
        any::<u32>(),
        prop_oneof![Just(ChapterLevel::Material), Just(ChapterLevel::Question)],
        proptest::option::of(0usize..12),
        0u32..50,
        0u64..1_000_000,
        0u64..60_000,
        prop_oneof![
            Just("引言".to_string()),
            Just("材料 1".to_string()),
            Just("材料 2（叮咚）".to_string()),
            Just("第 1 题".to_string()),
            Just("自定义标题".to_string()),
            "\\PC{0,16}",
        ],
        prop_oneof![
            Just(ChapterSource::Structure),
            Just(ChapterSource::Asr),
            Just(ChapterSource::Manual),
        ],
        0.0f32..=1.0f32,
        any::<bool>(),
    )
        .prop_map(
            |(seq, level, parent, ordinal, start_ms, dur, title, source, confidence, locked)| {
                Chapter {
                    seq,
                    level,
                    parent,
                    ordinal,
                    start_ms,
                    end_ms: start_ms.saturating_add(dur),
                    title,
                    source,
                    confidence,
                    locked,
                }
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn natural_cmp_is_strict_weak_order(
        a in "[a-zA-Z0-9_\\- \\u{4e00}-\\u{4e10}]{0,24}",
        b in "[a-zA-Z0-9_\\- \\u{4e00}-\\u{4e10}]{0,24}",
        c in "[a-zA-Z0-9_\\- \\u{4e00}-\\u{4e10}]{0,24}",
    ) {
        prop_assert_eq!(natural_cmp(&a, &a), Ordering::Equal);
        prop_assert_eq!(natural_cmp(&a, &b), natural_cmp(&b, &a).reverse());
        if natural_cmp(&a, &b) != Ordering::Greater && natural_cmp(&b, &c) != Ordering::Greater {
            prop_assert_ne!(natural_cmp(&a, &c), Ordering::Greater);
        }
    }

    #[test]
    fn match_audios_to_papers_preserves_invariants(
        audios in proptest::collection::vec("[a-zA-Z0-9_\\- 模拟试题卷AB第套]{0,20}", 0..12),
        papers in proptest::collection::vec("[a-zA-Z0-9_\\- 模拟试题卷AB第套]{0,20}", 0..12),
    ) {
        let a_refs: Vec<&str> = audios.iter().map(String::as_str).collect();
        let p_refs: Vec<&str> = papers.iter().map(String::as_str).collect();
        let items = match_audios_to_papers(&a_refs, &p_refs);

        prop_assert_eq!(items.len(), audios.len());
        let mut unique_papers = HashSet::new();
        for (i, item) in items.iter().enumerate() {
            prop_assert_eq!(item.audio_idx, i);
            match item.confidence {
                MatchConfidence::Unmatched => {
                    prop_assert!(item.paper_idx.is_none());
                }
                MatchConfidence::High | MatchConfidence::Medium => {
                    let pi = item.paper_idx.expect("matched item must have paper_idx");
                    prop_assert!(pi < papers.len());
                    prop_assert!(unique_papers.insert(pi), "non-conflict paper duplicated");
                }
                MatchConfidence::Conflict => {
                    let pi = item.paper_idx.expect("conflict item must have paper_idx");
                    prop_assert!(pi < papers.len());
                }
            }
        }
    }

    #[test]
    fn normalize_chapters_is_canonical_and_idempotent(
        chapters in proptest::collection::vec(arb_chapter(), 0..24),
    ) {
        let once = normalize_chapters(&chapters);
        prop_assert_eq!(once.len(), chapters.len());
        prop_assert!(chapters_are_canonical(&once));
        let twice = normalize_chapters(&once);
        prop_assert_eq!(once, twice);
    }

    #[test]
    fn exercise_parser_and_ocr_norm_never_panic(
        raw in "\\PC{0,256}",
        known_mats in 0usize..15,
        mode_idx in 0i32..4,
    ) {
        let mode = ExerciseMode::from_index(mode_idx);
        let norm = normalize_ocr_exercise_text(&raw);
        let _ = ExerciseParser::parse_with_mode(&norm, known_mats, mode);
        let _ = ExerciseParser::parse_with_mode(&raw, known_mats, mode);
    }

    #[test]
    fn pack_track_path_roundtrips(
        stem in "[a-zA-Z0-9_\\-]{1,20}",
        track_id in "[a-zA-Z0-9_\\-]{1,12}",
    ) {
        let base_str = format!("/tmp/{stem}.limepack");
        let base = Path::new(&base_str);
        let formatted = format_pack_track_path(base, &track_id);
        prop_assert!(is_pack_or_track_path(&formatted));
        let (parsed_base, parsed_id) = split_pack_track_path(&formatted);
        prop_assert_eq!(parsed_base, base);
        prop_assert_eq!(parsed_id.as_deref(), Some(track_id.as_str()));
    }

    #[test]
    fn limed_roundtrip_and_arbitrary_bytes_no_panic(
        filename in "[a-zA-Z0-9_.\\-]{1,24}",
        duration_ms in any::<u64>(),
        sample_rate in 8000u32..=96000,
        channels in 1u16..=8,
        chapters in proptest::collection::vec(arb_chapter(), 0..8),
        noise in proptest::collection::vec(any::<u8>(), 0..256),
    ) {
        let meta = LimedMeta {
            audio_filename: filename,
            duration_ms,
            sample_rate,
            channels,
            file_size: 1234,
            created_at: 0,
            version: 1,
            generator: "proptest".into(),
            asr_fp: String::new(),
        };
        let sentences = vec![Sentence {
            start_ms: 0,
            end_ms: 500,
            text: "Hello world".into(),
            words: vec![Word { start_ms: 0, end_ms: 250, text: "Hello".into() }],
            chapter: None,
        }];
        let file = LimedFile::new(meta, normalize_chapters(&chapters), sentences);
        let encoded = file.encode().expect("encode limed");
        let decoded = LimedFile::decode(&encoded).expect("decode limed");
        prop_assert_eq!(decoded.meta, file.meta);
        prop_assert_eq!(decoded.chapters, file.chapters);
        prop_assert_eq!(decoded.sentences, file.sentences);

        let _ = LimedFile::decode(&noise);
        let _ = extract_pdf_jpeg_spans(&noise);
        let _ = extract_docx_text(&noise);
    }
}
