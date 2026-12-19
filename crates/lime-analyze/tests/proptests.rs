use lime_analyze::repeat::{merge_repeated_materials_with, RepeatParams};
use lime_analyze::snap::{align_words_safe, snap_by_mode, SnapMode};
use lime_analyze::{energy_envelope, AnalyzeParams, EnvelopeAccumulator, Structure};
use lime_core::{chapters_are_canonical, Chapter, ChapterLevel, ChapterSource, Sentence, Word};
use proptest::prelude::*;

fn arb_words() -> impl Strategy<Value = Vec<Word>> {
    proptest::collection::vec((0u64..120_000, 0u64..2_000, "[a-zA-Z]{1,10}"), 0..40).prop_map(
        |items| {
            items
                .into_iter()
                .map(|(start_ms, dur, text)| Word {
                    start_ms,
                    end_ms: start_ms.saturating_add(dur),
                    text,
                })
                .collect()
        },
    )
}

fn arb_structure() -> impl Strategy<Value = Structure> {
    proptest::collection::vec((100u64..5_000, 100u64..5_000), 0..16).prop_map(|spans| {
        let mut t = 0u64;
        let mut speech = Vec::with_capacity(spans.len());
        for (gap, len) in spans {
            t = t.saturating_add(gap);
            let end = t.saturating_add(len);
            speech.push((t, end));
            t = end;
        }
        Structure {
            speech,
            gaps: Vec::new(),
            duration_ms: t.saturating_add(1_000),
            has_digital_silence: true,
        }
    })
}

fn arb_materials_and_sentences() -> impl Strategy<Value = (Vec<Chapter>, Vec<Sentence>)> {
    (
        proptest::collection::vec((1_000u64..15_000, any::<bool>()), 1..10),
        proptest::collection::vec(proptest::collection::vec("[a-z]{3,8}", 2..15), 1..10),
    )
        .prop_map(|(mat_specs, vocab_bags)| {
            let mut t = 0u64;
            let mut chapters = Vec::new();
            let mut sentences = Vec::new();
            for (idx, (dur, locked)) in mat_specs.into_iter().enumerate() {
                let start = t;
                let end = t.saturating_add(dur);
                t = end.saturating_add(500);
                chapters.push(Chapter {
                    seq: idx as u32,
                    level: ChapterLevel::Material,
                    parent: None,
                    ordinal: (idx + 1) as u32,
                    start_ms: start,
                    end_ms: end,
                    title: format!("材料 {}", idx + 1),
                    source: ChapterSource::Structure,
                    confidence: 0.9,
                    locked,
                });
                let bag = &vocab_bags[idx % vocab_bags.len()];
                let text = bag.join(" ");
                sentences.push(Sentence {
                    start_ms: start,
                    end_ms: end,
                    text,
                    words: Vec::new(),
                    chapter: None,
                });
            }
            (chapters, sentences)
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn align_words_safe_is_monotonic_and_preserves_len(
        words in arb_words(),
        structure in arb_structure(),
    ) {
        let aligned = align_words_safe(&words, &structure);
        prop_assert_eq!(aligned.len(), words.len());
        for pair in aligned.windows(2) {
            prop_assert!(pair[0].start_ms <= pair[1].start_ms);
        }
    }

    #[test]
    fn snap_by_mode_never_panics_and_preserves_len(
        words in arb_words(),
        structure in arb_structure(),
        mode in prop_oneof![
            Just(SnapMode::Ratio),
            Just(SnapMode::Index),
            Just(SnapMode::Affine),
            Just(SnapMode::Landmark),
            Just(SnapMode::Off),
        ],
    ) {
        let snapped = snap_by_mode(&words, &structure, mode);
        prop_assert_eq!(snapped.len(), words.len());
    }

    #[test]
    fn merge_repeated_materials_stays_canonical_and_shrinks_or_equal(
        (chapters, sentences) in arb_materials_and_sentences(),
    ) {
        let in_mats = chapters.iter().filter(|c| c.is_material()).count();
        let res = merge_repeated_materials_with(&chapters, &sentences, &RepeatParams::default());
        prop_assert!(chapters_are_canonical(&res.chapters));
        let out_mats = res.chapters.iter().filter(|c| c.is_material()).count();
        prop_assert!(out_mats <= in_mats);
        prop_assert_eq!(in_mats - out_mats, res.merged);
    }

    #[test]
    fn envelope_streaming_matches_batch_for_arbitrary_chunks(
        samples in proptest::collection::vec(-1.0f32..=1.0f32, 0..2048),
        chunk_sizes in proptest::collection::vec(1usize..256, 1..24),
        sample_rate in prop_oneof![Just(8_000u32), Just(16_000u32), Just(44_100u32), Just(48_000u32)],
    ) {
        let params = AnalyzeParams::default();
        let batch = energy_envelope(&samples, sample_rate, &params);

        let mut acc = EnvelopeAccumulator::new(sample_rate, params.frame_ms, params.hop_ms);
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < samples.len() {
            let take = chunk_sizes[ci % chunk_sizes.len()].min(samples.len() - pos);
            acc.push(&samples[pos..pos + take]);
            pos += take;
            ci += 1;
        }
        let (streamed, _hop_ms) = acc.finish();

        prop_assert_eq!(streamed.len(), batch.len());
        for (a, b) in streamed.iter().zip(batch.iter()) {
            prop_assert!(a.is_finite() && b.is_finite());
            prop_assert!((a - b).abs() < 1e-4, "streamed={a} vs batch={b}");
        }
    }
}
