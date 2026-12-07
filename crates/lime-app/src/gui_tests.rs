use super::*;
use lime_core::ChapterLevel;

fn mat(seq: u32, ordinal: u32, start: u64, end: u64, title: &str) -> Chapter {
    Chapter {
        seq,
        level: ChapterLevel::Material,
        parent: None,
        ordinal,
        start_ms: start,
        end_ms: end,
        title: title.into(),
        source: ChapterSource::Structure,
        confidence: 0.9,
        locked: false,
    }
}

fn question(seq: u32, ordinal: u32, parent: usize, start: u64, end: u64) -> Chapter {
    Chapter {
        seq,
        level: ChapterLevel::Question,
        parent: Some(parent),
        ordinal,
        start_ms: start,
        end_ms: end,
        title: format!("第 {ordinal} 遍"),
        source: ChapterSource::Structure,
        confidence: 0.8,
        locked: false,
    }
}

/// 引言 + 材料 1（两道题），已过规范顺序
fn two_materials() -> Vec<Chapter> {
    normalize_chapters(&[
        mat(0, 1, 0, 60_000, "材料 1"),
        question(1, 1, 0, 0, 20_000),
        question(2, 2, 0, 20_000, 60_000),
        mat(3, 2, 70_000, 130_000, "材料 2"),
        question(4, 1, 3, 70_000, 130_000),
    ])
}

#[test]
fn intro_is_collapsed_by_default_and_hides_its_questions() {
    let chapters = two_materials();
    assert_eq!(chapters[0].title, lime_core::INTRO_TITLE);

    let collapsed = HashMap::new();
    let rows = chapter_rows_from_list(&chapters, &collapsed);
    let titles: Vec<String> = rows.iter().map(|r| r.title.to_string()).collect();
    assert_eq!(titles, vec!["引言", "材料 1", "第 1 遍"]);
    assert!(rows[0].collapsed, "引言默认折叠");
    assert!(!rows[1].collapsed, "其余材料默认展开");
    assert_eq!(
        rows.iter().map(|r| r.chapter_index).collect::<Vec<_>>(),
        vec![0, 3, 4],
        "可见行必须回传规范章节下标"
    );
    assert_eq!(
        hidden_rows(&chapters, &collapsed),
        vec![false, true, true, false, false]
    );
}

#[test]
fn expanding_intro_reveals_questions_and_nav_skips_hidden() {
    let chapters = two_materials();
    let mut expanded = HashMap::new();
    expanded.insert(chapters[0].seq, false);
    assert_eq!(chapter_rows_from_list(&chapters, &expanded).len(), 5);

    let hidden = hidden_rows(&chapters, &HashMap::new());
    assert_eq!(step_visible(&chapters, &hidden, 0, 1), 3);
    assert_eq!(step_visible(&chapters, &hidden, 3, -1), 0);
    assert_eq!(uncloak_current(&chapters, &hidden, 2), 0);
    assert_eq!(uncloak_current(&chapters, &hidden, 4), 4);
}

#[test]
fn chapters_summary_counts_intro_separately() {
    assert_eq!(chapters_summary(&two_materials()), "引言 + 1 材料 / 3 遍");
    assert_eq!(chapters_summary(&[]), "0 材料 / 0 遍");
}

#[test]
fn stale_subtitle_cache_detection() {
    let full = crate::cli::asr_fingerprint().unwrap();
    let params = crate::cli::asr_params_fingerprint().unwrap();

    assert!(subtitle_cache_stale(None, true));
    assert!(subtitle_cache_stale(Some(""), true));
    assert!(subtitle_cache_stale(Some(""), false));

    assert!(!subtitle_cache_stale(Some(&full), true));
    assert!(!subtitle_cache_stale(Some(&params), false));
    assert!(subtitle_cache_stale(Some(&params), true));

    assert!(subtitle_cache_stale(
        Some("asr-pipeline/1|ml=1|sow=1"),
        true
    ));
    assert!(subtitle_cache_stale(
        Some("asr-pipeline/1|ml=1|sow=1"),
        false
    ));
}

#[test]
fn test_exercise_modal_state_and_text_binding() {
    let ui = MainWindow::new().unwrap();
    ui.set_show_exercise_modal(true);
    assert!(ui.get_show_exercise_modal());

    ui.set_exercise_import_text("Text 1\n1. Question\nA. Opt\n答案: A".into());
    assert_eq!(
        ui.get_exercise_import_text(),
        "Text 1\n1. Question\nA. Opt\n答案: A"
    );

    ui.set_exercise_modal_tab(1);
    assert_eq!(ui.get_exercise_modal_tab(), 1);

    ui.set_edit_q_mat_ordinal_text("2".into());
    ui.set_edit_q_mat_title_text("Text 2".into());
    ui.set_edit_q_num_text("5".into());
    ui.set_edit_q_stem("What does the man want?".into());
    ui.set_edit_q_opt_a("A cup of tea".into());
    ui.set_edit_q_opt_b("A cup of coffee".into());
    ui.set_edit_q_opt_c("A glass of water".into());
    ui.set_edit_q_answer("B".into());
    ui.set_edit_q_explanation("He asked for coffee.".into());

    assert_eq!(ui.get_edit_q_mat_ordinal_text(), "2");
    assert_eq!(ui.get_edit_q_mat_title_text(), "Text 2");
    assert_eq!(ui.get_edit_q_num_text(), "5");
    assert_eq!(ui.get_edit_q_stem(), "What does the man want?");
    assert_eq!(ui.get_edit_q_opt_a(), "A cup of tea");
    assert_eq!(ui.get_edit_q_opt_b(), "A cup of coffee");
    assert_eq!(ui.get_edit_q_opt_c(), "A glass of water");
    assert_eq!(ui.get_edit_q_answer(), "B");
    assert_eq!(ui.get_edit_q_explanation(), "He asked for coffee.");

    let st = GuiState {
        active_material_ordinal: 2,
        exercises: vec![
            MaterialExercise::new(
                1,
                "Text 1",
                vec![ExerciseQuestion::new(
                    1,
                    "Q1",
                    vec!["A. 1".into(), "B. 2".into()],
                )],
            ),
            MaterialExercise::new(
                2,
                "Text 2",
                vec![ExerciseQuestion::new(
                    2,
                    "Q2",
                    vec!["A. 3".into(), "B. 4".into()],
                )],
            ),
        ],
        ..Default::default()
    };

    init_manual_exercise_modal(&ui, &st);
    assert_eq!(ui.get_exercise_modal_tab(), 1);
    assert!(!ui.get_edit_q_is_editing());
    assert_eq!(ui.get_edit_q_mat_ordinal_text(), "2");
    assert_eq!(ui.get_edit_q_mat_title_text(), "Text 2");
    assert_eq!(ui.get_edit_q_num_text(), "3");
    assert_eq!(ui.get_edit_q_stem(), "");
    assert_eq!(ui.get_edit_q_opt_a(), "");
    assert_eq!(ui.get_edit_q_opt_b(), "");
}

#[test]
fn test_exercise_pipeline_roundtrip() {
    let text = r#"
Text 1
1. What is the woman doing?
A. Driving a car.
B. Walking in the park.
C. Waiting for a bus.
答案: C
解析: 女士在车站。

Text 2
2. Where are the speakers?
A. In a library.  B. In a school.
Key: A

3. When does the class start?
A. At 8:00.  B. At 9:00.
Key: B
"#;
    let exercises = lime_core::ExerciseParser::parse(text, 2);
    assert_eq!(exercises.len(), 2);
    assert_eq!(exercises[0].material_ordinal, 1);
    assert_eq!(exercises[0].questions.len(), 1);
    assert_eq!(exercises[0].questions[0].answer.as_deref(), Some("C"));
    assert_eq!(exercises[1].material_ordinal, 2);
    assert_eq!(exercises[1].questions.len(), 2);

    let store = Store::open_in_memory().unwrap();
    let mid = store
        .upsert_media("audio.mp3", 100, 100, 10000, 44100, 2)
        .unwrap();
    store.save_exercises(mid, &exercises).unwrap();
    let loaded_from_db = store.load_exercises(mid).unwrap();
    assert_eq!(loaded_from_db, exercises);

    let meta = LimedMeta {
        audio_filename: "audio.mp3".into(),
        duration_ms: 10000,
        sample_rate: 44100,
        channels: 2,
        file_size: 100,
        created_at: 0,
        version: 1,
        generator: "test".into(),
        asr_fp: "".into(),
    };
    let limed = LimedFile::new(meta, vec![], vec![]).with_exercises(exercises);
    let encoded = limed.encode().unwrap();
    let decoded = LimedFile::decode(&encoded).unwrap();
    assert_eq!(decoded.exercises.len(), 2);
    assert_eq!(
        decoded.exercises[0].questions[0].stem,
        "What is the woman doing?"
    );
    assert_eq!(
        decoded.exercises[0].questions[0].options[2],
        "C. Waiting for a bus."
    );
    assert_eq!(
        decoded.exercises[0].questions[0].answer.as_deref(),
        Some("C")
    );
    assert!(decoded.exercises[0].questions[0]
        .explanation
        .as_ref()
        .unwrap()
        .contains("车站"));
}

#[test]
fn test_format_and_strip_option_prefix() {
    assert_eq!(format_option('A', "In a hotel"), "A. In a hotel");
    assert_eq!(format_option('A', "A. In a hotel"), "A. In a hotel");
    assert_eq!(format_option('B', "B、At the station"), "B. At the station");
    assert_eq!(format_option('C', "c: In the park"), "C. In the park");
    assert_eq!(format_option('D', "D On a plane"), "D. On a plane");

    assert_eq!(strip_option_prefix("A. In a hotel"), "In a hotel");
    assert_eq!(strip_option_prefix("B、 At the station"), "At the station");
    assert_eq!(strip_option_prefix("C: In the park"), "In the park");
    assert_eq!(strip_option_prefix("D On a plane"), "On a plane");
    assert_eq!(strip_option_prefix("Just content"), "Just content");
    assert_eq!(strip_option_prefix(""), "");
}

#[test]
fn stale_transcribe_and_analyze_results_are_ignored() {
    let store = Rc::new(RefCell::new(Store::open_in_memory().unwrap()));
    let mid = store
        .borrow()
        .upsert_media("new.mp3", 100, 100, 10000, 44100, 2)
        .unwrap();
    let mut st = GuiState {
        media_id: Some(mid),
        path: Some(PathBuf::from("new.mp3")),
        ..Default::default()
    };
    let last_sentence = Rc::new(Cell::new(usize::MAX));

    handle_transcribe_done(
        None,
        &mut st,
        &store,
        &last_sentence,
        PathBuf::from("old.mp3"),
        vec![Sentence {
            start_ms: 0,
            end_ms: 1000,
            text: "stale".into(),
            words: vec![],
            chapter: None,
        }],
        vec![],
    );
    assert!(st.sentences.is_empty(), "旧音频转写结果不应污染当前状态");
    assert!(store.borrow().load_sentences(mid).unwrap().is_empty());

    let stale_core = AnalysisCore {
        path: PathBuf::from("old.mp3"),
        info: lime_audio::AudioInfo {
            duration_ms: 5000,
            sample_rate: 44100,
            channels: 2,
        },
        structure: lime_analyze::Structure {
            speech: vec![],
            gaps: vec![],
            duration_ms: 5000,
            has_digital_silence: false,
        },
        chimes: vec![],
        chapters: two_materials(),
    };
    handle_analyze_done(None, &mut st, &store, stale_core);
    assert!(st.core.is_none(), "旧音频切分结果不应污染当前状态");
    assert!(store.borrow().load_chapters(mid).unwrap().is_empty());
}

#[test]
fn subtitle_export_formats_correctly() {
    let sents = vec![Sentence {
        start_ms: 1250,
        end_ms: 3500,
        text: " Hello world. ".into(),
        words: vec![],
        chapter: None,
    }];
    assert_eq!(
        format_subtitles_content(&sents, "srt"),
        "1\n00:00:01,250 --> 00:00:03,500\nHello world.\n\n"
    );
    assert_eq!(
        format_subtitles_content(&sents, "lrc"),
        "[00:01.25]Hello world.\n"
    );
    assert_eq!(format_subtitles_content(&sents, "txt"), "Hello world.\n");
}
