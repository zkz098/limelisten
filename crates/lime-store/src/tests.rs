use super::*;
use lime_core::{ChapterLevel, Word};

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
        confidence: 0.95,
        locked: false,
    }
}

fn question(seq: u32, ordinal: u32, parent: Option<usize>, start: u64, end: u64) -> Chapter {
    Chapter {
        seq,
        level: ChapterLevel::Question,
        parent,
        ordinal,
        start_ms: start,
        end_ms: end,
        title: format!("第 {ordinal} 遍"),
        source: ChapterSource::Structure,
        confidence: 0.9,
        locked: false,
    }
}

fn titles(chapters: &[Chapter]) -> Vec<String> {
    chapters.iter().map(|c| c.title.clone()).collect()
}

fn two_materials() -> Vec<Chapter> {
    vec![
        mat(0, 1, 0, 60_000, "材料 1"),
        question(1, 1, Some(0), 0, 20_000),
        question(2, 2, Some(0), 20_000, 60_000),
        mat(3, 2, 70_000, 130_000, "材料 2"),
        question(4, 1, Some(3), 70_000, 90_000),
        question(5, 2, Some(3), 90_000, 130_000),
    ]
}

fn open_with_media() -> (Store, i64) {
    let s = Store::open_in_memory().unwrap();
    let mid = s
        .upsert_media("test.mp3", 1000, 2000, 60_000, 44100, 2)
        .unwrap();
    (s, mid)
}

#[test]
fn batch_upsert_and_progress_saver() {
    let path =
        std::env::temp_dir().join(format!("lime_store_progress_{}.redb", std::process::id()));
    let _ = std::fs::remove_file(&path);

    let mid = {
        let s = Store::open(&path).unwrap();
        let items = vec![
            MediaUpsert {
                path: "a.mp3".into(),
                size: 1,
                mtime: 2,
                duration_ms: 3_000,
                sample_rate: 44_100,
                channels: 2,
                title: Some("Track A".into()),
            },
            MediaUpsert {
                path: "b.mp3".into(),
                size: 3,
                mtime: 4,
                duration_ms: 5_000,
                sample_rate: 48_000,
                channels: 1,
                title: None,
            },
        ];
        s.upsert_media_batch(&items).unwrap();
        assert_eq!(s.list_media().unwrap().len(), 2);

        // 同路径再写入是更新而不是新增
        s.upsert_media_batch(&items[..1]).unwrap();
        assert_eq!(s.list_media().unwrap().len(), 2);

        let mid = s.get_media_by_path("a.mp3").unwrap().unwrap().id;
        let saver = ProgressSaver::spawn(&s).unwrap();
        saver.save(mid, 1_234, 2);
        saver.bump_stat(mid, 1, false);
        drop(saver);
        mid
    };

    let s = Store::open(&path).unwrap();
    assert_eq!(s.get_progress(mid).unwrap(), Some((1_234, 2)));
    let list = s.list_media().unwrap();
    let a = list.iter().find(|m| m.path == "a.mp3").unwrap();
    assert_eq!(a.filename, "Track A");
    assert_eq!(a.plays, 1);
    drop(s);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_store_crud() {
    let (s, mid) = open_with_media();
    assert!(mid > 0);

    let ch = two_materials();
    s.replace_chapters(mid, &ch).unwrap();
    let loaded_ch = s.load_chapters(mid).unwrap();
    assert_eq!(loaded_ch.len(), 6);

    let sents = vec![Sentence {
        start_ms: 1000,
        end_ms: 5000,
        text: "Hello world".into(),
        words: vec![
            Word {
                start_ms: 1000,
                end_ms: 2500,
                text: "Hello".into(),
            },
            Word {
                start_ms: 2600,
                end_ms: 5000,
                text: "world".into(),
            },
        ],
        chapter: Some(0),
    }];
    s.save_sentences(mid, &sents).unwrap();
    let loaded_s = s.load_sentences(mid).unwrap();
    assert_eq!(loaded_s.len(), 1);
    assert_eq!(loaded_s[0].words.len(), 2);
    assert_eq!(loaded_s[0].words[0].text, "Hello");

    s.save_progress(mid, 3500, 1).unwrap();
    assert_eq!(s.get_progress(mid).unwrap(), Some((3500, 1)));

    s.bump_stat(mid, 1, false).unwrap();
    s.bump_stat(mid, 1, true).unwrap();
    let media_list = s.list_media().unwrap();
    assert_eq!(media_list.len(), 1);
    assert_eq!(media_list[0].plays, 1);
    assert!(media_list[0].is_analyzed);
}

#[test]
fn analysis_fingerprint_and_clear_sentences() {
    let (s, mid) = open_with_media();
    assert_eq!(s.load_analysis(mid).unwrap(), None);

    s.save_analysis(mid, "ggml-large-v3-turbo-q5_0.bin", "fp-old", "")
        .unwrap();
    assert_eq!(
        s.load_analysis(mid).unwrap(),
        Some((
            "ggml-large-v3-turbo-q5_0.bin".to_string(),
            "fp-old".to_string()
        ))
    );
    s.save_analysis(mid, "ggml-large-v3-turbo-q5_0.bin", "fp-new", "")
        .unwrap();
    assert_eq!(s.load_analysis(mid).unwrap().unwrap().1, "fp-new");

    s.replace_chapters(mid, &two_materials()).unwrap();
    let sents = vec![Sentence {
        start_ms: 0,
        end_ms: 1000,
        text: "三个月之后,我会有十分钟的时间阅读一遍".into(),
        words: vec![Word {
            start_ms: 0,
            end_ms: 1000,
            text: "三个月之后".into(),
        }],
        chapter: Some(0),
    }];
    s.save_sentences(mid, &sents).unwrap();
    assert_eq!(s.load_sentences(mid).unwrap().len(), 1);

    s.clear_sentences(mid).unwrap();
    assert!(s.load_sentences(mid).unwrap().is_empty());
    assert_eq!(s.load_chapters(mid).unwrap().len(), 6, "章节不能被顺带清掉");
}

#[test]
fn chapters_keep_material_question_order() {
    let (s, mid) = open_with_media();
    s.replace_chapters(mid, &two_materials()).unwrap();

    let loaded = s.load_chapters(mid).unwrap();
    assert_eq!(
        titles(&loaded),
        vec!["引言", "第 1 遍", "第 2 遍", "材料 1", "第 1 遍", "第 2 遍"]
    );
    assert!(lime_core::chapters_are_canonical(&loaded));
    assert_eq!(loaded[1].parent, Some(0));
    assert_eq!(loaded[4].parent, Some(3));

    let again = s.load_chapters(mid).unwrap();
    assert_eq!(again, loaded);
}

#[test]
fn update_range_targets_single_chapter() {
    let (s, mid) = open_with_media();
    s.replace_chapters(mid, &two_materials()).unwrap();

    s.update_chapter_range(mid, 4, 69_000, 92_000).unwrap();
    let loaded = s.load_chapters(mid).unwrap();
    assert_eq!(loaded[4].start_ms, 69_000);
    assert_eq!(loaded[4].end_ms, 92_000);
    assert!(loaded[4].locked);
    assert_eq!(loaded[4].source, ChapterSource::Manual);

    assert_eq!(loaded[1].start_ms, 0);
    assert_eq!(loaded[1].end_ms, 20_000);
    assert!(!loaded[1].locked);
}

#[test]
fn locked_chapter_survives_reanalysis() {
    let (s, mid) = open_with_media();
    let list = two_materials();
    s.replace_chapters(mid, &list).unwrap();
    s.update_chapter_range(mid, 4, 66_000, 92_000).unwrap();

    let mut reanalyzed = list.clone();
    reanalyzed[4].start_ms = 70_500;
    reanalyzed[4].end_ms = 90_500;
    reanalyzed[5].start_ms = 90_500;
    s.replace_chapters(mid, &reanalyzed).unwrap();

    let loaded = s.load_chapters(mid).unwrap();
    assert_eq!(loaded.len(), 6);
    assert_eq!(loaded[4].start_ms, 66_000, "人工修正必须保留");
    assert_eq!(loaded[4].end_ms, 92_000);
    assert_eq!(loaded[5].start_ms, 90_500, "其余章节跟随新分析");
    assert!(loaded[4].locked);
    assert!(lime_core::chapters_are_canonical(&loaded));
}

#[test]
fn split_and_merge_stay_inside_material() {
    let (s, mid) = open_with_media();
    s.replace_chapters(mid, &two_materials()).unwrap();

    assert!(s.split_chapter(mid, 1, 8_000).unwrap());
    let loaded = s.load_chapters(mid).unwrap();
    assert_eq!(
        titles(&loaded),
        vec![
            "引言",
            "第 1 遍",
            "第 2 遍",
            "第 3 遍",
            "材料 1",
            "第 1 遍",
            "第 2 遍"
        ]
    );
    assert_eq!(loaded[1].end_ms, 8_000);
    assert_eq!(loaded[2].start_ms, 8_000);
    assert_eq!(loaded[2].parent, Some(0));
    assert!(loaded[1].locked && loaded[2].locked);
    assert!(lime_core::chapters_are_canonical(&loaded));

    assert!(s.merge_next_chapter(mid, 1).unwrap());
    let merged = s.load_chapters(mid).unwrap();
    assert_eq!(merged.len(), 6);
    assert_eq!(merged[1].start_ms, 0);
    assert_eq!(merged[1].end_ms, 20_000);
    assert!(merged[1].locked);

    assert!(!s.merge_next_chapter(mid, 2).unwrap());
    assert!(!s.split_chapter(mid, 2, 61_000).unwrap());
    assert_eq!(s.load_chapters(mid).unwrap().len(), 6);
}

#[test]
fn test_exercise_storage() {
    use lime_core::ExerciseQuestion;

    let s = Store::open_in_memory().unwrap();
    let mid = s
        .upsert_media("test.mp3", 1000, 1000, 60000, 44100, 2)
        .unwrap();

    let exercises = vec![
        MaterialExercise::new(
            1,
            "Text 1",
            vec![
                ExerciseQuestion::new(1, "What is it?", vec!["A. One".into(), "B. Two".into()])
                    .with_answer("A")
                    .with_explanation("Detail explanation"),
                ExerciseQuestion::new(2, "Where is it?", vec!["A. Here".into(), "B. There".into()])
                    .with_answer("B"),
            ],
        ),
        MaterialExercise::new(
            2,
            "Text 2",
            vec![ExerciseQuestion::new(
                3,
                "When?",
                vec!["A. Today".into(), "B. Tomorrow".into()],
            )],
        ),
    ];

    s.save_exercises(mid, &exercises).unwrap();
    let loaded = s.load_exercises(mid).unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].material_ordinal, 1);
    assert_eq!(loaded[0].title, "Text 1");
    assert_eq!(loaded[0].questions.len(), 2);
    assert_eq!(loaded[0].questions[0].answer.as_deref(), Some("A"));
    assert_eq!(
        loaded[0].questions[0].explanation.as_deref(),
        Some("Detail explanation")
    );
    assert_eq!(loaded[1].material_ordinal, 2);
    assert_eq!(loaded[1].questions.len(), 1);

    s.delete_exercises(mid).unwrap();
    assert!(s.load_exercises(mid).unwrap().is_empty());
}

#[test]
fn merge_adjacent_materials_keeps_child_questions() {
    let (s, mid) = open_with_media();
    s.replace_chapters(mid, &two_materials()).unwrap();
    assert!(s.merge_next_chapter(mid, 0).unwrap());
    let loaded = s.load_chapters(mid).unwrap();
    assert_eq!(loaded.len(), 5);
    assert_eq!(loaded[0].level, ChapterLevel::Material);
    assert_eq!(loaded[0].end_ms, 130_000);
    assert!(loaded[1..].iter().all(|c| c.parent == Some(0)));
    assert!(lime_core::chapters_are_canonical(&loaded));
}

#[test]
fn open_recovers_from_legacy_sqlite_file() {
    let dir = std::env::temp_dir().join(format!("lime_store_sqlite_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("library.db");
    std::fs::write(&db_path, b"SQLite format 3\0legacy content").unwrap();

    let s = Store::open(&db_path).unwrap();
    let mid = s.upsert_media("a.mp3", 100, 1, 5000, 44100, 2).unwrap();
    assert!(mid > 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn relocated_media_reuses_id_when_old_path_missing() {
    let s = Store::open_in_memory().unwrap();
    let id1 = s
        .upsert_media("/nonexistent/old/lesson01.mp3", 123456, 1, 60000, 44100, 2)
        .unwrap();
    let id2 = s
        .upsert_media("/new/classroom/lesson01.mp3", 123456, 2, 60000, 44100, 2)
        .unwrap();
    assert_eq!(id1, id2);
    assert!(s
        .get_media_by_path("/new/classroom/lesson01.mp3")
        .unwrap()
        .is_some());
}

#[test]
fn write_back_batch_and_cache_flags() {
    use lime_core::ExerciseQuestion;

    let s = Store::open_in_memory().unwrap();
    let id1 = s
        .upsert_media("/nonexistent/old/lesson_a.mp3", 222, 1, 60_000, 44_100, 2)
        .unwrap();
    s.replace_chapters(id1, &two_materials()).unwrap();
    s.update_chapter_range(id1, 4, 65_000, 91_000).unwrap();

    let mut fresh_ch = two_materials();
    fresh_ch[4].start_ms = 71_000;

    let batch = vec![
        TrackWriteBack {
            media: MediaUpsert {
                path: "/moved/lesson_a.mp3".into(),
                size: 222,
                mtime: 2,
                duration_ms: 60_000,
                sample_rate: 44_100,
                channels: 2,
                title: Some("Lesson A".into()),
            },
            chapters: fresh_ch,
            sentences: vec![Sentence {
                start_ms: 0,
                end_ms: 1000,
                text: "hi".into(),
                words: vec![],
                chapter: Some(0),
            }],
            exercises: vec![MaterialExercise::new(
                1,
                "Text 1",
                vec![ExerciseQuestion::new(1, "Q1?", vec!["A. 1".into()])],
            )],
        },
        TrackWriteBack {
            media: MediaUpsert {
                path: "/moved/lesson_b.mp3".into(),
                size: 333,
                mtime: 3,
                duration_ms: 30_000,
                sample_rate: 44_100,
                channels: 2,
                title: None,
            },
            chapters: vec![],
            sentences: vec![],
            exercises: vec![],
        },
    ];
    s.write_back_tracks_batch(&batch).unwrap();

    let m1 = s.get_media_by_path("/moved/lesson_a.mp3").unwrap().unwrap();
    assert_eq!(m1.id, id1);
    let ch = s.load_chapters(id1).unwrap();
    assert_eq!(ch[4].start_ms, 65_000, "locked chapter must be preserved");
    assert!(s.has_analysis(id1).unwrap());

    let flags = s.load_cache_flags().unwrap();
    assert_eq!(flags.get("/moved/lesson_a.mp3"), Some(&(true, true, true)));
    assert_eq!(
        flags.get("/moved/lesson_b.mp3"),
        Some(&(false, false, false))
    );
}
