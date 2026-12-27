use super::*;
use crate::{
    Chapter, ChapterLevel, ChapterSource, ExerciseQuestion, LimedMeta, MaterialExercise, Sentence,
    Word,
};
use std::fs::File;
use std::io::{Read, Seek};

fn sample_limed(name: &str, ex_stem: Option<&str>) -> LimedFile {
    let meta = LimedMeta {
        audio_filename: format!("{name}.mp3"),
        duration_ms: 42_000,
        sample_rate: 44_100,
        channels: 2,
        file_size: 16,
        created_at: 1_700_000_000,
        version: 1,
        generator: "limelisten-test".into(),
        asr_fp: "asr-pipeline/test".into(),
    };
    let chapters = vec![Chapter {
        seq: 0,
        level: ChapterLevel::Material,
        parent: None,
        ordinal: 1,
        start_ms: 0,
        end_ms: 42_000,
        title: format!("{name} 材料 1"),
        source: ChapterSource::Structure,
        confidence: 0.96,
        locked: false,
    }];
    let sentences = vec![Sentence {
        start_ms: 100,
        end_ms: 900,
        text: format!("Hello from {name}."),
        words: vec![Word {
            start_ms: 100,
            end_ms: 500,
            text: "Hello".into(),
        }],
        chapter: Some(0),
    }];
    let mut limed = LimedFile::new(meta, chapters, sentences);
    if let Some(stem) = ex_stem {
        limed.exercises = vec![MaterialExercise::new(
            1,
            "Text 1",
            vec![ExerciseQuestion::new(
                1,
                stem,
                vec!["A. One".into(), "B. Two".into(), "C. Three".into()],
            )],
        )];
    }
    limed
}

fn test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "limelisten_pack_{}_{}_{}",
        tag,
        std::process::id(),
        unix_now_secs()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn split_and_format_pack_track_paths() {
    let pack = PathBuf::from("/tmp/set1.limepack");
    let track_ref = format_pack_track_path(&pack, "02");
    assert_eq!(track_ref, PathBuf::from("/tmp/set1.limepack#02"));
    assert!(is_pack_or_track_path(&track_ref));
    assert_eq!(
        split_pack_track_path(&track_ref),
        (pack.clone(), Some("02".into()))
    );

    let raw_mp3 = PathBuf::from("/tmp/unit#1.mp3");
    assert!(!is_pack_or_track_path(&raw_mp3));
    assert_eq!(split_pack_track_path(&raw_mp3), (raw_mp3, None));
}

#[test]
fn create_inspect_and_slice_roundtrip() {
    let dir = test_dir("roundtrip");
    let audio_path = dir.join("lesson1.mp3");
    let audio_bytes = b"FAKE-MP3-HEADER-AND-FRAMES-0123456789abcdef".to_vec();
    std::fs::write(&audio_path, &audio_bytes).unwrap();

    let pack_path = dir.join("lesson1.limepack");
    let limed = sample_limed("lesson1", None);
    let manifest = LimePack::create(&pack_path, &audio_path, &limed, None).unwrap();
    assert_eq!(manifest.schema_version, PACK_SCHEMA_VERSION);
    assert_eq!(manifest.audio_entry, "audio/track.mp3");
    assert!(!manifest.has_limeword);
    assert!(is_pack_path(&pack_path));

    let inspected = LimePack::inspect(&pack_path).unwrap();
    assert_eq!(inspected.limed, limed);
    assert!(!inspected.audio.compressed);
    assert_eq!(inspected.audio.len, audio_bytes.len() as u64);

    let mut f = File::open(&pack_path).unwrap();
    f.seek(std::io::SeekFrom::Start(inspected.audio.offset))
        .unwrap();
    let mut slice_buf = vec![0u8; inspected.audio.len as usize];
    f.read_exact(&mut slice_buf).unwrap();
    assert_eq!(slice_buf, audio_bytes);

    let quick_slice = LimePack::inspect_audio_slice(&pack_path).unwrap();
    assert_eq!(quick_slice, inspected.audio);
    assert!(LimePack::read_limeword(&pack_path).unwrap().is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn create_with_limeword_and_update_limed_preserves_assets() {
    let dir = test_dir("update");
    let audio_path = dir.join("demo.wav");
    let audio_bytes = vec![0x55u8; 4096];
    std::fs::write(&audio_path, &audio_bytes).unwrap();

    let lw_path = dir.join("demo.limeword");
    let lw_bytes = b"LIMEWORD-MOCK-PAYLOAD".to_vec();
    std::fs::write(&lw_path, &lw_bytes).unwrap();

    let pack_path = dir.join("demo.limepack");
    let mut limed = sample_limed("demo", None);
    let manifest = LimePack::create(&pack_path, &audio_path, &limed, Some(&lw_path)).unwrap();
    assert!(manifest.has_limeword);

    limed.chapters[0].title = "修改后的材料名".into();
    LimePack::update_limed(&pack_path, &pack_path, &limed).unwrap();

    let inspected = LimePack::inspect(&pack_path).unwrap();
    assert_eq!(inspected.limed.chapters[0].title, "修改后的材料名");
    assert!(!inspected.audio.compressed);
    assert_eq!(inspected.audio.len, audio_bytes.len() as u64);
    assert_eq!(LimePack::read_limeword(&pack_path).unwrap(), Some(lw_bytes));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_track_create_inspect_slice_and_partial_update() {
    let dir = test_dir("multi");
    let a1 = dir.join("set1.mp3");
    let a2 = dir.join("set2.wav");
    let b1 = b"TRACK-ONE-AUDIO-PAYLOAD-AAAA1111".to_vec();
    let b2 = b"TRACK-TWO-AUDIO-PAYLOAD-BBBB22223333".to_vec();
    std::fs::write(&a1, &b1).unwrap();
    std::fs::write(&a2, &b2).unwrap();

    let l1 = sample_limed("set1", Some("Where is the speaker?"));
    let mut l2 = sample_limed("set2", Some("What does the woman want?"));

    let pack_path = dir.join("bundle.limepack");
    let inputs = vec![
        PackTrackInput {
            id: None,
            title: Some("2025 模拟卷一".into()),
            audio: PackAudioSource::File(&a1),
            limed: &l1,
        },
        PackTrackInput {
            id: None,
            title: Some("2025 模拟卷二".into()),
            audio: PackAudioSource::File(&a2),
            limed: &l2,
        },
    ];
    let manifest =
        LimePack::create_multi(&pack_path, Some("2025 冲刺合集"), &inputs, None).unwrap();
    assert_eq!(manifest.schema_version, PACK_SCHEMA_VERSION);
    assert!(manifest.is_multi_track());
    assert_eq!(manifest.tracks.len(), 2);
    assert_eq!(manifest.tracks[0].id, "01");
    assert_eq!(manifest.tracks[1].id, "02");
    assert_eq!(manifest.tracks[0].exercise_count, 1);
    assert_eq!(manifest.tracks[1].exercise_count, 1);

    let t1 = LimePack::inspect_track(&pack_path, Some("01")).unwrap();
    let t2 = LimePack::inspect_track(&pack_path, Some("02")).unwrap();
    assert_eq!(
        t1.limed.exercises[0].questions[0].stem,
        "Where is the speaker?"
    );
    assert_eq!(
        t2.limed.exercises[0].questions[0].stem,
        "What does the woman want?"
    );

    let mut f = File::open(&pack_path).unwrap();
    let mut read_slice = |s: &PackAudioSlice| {
        f.seek(std::io::SeekFrom::Start(s.offset)).unwrap();
        let mut buf = vec![0u8; s.len as usize];
        f.read_exact(&mut buf).unwrap();
        buf
    };
    assert_eq!(read_slice(&t1.audio), b1);
    assert_eq!(read_slice(&t2.audio), b2);

    l2.exercises[0].questions[0].stem = "Updated question stem?".into();
    LimePack::update_track_limed(&pack_path, &pack_path, Some("02"), &l2).unwrap();

    let t1_after = LimePack::inspect_track(&pack_path, Some("01")).unwrap();
    let t2_after = LimePack::inspect_track(&pack_path, Some("02")).unwrap();
    assert_eq!(t1_after.limed, l1);
    assert_eq!(
        t2_after.limed.exercises[0].questions[0].stem,
        "Updated question stem?"
    );
    let mut f2 = File::open(&pack_path).unwrap();
    f2.seek(std::io::SeekFrom::Start(t1_after.audio.offset))
        .unwrap();
    let mut check1 = vec![0u8; t1_after.audio.len as usize];
    f2.read_exact(&mut check1).unwrap();
    assert_eq!(check1, b1);

    let _ = std::fs::remove_dir_all(&dir);
}
