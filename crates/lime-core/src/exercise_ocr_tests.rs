use super::*;

#[test]
fn repairs_circled_options_and_missing_question_numbers() {
    let raw = "\
试卷Ａ
听下面五段对话。每段对话仅读一遍。
What is Karen doing?
O Creating digital art. ③ Signing up for a competition.O Reading news on the Internet.
How long can a presentation be?
A Within 15 minutes. ③ Within 20 minutes.  Within 30 minutes.
? Where does the conversation take place?
O In a school. B In a shop. O In Michelle's house.
① What is Lucy?
A A student. ③ A teacher. O A salesperson.
Useful Words and Phrases
intensity /in'tensoti/ 紧张
";
    let fixed = normalize_ocr_exercise_text(raw);
    assert!(fixed.contains("1. What is Karen doing?"));
    assert!(fixed.contains(
        "A. Creating digital art.  B. Signing up for a competition.  C. Reading news on the Internet."
    ));
    assert!(fixed.contains("2. How long can a presentation be?"));
    assert!(fixed.contains("A. Within 15 minutes.  B. Within 20 minutes.  C. Within 30 minutes."));
    assert!(fixed.contains("3. Where does the conversation take place?"));
    assert!(fixed.contains("4. What is Lucy?"));
    assert!(!fixed.contains("Useful Words"));
}

#[test]
fn parses_page_ranges_and_splits_papers() {
    assert_eq!(parse_page_range("", 36).unwrap(), None);
    assert_eq!(parse_page_range("1-2, 4", 36).unwrap(), Some(vec![0, 1, 3]));
    let papers = split_ocr_papers("封面\n试卷A\n1. Q1?\n试卷B\n1. Q2?\n");
    assert_eq!(papers.len(), 2);
    assert_eq!(papers[0].0, "试卷A");
    assert_eq!(papers[1].0, "试卷B");
}

#[test]
fn footer_skips_until_page_break_or_next_exam_set() {
    let raw = "\
高考英语听力模拟试题
试卷A
What is Karen doing?
A Reading. B Writing. C Running.
Useful Words and Phrases
intensity 紧张
\x0c
5. What are the speakers talking about?
A A friend. B A plan. C A gift.
Useful Words and Phrases
strategy 策略
模拟试题
2
高考英语听力模拟试题
试卷 A
What is the woman doing?
A Asking the way. B Giving directions. C Running.
";
    let fixed = normalize_ocr_exercise_text(raw);
    assert!(!fixed.contains("intensity"));
    assert!(!fixed.contains("strategy"));
    assert!(fixed.contains("2. What are the speakers talking about?"));
    assert!(fixed.contains("1. What is the woman doing?"));

    let papers = split_ocr_papers(&fixed);
    assert_eq!(papers.len(), 2);
    assert_eq!(papers[0].0, "模拟试题1 试卷A");
    assert_eq!(papers[1].0, "模拟试题2 试卷A");
}

#[test]
fn builds_catalog_and_matches_audio_filename_precisely() {
    let h = |text: &str, y_ratio: f32| PageHeaderHit {
        text: text.to_string(),
        y_ratio,
    };
    let pages = vec![
        vec![h("高考英语听力模拟试题", 0.12), h("试卷 A", 0.16)],
        vec![h("模拟试题", 0.03), h("试卷 B", 0.54)],
        vec![h("宝典", 0.03)],
        vec![
            h("2", 0.08),
            h("高考英语听力模拟试题", 0.12),
            h("试卷 A", 0.16),
        ],
        vec![h("模拟试题", 0.03), h("试卷 B", 0.52)],
        vec![h("宝典", 0.03)],
    ];
    let catalog = build_pdf_catalog(&pages);
    assert_eq!(catalog.len(), 4);
    assert_eq!(catalog[0].title, "模拟试题1 试卷A (P1-2)");
    assert_eq!((catalog[0].start_page, catalog[0].end_page), (0, 1));
    assert_eq!(catalog[1].title, "模拟试题1 试卷B (P2-3)");
    assert_eq!((catalog[1].start_page, catalog[1].end_page), (1, 2));
    assert_eq!(catalog[2].title, "模拟试题2 试卷A (P4-5)");
    assert_eq!((catalog[2].start_page, catalog[2].end_page), (3, 4));
    assert_eq!(catalog[3].title, "模拟试题2 试卷B (P5-6)");
    assert_eq!((catalog[3].start_page, catalog[3].end_page), (4, 5));

    let keys: Vec<&str> = vec!["模拟试题1 试卷A", "模拟试题1 试卷B", "模拟试题10 试卷A"];
    assert_eq!(
        pick_best_paper_index(&keys, "008 模拟试题1 试卷B 英美.mp3"),
        1
    );
    assert_eq!(pick_best_paper_index(&keys, "026 模拟试题10 试卷A.mp3"), 2);
    assert_eq!(pick_best_paper_index(&keys, "008 模拟试题1 试卷A.mp3"), 0);
}

#[test]
fn normalizes_v6_running_headers_circled_glyphs_and_sticky_boundaries() {
    let raw = "\
模拟试题 1
试卷A
第一节
1. What is the competition about?
A. Winning a competition.Reading books.  © C. Learning coding.
8. © Why did the boy leave?
A. Terrible.⑤ Expensive.  B. Healthy.
9. Θ What does Mr. Smith do?
A. He went to U.S. Army.  B. center.BAt home.
10. ☺ How did they go?
A. Bus.
B. Train.
C. Taxi.
024
节
宝典
模拟试题第三部分
11. What time does the train leave?
";
    let norm = normalize_ocr_exercise_text(raw);
    assert!(
        !norm.contains("第三部分"),
        "running header should strip 第三部分 stop keyword:\n{norm}"
    );
    assert!(
        norm.contains("A. Winning a competition.  B. Reading books.  C. Learning coding."),
        "{norm}"
    );
    assert!(norm.contains("2. Why did the boy leave?"), "{norm}");
    assert!(
        norm.contains("A. Terrible.  B. Expensive.  C. Healthy."),
        "{norm}"
    );
    assert!(norm.contains("3. What does Mr. Smith do?"), "{norm}");
    assert!(
        norm.contains("A. He went to U.S. Army.  B. center.  C. At home."),
        "{norm}"
    );
    assert!(norm.contains("4. How did they go?"), "{norm}");
    assert!(
        norm.contains("5. What time does the train leave?"),
        "{norm}"
    );
    assert!(
        !norm.contains("024"),
        "zero-padded page number should drop:\n{norm}"
    );
    assert!(
        !norm.contains("D. 节") && !norm.contains("D. 宝典"),
        "{norm}"
    );
}

#[test]
fn normalizes_split_headers_numeric_options_and_misread_circled_markers() {
    let raw = "\
模拟试题 1
试卷A
第一节
1. How far is the town?
A. 40 kilometers.  60 kilometers. © 100 kilometers.
2. How much is the ticket?
A. $2.60.  $3.40. © $3.50.
3. How many kids does she have?
A. 1. 02. 03.
4. How much is it for a child?
A. $2. 0$15. © $50.
5. How long will he stay?
A. 4 nights. 6 nights. 8 nights.
6. What is the price?
A. $20.  B. B$12.50. © $7.50.
模拟试题
第三部分
7. What is their relationship?
A. Classmates. - Mother and son.  B. Teacher and student.
8. How did he feel?
A. Pleased. 6 Embarrassed.  B. In a shop. 8 At the entrance.
9. What was it?
A. -  B. way of recycling.  C. BA kind of old junk.
C. uip over 绊;绊倒
10. What does she do?
A. Doctor.  B. Nurse.  C. Teacher.
C. U宝典
Uefulrdsd Ph
run /ran/ drop off
";
    let norm = normalize_ocr_exercise_text(raw);
    assert!(!norm.contains("第三部分"), "{norm}");
    assert!(
        norm.contains("A. 40 kilometers.  B. 60 kilometers.  C. 100 kilometers."),
        "{norm}"
    );
    assert!(norm.contains("A. $2.60.  B. $3.40.  C. $3.50."), "{norm}");
    assert!(norm.contains("A. 1.  B. 2.  C. 3."), "{norm}");
    assert!(norm.contains("A. $2.  B. $15.  C. $50."), "{norm}");
    assert!(
        norm.contains("A. 4 nights.  B. 6 nights.  C. 8 nights."),
        "{norm}"
    );
    assert!(norm.contains("A. $20.  B. $12.50.  C. $7.50."), "{norm}");
    assert!(
        norm.contains("A. Classmates.  B. Mother and son.  C. Teacher and student."),
        "{norm}"
    );
    assert!(norm.contains("A. Pleased.  B. Embarrassed."), "{norm}");
    assert!(norm.contains("C. In a shop."), "{norm}");
    assert!(
        norm.contains("A. way of recycling.  B. A kind of old junk."),
        "{norm}"
    );
    assert!(!norm.contains("绊;绊倒"), "{norm}");
    assert!(!norm.contains("U宝典"), "{norm}");
    assert!(!norm.contains("drop off"), "{norm}");
}

#[test]
fn natural_sort_orders_numeric_chunks_by_value() {
    let mut names = vec![
        "10.mp3",
        "2.mp3",
        "1.mp3",
        "模拟试题10.mp3",
        "模拟试题2.mp3",
    ];
    names.sort_by(|a, b| natural_cmp(a, b));
    assert_eq!(
        names,
        vec![
            "1.mp3",
            "2.mp3",
            "10.mp3",
            "模拟试题2.mp3",
            "模拟试题10.mp3"
        ]
    );
}

#[test]
fn batch_match_handles_exact_conflict_and_unmatched() {
    let papers = vec![
        "模拟试题1 试卷A",
        "模拟试题1 试卷B",
        "模拟试题2 试卷A",
        "模拟试题10 试卷A",
    ];
    let audios = vec![
        "001 模拟试题1 试卷A 英音.mp3",
        "002 模拟试题1 试卷A 美音.mp3",
        "003 模拟试题10 试卷A.mp3",
        "开场试音说明.mp3",
    ];
    let matches = match_audios_to_papers(&audios, &papers);
    assert_eq!(matches.len(), 4);

    // 两条音频抢同一套「模拟试题1 试卷A」，双方均标为 Conflict
    assert_eq!(matches[0].paper_idx, Some(0));
    assert_eq!(matches[0].confidence, MatchConfidence::Conflict);
    assert_eq!(matches[1].paper_idx, Some(0));
    assert_eq!(matches[1].confidence, MatchConfidence::Conflict);

    // 模拟试题10 试卷A 唯一高置信命中
    assert_eq!(matches[2].paper_idx, Some(3));
    assert_eq!(matches[2].confidence, MatchConfidence::High);

    // 无关音频不被误绑到第 0 套
    assert_eq!(matches[3].paper_idx, None);
    assert_eq!(matches[3].confidence, MatchConfidence::Unmatched);
}

#[test]
fn batch_match_supports_generic_numbered_names() {
    let papers = vec!["Test 1", "Test 2", "Test 10"];
    let audios = vec!["02.mp3", "10_listening.mp3", "01.mp3"];
    let matches = match_audios_to_papers(&audios, &papers);
    assert_eq!(matches[0].paper_idx, Some(1));
    assert_eq!(matches[0].confidence, MatchConfidence::Medium);
    assert_eq!(matches[1].paper_idx, Some(2));
    assert_eq!(matches[2].paper_idx, Some(0));
}

#[test]
fn catalog_resolves_offset_set_numbers_consensus_and_garbled_markers() {
    let h = |text: &str, y_ratio: f32| PageHeaderHit {
        text: text.to_string(),
        y_ratio,
    };

    // 10..=18 with missing badges (11, 16), one outlier (17 -> 7),
    // Traditional Chinese title (語), and garbled top marker (试卷會).
    let mut pages = Vec::new();
    let specs: &[(Option<&str>, &str, &str)] = &[
        (Some("10"), "高考英语听力模拟试题", "试卷A"),
        (None, "高考英语听力模拟试题", "试卷A"),
        (Some("12"), "高考英语听力模拟试题", "试卷A"),
        (Some("13"), "高考英语听力模拟试题", "试卷A"),
        (Some("14"), "高考英语听力模拟试题", "试卷A"),
        (Some("15"), "高考英语听力模拟试题", "试卷A"),
        (None, "高考英语听力模拟试题", "试卷A"),
        (Some("7"), "高考英語听力模拟试题", "试卷A"),
        (Some("18"), "高考英语听力模拟试题", "试卷會"),
    ];
    for &(badge, title, marker) in specs {
        let mut p1 = vec![h(title, 0.10), h(marker, 0.15)];
        if let Some(b) = badge {
            p1.insert(0, h(b, 0.08));
        }
        pages.push(p1);
        pages.push(vec![h("试卷B", 0.50)]);
        pages.push(vec![h("宝典", 0.03)]);
    }
    let catalog = build_pdf_catalog(&pages);
    assert_eq!(catalog.len(), 18);
    for idx in 0..9 {
        let set_num = 10 + idx;
        assert_eq!(
            catalog[idx * 2].match_key,
            format!("模拟试题{set_num} 试卷A")
        );
        assert_eq!(
            catalog[idx * 2 + 1].match_key,
            format!("模拟试题{set_num} 试卷B")
        );
    }

    // Non-consecutive explicit sets [1, 3, 5] must be preserved as-is.
    let sparse_pages = vec![
        vec![
            h("1", 0.08),
            h("高考英语听力模拟试题", 0.12),
            h("试卷A", 0.16),
        ],
        vec![
            h("3", 0.08),
            h("高考英语听力模拟试题", 0.12),
            h("试卷A", 0.16),
        ],
        vec![
            h("5", 0.08),
            h("高考英语听力模拟试题", 0.12),
            h("试卷A", 0.16),
        ],
    ];
    let sparse_catalog = build_pdf_catalog(&sparse_pages);
    assert_eq!(sparse_catalog.len(), 3);
    assert_eq!(sparse_catalog[0].match_key, "模拟试题1 试卷A");
    assert_eq!(sparse_catalog[1].match_key, "模拟试题3 试卷A");
    assert_eq!(sparse_catalog[2].match_key, "模拟试题5 试卷A");
}
