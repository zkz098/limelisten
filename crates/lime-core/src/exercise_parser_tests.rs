use super::*;

#[test]
fn test_parse_standard_text_with_materials() {
    let text = r#"
Text 1
1. Where does the conversation probably take place?
A. In a library.
B. In a bookstore.
C. In a restaurant.
答案: A
解析: 女士提到了图书借阅证。

Text 2
2. What time will the train leave?
A. At 8:30.  B. At 9:00.  C. At 9:30.
Key: B
"#;

    let result = ExerciseParser::parse(text, 2);
    assert_eq!(result.len(), 2);

    // 材料 1
    assert_eq!(result[0].material_ordinal, 1);
    assert_eq!(result[0].title, "Text 1");
    assert_eq!(result[0].questions.len(), 1);
    let q1 = &result[0].questions[0];
    assert_eq!(q1.num, 1);
    assert_eq!(q1.stem, "Where does the conversation probably take place?");
    assert_eq!(q1.options.len(), 3);
    assert_eq!(q1.options[0], "A. In a library.");
    assert_eq!(q1.answer.as_deref(), Some("A"));
    assert!(q1.explanation.as_ref().unwrap().contains("图书借阅证"));

    // 材料 2
    assert_eq!(result[1].material_ordinal, 2);
    assert_eq!(result[1].title, "Text 2");
    assert_eq!(result[1].questions.len(), 1);
    let q2 = &result[1].questions[0];
    assert_eq!(q2.num, 2);
    assert_eq!(q2.stem, "What time will the train leave?");
    assert_eq!(q2.options.len(), 3);
    assert_eq!(q2.options[1], "B. At 9:00.");
    assert_eq!(q2.answer.as_deref(), Some("B"));
}

#[test]
fn test_parse_end_answer_block() {
    let text = r#"
1. What does the man want to buy?
A. A shirt.
B. A coat.
2. How much is it?
A. $20.
B. $30.

【参考答案】
1. A  2. B
"#;

    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].questions.len(), 2);
    assert_eq!(result[0].questions[0].answer.as_deref(), Some("A"));
    assert_eq!(result[0].questions[1].answer.as_deref(), Some("B"));
}

#[test]
fn test_parse_json_format() {
    let json = r#"[
        {
            "material_ordinal": 1,
            "title": "Passage 1",
            "questions": [
                {
                    "num": 1,
                    "stem": "Who is the speaker?",
                    "options": ["A. A teacher", "B. A student"],
                    "answer": "A"
                }
            ]
        }
    ]"#;

    let result = ExerciseParser::parse(json, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].title, "Passage 1");
    assert_eq!(result[0].questions[0].stem, "Who is the speaker?");
    assert_eq!(result[0].questions[0].answer.as_deref(), Some("A"));
}

#[test]
fn test_parse_chinese_punctuation_and_parentheses() {
    let text = r#"
听力材料一
1、这个人在做什么？
(A) 看书 (B) 睡觉 (C) 跑步
答案：C
解析：听到脚步声。
"#;
    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].questions.len(), 1);
    let q = &result[0].questions[0];
    assert_eq!(q.num, 1);
    assert_eq!(q.stem, "这个人在做什么？");
    assert_eq!(q.options.len(), 3);
    assert_eq!(q.options[0], "A. 看书");
    assert_eq!(q.options[1], "B. 睡觉");
    assert_eq!(q.options[2], "C. 跑步");
    assert_eq!(q.answer.as_deref(), Some("C"));
    assert_eq!(q.explanation.as_deref(), Some("听到脚步声。"));
}

#[test]
fn test_group_without_material_header_using_known_count() {
    let text = r#"
1. Question one
A. Opt 1   B. Opt 2
2. Question two
A. Opt 1   B. Opt 2
3. Question three
A. Opt 1   B. Opt 2
4. Question four
A. Opt 1   B. Opt 2
"#;
    // 已知音频切分出了 2 个材料
    let result = ExerciseParser::parse(text, 2);
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].material_ordinal, 1);
    assert_eq!(result[0].questions.len(), 2);
    assert_eq!(result[1].material_ordinal, 2);
    assert_eq!(result[1].questions.len(), 2);
}

#[test]
fn test_parse_with_bom_and_zero_width_chars() {
    let text = "\u{feff}Text 1\u{200b}\n\
                1\u{200b}. What is the woman doing?\n\
                A\u{200b}. Driving a car.\n\
                B\u{200b}. Walking in the park.\n\
                答案\u{200b}: B\n\
                解析\u{200b}: 女士在公园散步。";

    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].title, "Text 1");
    assert_eq!(result[0].questions.len(), 1);
    let q = &result[0].questions[0];
    assert_eq!(q.num, 1);
    assert_eq!(q.stem, "What is the woman doing?");
    assert_eq!(
        q.options,
        vec!["A. Driving a car.", "B. Walking in the park."]
    );
    assert_eq!(q.answer.as_deref(), Some("B"));
    assert_eq!(q.explanation.as_deref(), Some("女士在公园散步。"));
}

#[test]
fn test_parse_fullwidth_digits_and_letters() {
    let text = "Ｔｅｘｔ　１\n\
                １．女士在做什么？\n\
                Ａ．看书　Ｂ．睡觉　Ｃ．跑步\n\
                答案：Ｃ\n\
                解析：听到脚步声。";

    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].title, "Text 1");
    assert_eq!(result[0].questions.len(), 1);
    let q = &result[0].questions[0];
    assert_eq!(q.num, 1);
    assert_eq!(q.stem, "女士在做什么？");
    assert_eq!(q.options, vec!["A. 看书", "B. 睡觉", "C. 跑步"]);
    assert_eq!(q.answer.as_deref(), Some("C"));
    assert_eq!(q.explanation.as_deref(), Some("听到脚步声。"));
}

#[test]
fn test_parse_nbsp_crlf_and_unicode_line_separators() {
    let text = "Text\u{00a0}1\r\n\
                1.\u{00a0}Where are the speakers?\u{2028}\
                A.\u{00a0}In a library.\r\n\
                B.\u{00a0}In a bank.\u{2028}\
                Key:\u{00a0}A";

    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].questions.len(), 1);
    let q = &result[0].questions[0];
    assert_eq!(q.stem, "Where are the speakers?");
    assert_eq!(q.options, vec!["A. In a library.", "B. In a bank."]);
    assert_eq!(q.answer.as_deref(), Some("A"));
}

#[test]
fn test_parse_json_with_bom() {
    let json = "\u{feff}[{\"material_ordinal\":1,\"title\":\"Passage 1\",\"questions\":[{\"num\":1,\"stem\":\"Who is the speaker?\",\"options\":[\"A. A teacher\",\"B. A student\"],\"answer\":\"A\"}]}]";

    let result = ExerciseParser::parse(json, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].title, "Passage 1");
    assert_eq!(result[0].questions[0].stem, "Who is the speaker?");
    assert_eq!(result[0].questions[0].answer.as_deref(), Some("A"));
}

#[test]
fn test_parse_chinese_standard_exam_listening_paper() {
    let text = r#"一. 听力练习
第一节（共5小题；每小题1分，满分5分）
1．What do we know about Jim?
A．He has a leg injury.									B．He withdrew from the football team.
C．He spent his holiday with his teammates.
2．What is the woman?
A．Working in sales.	B．Working with people.		C．Working with numbers.
3．What happened to the man last week?
A．He lost his job.	B．He bought a newspaper.	C．He refused his co-workers.
4．Where does the woman live now?
A．In Miami.	B．In New York.			C．In Los Angeles.
5．What probably is the man?
A．A teacher.	B．A reporter.			C．A student.
第二节（共10小题；每小题1.5分，满分15分）
听下面一段对话，回答第6至第8小题。
6．What did the woman feel scared of at university at the beginning?
A．Taking tests.	B．Leaving home.			C．Communicating with new people.
7．What is the woman studying at university?
A．English.	B．French.			C．Russian.
8．What does the man want to be?
A．A teacher.	B．A translator.			C．A historian.
听下面一段对话，回答第9至第11小题。
9．What happened to the man on his journey?
A．He was late arriving.									B．He couldn’t find his bags.	
C．He lost his way to the destination.
10．How long has the man been traveling?
A．For 17 hours.	B．For 20 hours.			C．For 24 hours.
11．Why did the hotel change the man’s room?
A．He paid to have a better room.						B．The hotel has made a mistake.
C．He has experienced a tough time.
听下面一段独白，回答第12至第15小题。
12．What did the speaker do before the year 2012?
A．A fitness coach.	       B．A chess player.			C．A marathon runner.
13．Why was the 2016 Olympics important for the speaker?
A．He was motivated by Bolt.  B．He broke a world record.	C．He won fifth place.
14．Which is the hardest for the speaker?
A．Getting over an injury.     B．Doing strength training 	C．Representing Botswana.
15．What is the speaker mainly talking about?
A．His plan to go for the gold.					B．His experience on the track.	
C．His love for his home country.
"#;
    // 未指定多材料时保留 4 个显式材料组
    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 4);
    assert!(result[0].title.contains("第一节"));
    assert_eq!(result[0].questions.len(), 5);
    assert_eq!(result[0].questions[0].num, 1);
    assert_eq!(result[0].questions[4].num, 5);

    assert_eq!(result[1].title, "听下面一段对话，回答第6至第8小题");
    assert_eq!(result[1].questions.len(), 3);
    assert_eq!(result[1].questions[0].num, 6);
    assert_eq!(result[1].questions[2].num, 8);

    assert_eq!(result[2].title, "听下面一段对话，回答第9至第11小题");
    assert_eq!(result[2].questions.len(), 3);
    assert_eq!(result[2].questions[0].num, 9);
    assert_eq!(result[2].questions[2].num, 11);

    assert_eq!(result[3].title, "听下面一段独白，回答第12至第15小题");
    assert_eq!(result[3].questions.len(), 4);
    assert_eq!(result[3].questions[0].num, 12);
    assert_eq!(result[3].questions[3].num, 15);

    // 当已知音频切分为 8 个材料时（前 5 题为单题短对话，后 3 段长材料），智能展开第一节
    let result_8 = ExerciseParser::parse(text, 8);
    assert_eq!(result_8.len(), 8);
    for i in 1..=5 {
        assert_eq!(result_8[i - 1].material_ordinal, i as u32);
        assert_eq!(result_8[i - 1].questions.len(), 1);
        assert_eq!(result_8[i - 1].questions[0].num, i as u32);
    }
    assert_eq!(result_8[5].material_ordinal, 6);
    assert_eq!(result_8[5].questions.len(), 3);
    assert_eq!(result_8[6].material_ordinal, 7);
    assert_eq!(result_8[6].questions.len(), 3);
    assert_eq!(result_8[7].material_ordinal, 8);
    assert_eq!(result_8[7].questions.len(), 4);
}

#[test]
fn test_ignores_leading_year_notices_and_sample_intro() {
    let text = r#"
2026 年普通高等学校招生全国统一考试
注意事项：
1. 答卷前，考生务必将自己的姓名、准考证号填写在答题卡上。
2. 回答选择题时，选出每小题答案后，用铅笔把答题卡上对应题目的答案标号涂黑。

第一部分 听力
1. 听下面5段对话，每段对话后有一个小题。
0. How much is the shirt?
A. £19.15.
B. £9.18.
C. £9.15.
答案: C

1. What does the man want to buy?
A. A book.
B. A pen.
C. A bag.
答案: A

2. Where does the conversation take place?
A. In a library.
B. In a store.
C. At home.
答案: B
"#;

    let auto_res = ExerciseParser::parse(text, 2);
    let all_auto: Vec<_> = auto_res.iter().flat_map(|m| &m.questions).collect();
    assert_eq!(all_auto.len(), 2);
    assert_eq!(all_auto[0].num, 1);
    assert_eq!(all_auto[0].stem, "What does the man want to buy?");
    assert_eq!(all_auto[1].num, 2);

    let tj_res = ExerciseParser::parse_with_mode(text, 2, ExerciseMode::TianjinGaokao);
    let all_tj: Vec<_> = tj_res.iter().flat_map(|m| &m.questions).collect();
    assert_eq!(all_tj.len(), 2);
    assert_eq!(all_tj[0].num, 1);
    assert_eq!(all_tj[0].stem, "What does the man want to buy?");
    assert_eq!(all_tj[1].num, 2);
}

#[test]
fn test_ignores_leading_sample_with_li_prefix() {
    let text = r#"
1. 例：How much is the shirt?
A. £19.15.
B. £9.18.
C. £9.15.
1. What is the woman doing?
A. Reading.
B. Writing.
"#;
    let result = ExerciseParser::parse(text, 1);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].questions.len(), 1);
    assert_eq!(result[0].questions[0].stem, "What is the woman doing?");
}
