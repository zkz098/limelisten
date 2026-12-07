//! 听力播放进度与试题材料切换的同步逻辑。

use lime_core::{Chapter, MaterialExercise};

/// 根据当前播放位置 `pos_ms` 与章节列表，计算应当展示的材料序号与高亮题号。
///
/// - 若处于「引言」章节（或其子章节），返回 `(0, None)`，不展示正式试题；
/// - 若处于材料级章节，返回 `(material_ordinal, None)`；
/// - 若处于子章节「第 N 遍」（同一材料的朗读遍次），保持父材料的 `material_ordinal`，不误判为第 N 题；
/// - 若处于明确标号「第 N 题」的子章节，额外返回高亮题号 `Some(N)`。
pub fn resolve_exercise_sync(
    chapters: &[Chapter],
    pos_ms: u64,
    fallback_mat_ord: u32,
) -> (u32, Option<u32>) {
    let cur_chap = chapters
        .iter()
        .enumerate()
        .find(|(_, c)| pos_ms >= c.start_ms && pos_ms < c.end_ms);

    match cur_chap {
        Some((idx, c)) if c.is_material() => (exercise_material_ordinal(chapters, idx), None),
        Some((_, c)) => {
            let p_ord = c
                .parent
                .filter(|&p_idx| chapters.get(p_idx).is_some_and(|p| p.is_material()))
                .map(|p_idx| exercise_material_ordinal(chapters, p_idx))
                .unwrap_or(1);
            let q_num = c
                .title
                .strip_prefix("第")
                .and_then(|s| s.strip_suffix("题"))
                .and_then(|s| s.trim().parse::<u32>().ok());
            (p_ord, q_num)
        }
        None => (fallback_mat_ord, None),
    }
}

fn exercise_material_ordinal(chapters: &[Chapter], material_idx: usize) -> u32 {
    chapters
        .iter()
        .take(material_idx + 1)
        .filter(|c| c.is_material() && c.title.trim() != lime_core::INTRO_TITLE)
        .count() as u32
}

/// 在演示模式下按方向翻页材料序号（1-based，钳位在 `1..=total`；若当前在引言 `0`，向后翻页进入材料 1）。
pub fn step_material_ordinal(current: u32, total: usize, dir: i32) -> u32 {
    if total == 0 {
        return current;
    }
    if current == 0 {
        return if dir > 0 { 1 } else { 0 };
    }
    let max_ord = total as u32;
    let cur = current.clamp(1, max_ord);
    if dir < 0 {
        cur.saturating_sub(1).max(1)
    } else {
        (cur + 1).min(max_ord)
    }
}

/// 从选项文本（如 `"A. In a library."`）中提取大写选项字母键。
pub fn extract_option_key(opt_str: &str) -> String {
    opt_str
        .chars()
        .find(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase().to_string())
        .unwrap_or_else(|| "A".to_string())
}

/// 根据当前材料序号与题号，定位右侧试题区应展示的材料；
/// 当处于「引言」（`cur_mat_ord == 0`）时返回 `None`，不回退展示第一题。
pub fn resolve_material_for_ui(
    exercises: &[MaterialExercise],
    cur_mat_ord: u32,
    active_q_num: Option<u32>,
) -> Option<&MaterialExercise> {
    if cur_mat_ord == 0 {
        return None;
    }
    active_q_num
        .and_then(|q_num| {
            exercises
                .iter()
                .find(|m| m.questions.iter().any(|q| q.num == q_num))
        })
        .or_else(|| exercises.iter().find(|m| m.material_ordinal == cur_mat_ord))
        .or_else(|| exercises.first())
}

/// 判断是否应该应用自动播放进度同步：
/// 当用户在演示模式手动翻页后，只要播放进度仍停留在发起翻页时的材料，保持手动页；
/// 一旦播放进入其他材料，则清除手动覆盖并恢复自动同步。
pub fn should_apply_exercise_sync(manual_sync_mat: &mut Option<u32>, resolved_mat: u32) -> bool {
    if *manual_sync_mat == Some(resolved_mat) {
        return false;
    }
    *manual_sync_mat = None;
    true
}

/// 查找某道小题对应的音频起始位置（毫秒）：
/// 1. 优先匹配标有「第 N 题」的子章节（不误匹配「第 N 遍」）；
/// 2. 否则反查该题所属的材料序号（跳过「引言」章节，按 1-based 匹配材料起始时间）。
pub fn find_question_seek_ms(
    chapters: &[Chapter],
    exercises: &[MaterialExercise],
    q_num: u32,
    fallback_mat_ord: u32,
) -> Option<u64> {
    let q_tag = format!("第 {q_num} 题");
    let q_compact = format!("第{q_num}题");
    if let Some(ch) = chapters
        .iter()
        .find(|c| !c.is_material() && (c.title.contains(&q_tag) || c.title.contains(&q_compact)))
    {
        return Some(ch.start_ms);
    }

    let target_mat_ord = exercises
        .iter()
        .find(|m| m.questions.iter().any(|q| q.num == q_num))
        .map(|m| m.material_ordinal)
        .unwrap_or(fallback_mat_ord);

    if target_mat_ord == 0 {
        return None;
    }

    let mut non_intro_ord = 0u32;
    for c in chapters {
        if c.is_material() && c.title.trim() != lime_core::INTRO_TITLE {
            non_intro_ord += 1;
            if non_intro_ord == target_mat_ord {
                return Some(c.start_ms);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use lime_core::{ChapterLevel, ChapterSource};

    fn make_mat(seq: u32, ordinal: u32, start: u64, end: u64, title: &str) -> Chapter {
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

    fn make_pass(seq: u32, ordinal: u32, parent: usize, start: u64, end: u64) -> Chapter {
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

    #[test]
    fn sync_stays_on_parent_material_during_pass_subchapters() {
        let chapters = vec![
            make_mat(0, 1, 0, 10_000, lime_core::INTRO_TITLE),
            make_pass(1, 1, 0, 2_000, 8_000),
            make_mat(2, 2, 10_000, 30_000, "材料 1"),
            make_mat(3, 3, 30_000, 70_000, "材料 2"),
            make_pass(4, 1, 3, 30_000, 50_000),
            make_pass(5, 2, 3, 50_000, 70_000),
        ];

        // 处于「引言」或其子遍次时，返回 (0, None)，不展示第一题
        assert_eq!(resolve_exercise_sync(&chapters, 1_000, 1), (0, None));
        assert_eq!(resolve_exercise_sync(&chapters, 5_000, 1), (0, None));
        assert_eq!(resolve_exercise_sync(&chapters, 15_000, 1), (1, None));
        // 在材料 2 的「第 1 遍」播放时，必须保持在材料 2，而不是误判为第 1 题
        assert_eq!(resolve_exercise_sync(&chapters, 35_000, 1), (2, None));
        assert_eq!(resolve_exercise_sync(&chapters, 55_000, 1), (2, None));
    }

    #[test]
    fn step_material_clamps_to_bounds() {
        assert_eq!(step_material_ordinal(0, 5, -1), 0);
        assert_eq!(step_material_ordinal(0, 5, 1), 1);
        assert_eq!(step_material_ordinal(1, 5, -1), 1);
        assert_eq!(step_material_ordinal(1, 5, 1), 2);
        assert_eq!(step_material_ordinal(5, 5, 1), 5);
        assert_eq!(step_material_ordinal(5, 5, -1), 4);
    }

    #[test]
    fn resolve_material_for_ui_hides_questions_on_intro() {
        let exs = vec![MaterialExercise::new(1, "材料 1", vec![])];
        assert!(resolve_material_for_ui(&exs, 0, None).is_none());
        assert_eq!(
            resolve_material_for_ui(&exs, 1, None).map(|m| m.material_ordinal),
            Some(1)
        );
    }

    #[test]
    fn manual_step_holds_until_audio_enters_next_material() {
        let mut manual = Some(1);
        assert!(!should_apply_exercise_sync(&mut manual, 1));
        assert_eq!(manual, Some(1));

        assert!(should_apply_exercise_sync(&mut manual, 2));
        assert_eq!(manual, None);

        assert!(should_apply_exercise_sync(&mut manual, 2));
    }

    #[test]
    fn find_question_seek_ignores_pass_subchapters_and_skips_intro() {
        use lime_core::ExerciseQuestion;

        let chapters = vec![
            make_mat(0, 1, 0, 10_000, lime_core::INTRO_TITLE),
            make_pass(1, 1, 0, 2_000, 8_000),
            make_mat(2, 2, 10_000, 30_000, "材料 1"),
            make_pass(3, 1, 2, 10_000, 20_000),
            make_pass(4, 2, 2, 20_000, 30_000),
            make_mat(5, 3, 30_000, 60_000, "材料 2"),
            make_pass(6, 1, 5, 30_000, 45_000),
        ];
        let exercises = vec![
            MaterialExercise::new(1, "材料 1", vec![ExerciseQuestion::new(1, "Q1", vec![])]),
            MaterialExercise::new(2, "材料 2", vec![ExerciseQuestion::new(2, "Q2", vec![])]),
        ];

        // 不能误匹配材料 1 下属的 "第 2 遍"，应落到材料 2 起点 30_000
        assert_eq!(
            find_question_seek_ms(&chapters, &exercises, 2, 1),
            Some(30_000)
        );
        // 不能误匹配引言下的 "第 1 遍"，应落到材料 1 起点 10_000
        assert_eq!(
            find_question_seek_ms(&chapters, &exercises, 1, 2),
            Some(10_000)
        );
    }
}
