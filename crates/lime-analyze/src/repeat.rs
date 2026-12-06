//! 相邻材料的「同一材料被朗读多遍」检测与合并（切分的语义兜底）。
//!
//! 背景（见 `docs/GRILLING.md` §2.1 / chime.rs 模块头 §5）：
//! 本类素材里同一材料常被朗读两遍。切分骨架（静音 + 叮咚）有时会在「读第二遍」的分界处
//! 给出一个材料级切点（真叮咚、或两遍之间间隔 ≥ `gap_material_s`），于是同一份材料裂成
//! 两份。DSP 层已尽量收紧（chime.rs 的音调纯度闸门），但语义上仍需要一个与声学无关的
//! 兜底：**如果后一份材料的文本几乎是前一份的重复，就认定它是同一材料的第 N 遍。**
//!
//! 判据：取每份材料时间范围内的英文词元（小写、只留 ASCII 字母数字），做词级 LCS，
//! 用 Sørensen–Dice 系数 `2·LCS/(|a|+|b|)` 作为相似度。实测 4 个素材：
//! - 真正的两遍：0.97 / 1.00；
//! - 所有相邻的不同材料：≤ 0.20。
//!
//! 阈值 0.65、最少 8 词，有巨大余量。中文念白（无 ASCII 词元）天然被跳过。
//!
//! 合并结果：一份 `Material` 覆盖两遍，两个「第 1 遍 / 第 2 遍」`Question` 子章节
//! （人工锁定的材料不参与合并）。

use crate::acoustic::{extract_log_mel, log_mel_dtw_similarity, LogMelSequence};
use lime_core::{normalize_chapters, Chapter, ChapterLevel, Sentence, INTRO_TITLE};
use std::collections::HashMap;

/// 重复检测参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepeatParams {
    /// 参与比较的最少词数（低于此值不判重复，避免把短念白/公告并进来）。
    pub min_tokens: usize,
    /// 相似度阈值。
    pub min_similarity: f32,
    /// 两遍时长（词数）比例上限。
    pub max_len_ratio: f32,
}

impl Default for RepeatParams {
    fn default() -> Self {
        Self {
            min_tokens: 8,
            min_similarity: 0.65,
            max_len_ratio: 2.5,
        }
    }
}

/// 合并结果。
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatMerge {
    /// 规范化后的章节列表。
    pub chapters: Vec<Chapter>,
    /// 被并掉的重复材料数（0 = 没有任何重复）。
    pub merged: usize,
}

/// 合并相邻的重复材料（默认参数）。返回规范化的章节列表。
pub fn merge_repeated_materials(chapters: &[Chapter], sentences: &[Sentence]) -> Vec<Chapter> {
    merge_repeated_materials_with(chapters, sentences, &RepeatParams::default()).chapters
}

/// 带参数与合并计数的版本。
pub fn merge_repeated_materials_with(
    chapters: &[Chapter],
    sentences: &[Sentence],
    params: &RepeatParams,
) -> RepeatMerge {
    let list = normalize_chapters(chapters);
    let n = list.len();
    if n == 0 {
        return RepeatMerge {
            chapters: list,
            merged: 0,
        };
    }

    // 题的父材料下标（normalize 之后已重建，可靠）
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut loose: Vec<usize> = Vec::new();
    for (i, item) in list.iter().enumerate() {
        if item.is_material() {
            continue;
        }
        match item.parent {
            Some(m) if m < n => children[m].push(i),
            _ => loose.push(i),
        }
    }

    let mats: Vec<usize> = (0..n).filter(|&i| list[i].is_material()).collect();
    let mut consumed = vec![false; n];
    let mut out: Vec<Chapter> = Vec::with_capacity(n);
    let mut merged = 0usize;

    // 预先算好每份材料的词元，避免重复扫描句子
    let tokens: Vec<Vec<String>> = (0..n)
        .map(|i| material_tokens(&list[i], sentences))
        .collect();

    for (pos, &mi) in mats.iter().enumerate() {
        if consumed[mi] {
            continue;
        }
        // 往后找连续重复的材料（跳过已消费的与题）
        let mut run = vec![mi];
        let mut p = pos + 1;
        while p < mats.len() {
            let mj = mats[p];
            p += 1;
            if consumed[mj] {
                continue;
            }
            if is_repeat(&tokens[mi], &tokens[mj], params) {
                run.push(mj);
                consumed[mj] = true;
            } else {
                break;
            }
        }

        // 人工锁定时不合并（尊重用户修正）
        let locked = run.iter().any(|&m| is_material_locked(m, &list, &children));
        if run.len() == 1 || locked {
            for &m in &run {
                push_unmerged_material(&list, &children, m, &mut out);
            }
            continue;
        }

        merged += run.len() - 1;
        push_merged_run(&list, &run, &mut out);
    }

    for &i in &loose {
        out.push(list[i].clone());
    }

    RepeatMerge {
        chapters: normalize_chapters(&out),
        merged,
    }
}

/// 针对天津高考等“前 N 份短对话单遍、后续材料可能因重读叮咚被拆成两段”的声学两两合并参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticMergeParams {
    /// 保留前多少份非引言材料不参与合并（天津高考为 5）。
    pub keep_leading_materials: usize,
    /// Log-Mel DTW 声学相似度最低阈值。
    pub min_similarity: f32,
}

impl Default for AcousticMergeParams {
    fn default() -> Self {
        Self {
            keep_leading_materials: 5,
            min_similarity: 0.55,
        }
    }
}

/// 不依赖 Whisper：当非引言材料数多于 `target_material_count` 时，
/// 对前 `keep_leading_materials` 份之后的材料按声学相似度尝试两两合并。
pub fn merge_tianjin_excess_materials(
    chapters: &[Chapter],
    target_material_count: usize,
    sample_rate: u32,
    mut pcm_slice: impl FnMut(u64, u64) -> Option<Vec<f32>>,
    params: &AcousticMergeParams,
) -> RepeatMerge {
    let list = normalize_chapters(chapters);
    if list.is_empty() {
        return RepeatMerge {
            chapters: list,
            merged: 0,
        };
    }

    let (children, loose, mats) = partition_chapters(&list);
    let intro_offset = mats
        .first()
        .is_some_and(|&i| list[i].title.trim() == INTRO_TITLE) as usize;
    let non_intro = &mats[intro_offset..];

    if non_intro.len() <= target_material_count || non_intro.len() <= params.keep_leading_materials
    {
        return RepeatMerge {
            chapters: list,
            merged: 0,
        };
    }

    let tail = &non_intro[params.keep_leading_materials..];
    let expected_tail_count = target_material_count.saturating_sub(params.keep_leading_materials);
    let mut runs: Vec<Vec<usize>> = tail.iter().map(|&m| vec![m]).collect();

    // 1. 尾段若为极短结束语（如「听力部分到此结束」< 15s），先并入上一份长材料
    fold_trailing_announcement(&mut runs, &list, &children, expected_tail_count);

    // 2. 优先用 Log-Mel + DTW 声学相似度合并同一材料被拆开的两遍朗读
    if runs.len() > expected_tail_count {
        let feats: Vec<Option<LogMelSequence>> = runs
            .iter()
            .map(|r| {
                if r.len() != 1 || is_material_locked(r[0], &list, &children) {
                    return None;
                }
                pcm_slice(list[r[0]].start_ms, list[r[0]].end_ms)
                    .map(|pcm| extract_log_mel(&pcm, sample_rate))
            })
            .collect();
        let acoustic_pairs = select_acoustic_pairs(
            &runs,
            &feats,
            &list,
            &children,
            runs.len() - expected_tail_count,
            params.min_similarity,
        );
        apply_pair_merges(&mut runs, &acoustic_pairs);
    }

    // 3. 若仍多于目标材料数（常见于「中文引导语+读题时间」后接叮咚导致被拆成 短引导+长对话），
    //    按 2:1 精确配对或「短引导 + 长正文」结构特征继续两两合并
    if runs.len() > expected_tail_count {
        let structural_pairs =
            select_prompt_dialogue_pairs(&runs, &list, &children, expected_tail_count);
        apply_pair_merges(&mut runs, &structural_pairs);
    }

    let merged = tail.len().saturating_sub(runs.len());
    if merged == 0 {
        return RepeatMerge {
            chapters: list,
            merged: 0,
        };
    }

    let mut out = Vec::with_capacity(list.len());
    for &m in &mats[..intro_offset + params.keep_leading_materials] {
        push_unmerged_material(&list, &children, m, &mut out);
    }

    for run in &runs {
        if run.len() == 1 {
            push_unmerged_material(&list, &children, run[0], &mut out);
        } else {
            push_merged_run(&list, run, &mut out);
        }
    }

    for &i in &loose {
        out.push(list[i].clone());
    }

    RepeatMerge {
        chapters: normalize_chapters(&out),
        merged,
    }
}

fn partition_chapters(list: &[Chapter]) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
    let n = list.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut loose: Vec<usize> = Vec::new();
    let mut mats: Vec<usize> = Vec::new();
    for (i, item) in list.iter().enumerate() {
        if item.is_material() {
            mats.push(i);
            continue;
        }
        match item.parent {
            Some(m) if m < n => children[m].push(i),
            _ => loose.push(i),
        }
    }
    (children, loose, mats)
}

fn is_material_locked(m: usize, list: &[Chapter], children: &[Vec<usize>]) -> bool {
    list[m].locked || children[m].iter().any(|&q| list[q].locked)
}

fn push_unmerged_material(
    list: &[Chapter],
    children: &[Vec<usize>],
    m: usize,
    out: &mut Vec<Chapter>,
) {
    out.push(list[m].clone());
    for &q in &children[m] {
        out.push(list[q].clone());
    }
}

fn push_merged_run(list: &[Chapter], run: &[usize], out: &mut Vec<Chapter>) {
    let first = run[0];
    let mut mat = list[first].clone();
    mat.start_ms = list[first].start_ms;
    mat.end_ms = run
        .iter()
        .map(|&m| list[m].end_ms)
        .max()
        .unwrap_or(list[first].end_ms);
    mat.level = ChapterLevel::Material;
    mat.parent = None;
    mat.locked = false;
    out.push(mat);

    // 每一遍降级为一个题级子章节，标题「第 N 遍」（normalize 不会改写它）
    for (r, &m) in run.iter().enumerate() {
        let mut q = list[m].clone();
        q.level = ChapterLevel::Question;
        q.parent = None;
        q.ordinal = r as u32 + 1;
        q.title = format!("第 {} 遍", r + 1);
        q.locked = false;
        out.push(q);
    }
}

fn run_duration_ms(run: &[usize], list: &[Chapter]) -> u64 {
    let start = run.first().map(|&m| list[m].start_ms).unwrap_or(0);
    let end = run.iter().map(|&m| list[m].end_ms).max().unwrap_or(start);
    end.saturating_sub(start)
}

fn is_run_locked(run: &[usize], list: &[Chapter], children: &[Vec<usize>]) -> bool {
    run.iter().any(|&m| is_material_locked(m, list, children))
}

fn fold_trailing_announcement(
    runs: &mut Vec<Vec<usize>>,
    list: &[Chapter],
    children: &[Vec<usize>],
    expected_tail_count: usize,
) {
    if runs.len() <= expected_tail_count || runs.len() < 2 {
        return;
    }
    let last_idx = runs.len() - 1;
    let prev_idx = runs.len() - 2;
    if is_run_locked(&runs[last_idx], list, children)
        || is_run_locked(&runs[prev_idx], list, children)
    {
        return;
    }
    let last_dur = run_duration_ms(&runs[last_idx], list);
    let prev_dur = run_duration_ms(&runs[prev_idx], list);
    if last_dur < 15_000 && prev_dur > 40_000 {
        let last = runs.pop().unwrap();
        runs[prev_idx].extend(last);
    }
}

fn select_acoustic_pairs(
    runs: &[Vec<usize>],
    feats: &[Option<LogMelSequence>],
    list: &[Chapter],
    children: &[Vec<usize>],
    needed: usize,
    min_similarity: f32,
) -> Vec<usize> {
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for i in 0..runs.len().saturating_sub(1) {
        if is_run_locked(&runs[i], list, children) || is_run_locked(&runs[i + 1], list, children) {
            continue;
        }
        let (Some(fa), Some(fb)) = (&feats[i], &feats[i + 1]) else {
            continue;
        };
        let sim = log_mel_dtw_similarity(fa, fb);
        if sim >= min_similarity {
            candidates.push((i, sim));
        }
    }
    pick_non_overlapping_pairs(runs.len(), candidates, needed)
}

fn select_prompt_dialogue_pairs(
    runs: &[Vec<usize>],
    list: &[Chapter],
    children: &[Vec<usize>],
    expected_tail_count: usize,
) -> Vec<usize> {
    let needed = runs.len().saturating_sub(expected_tail_count);
    if needed == 0 {
        return Vec::new();
    }
    if expected_tail_count > 0 && runs.len() == 2 * expected_tail_count {
        return (0..runs.len())
            .step_by(2)
            .filter(|&i| {
                !is_run_locked(&runs[i], list, children)
                    && !is_run_locked(&runs[i + 1], list, children)
            })
            .take(needed)
            .collect();
    }

    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for i in 0..runs.len().saturating_sub(1) {
        if is_run_locked(&runs[i], list, children) || is_run_locked(&runs[i + 1], list, children) {
            continue;
        }
        let d_prompt = run_duration_ms(&runs[i], list);
        let d_body = run_duration_ms(&runs[i + 1], list);
        if d_prompt > 0 && d_prompt < 65_000 && d_body >= 75_000 && d_body > d_prompt * 3 / 2 {
            candidates.push((i, d_body as f32 / d_prompt as f32));
        }
    }
    pick_non_overlapping_pairs(runs.len(), candidates, needed)
}

fn pick_non_overlapping_pairs(
    len: usize,
    mut candidates: Vec<(usize, f32)>,
    needed: usize,
) -> Vec<usize> {
    candidates.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut used = vec![false; len];
    let mut chosen = Vec::new();
    for (i, _) in candidates {
        if chosen.len() >= needed {
            break;
        }
        if i + 1 < len && !used[i] && !used[i + 1] {
            used[i] = true;
            used[i + 1] = true;
            chosen.push(i);
        }
    }
    chosen
}

fn apply_pair_merges(runs: &mut Vec<Vec<usize>>, chosen: &[usize]) {
    if chosen.is_empty() {
        return;
    }
    let mut next_runs = Vec::with_capacity(runs.len() - chosen.len());
    let mut i = 0usize;
    while i < runs.len() {
        if chosen.contains(&i) && i + 1 < runs.len() {
            let mut merged = runs[i].clone();
            merged.extend_from_slice(&runs[i + 1]);
            next_runs.push(merged);
            i += 2;
        } else {
            next_runs.push(runs[i].clone());
            i += 1;
        }
    }
    *runs = next_runs;
}

/// 一份材料时间范围内的英文词元（小写、只留 ASCII 字母数字）。
fn material_tokens(c: &Chapter, sentences: &[Sentence]) -> Vec<String> {
    let mut out = Vec::new();
    for s in sentences {
        let mid = s.start_ms + s.end_ms.saturating_sub(s.start_ms) / 2;
        if mid >= c.start_ms && mid < c.end_ms {
            out.extend(
                s.text
                    .split(|ch: char| !ch.is_ascii_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_ascii_lowercase()),
            );
        }
    }
    out
}

fn is_repeat(a: &[String], b: &[String], p: &RepeatParams) -> bool {
    if a.len() < p.min_tokens || b.len() < p.min_tokens {
        return false;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if long.len() as f32 > short.len() as f32 * p.max_len_ratio {
        return false;
    }
    if a == b {
        return true;
    }
    // O(n+m) 上界预筛：LCS 不可能超过两份词表的多重集交集。
    // 相邻的不同材料通常在这里就被排除，不再进 O(n·m) 的 LCS；
    // 只有疑似重复（真正的第二遍朗读）才支付完整代价。
    let common = multiset_overlap_upper_bound(a, b) as f32;
    if 2.0 * common / ((a.len() + b.len()) as f32) < p.min_similarity {
        return false;
    }
    let l = lcs_len(a, b) as f32;
    let sim = 2.0 * l / (a.len() + b.len()) as f32;
    sim >= p.min_similarity
}

/// 两份词表的多重集交集大小（同时是 LCS 的严格上界）。
fn multiset_overlap_upper_bound(a: &[String], b: &[String]) -> usize {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(long.len());
    for w in long {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let mut common = 0;
    for w in short {
        if let Some(c) = counts.get_mut(w.as_str()) {
            if *c > 0 {
                *c -= 1;
                common += 1;
            }
        }
    }
    common
}

/// 词级最长公共子序列长度（滚动数组，O(n·m)）。
fn lcs_len(a: &[String], b: &[String]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for x in a {
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = if x == y {
                prev[j] + 1
            } else {
                prev[j + 1].max(cur[j])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use lime_core::ChapterSource;

    fn mat(seq: u32, start: u64, end: u64) -> Chapter {
        Chapter {
            seq,
            level: ChapterLevel::Material,
            parent: None,
            ordinal: seq + 1,
            start_ms: start,
            end_ms: end,
            title: format!("材料 {}", seq + 1),
            source: ChapterSource::Structure,
            confidence: 0.9,
            locked: false,
        }
    }

    /// 在 [start,end) 内按固定步长铺一句话，词来自 `text`。
    fn sent(start: u64, end: u64, text: &str) -> Sentence {
        Sentence {
            start_ms: start,
            end_ms: end,
            text: text.to_string(),
            words: Vec::new(),
            chapter: None,
        }
    }

    fn reading_a(t0: u64) -> Sentence {
        sent(
            t0,
            t0 + 10_000,
            "John have you seen Jeff not since he left my office an hour ago why he is supposed to be",
        )
    }

    fn reading_b(t0: u64) -> Sentence {
        // 与 A 高度重叠（模拟第二遍；ASR 可能少一两个词）
        sent(
            t0,
            t0 + 10_000,
            "not since he left my office an hour ago why he is supposed to be at the airport now",
        )
    }

    #[test]
    fn merges_same_material_read_twice() {
        let chapters = vec![mat(0, 0, 12_000), mat(1, 13_000, 25_000)];
        let sentences = vec![reading_a(0), reading_b(13_000)];
        let rep = merge_repeated_materials_with(&chapters, &sentences, &RepeatParams::default());
        assert_eq!(rep.merged, 1);
        let mats: Vec<_> = rep.chapters.iter().filter(|c| c.is_material()).collect();
        assert_eq!(mats.len(), 1, "{:?}", rep.chapters);
        assert_eq!(mats[0].start_ms, 0);
        assert_eq!(mats[0].end_ms, 25_000);
        let titles: Vec<_> = rep.chapters.iter().map(|c| c.title.clone()).collect();
        assert_eq!(titles, vec!["引言", "第 1 遍", "第 2 遍"], "{titles:?}");
        assert!(lime_core::chapters_are_canonical(&rep.chapters));
        // 幂等
        let again = merge_repeated_materials(&rep.chapters, &sentences);
        assert_eq!(again, rep.chapters);
    }

    #[test]
    fn keeps_distinct_materials() {
        let chapters = vec![mat(0, 0, 12_000), mat(1, 13_000, 25_000)];
        let sentences = vec![
            reading_a(0),
            sent(
                13_000,
                23_000,
                "the quick brown fox jumps over the lazy dog every single morning",
            ),
        ];
        let rep = merge_repeated_materials_with(&chapters, &sentences, &RepeatParams::default());
        assert_eq!(rep.merged, 0);
        assert_eq!(rep.chapters.iter().filter(|c| c.is_material()).count(), 2);
    }

    /// 多重集交集是 LCS 的上界；不同材料的交集应当远低于阈值，从而跳过 O(n·m) 的 LCS。
    #[test]
    fn multiset_overlap_is_a_safe_lcs_upper_bound() {
        let a: Vec<String> = "the quick brown fox jumps over the lazy dog today"
            .split(' ')
            .map(String::from)
            .collect();
        let b: Vec<String> = "a completely different passage about listening practice"
            .split(' ')
            .map(String::from)
            .collect();
        let overlap = multiset_overlap_upper_bound(&a, &b);
        assert!(overlap >= lcs_len(&a, &b));
        let dice_upper = 2.0 * overlap as f32 / (a.len() + b.len()) as f32;
        assert!(
            dice_upper < RepeatParams::default().min_similarity,
            "不同材料不应进入 LCS: {dice_upper}"
        );
    }

    #[test]
    fn ignores_short_announcements() {
        // 中文念白没有 ASCII 词元；即便两份短材料词表相同也不合并
        let chapters = vec![mat(0, 0, 12_000), mat(1, 13_000, 25_000)];
        let sentences = vec![
            sent(0, 4_000, "听下面一段对话 回答第九至第十一小题"),
            sent(13_000, 17_000, "听下面一段对话 回答第九至第十一小题"),
        ];
        let rep = merge_repeated_materials_with(&chapters, &sentences, &RepeatParams::default());
        assert_eq!(rep.merged, 0);
    }

    #[test]
    fn locked_material_is_not_merged() {
        let mut a = mat(0, 0, 12_000);
        a.locked = true;
        let chapters = vec![a, mat(1, 13_000, 25_000)];
        let sentences = vec![reading_a(0), reading_b(13_000)];
        let rep = merge_repeated_materials_with(&chapters, &sentences, &RepeatParams::default());
        assert_eq!(rep.merged, 0);
        assert_eq!(rep.chapters.iter().filter(|c| c.is_material()).count(), 2);
    }

    fn synth_tone(sr: u32, freqs: &[(f32, f32)], dur_s: f32) -> Vec<f32> {
        let n = (sr as f32 * dur_s) as usize;
        let seg_len = (n / freqs.len().max(1)).max(1);
        (0..n)
            .map(|i| {
                let (f1, f2) = freqs[(i / seg_len).min(freqs.len() - 1)];
                let t = i as f32 / sr as f32;
                let env = (2.0 * std::f32::consts::PI * 3.0 * t).sin().abs();
                env * (0.6 * (2.0 * std::f32::consts::PI * f1 * t).sin()
                    + 0.4 * (2.0 * std::f32::consts::PI * f2 * t).sin())
            })
            .collect()
    }

    #[test]
    fn tianjin_merge_only_merges_similar_pairs_after_material_5() {
        let sr = 16_000u32;
        let mut intro = mat(0, 0, 5_000);
        intro.title = INTRO_TITLE.into();
        let mut chapters = vec![intro];
        // 材料 1..=5（短对话）+ 材料 6..=9（其中 6 和 7 为同一段重读，8 和 9 为两段不同材料）
        for i in 1..=9u32 {
            let start = i as u64 * 10_000;
            chapters.push(mat(i, start, start + 3_000));
        }

        let pat_a = [
            (220.0, 900.0),
            (440.0, 1800.0),
            (310.0, 1300.0),
            (520.0, 2400.0),
        ];
        let pat_b = [
            (1400.0, 3200.0),
            (900.0, 2600.0),
            (1800.0, 3600.0),
            (1100.0, 2900.0),
        ];
        let pat_c = [
            (300.0, 1100.0),
            (650.0, 2100.0),
            (410.0, 1500.0),
            (750.0, 2300.0),
        ];

        let rep = merge_tianjin_excess_materials(
            &chapters,
            8,
            sr,
            |start_ms, _end_ms| match start_ms {
                60_000 | 70_000 => Some(synth_tone(sr, &pat_a, 2.0)),
                80_000 => Some(synth_tone(sr, &pat_b, 2.0)),
                90_000 => Some(synth_tone(sr, &pat_c, 2.0)),
                _ => None,
            },
            &AcousticMergeParams::default(),
        );

        assert_eq!(rep.merged, 1);
        let non_intro_mats: Vec<&Chapter> = rep
            .chapters
            .iter()
            .filter(|c| c.is_material() && c.title != INTRO_TITLE)
            .collect();
        assert_eq!(non_intro_mats.len(), 8);
        assert_eq!(non_intro_mats[5].start_ms, 60_000);
        assert_eq!(non_intro_mats[5].end_ms, 73_000);
        assert_eq!(non_intro_mats[6].start_ms, 80_000);
        assert_eq!(non_intro_mats[7].start_ms, 90_000);
    }

    #[test]
    fn tianjin_merge_folds_prompt_dialogue_splits_and_trailing_closing() {
        let mut intro = mat(0, 200, 62_400);
        intro.title = INTRO_TITLE.into();
        let chapters = vec![
            intro,
            mat(1, 63_100, 84_100),    // 材料 1
            mat(2, 94_800, 116_300),   // 材料 2
            mat(3, 126_800, 141_200),  // 材料 3
            mat(4, 151_800, 171_600),  // 材料 4
            mat(5, 182_100, 207_900),  // 材料 5
            mat(6, 208_600, 268_100),  // 第二节引导+读题 (59.5s)
            mat(7, 284_200, 464_400),  // Q6-8 对话 (180.2s)
            mat(8, 483_100, 498_000),  // 引导+读题 (14.9s)
            mat(9, 514_100, 648_600),  // Q9-11 对话 (134.5s)
            mat(10, 664_500, 679_600), // 引导+读题 (15.1s)
            mat(11, 700_900, 918_800), // Q12-15 独白 (217.9s)
            mat(12, 939_900, 944_000), // 结束语 (4.1s)
        ];

        let rep = merge_tianjin_excess_materials(
            &chapters,
            8,
            16_000,
            |_, _| None,
            &AcousticMergeParams::default(),
        );
        assert_eq!(rep.merged, 4);
        let non_intro: Vec<&Chapter> = rep
            .chapters
            .iter()
            .filter(|c| c.is_material() && c.title != INTRO_TITLE)
            .collect();
        assert_eq!(non_intro.len(), 8);
        assert_eq!(non_intro[5].start_ms, 208_600);
        assert_eq!(non_intro[5].end_ms, 464_400);
        assert_eq!(non_intro[6].start_ms, 483_100);
        assert_eq!(non_intro[6].end_ms, 648_600);
        assert_eq!(non_intro[7].start_ms, 664_500);
        assert_eq!(non_intro[7].end_ms, 944_000);
    }
}
