//! 自然排序与音频文件名 ↔ PDF 试卷目录的全局配对算法。

use super::normalize::normalize_fullwidth_ascii;

const MIN_MATCH_SCORE: u32 = 40;
const HIGH_CONF_SCORE: u32 = 90;

/// 批量配对的置信等级。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchConfidence {
    /// 高置信度（≥ 90 分且唯一命中）。
    High,
    /// 中等置信度（40–89 分，建议人工复核）。
    Medium,
    /// 冲突（多条音频指向同一套试卷，如英音/美音双版本或命名重复）。
    Conflict,
    /// 未匹配（最高分 < 40，默认不绑定试题）。
    Unmatched,
}

/// 批量配对结果中的单条音频绑定项。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchMatchItem {
    pub audio_idx: usize,
    pub paper_idx: Option<usize>,
    pub score: u32,
    pub confidence: MatchConfidence,
}

/// 自然排序比较器：按数字块数值大小比较（使 `2.mp3` 排在 `10.mp3` 前），文本块忽略 ASCII 大小写。
pub fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let (ord, ni, nj) = cmp_digit_run(a, b, i, j);
            if ord != Ordering::Equal {
                return ord;
            }
            (i, j) = (ni, nj);
        } else {
            let ca = a[i..].chars().next().unwrap();
            let cb = b[j..].chars().next().unwrap();
            let ord = ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase());
            if ord != Ordering::Equal {
                return ord;
            }
            i += ca.len_utf8();
            j += cb.len_utf8();
        }
    }
    ab.len().cmp(&bb.len()).then_with(|| a.cmp(b))
}

fn cmp_digit_run(
    a: &str,
    b: &str,
    mut i: usize,
    mut j: usize,
) -> (std::cmp::Ordering, usize, usize) {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (i0, j0) = (i, j);
    while i < ab.len() && ab[i].is_ascii_digit() {
        i += 1;
    }
    while j < bb.len() && bb[j].is_ascii_digit() {
        j += 1;
    }
    let (na, nb) = (&a[i0..i], &b[j0..j]);
    let (sa, sb) = (na.trim_start_matches('0'), nb.trim_start_matches('0'));
    let ord = sa
        .len()
        .cmp(&sb.len())
        .then_with(|| sa.cmp(sb))
        .then_with(|| na.len().cmp(&nb.len()));
    (ord, i, j)
}

/// 计算单条音频文件名与单套试卷关键字的匹配置信分（0–100）。
pub fn score_audio_paper_pair(raw_key: &str, audio_name: &str) -> u32 {
    let audio_norm = collapse_ascii_ws(&normalize_fullwidth_ascii(audio_name)).to_ascii_lowercase();
    let key_norm = collapse_ascii_ws(&normalize_fullwidth_ascii(raw_key)).to_ascii_lowercase();
    if key_norm.is_empty() || audio_norm.is_empty() {
        return 0;
    }

    let mut score = if contains_with_digit_boundary(&audio_norm, &key_norm) {
        100
    } else {
        0
    };
    let audio_set = extract_tagged_number(&audio_norm, "模拟试题");
    let key_set = extract_tagged_number(&key_norm, "模拟试题");
    let same_paper = same_paper_letter(&audio_norm, &key_norm);

    score = score.max(score_mock_set(audio_set, key_set, same_paper));
    if score == 0 && audio_norm.contains(&key_norm) {
        score = 20;
    }
    if score == 0 && audio_set.is_none() && key_set.is_none() {
        score = score_generic_index(&audio_norm, &key_norm, same_paper);
    }
    score
}

fn same_paper_letter(audio_norm: &str, key_norm: &str) -> bool {
    let a = extract_paper_letter(audio_norm);
    a.is_some() && a == extract_paper_letter(key_norm)
}

fn score_mock_set(audio_set: Option<usize>, key_set: Option<usize>, same_paper: bool) -> u32 {
    match (audio_set, key_set) {
        (Some(an), Some(kn)) if an == kn => {
            if same_paper {
                95
            } else {
                60
            }
        }
        (Some(_), Some(_)) => 0,
        _ if same_paper => 40,
        _ => 0,
    }
}

fn score_generic_index(audio_norm: &str, key_norm: &str, same_paper: bool) -> u32 {
    let (Some(an), Some(kn)) = (
        extract_generic_index(audio_norm),
        extract_generic_index(key_norm),
    ) else {
        return 0;
    };
    if an != kn {
        return 0;
    }
    if same_paper {
        85
    } else {
        50
    }
}

/// 根据音频文件名在候选试卷标题/关键字列表中匹配最佳下标及置信分值。
pub fn pick_best_paper_with_score(keys: &[&str], audio_name: &str) -> (usize, u32) {
    if keys.is_empty() {
        return (0, 0);
    }
    let mut best_idx = 0usize;
    let mut best_score = 0u32;
    for (idx, &raw_key) in keys.iter().enumerate() {
        let score = score_audio_paper_pair(raw_key, audio_name);
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    (best_idx, best_score)
}

/// 根据音频文件名在候选试卷标题/关键字列表中匹配最佳下标。
pub fn pick_best_paper_index(keys: &[&str], audio_name: &str) -> usize {
    pick_best_paper_with_score(keys, audio_name).0
}

/// 批量将多条音频与多套 PDF 试卷进行全局配对：
/// 1. 先按分数降序做无冲突一对一贪心匹配（阈值 ≥ 40）；
/// 2. 未抢到试卷但最高分 ≥ 40 的音频仍指向最佳试卷并标记 `Conflict`（原占用者也标为 `Conflict`）；
/// 3. 最高分 < 40 的音频置为 `paper_idx: None` + `Unmatched`。
pub fn match_audios_to_papers(audio_names: &[&str], paper_keys: &[&str]) -> Vec<BatchMatchItem> {
    let mut result: Vec<BatchMatchItem> = (0..audio_names.len())
        .map(|i| BatchMatchItem {
            audio_idx: i,
            paper_idx: None,
            score: 0,
            confidence: MatchConfidence::Unmatched,
        })
        .collect();
    if audio_names.is_empty() || paper_keys.is_empty() {
        return result;
    }

    let (scores, edges) = build_score_matrix_and_edges(audio_names, paper_keys);
    let (audio_used, paper_owner) =
        assign_greedy_matches(&edges, audio_names.len(), paper_keys.len(), &mut result);
    mark_conflict_matches(&scores, &audio_used, &paper_owner, &mut result);
    result
}

type ScoreMatrix = Vec<Vec<u32>>;
type MatchEdge = (u32, usize, usize);

fn build_score_matrix_and_edges(
    audio_names: &[&str],
    paper_keys: &[&str],
) -> (ScoreMatrix, Vec<MatchEdge>) {
    let mut scores = vec![vec![0u32; paper_keys.len()]; audio_names.len()];
    let mut edges = Vec::new();
    for (ai, &aname) in audio_names.iter().enumerate() {
        let mut row_max = 0u32;
        for (pi, &pkey) in paper_keys.iter().enumerate() {
            let s = score_audio_paper_pair(pkey, aname);
            scores[ai][pi] = s;
            row_max = row_max.max(s);
        }
        // 高置信精确命中的音频禁止降级到低分兄弟试卷
        let threshold = if row_max >= HIGH_CONF_SCORE {
            HIGH_CONF_SCORE
        } else {
            MIN_MATCH_SCORE
        };
        for (pi, &s) in scores[ai].iter().enumerate() {
            if s >= threshold {
                edges.push((s, ai, pi));
            }
        }
    }
    edges.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    (scores, edges)
}

fn assign_greedy_matches(
    edges: &[(u32, usize, usize)],
    n_audio: usize,
    n_paper: usize,
    result: &mut [BatchMatchItem],
) -> (Vec<bool>, Vec<Option<usize>>) {
    let mut audio_used = vec![false; n_audio];
    let mut paper_owner = vec![None; n_paper];
    for &(score, ai, pi) in edges {
        if audio_used[ai] || paper_owner[pi].is_some() {
            continue;
        }
        audio_used[ai] = true;
        paper_owner[pi] = Some(ai);
        result[ai] = BatchMatchItem {
            audio_idx: ai,
            paper_idx: Some(pi),
            score,
            confidence: if score >= HIGH_CONF_SCORE {
                MatchConfidence::High
            } else {
                MatchConfidence::Medium
            },
        };
    }
    (audio_used, paper_owner)
}

fn mark_conflict_matches(
    scores: &[Vec<u32>],
    audio_used: &[bool],
    paper_owner: &[Option<usize>],
    result: &mut [BatchMatchItem],
) {
    for (ai, row) in scores.iter().enumerate() {
        if audio_used[ai] {
            continue;
        }
        let best = row
            .iter()
            .enumerate()
            .max_by_key(|&(_, s)| s)
            .map(|(pi, &s)| (pi, s));
        if let Some((pi, best_score)) = best.filter(|&(_, s)| s >= MIN_MATCH_SCORE) {
            result[ai] = BatchMatchItem {
                audio_idx: ai,
                paper_idx: Some(pi),
                score: best_score,
                confidence: MatchConfidence::Conflict,
            };
            if let Some(owner_ai) = paper_owner[pi] {
                result[owner_ai].confidence = MatchConfidence::Conflict;
            }
        }
    }
}

fn extract_generic_index(text: &str) -> Option<usize> {
    for prefix in [
        "test", "unit", "set", "lesson", "track", "model", "第", "套", "试卷", "试题",
    ] {
        if let Some(n) = extract_tagged_number(text, prefix) {
            if n > 0 {
                return Some(n);
            }
        }
    }
    let trimmed = text.trim_start();
    let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !digits.is_empty() && digits.len() <= 3 {
        if let Ok(n) = digits.parse::<usize>() {
            if n > 0 {
                return Some(n);
            }
        }
    }
    None
}

fn collapse_ascii_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn contains_with_digit_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let ends_digit = needle.as_bytes().last().is_some_and(u8::is_ascii_digit);
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let after = abs + needle.len();
        let next_digit = haystack
            .as_bytes()
            .get(after)
            .is_some_and(u8::is_ascii_digit);
        if !ends_digit || !next_digit {
            return true;
        }
        start = abs + needle.len().max(1);
    }
    false
}

fn extract_tagged_number(text: &str, prefix: &str) -> Option<usize> {
    let pos = text.find(prefix)?;
    let rest = text[pos + prefix.len()..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

fn extract_paper_letter(text: &str) -> Option<char> {
    let pos = text.find("试卷")?;
    text[pos + "试卷".len()..]
        .trim_start()
        .chars()
        .next()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
}
