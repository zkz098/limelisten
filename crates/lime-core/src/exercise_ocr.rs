//! 扫描版试题 OCR 文本后处理：
//! 1. 修复《听力宝典》等试卷中圆圈题号（`①` / `?` / `0` / 缺失题号）与圆圈选项（`O` / `③` / `@`）；
//! 2. 解析 PDF 页码范围字符串（如 `"1-3, 5"`）；
//! 3. 按 `试卷A` / `试卷B` 等标题拆分多套试题。

use regex::Regex;
use std::sync::OnceLock;

/// 解析用户输入的页码范围（1-based，如 `"1-3, 5"`），返回去重排序后的 0-based 页码下标。
/// 空字符串返回 `Ok(None)`（表示全部页面）。
pub fn parse_page_range(spec: &str, total_pages: usize) -> Result<Option<Vec<usize>>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut pages = Vec::new();
    for part in trimmed.split([',', '，', ';', '；']) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once(['-', '~', '—', '–']) {
            let start: usize = a.trim().parse().map_err(|_| format!("无效页码: {p}"))?;
            let end: usize = b.trim().parse().map_err(|_| format!("无效页码: {p}"))?;
            if start == 0 || end == 0 || start > end {
                return Err(format!("无效页码范围: {p}"));
            }
            for page in start..=end.min(total_pages) {
                pages.push(page - 1);
            }
        } else {
            let page: usize = p.parse().map_err(|_| format!("无效页码: {p}"))?;
            if page == 0 {
                return Err(format!("页码须从 1 开始: {p}"));
            }
            if page <= total_pages {
                pages.push(page - 1);
            }
        }
    }
    pages.sort_unstable();
    pages.dedup();
    if pages.is_empty() {
        return Err(format!("页码超出总页数（共 {total_pages} 页）"));
    }
    Ok(Some(pages))
}

/// 按 `试卷A` / `试卷B` 等试卷标题拆分 OCR 文本；若未检测到多套试卷，返回单元素列表。
pub fn split_ocr_papers(text: &str) -> Vec<(String, String)> {
    static RE_PAPER: OnceLock<Regex> = OnceLock::new();
    let re = RE_PAPER.get_or_init(|| {
        Regex::new(r"^(?:试卷\s*[A-Za-zＡ-Ｚ0-9]+|模拟试题\s*\d+(?:\s*试卷\s*[A-Za-zＡ-Ｚ])?)$")
            .unwrap()
    });

    let mut papers: Vec<(String, Vec<&str>)> = Vec::new();
    let mut cur_title: Option<String> = None;
    let mut cur_lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        let norm = normalize_fullwidth_ascii(line.trim());
        if re.is_match(&norm) {
            if let Some(title) = cur_title.take() {
                papers.push((title, std::mem::take(&mut cur_lines)));
            } else if !cur_lines.is_empty() {
                // 丢弃第一套试卷前的封面页眉（如「宝典 / 高考英语听力模拟试题」）
                cur_lines.clear();
            }
            cur_title = Some(norm);
        } else {
            cur_lines.push(line);
        }
    }

    if let Some(title) = cur_title {
        papers.push((title, cur_lines));
    }

    if papers.is_empty() {
        return vec![("全部内容".to_string(), text.to_string())];
    }

    papers
        .into_iter()
        .map(|(t, lines)| {
            let body = format!("{t}\n{}", lines.join("\n"));
            (t, body)
        })
        .collect()
}

/// 对 OCR 识别出的听力试题文本做启发式修复：
/// - 截断末尾词汇表（`Useful Words and Phrases` 等）
/// - 修复缺失或被误识的圆圈题号（`?`、`①`、`0`、`12`、`9)` 等）
/// - 将圆圈选项（`O`、`③`、`@`、裸 `A`/`B`/`C` 及合并在一行的三选项）规范为 `A. ... B. ... C. ...`
pub fn normalize_ocr_exercise_text(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut expected_q = 1u32;
    let mut in_question = false;
    let mut next_opt_idx = 0usize;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let norm_line = normalize_fullwidth_ascii(line);
        if is_ocr_footer_heading(&norm_line) {
            break;
        }
        if is_paper_or_section_heading(&norm_line) {
            if norm_line.starts_with("试卷") {
                expected_q = 1;
            }
            in_question = false;
            next_opt_idx = 0;
            out.push(norm_line);
            continue;
        }

        if let Some(stem) = try_parse_question_stem(&norm_line, expected_q, in_question) {
            out.push(format!("{expected_q}. {stem}"));
            expected_q += 1;
            in_question = true;
            next_opt_idx = 0;
            continue;
        }

        if in_question && !is_chinese_instruction(&norm_line) {
            if next_opt_idx >= 3 && norm_line.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let opts = split_ocr_options(&norm_line, &mut next_opt_idx);
            if !opts.is_empty() {
                out.push(opts.join("  "));
                continue;
            }
        }

        out.push(norm_line);
    }

    out.join("\n")
}

fn normalize_fullwidth_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'Ａ'..='Ｚ' => char::from_u32(c as u32 - 'Ａ' as u32 + 'A' as u32).unwrap_or(c),
            'ａ'..='ｚ' => char::from_u32(c as u32 - 'ａ' as u32 + 'a' as u32).unwrap_or(c),
            '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32).unwrap_or(c),
            _ => c,
        })
        .collect()
}

fn is_ocr_footer_heading(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.starts_with("useful words") || lower.starts_with("words and phrases")
}

fn is_paper_or_section_heading(line: &str) -> bool {
    line.starts_with("试卷")
        || line.starts_with("模拟试题")
        || line.starts_with("第一节")
        || line.starts_with("第二节")
        || line.starts_with("听下面")
}

fn is_chinese_instruction(line: &str) -> bool {
    let cjk = line
        .chars()
        .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
        .count();
    cjk >= 4
}

fn try_parse_question_stem(line: &str, expected_q: u32, in_question: bool) -> Option<String> {
    if is_chinese_instruction(line) {
        return None;
    }

    // 1. 显式数字/圆圈/误识前缀 + 英文问句（以 ? 或 : 结尾，或明显是题干）
    static RE_CORRUPT_STEM: OnceLock<Regex> = OnceLock::new();
    let re = RE_CORRUPT_STEM.get_or_init(|| {
        Regex::new(r"^(?:\d{1,2}\s*[.、):]?|[?？①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳O@])\s*([A-Z].+)$").unwrap()
    });
    if let Some(caps) = re.captures(line) {
        let body = caps.get(1)?.as_str().trim();
        if looks_like_question_body(body) {
            return Some(body.to_string());
        }
    }

    // 2. 完全丢失题号的纯英文问句（如 "What is Karen doing?"）
    let _ = (expected_q, in_question);
    if looks_like_question_body(line) && !starts_with_option_marker(line) {
        return Some(line.to_string());
    }
    None
}

fn looks_like_question_body(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.len() < 8 {
        return false;
    }
    trimmed.ends_with('?') || trimmed.ends_with('？')
}

fn starts_with_option_marker(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'A'..=b'D') && matches!(b[1], b' ' | b'.') {
        return true;
    }
    s.starts_with("O ") || s.starts_with("@ ") || s.starts_with('③')
}

fn split_ocr_options(line: &str, next_opt_idx: &mut usize) -> Vec<String> {
    static RE_SPLIT: OnceLock<Regex> = OnceLock::new();
    let re =
        RE_SPLIT.get_or_init(|| Regex::new(r"(?:^|\s+)(?:[A-D][.、\s]\s*|[O@]\s+|③\s*)").unwrap());

    let mut raw_parts: Vec<String> = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(line) {
        let seg = line[last..m.start()].trim();
        if !seg.is_empty() {
            raw_parts.push(seg.to_string());
        }
        last = m.end();
    }
    let tail = line[last..].trim();
    if !tail.is_empty() {
        raw_parts.push(tail.to_string());
    }

    // 针对漏掉字母标记但以句号分隔的多选项行（如 "Within 20 minutes.  Within 30 minutes."）再拆分一次
    let mut expanded = Vec::new();
    for part in raw_parts {
        split_sentence_options(&part, &mut expanded);
    }

    let mut out = Vec::with_capacity(expanded.len());
    for part in expanded {
        let clean = strip_sticky_option_prefix(&part);
        if clean.is_empty() {
            continue;
        }
        let letter = match *next_opt_idx {
            0 => 'A',
            1 => 'B',
            2 => 'C',
            _ => 'D',
        };
        *next_opt_idx = (*next_opt_idx + 1).min(3);
        out.push(format!("{letter}. {clean}"));
    }
    out
}

fn split_sentence_options(part: &str, out: &mut Vec<String>) {
    let mut start = 0usize;
    let bytes = part.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'.' && (bytes[i + 1] == b' ' || matches!(bytes[i + 1], b'O' | b'@')) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && (bytes[j].is_ascii_uppercase() || matches!(bytes[j], b'O' | b'@'))
            {
                let seg = part[start..=i].trim();
                if !seg.is_empty() {
                    out.push(seg.to_string());
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    let rest = part[start..].trim();
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
}

fn strip_sticky_option_prefix(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.len() >= 3
        && matches!(bytes[0], b'A'..=b'D')
        && bytes[1].is_ascii_uppercase()
        && bytes[2].is_ascii_lowercase()
    {
        return &s[1..];
    }
    s.trim_start_matches(['O', '@', '③', '①', '②', '④', ' '])
}

#[cfg(test)]
mod tests {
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
        assert!(fixed.contains("A. Creating digital art.  B. Signing up for a competition.  C. Reading news on the Internet."));
        assert!(fixed.contains("2. How long can a presentation be?"));
        assert!(
            fixed.contains("A. Within 15 minutes.  B. Within 20 minutes.  C. Within 30 minutes.")
        );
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
}
