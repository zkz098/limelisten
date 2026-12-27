//! OCR 识别试题文本清洗、题干修复与选项拆行。

use super::catalog::{is_exam_title_line, parse_numbered_mock};
use regex::Regex;
use std::sync::OnceLock;

struct OcrNormState {
    expected_q: u32,
    in_question: bool,
    next_opt_idx: usize,
    skipping_footer: bool,
}

impl OcrNormState {
    fn new() -> Self {
        Self {
            expected_q: 1,
            in_question: false,
            next_opt_idx: 0,
            skipping_footer: false,
        }
    }

    fn push_line(&mut self, raw_line: &str, out: &mut Vec<String>) {
        if raw_line.contains('\x0c') {
            self.skipping_footer = false;
        }
        let cleaned = raw_line.replace('\x0c', "");
        let line = cleaned.trim();
        if line.is_empty() {
            return;
        }
        let norm_line = normalize_fullwidth_ascii(line);
        if matches!(norm_line.as_str(), "第三部分" | "第三邮分" | "每三部分")
            && out.last().is_some_and(|l| l == "模拟试题")
        {
            return;
        }
        if is_ocr_footer_heading(&norm_line) {
            self.skipping_footer = true;
            self.in_question = false;
            self.next_opt_idx = 0;
            return;
        }
        let is_heading = is_paper_or_section_heading(&norm_line) || is_exam_title_line(&norm_line);
        if self.skipping_footer && !is_heading {
            return;
        }
        self.skipping_footer = false;
        if is_heading {
            if norm_line.starts_with("试卷") || parse_numbered_mock(&norm_line).is_some() {
                self.expected_q = 1;
            }
            self.in_question = false;
            self.next_opt_idx = 0;
            if norm_line.starts_with("模拟试题") && parse_numbered_mock(&norm_line).is_none() {
                out.push("模拟试题".to_string());
            } else {
                out.push(norm_line);
            }
            return;
        }
        self.push_body_line(norm_line, out);
    }

    fn push_body_line(&mut self, norm_line: String, out: &mut Vec<String>) {
        if let Some(stem) = try_parse_question_stem(&norm_line, self.expected_q, self.in_question) {
            out.push(format!("{}. {stem}", self.expected_q));
            self.expected_q += 1;
            self.in_question = true;
            self.next_opt_idx = 0;
            return;
        }
        if self.in_question && !is_chinese_instruction(&norm_line) {
            if norm_line.len() >= 2
                && norm_line.starts_with('0')
                && norm_line.chars().all(|c| c.is_ascii_digit())
            {
                return;
            }
            if norm_line
                .chars()
                .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
            {
                return;
            }
            if self.next_opt_idx >= 3 && norm_line.chars().all(|c| c.is_ascii_digit()) {
                return;
            }
            let opts = split_ocr_options(&norm_line, &mut self.next_opt_idx);
            if !opts.is_empty() {
                out.push(opts.join("  "));
                return;
            }
        }
        out.push(norm_line);
    }
}

/// 对 OCR 识别出的听力试题文本做启发式修复：
/// - 跳过每页末尾词汇表（`Useful Words and Phrases` 等），并在换页符 `\x0c` 或新试卷标题处恢复
/// - 修复缺失或被误识的圆圈题号（`?`、`①`、`0`、`12`、`9)` 等）
/// - 将圆圈选项（`O`、`③`、`@`、裸 `A`/`B`/`C` 及合并在一行的三选项）规范为 `A. ... B. ... C. ...`
pub fn normalize_ocr_exercise_text(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut state = OcrNormState::new();
    for raw_line in raw.lines() {
        state.push_line(raw_line, &mut out);
    }
    out.join("\n")
}

pub(super) fn normalize_fullwidth_ascii(s: &str) -> String {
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
    let compact: String = line
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    compact.starts_with("usefulwords")
        || compact.starts_with("wordsandphrases")
        || ((compact.contains("phrases")
            || compact.contains("phases")
            || compact.contains("prases"))
            && (compact.contains("usef")
                || compact.contains("usf")
                || compact.contains("word")
                || compact.contains("ward")))
        || (compact.starts_with("ue") && compact.contains("rd") && compact.ends_with("ph"))
        || compact == "uewordadp"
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

    static RE_CORRUPT_STEM: OnceLock<Regex> = OnceLock::new();
    let re = RE_CORRUPT_STEM.get_or_init(|| {
        Regex::new(r"^(?:\d{1,2}\s*[.、):]?\s*[©®Θ☺①-⑳]?|[?？①-⑳©®Θ☺O@])\s*([A-Z].+)$").unwrap()
    });
    if let Some(caps) = re.captures(line) {
        let body = caps.get(1)?.as_str().trim();
        if looks_like_question_body(body) {
            return Some(body.to_string());
        }
    }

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

fn is_ocr_circled_marker(c: char) -> bool {
    matches!(c, '©' | '®' | 'Θ' | '☺') || ('①'..='⑳').contains(&c)
}

fn starts_with_option_marker(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'A'..=b'D') && matches!(b[1], b' ' | b'.') {
        return true;
    }
    s.starts_with("O ")
        || s.starts_with("@ ")
        || s.chars().next().is_some_and(is_ocr_circled_marker)
}

fn split_ocr_options(line: &str, next_opt_idx: &mut usize) -> Vec<String> {
    static RE_SPLIT: OnceLock<Regex> = OnceLock::new();
    let re = RE_SPLIT.get_or_init(|| {
        Regex::new(r"(?:^|\s+)(?:(?:[©®Θ☺①-⑳]\s+)?[A-D][.、\s]\s*|[O@]\s+|[©®Θ☺①-⑳]\s*)").unwrap()
    });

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

fn is_abbreviation_before_dot(prefix: &str) -> bool {
    let token = prefix.rsplit([' ', '\t']).next().unwrap_or("");
    if token.is_empty() {
        return true;
    }
    if token.len() == 1 && token.chars().all(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    matches!(
        token.to_ascii_lowercase().as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "st"
            | "no"
            | "vs"
            | "jr"
            | "sr"
            | "a.m"
            | "p.m"
            | "u.s"
            | "u.k"
            | "e.g"
            | "i.e"
    )
}

fn split_sentence_options(part: &str, out: &mut Vec<String>) {
    let mut start = 0usize;
    let bytes = part.as_bytes();
    let mut i = 0usize;
    while i + 2 <= bytes.len() {
        if bytes[i] == b'.' && !is_abbreviation_before_dot(&part[..i]) {
            let after = &part[i + 1..];
            let trimmed = after.trim_start_matches(' ');
            let had_space = trimmed.len() < after.len();
            let prev_lower = part[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_lowercase());
            let next_char = trimmed.chars().next();
            let is_boundary = match next_char {
                Some(c) if is_ocr_circled_marker(c) || matches!(c, 'O' | '@') => true,
                Some(c) if c.is_ascii_uppercase() => had_space || prev_lower,
                Some(c) if had_space && (c.is_ascii_digit() || c == '$') => true,
                Some('-' | '?')
                    if had_space
                        && trimmed[1..]
                            .trim_start()
                            .starts_with(|c: char| c.is_ascii_uppercase()) =>
                {
                    true
                }
                _ => false,
            };
            if is_boundary {
                let seg = part[start..=i].trim();
                if !seg.is_empty() {
                    out.push(seg.to_string());
                }
                start = part.len() - trimmed.len();
                i = start;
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
    let s =
        s.trim_start_matches(|c: char| matches!(c, 'O' | '@' | ' ') || is_ocr_circled_marker(c));
    if s == "-" {
        return "";
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 3
        && matches!(bytes[0], b'-' | b'?' | b'0' | b'6' | b'8')
        && bytes[1] == b' '
        && bytes[2].is_ascii_uppercase()
    {
        return &s[2..];
    }
    if bytes.len() >= 2 && bytes[0] == b'0' && (bytes[1].is_ascii_digit() || bytes[1] == b'$') {
        return &s[1..];
    }
    if bytes.len() >= 3
        && matches!(bytes[0], b'A'..=b'D')
        && ((bytes[1].is_ascii_uppercase()
            && (bytes[2].is_ascii_lowercase()
                || (matches!(bytes[1], b'A' | b'I') && bytes[2] == b' ')))
            || bytes[1] == b'$')
    {
        return &s[1..];
    }
    s
}
