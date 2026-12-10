//! 扫描版试题 OCR 文本后处理：
//! 1. 修复《听力宝典》等试卷中圆圈题号（`①` / `?` / `0` / 缺失题号）与圆圈选项（`O` / `③` / `@`）；
//! 2. 解析 PDF 页码范围字符串（如 `"1-3, 5"`）；
//! 3. 按 `试卷A` / `试卷B` 等标题拆分多套试题、生成 PDF 试卷目录并匹配音频文件名。

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

/// 多套试卷 PDF 的目录条目。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfPaperEntry {
    /// 供 UI 展示的标题，如 `"模拟试题1 试卷A (P1-2)"`。
    pub title: String,
    /// 用于匹配音频文件名的规范化关键字，如 `"模拟试题1 试卷A"`。
    pub match_key: String,
    /// 起始页（0-based，含）。
    pub start_page: usize,
    /// 结束页（0-based，含）。
    pub end_page: usize,
    /// 试卷内小标记，如 `"试卷A"` / `"试卷B"`。
    pub paper_marker: String,
}

/// 单页轻量级标题扫描命中的文本行及纵向相对位置。
#[derive(Debug, Clone)]
pub struct PageHeaderHit {
    pub text: String,
    /// 文本框纵向中心在页面高度中的比例 `[0.0, 1.0]`。
    pub y_ratio: f32,
}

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

fn parse_paper_marker(norm: &str) -> Option<String> {
    static RE_PAPER: OnceLock<Regex> = OnceLock::new();
    let re = RE_PAPER.get_or_init(|| Regex::new(r"^试卷\s*([A-Za-z0-9]+)$").unwrap());
    re.captures(norm)
        .map(|c| format!("试卷{}", c[1].to_ascii_uppercase()))
}

fn parse_numbered_mock(norm: &str) -> Option<(usize, Option<String>)> {
    static RE_MOCK: OnceLock<Regex> = OnceLock::new();
    let re = RE_MOCK
        .get_or_init(|| Regex::new(r"^模拟试题\s*(\d{1,2})(?:\s*试卷\s*([A-Za-z]))?$").unwrap());
    let caps = re.captures(norm)?;
    let num = caps[1].parse::<usize>().ok()?;
    let paper = caps
        .get(2)
        .map(|m| format!("试卷{}", m.as_str().to_ascii_uppercase()));
    Some((num, paper))
}

fn parse_standalone_set_num(norm: &str) -> Option<usize> {
    if !(1..=2).contains(&norm.len()) || !norm.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n = norm.parse::<usize>().ok()?;
    (1..=99).contains(&n).then_some(n)
}

fn is_exam_title_line(norm: &str) -> bool {
    norm.contains("高考英语听力模拟试题") || norm.contains("英语听力模拟试题")
}

fn extract_set_num_from_exam_line(norm: &str) -> Option<usize> {
    static RE_NUM: OnceLock<Regex> = OnceLock::new();
    let re = RE_NUM.get_or_init(|| Regex::new(r"(?:^|\D)(\d{1,2})(?:\D|$)").unwrap());
    let caps = re.captures(norm)?;
    let n = caps[1].parse::<usize>().ok()?;
    (1..=99).contains(&n).then_some(n)
}

fn deduplicate_paper_titles(papers: Vec<(String, Vec<&str>)>) -> Vec<(String, String)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (title, _) in &papers {
        *counts.entry(title.clone()).or_insert(0) += 1;
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    papers
        .into_iter()
        .map(|(t, lines)| {
            let unique_title = if counts.get(&t).copied().unwrap_or(0) > 1 {
                let idx = seen.entry(t.clone()).or_insert(0);
                *idx += 1;
                format!("{t} #{idx}")
            } else {
                t
            };
            let body = format!("{unique_title}\n{}", lines.join("\n"));
            (unique_title, body)
        })
        .collect()
}

/// 按 `试卷A` / `试卷B` 等试卷标题拆分 OCR 文本；若检测到多套模拟试题会自动冠以套号（如 `模拟试题1 试卷A`）。
pub fn split_ocr_papers(text: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut papers: Vec<(String, Vec<&str>)> = Vec::new();
    let mut cur_title: Option<String> = None;
    let mut cur_lines: Vec<&str> = Vec::new();
    let mut cur_set: Option<usize> = None;
    let mut next_auto_set = 1usize;

    for (idx, &line) in lines.iter().enumerate() {
        let norm = normalize_fullwidth_ascii(line.trim());
        if is_exam_title_line(&norm) {
            let explicit =
                extract_set_num_from_exam_line(&norm).or_else(|| adjacent_set_num(&lines, idx));
            let n = explicit.unwrap_or(next_auto_set);
            cur_set = Some(n);
            next_auto_set = n + 1;
            continue;
        }
        if let Some((num, maybe_paper)) = parse_numbered_mock(&norm) {
            cur_set = Some(num);
            next_auto_set = num + 1;
            let title = match maybe_paper {
                Some(p) => format!("模拟试题{num} {p}"),
                None => format!("模拟试题{num}"),
            };
            push_paper_section(&mut papers, &mut cur_title, &mut cur_lines, title);
            continue;
        }
        if let Some(marker) = parse_paper_marker(&norm) {
            let title = match cur_set {
                Some(n) => format!("模拟试题{n} {marker}"),
                None => marker,
            };
            push_paper_section(&mut papers, &mut cur_title, &mut cur_lines, title);
            continue;
        }
        cur_lines.push(line);
    }

    if let Some(title) = cur_title {
        papers.push((title, cur_lines));
    }
    if papers.is_empty() {
        return vec![("全部内容".to_string(), text.to_string())];
    }
    deduplicate_paper_titles(papers)
}

fn adjacent_set_num(lines: &[&str], idx: usize) -> Option<usize> {
    let prev = idx
        .checked_sub(1)
        .and_then(|i| lines.get(i))
        .map(|s| normalize_fullwidth_ascii(s.trim()))
        .and_then(|s| parse_standalone_set_num(&s));
    if prev.is_some() {
        return prev;
    }
    lines
        .get(idx + 1)
        .map(|s| normalize_fullwidth_ascii(s.trim()))
        .and_then(|s| parse_standalone_set_num(&s))
}

fn push_paper_section<'a>(
    papers: &mut Vec<(String, Vec<&'a str>)>,
    cur_title: &mut Option<String>,
    cur_lines: &mut Vec<&'a str>,
    new_title: String,
) {
    if let Some(title) = cur_title.take() {
        papers.push((title, std::mem::take(cur_lines)));
    } else if !cur_lines.is_empty() {
        cur_lines.clear();
    }
    *cur_title = Some(new_title);
}

/// 根据每页轻量扫描得到的标题候选，构建整本 PDF 的试卷目录（含 0-based 页码范围）。
pub fn build_pdf_catalog(pages_hits: &[Vec<PageHeaderHit>]) -> Vec<PdfPaperEntry> {
    let mut entries: Vec<PdfPaperEntry> = Vec::new();
    let mut cur_set: Option<usize> = None;
    let mut next_auto_set = 1usize;

    for (page_idx, hits) in pages_hits.iter().enumerate() {
        let mut sorted: Vec<&PageHeaderHit> = hits.iter().collect();
        sorted.sort_by(|a, b| a.y_ratio.total_cmp(&b.y_ratio));
        let exam_y = detect_page_exam_set(&sorted, &mut cur_set, &mut next_auto_set);
        append_page_catalog_entries(
            &sorted,
            page_idx,
            exam_y,
            &mut cur_set,
            &mut next_auto_set,
            &mut entries,
        );
    }

    if let Some(last) = entries.last_mut() {
        last.end_page = pages_hits.len().saturating_sub(1).max(last.start_page);
    }
    finalize_catalog_titles(&mut entries);
    entries
}

fn append_page_catalog_entries(
    sorted: &[&PageHeaderHit],
    page_idx: usize,
    exam_y: Option<f32>,
    cur_set: &mut Option<usize>,
    next_auto_set: &mut usize,
    entries: &mut Vec<PdfPaperEntry>,
) {
    let mut had_marker = false;
    for hit in sorted {
        let norm = normalize_fullwidth_ascii(hit.text.trim());
        let Some(marker) = parse_paper_marker(&norm) else {
            continue;
        };
        had_marker = true;
        let starts_near_top =
            hit.y_ratio < 0.30 || exam_y.is_some_and(|ey| ey < 0.25 && hit.y_ratio < 0.38);
        close_prev_catalog_entry(entries, page_idx, starts_near_top);
        let match_key = match *cur_set {
            Some(n) => format!("模拟试题{n} {marker}"),
            None => marker.clone(),
        };
        entries.push(PdfPaperEntry {
            title: String::new(),
            match_key,
            start_page: page_idx,
            end_page: page_idx,
            paper_marker: marker,
        });
    }
    if !had_marker && exam_y.is_none() {
        append_numbered_mock_entries(sorted, page_idx, cur_set, next_auto_set, entries);
    }
}

fn append_numbered_mock_entries(
    sorted: &[&PageHeaderHit],
    page_idx: usize,
    cur_set: &mut Option<usize>,
    next_auto_set: &mut usize,
    entries: &mut Vec<PdfPaperEntry>,
) {
    for hit in sorted {
        let norm = normalize_fullwidth_ascii(hit.text.trim());
        let Some((num, maybe_paper)) = parse_numbered_mock(&norm) else {
            continue;
        };
        *cur_set = Some(num);
        *next_auto_set = num + 1;
        close_prev_catalog_entry(entries, page_idx, hit.y_ratio < 0.30);
        let marker = maybe_paper.unwrap_or_else(|| format!("模拟试题{num}"));
        let match_key = if marker.starts_with("模拟试题") {
            marker.clone()
        } else {
            format!("模拟试题{num} {marker}")
        };
        entries.push(PdfPaperEntry {
            title: String::new(),
            match_key,
            start_page: page_idx,
            end_page: page_idx,
            paper_marker: marker,
        });
    }
}

fn detect_page_exam_set(
    sorted_hits: &[&PageHeaderHit],
    cur_set: &mut Option<usize>,
    next_auto_set: &mut usize,
) -> Option<f32> {
    let exam_hit = sorted_hits
        .iter()
        .find(|h| is_exam_title_line(&normalize_fullwidth_ascii(h.text.trim())))?;
    let norm = normalize_fullwidth_ascii(exam_hit.text.trim());
    let explicit = extract_set_num_from_exam_line(&norm).or_else(|| {
        sorted_hits
            .iter()
            .filter(|h| h.y_ratio < 0.25)
            .find_map(|h| parse_standalone_set_num(&normalize_fullwidth_ascii(h.text.trim())))
    });
    let n = explicit.unwrap_or(*next_auto_set);
    *cur_set = Some(n);
    *next_auto_set = n + 1;
    Some(exam_hit.y_ratio)
}

fn close_prev_catalog_entry(entries: &mut [PdfPaperEntry], page_idx: usize, starts_near_top: bool) {
    if let Some(prev) = entries.last_mut() {
        prev.end_page = if starts_near_top {
            page_idx.saturating_sub(1).max(prev.start_page)
        } else {
            page_idx.max(prev.start_page)
        };
    }
}

fn finalize_catalog_titles(entries: &mut [PdfPaperEntry]) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for entry in entries.iter() {
        *counts.entry(entry.match_key.clone()).or_insert(0) += 1;
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    for entry in entries.iter_mut() {
        if counts.get(&entry.match_key).copied().unwrap_or(0) > 1 {
            let idx = seen.entry(entry.match_key.clone()).or_insert(0);
            *idx += 1;
            entry.match_key = format!("{} #{idx}", entry.match_key);
        }
        let page_tag = if entry.start_page == entry.end_page {
            format!("P{}", entry.start_page + 1)
        } else {
            format!("P{}-{}", entry.start_page + 1, entry.end_page + 1)
        };
        entry.title = format!("{} ({page_tag})", entry.match_key);
    }
}

/// 根据音频文件名在候选试卷标题/关键字列表中匹配最佳下标（避免 `模拟试题1` 误命中 `模拟试题10`）。
pub fn pick_best_paper_index(keys: &[&str], audio_name: &str) -> usize {
    if keys.is_empty() {
        return 0;
    }
    let audio_norm = collapse_ascii_ws(&normalize_fullwidth_ascii(audio_name)).to_ascii_lowercase();
    let audio_set = extract_tagged_number(&audio_norm, "模拟试题");
    let audio_paper = extract_paper_letter(&audio_norm);

    let mut best_idx = 0usize;
    let mut best_score = 0u32;
    for (idx, &raw_key) in keys.iter().enumerate() {
        let key_norm = collapse_ascii_ws(&normalize_fullwidth_ascii(raw_key)).to_ascii_lowercase();
        let mut score = 0u32;
        if contains_with_digit_boundary(&audio_norm, &key_norm) {
            score = score.max(100);
        }
        let key_set = extract_tagged_number(&key_norm, "模拟试题");
        let key_paper = extract_paper_letter(&key_norm);
        if let (Some(as_n), Some(ks_n)) = (audio_set, key_set) {
            if as_n == ks_n {
                score = score.max(if audio_paper.is_some() && audio_paper == key_paper {
                    95
                } else {
                    60
                });
            }
        } else if audio_paper.is_some() && audio_paper == key_paper {
            score = score.max(40);
        }
        if score == 0 && !key_norm.is_empty() && audio_norm.contains(&key_norm) {
            score = 20;
        }
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    best_idx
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
            out.push(norm_line);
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
    let compact: String = line
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    compact.starts_with("usefulwords") || compact.starts_with("wordsandphrases")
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
}
