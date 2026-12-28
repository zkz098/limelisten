//! PDF 页码范围解析、OCR 试卷拆分与多套试卷目录构建。

use super::normalize::normalize_fullwidth_ascii;
use super::{PageHeaderHit, PdfPaperEntry};
use regex::Regex;
use std::collections::HashMap;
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
        if !p.is_empty() {
            parse_page_range_part(p, total_pages, &mut pages)?;
        }
    }
    pages.sort_unstable();
    pages.dedup();
    if pages.is_empty() {
        return Err(format!("页码超出总页数（共 {total_pages} 页）"));
    }
    Ok(Some(pages))
}

fn parse_page_range_part(
    p: &str,
    total_pages: usize,
    pages: &mut Vec<usize>,
) -> Result<(), String> {
    if let Some((a, b)) = p.split_once(['-', '~', '—', '–']) {
        let start: usize = a.trim().parse().map_err(|_| format!("无效页码: {p}"))?;
        let end: usize = b.trim().parse().map_err(|_| format!("无效页码: {p}"))?;
        if start == 0 || end == 0 || start > end {
            return Err(format!("无效页码范围: {p}"));
        }
        for page in start..=end.min(total_pages) {
            pages.push(page - 1);
        }
        return Ok(());
    }
    let page: usize = p.parse().map_err(|_| format!("无效页码: {p}"))?;
    if page == 0 {
        return Err(format!("页码须从 1 开始: {p}"));
    }
    if page <= total_pages {
        pages.push(page - 1);
    }
    Ok(())
}

pub(super) fn parse_paper_marker(norm: &str) -> Option<String> {
    static RE_PAPER: OnceLock<Regex> = OnceLock::new();
    let re = RE_PAPER.get_or_init(|| Regex::new(r"^试卷\s*([A-Za-z0-9]+)$").unwrap());
    re.captures(norm)
        .map(|c| format!("试卷{}", c[1].to_ascii_uppercase()))
}

pub(super) fn parse_numbered_mock(norm: &str) -> Option<(usize, Option<String>)> {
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

pub(super) fn is_exam_title_line(norm: &str) -> bool {
    norm.contains("听力模拟试题")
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
    let sorted_pages: Vec<Vec<&PageHeaderHit>> = pages_hits
        .iter()
        .map(|hits| {
            let mut sorted: Vec<&PageHeaderHit> = hits.iter().collect();
            sorted.sort_by(|a, b| a.y_ratio.total_cmp(&b.y_ratio));
            sorted
        })
        .collect();

    let raw_explicit: Vec<Option<usize>> = sorted_pages
        .iter()
        .filter_map(|sorted| {
            find_exam_title_hit(sorted).map(|hit| extract_page_explicit_set(sorted, hit))
        })
        .collect();
    let resolved_sets = resolve_exam_set_numbers(&raw_explicit);

    let mut entries: Vec<PdfPaperEntry> = Vec::new();
    let mut cur_set: Option<usize> = None;
    let mut next_auto_set = 1usize;
    let mut exam_ord = 0usize;

    for (page_idx, sorted) in sorted_pages.iter().enumerate() {
        let exam_hit = find_exam_title_hit(sorted);
        let exam_y = if let Some(hit) = exam_hit {
            let explicit = resolved_sets.get(exam_ord).copied().flatten();
            exam_ord += 1;
            let n = explicit.unwrap_or(next_auto_set);
            cur_set = Some(n);
            next_auto_set = n + 1;
            Some(hit.y_ratio)
        } else {
            None
        };
        append_page_catalog_entries(
            sorted,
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

fn find_exam_title_hit<'a>(sorted_hits: &[&'a PageHeaderHit]) -> Option<&'a PageHeaderHit> {
    sorted_hits
        .iter()
        .copied()
        .find(|h| is_exam_title_line(&normalize_fullwidth_ascii(h.text.trim())))
}

fn extract_page_explicit_set(
    sorted_hits: &[&PageHeaderHit],
    exam_hit: &PageHeaderHit,
) -> Option<usize> {
    let norm = normalize_fullwidth_ascii(exam_hit.text.trim());
    extract_set_num_from_exam_line(&norm).or_else(|| {
        sorted_hits
            .iter()
            .filter(|h| h.y_ratio < 0.25)
            .find_map(|h| parse_standalone_set_num(&normalize_fullwidth_ascii(h.text.trim())))
    })
}

fn resolve_exam_set_numbers(raw_explicit: &[Option<usize>]) -> Vec<Option<usize>> {
    let mut votes: HashMap<usize, usize> = HashMap::new();
    let mut total_valid_votes = 0usize;
    for (ord, &maybe_num) in raw_explicit.iter().enumerate() {
        if let Some(num) = maybe_num {
            if num > ord {
                *votes.entry(num - ord).or_insert(0) += 1;
                total_valid_votes += 1;
            }
        }
    }

    let mut best: Option<(usize, usize)> = None;
    let mut tied = false;
    for (base, count) in votes {
        match best {
            None => {
                best = Some((base, count));
                tied = false;
            }
            Some((_, best_count)) if count > best_count => {
                best = Some((base, count));
                tied = false;
            }
            Some((_, best_count)) if count == best_count => {
                tied = true;
            }
            _ => {}
        }
    }

    if let Some((best_base, best_votes)) = best {
        let use_consensus = (best_votes >= 2 && !tied) || total_valid_votes == 1;
        if use_consensus {
            return (0..raw_explicit.len())
                .map(|ord| Some(best_base + ord))
                .collect();
        }
    }
    raw_explicit.to_vec()
}

fn parse_exam_top_paper_marker(sorted: &[&PageHeaderHit], exam_y: f32) -> Option<String> {
    sorted.iter().find_map(|h| {
        if h.y_ratio <= exam_y || h.y_ratio >= exam_y + 0.12 {
            return None;
        }
        let norm = normalize_fullwidth_ascii(h.text.trim());
        (norm.starts_with("试卷") && norm.chars().count() <= 4).then(|| "试卷A".to_string())
    })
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
    if !had_marker {
        if let Some(marker) = exam_y.and_then(|ey| parse_exam_top_paper_marker(sorted, ey)) {
            close_prev_catalog_entry(entries, page_idx, true);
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
            return;
        }
        if exam_y.is_none() {
            append_numbered_mock_entries(sorted, page_idx, cur_set, next_auto_set, entries);
        }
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
