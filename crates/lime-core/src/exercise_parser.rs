//! 智能听力题目解析器：支持纯文本/Markdown 启发式解析与 JSON 结构化解析。

use crate::{ExerciseMode, ExerciseQuestion, MaterialExercise};
use regex::Regex;
use std::collections::HashMap;

pub struct ExerciseParser;

impl ExerciseParser {
    /// 解析输入的文本或 JSON 字符串（自动模式）。
    /// `known_material_count` 是音频当前切分出的材料数（去除引言后），用于在未检测到显式材料头时智能分组。
    pub fn parse(input: &str, known_material_count: usize) -> Vec<MaterialExercise> {
        Self::parse_with_mode(input, known_material_count, ExerciseMode::Auto)
    }

    /// 按指定题目模式解析输入的文本或 JSON 字符串。
    pub fn parse_with_mode(
        input: &str,
        known_material_count: usize,
        mode: ExerciseMode,
    ) -> Vec<MaterialExercise> {
        let sanitized = sanitize_input(input);
        let trimmed = sanitized.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }

        // 1. 尝试作为 JSON 解析
        if let Ok(materials) = serde_json::from_str::<Vec<MaterialExercise>>(trimmed) {
            if !materials.is_empty() {
                return materials;
            }
        }
        if let Ok(questions) = serde_json::from_str::<Vec<ExerciseQuestion>>(trimmed) {
            if !questions.is_empty() {
                let groups = mode.apply_grouping(
                    vec![("材料 1".to_string(), questions)],
                    known_material_count,
                );
                return Self::build_material_exercises(groups);
            }
        }

        // 2. 启发式文本/Markdown 解析
        Self::parse_text(trimmed, known_material_count, mode)
    }

    /// 启发式纯文本解析
    fn parse_text(
        text: &str,
        known_material_count: usize,
        mode: ExerciseMode,
    ) -> Vec<MaterialExercise> {
        let lines: Vec<&str> = text.lines().map(|l| l.trim()).collect();
        let rx = ParserRegexes::new();
        let end_answers = Self::collect_end_answers(&lines, &rx.end_answer_block);
        let mut st = TextParseState::new(mode, end_answers);

        for line in &lines {
            if !st.process_line(line, &rx) {
                break;
            }
        }
        st.finish(known_material_count)
    }

    fn build_material_exercises(
        groups: Vec<(String, Vec<ExerciseQuestion>)>,
    ) -> Vec<MaterialExercise> {
        groups
            .into_iter()
            .enumerate()
            .map(|(i, (title, questions))| MaterialExercise::new(i as u32 + 1, title, questions))
            .collect()
    }

    fn collect_end_answers(lines: &[&str], re_end_answer_block: &Regex) -> HashMap<u32, String> {
        let re_item_ans = Regex::new(r"(\d+)[\.、\s\:\-]+([A-Ga-g])").unwrap();
        let mut end_answers: HashMap<u32, String> = HashMap::new();
        let mut in_end_answer_block = false;

        for line in lines {
            if line.is_empty() {
                continue;
            }
            if re_end_answer_block.is_match(line) {
                in_end_answer_block = true;
                continue;
            }
            if in_end_answer_block {
                for cap in re_item_ans.captures_iter(line) {
                    if let (Some(num_m), Some(ans_m)) = (cap.get(1), cap.get(2)) {
                        if let Ok(num) = num_m.as_str().parse::<u32>() {
                            // 保留首次出现的答案，避免全卷末尾笔试重编题号（如 1-15）覆盖听力答案
                            end_answers
                                .entry(num)
                                .or_insert_with(|| ans_m.as_str().to_ascii_uppercase());
                        }
                    }
                }
            }
        }
        end_answers
    }

    fn is_section_instruction(line: &str) -> bool {
        (line.contains("听下面五段对话")
            || line.contains("听下面5段对话")
            || line.contains("听下面几段材料")
            || line.contains("听下面5段对话或独白"))
            && !line.contains("回答第")
    }

    /// 清理出现在第一道正式题目之前的引言、考前注意事项、试音例题等非试题条目。
    /// 若全卷均无选项（纯题干列表），则不做裁剪以保持兼容。
    fn strip_leading_intro_items(groups: &mut Vec<(String, Vec<ExerciseQuestion>)>) {
        let has_optioned = groups
            .iter()
            .flat_map(|(_, qs)| qs.iter())
            .any(|q| !q.options.is_empty());
        if !has_optioned {
            return;
        }

        let has_positive_optioned = groups
            .iter()
            .flat_map(|(_, qs)| qs.iter())
            .any(|q| q.num >= 1 && !q.options.is_empty());

        let mut seen_real_question = false;
        for (_, questions) in groups.iter_mut() {
            if seen_real_question {
                break;
            }
            let mut keep_from = 0;
            for (idx, q) in questions.iter().enumerate() {
                let is_leading_intro = q.options.is_empty()
                    || (q.num == 0 && has_positive_optioned)
                    || Self::is_intro_or_sample_stem(&q.stem);
                if !is_leading_intro {
                    seen_real_question = true;
                    break;
                }
                keep_from = idx + 1;
            }
            if keep_from > 0 {
                questions.drain(0..keep_from);
            }
        }
        groups.retain(|(_, qs)| !qs.is_empty());
    }

    fn is_intro_or_sample_stem(stem: &str) -> bool {
        let s = stem.trim();
        let prefixes = [
            "例:",
            "例：",
            "例题:",
            "例题：",
            "试音:",
            "试音：",
            "引言:",
            "引言：",
        ];
        if prefixes.iter().any(|p| s.starts_with(p)) {
            return true;
        }
        s.starts_with("听下面")
            && (s.contains("对话")
                || s.contains("独白")
                || s.contains("材料")
                || s.contains("录音"))
    }

    fn should_stop_at_question(mode: ExerciseMode, last_seen: Option<u32>, num: u32) -> bool {
        let Some(prev) = last_seen else {
            return false;
        };
        if let Some(max_q) = mode.max_question_num() {
            if num > max_q || num <= prev {
                return true;
            }
        }
        false
    }

    /// 将一组题目按已知材料数均分或平铺
    pub(crate) fn split_questions_evenly(
        questions: Vec<ExerciseQuestion>,
        material_count: usize,
    ) -> Vec<(String, Vec<ExerciseQuestion>)> {
        if questions.is_empty() {
            return Vec::new();
        }
        let mat_count = material_count.max(1);
        if mat_count == 1 {
            return vec![("材料 1".to_string(), questions)];
        }

        // 尝试均匀切分
        let total = questions.len();
        let chunk_size = total.div_ceil(mat_count);
        let mut out = Vec::new();
        let mut iter = questions.into_iter();

        for i in 1..=mat_count {
            let cur_chunk: Vec<ExerciseQuestion> = iter.by_ref().take(chunk_size).collect();
            if cur_chunk.is_empty() {
                break;
            }
            out.push((format!("材料 {i}"), cur_chunk));
        }

        out
    }

    /// 从单行文本中精确切分出一个或多个 A-G 选项
    fn extract_options_from_line(line: &str) -> Vec<String> {
        // 选项头正则：行首或空格后，跟 [A-G] 或 (A-G)，再跟点/括号/顿号/冒号
        let re_head = Regex::new(
            r"(?i)(?:^|[\s\t]+)(?:(?:\(|（)?([A-G])(?:\)|）|[\.、:：])|([A-G])[\.、:：])\s*",
        )
        .unwrap();

        let matches: Vec<_> = re_head.find_iter(line).collect();
        if matches.is_empty() {
            return Vec::new();
        }

        // 第一个匹配项必须在比较靠近行首的位置（允许少量缩进）
        if matches[0].start() > 4 {
            return Vec::new();
        }

        let mut opts = Vec::new();
        for i in 0..matches.len() {
            let cur_m = &matches[i];
            let next_start = if i + 1 < matches.len() {
                matches[i + 1].start()
            } else {
                line.len()
            };

            // 提取选项标签字母（如 'A'）
            let matched_str = cur_m.as_str().trim();
            let key = matched_str
                .chars()
                .find(|c| c.is_ascii_alphabetic())
                .map(|c| c.to_ascii_uppercase())
                .unwrap_or('A');

            let content = line[cur_m.end()..next_start].trim();
            opts.push(format!("{key}. {content}"));
        }

        opts
    }
}

/// 归一化复制粘贴文本：统一换行与空白，折叠影响结构识别的全角字符，
/// 并清除零宽等不可见格式符。正文中的中文标点保持原样。
pub(crate) fn sanitize_input(input: &str) -> String {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len());
    for c in normalized.chars() {
        if c == '\n' || matches!(c, '\u{0085}' | '\u{2028}' | '\u{2029}') {
            out.push('\n');
        } else if is_invisible_format(c) {
            continue;
        } else if c.is_whitespace() {
            out.push(' ');
        } else {
            out.push(fold_structural_fullwidth(c));
        }
    }
    out
}

/// 仅折叠题号/选项/答案等结构位置可能出现的全角字符，
/// 避免像 NFKC 那样连正文问号、逗号等一并改写。
fn fold_structural_fullwidth(c: char) -> char {
    match c {
        '\u{FF10}'..='\u{FF19}' | '\u{FF21}'..='\u{FF3A}' | '\u{FF41}'..='\u{FF5A}' => {
            char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)
        }
        '\u{FF0D}' => '-',
        '\u{FF0E}' => '.',
        '\u{FF1A}' => ':',
        '\u{FF08}' => '(',
        '\u{FF09}' => ')',
        _ => c,
    }
}

/// 复制粘贴常见的零宽/格式控制/变体选择符：无字形但会打断正则锚点。
fn is_invisible_format(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

struct ParserRegexes {
    mat: Regex,
    stem: Regex,
    answer: Regex,
    expl: Regex,
    end_answer_block: Regex,
}

impl ParserRegexes {
    fn new() -> Self {
        Self {
            mat: Regex::new(concat!(
                r"(?i)^(?:Text|Passage|Section|Conversation|Dialogue|材料|听力材料)\s*([0-9A-Za-z一二三四五六七八九十]+)?.*$|",
                r"^第\s*[一二三四五六七八九十0-9]+\s*[节部分].*$|",
                r"(?i)^Part\s+[A-Za-z0-9IVXLC]+.*$|",
                r"^听(?:下面|第)\s*[0-9一二三四五六七八九十两\s]*段?\s*(?:对话|独白|录音|材料|话).*$|",
                r"(?i)^Questions?\s+\d+\s*(?:to|-|—)\s*\d+.*$|",
                r"^[一二三四五六七八九十]+[、.．:：\s]\s*听力.*$"
            )).unwrap(),
            stem: Regex::new(r"^(?:第\s*(\d+)\s*题[\.、\s\)\:\-]*|(\d+)\s*[\.、\)\:\-]+)\s*(.+)$")
                .unwrap(),
            answer: Regex::new(r"(?i)^(?:【?答案】?|【?Keys?】?|【?Answers?】?)[:：\s]*([A-Ga-g])\b")
                .unwrap(),
            expl: Regex::new(r"(?i)^(?:【?解析】?|【?Explanation】?|【?Notes?】?)[:：\s]*(.+)$")
                .unwrap(),
            end_answer_block: Regex::new(r"(?i)^[【\[]?(?:参考答案|答案|Keys?|Answers?)[】\]]?$")
                .unwrap(),
        }
    }
}

struct TextParseState {
    mode: ExerciseMode,
    end_answers: HashMap<u32, String>,
    groups: Vec<(String, Vec<ExerciseQuestion>)>,
    cur_mat_title: String,
    cur_questions: Vec<ExerciseQuestion>,
    last_seen_q_num: Option<u32>,
    cur_q_num: Option<u32>,
    cur_q_stem: String,
    cur_q_opts: Vec<String>,
    cur_q_ans: Option<String>,
    cur_q_expl: Option<String>,
}

impl TextParseState {
    fn new(mode: ExerciseMode, end_answers: HashMap<u32, String>) -> Self {
        Self {
            mode,
            end_answers,
            groups: Vec::new(),
            cur_mat_title: String::new(),
            cur_questions: Vec::new(),
            last_seen_q_num: None,
            cur_q_num: None,
            cur_q_stem: String::new(),
            cur_q_opts: Vec::new(),
            cur_q_ans: None,
            cur_q_expl: None,
        }
    }

    fn flush_current_question(&mut self) {
        if let Some(num) = self.cur_q_num {
            if !self.cur_q_stem.is_empty() {
                let mut q = ExerciseQuestion::new(
                    num,
                    self.cur_q_stem.trim(),
                    std::mem::take(&mut self.cur_q_opts),
                );
                let final_ans = self
                    .cur_q_ans
                    .take()
                    .or_else(|| self.end_answers.get(&num).cloned());
                if let Some(a) = final_ans {
                    q.answer = Some(a);
                }
                if let Some(e) = self.cur_q_expl.take() {
                    q.explanation = Some(e.trim().to_string());
                }
                if !q.options.is_empty() {
                    self.last_seen_q_num = Some(num);
                }
                self.cur_questions.push(q);
            }
        }
        self.cur_q_num = None;
        self.cur_q_stem.clear();
    }

    fn flush_material_group(&mut self) {
        if !self.cur_questions.is_empty() {
            let title = if self.cur_mat_title.is_empty() {
                format!("材料 {}", self.groups.len() + 1)
            } else {
                self.cur_mat_title.clone()
            };
            self.groups
                .push((title, std::mem::take(&mut self.cur_questions)));
        }
    }

    fn handle_material_line(&mut self, line: &str) {
        if self.cur_q_num.is_none()
            && self.cur_questions.is_empty()
            && !self.cur_mat_title.is_empty()
            && ExerciseParser::is_section_instruction(line)
        {
            return;
        }
        self.flush_current_question();
        self.flush_material_group();
        self.cur_mat_title = line
            .trim_end_matches(['。', '！', '!', '；', ';', '.'])
            .to_string();
    }

    fn handle_stem_line(&mut self, cap: &regex::Captures<'_>) -> bool {
        let Some(num_m) = cap.get(1).or_else(|| cap.get(2)) else {
            return true;
        };
        let Some(stem_m) = cap.get(3) else {
            return true;
        };
        let Ok(num) = num_m.as_str().parse::<u32>() else {
            return true;
        };
        let effective_last = if self.cur_q_num.is_some() && !self.cur_q_opts.is_empty() {
            self.cur_q_num
        } else {
            self.last_seen_q_num
        };
        if ExerciseParser::should_stop_at_question(self.mode, effective_last, num) {
            return false;
        }
        self.flush_current_question();
        self.cur_q_num = Some(num);
        self.cur_q_stem = stem_m.as_str().to_string();
        true
    }

    fn process_line(&mut self, line: &str, rx: &ParserRegexes) -> bool {
        if line.is_empty() {
            return true;
        }
        if rx.end_answer_block.is_match(line) {
            return false;
        }
        if self.last_seen_q_num.is_some() && self.mode.is_non_listening_section(line) {
            return false;
        }
        if line.chars().count() <= 80 && rx.mat.is_match(line) && !rx.stem.is_match(line) {
            self.handle_material_line(line);
            return true;
        }
        if let Some(m) = rx.answer.captures(line).and_then(|c| c.get(1)) {
            self.cur_q_ans = Some(m.as_str().to_ascii_uppercase());
            return true;
        }
        if let Some(m) = rx.expl.captures(line).and_then(|c| c.get(1)) {
            self.cur_q_expl = Some(m.as_str().to_string());
            return true;
        }
        if self.cur_q_num.is_some() {
            let opts = ExerciseParser::extract_options_from_line(line);
            if !opts.is_empty() {
                self.cur_q_opts.extend(opts);
                return true;
            }
        }
        if let Some(cap) = rx.stem.captures(line) {
            return self.handle_stem_line(&cap);
        }
        self.append_continuation(line);
        true
    }

    fn append_continuation(&mut self, line: &str) {
        if self.cur_q_num.is_none() {
            return;
        }
        if let Some(expl) = self.cur_q_expl.as_mut() {
            expl.push(' ');
            expl.push_str(line);
        } else if self.cur_q_opts.is_empty() {
            self.cur_q_stem.push(' ');
            self.cur_q_stem.push_str(line);
        }
    }

    fn finish(mut self, known_material_count: usize) -> Vec<MaterialExercise> {
        self.flush_current_question();
        self.flush_material_group();
        ExerciseParser::strip_leading_intro_items(&mut self.groups);
        if self.groups.is_empty() {
            return Vec::new();
        }
        let groups = self.mode.apply_grouping(self.groups, known_material_count);
        ExerciseParser::build_material_exercises(groups)
    }
}

#[cfg(test)]
#[path = "exercise_parser_tests.rs"]
mod tests;
