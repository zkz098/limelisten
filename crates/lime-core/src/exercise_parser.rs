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

        // 正则表达式定义
        // 材料标题行，支持常见的英文与中文各类标题形式：
        // 1. 标准前缀: "Text 1", "Passage 2", "Section A", "Conversation 1", "Dialogue 1", "材料 1", "听力材料"
        // 2. 中文节/部分: "第一节", "第二节", "第一部分" 等
        // 3. 英文 Part: "Part I", "Part A", "Part 1" 等
        // 4. 听力引导语: "听下面一段对话，回答第6至第8小题。", "听下面一段独白...", "听下面5段对话..."
        // 5. 英文引导语: "Questions 6 to 8 are based on...", "Listen to..."
        // 6. 顶层听力总标题: "一. 听力练习", "一、听力理解"
        let re_mat = Regex::new(concat!(
            r"(?i)^(?:Text|Passage|Section|Conversation|Dialogue|材料|听力材料)\s*([0-9A-Za-z一二三四五六七八九十]+)?.*$|",
            r"^第\s*[一二三四五六七八九十0-9]+\s*[节部分].*$|",
            r"(?i)^Part\s+[A-Za-z0-9IVXLC]+.*$|",
            r"^听(?:下面|第)\s*[0-9一二三四五六七八九十两\s]*段?\s*(?:对话|独白|录音|材料|话).*$|",
            r"(?i)^Questions?\s+\d+\s*(?:to|-|—)\s*\d+.*$|",
            r"^[一二三四五六七八九十]+[、.．:：\s]\s*听力.*$"
        )).unwrap();

        // 题干行，例如: "1. What is the woman doing?", "第 2 题: ...", "3、..."
        // 要求题号后必须有标点分隔符（或为“第 N 题”），避免将年份/数量（如 "2026 年..."、"15 分钟"）误判为题号
        let re_stem =
            Regex::new(r"^(?:第\s*(\d+)\s*题[\.、\s\)\:\-]*|(\d+)\s*[\.、\)\:\-]+)\s*(.+)$")
                .unwrap();

        // 答案行，例如: "答案: A", "Key: B", "[答案] C", "Answer: A"
        let re_answer =
            Regex::new(r"(?i)^(?:【?答案】?|【?Keys?】?|【?Answers?】?)[:：\s]*([A-Ga-g])\b")
                .unwrap();

        // 解析行，例如: "解析: 女士提到了...", "Explanation: ..."
        let re_expl =
            Regex::new(r"(?i)^(?:【?解析】?|【?Explanation】?|【?Notes?】?)[:：\s]*(.+)$").unwrap();

        // 集中答案块特征行，例如: "【参考答案】", "Keys:"
        let re_end_answer_block =
            Regex::new(r"(?i)^[【\[]?(?:参考答案|答案|Keys?|Answers?)[】\]]?$").unwrap();

        let end_answers = Self::collect_end_answers(&lines, &re_end_answer_block);

        let mut groups: Vec<(String, Vec<ExerciseQuestion>)> = Vec::new();
        let mut cur_mat_title = String::new();
        let mut cur_questions: Vec<ExerciseQuestion> = Vec::new();
        let mut last_seen_q_num: Option<u32> = None;

        let mut cur_q_num: Option<u32> = None;
        let mut cur_q_stem = String::new();
        let mut cur_q_opts: Vec<String> = Vec::new();
        let mut cur_q_ans: Option<String> = None;
        let mut cur_q_expl: Option<String> = None;

        let flush_current_question =
            |cur_num: &mut Option<u32>,
             cur_stem: &mut String,
             cur_opts: &mut Vec<String>,
             cur_ans: &mut Option<String>,
             cur_expl: &mut Option<String>,
             questions: &mut Vec<ExerciseQuestion>,
             end_ans_map: &HashMap<u32, String>,
             last_seen_q_num: &mut Option<u32>| {
                if let Some(num) = *cur_num {
                    if !cur_stem.is_empty() {
                        let mut q =
                            ExerciseQuestion::new(num, cur_stem.trim(), std::mem::take(cur_opts));
                        let final_ans = cur_ans.take().or_else(|| end_ans_map.get(&num).cloned());
                        if let Some(a) = final_ans {
                            q.answer = Some(a);
                        }
                        if let Some(e) = cur_expl.take() {
                            q.explanation = Some(e.trim().to_string());
                        }
                        if !q.options.is_empty() {
                            *last_seen_q_num = Some(num);
                        }
                        questions.push(q);
                    }
                }
                *cur_num = None;
                cur_stem.clear();
            };

        for line in &lines {
            if line.is_empty() {
                continue;
            }

            // 遇到文末答案块标记，停止提取正文
            if re_end_answer_block.is_match(line) {
                break;
            }

            // 模式截断：已解析出听力题后遇到非听力大题（如单项填空、完形填空、阅读理解）
            if last_seen_q_num.is_some() && mode.is_non_listening_section(line) {
                break;
            }

            // 1. 判断是否是材料分割行
            // 条件：匹配 re_mat 且不包含题号特征，且长度不过长（<= 80 Unicode 字符，避免中文 UTF-8 字节溢出）
            if line.chars().count() <= 80 && re_mat.is_match(line) && !re_stem.is_match(line) {
                // 若当前已有一级节标题（如"第一节..."/"第二节..."）且尚未收集到题目，
                // 紧随其后的总说明（如"听下面五段对话。"/"听下面几段材料。"）不覆盖节标题。
                if cur_q_num.is_none()
                    && cur_questions.is_empty()
                    && !cur_mat_title.is_empty()
                    && Self::is_section_instruction(line)
                {
                    continue;
                }

                flush_current_question(
                    &mut cur_q_num,
                    &mut cur_q_stem,
                    &mut cur_q_opts,
                    &mut cur_q_ans,
                    &mut cur_q_expl,
                    &mut cur_questions,
                    &end_answers,
                    &mut last_seen_q_num,
                );

                if !cur_questions.is_empty() {
                    let title = if cur_mat_title.is_empty() {
                        format!("材料 {}", groups.len() + 1)
                    } else {
                        cur_mat_title.clone()
                    };
                    groups.push((title, std::mem::take(&mut cur_questions)));
                }
                cur_mat_title = line
                    .trim_end_matches(['。', '！', '!', '；', ';', '.'])
                    .to_string();
                continue;
            }

            // 2. 答案行
            if let Some(cap) = re_answer.captures(line) {
                if let Some(m) = cap.get(1) {
                    cur_q_ans = Some(m.as_str().to_ascii_uppercase());
                }
                continue;
            }

            // 3. 解析行
            if let Some(cap) = re_expl.captures(line) {
                if let Some(m) = cap.get(1) {
                    cur_q_expl = Some(m.as_str().to_string());
                }
                continue;
            }

            // 4. 选项行探测（支持同行多个选项 "A. ... B. ..." 或单行 "A. ..."）
            if cur_q_num.is_some() {
                let opts = Self::extract_options_from_line(line);
                if !opts.is_empty() {
                    cur_q_opts.extend(opts);
                    continue;
                }
            }

            // 5. 题干行
            if let Some(cap) = re_stem.captures(line) {
                if let (Some(num_m), Some(stem_m)) = (cap.get(1).or_else(|| cap.get(2)), cap.get(3))
                {
                    if let Ok(num) = num_m.as_str().parse::<u32>() {
                        let effective_last = if cur_q_num.is_some() && !cur_q_opts.is_empty() {
                            cur_q_num
                        } else {
                            last_seen_q_num
                        };
                        if Self::should_stop_at_question(mode, effective_last, num) {
                            break;
                        }
                        // 保存上一题
                        flush_current_question(
                            &mut cur_q_num,
                            &mut cur_q_stem,
                            &mut cur_q_opts,
                            &mut cur_q_ans,
                            &mut cur_q_expl,
                            &mut cur_questions,
                            &end_answers,
                            &mut last_seen_q_num,
                        );
                        cur_q_num = Some(num);
                        cur_q_stem = stem_m.as_str().to_string();
                    }
                }
                continue;
            }

            // 6. 普通正文延伸（可能是跨行的题干或跨行的解析）
            if cur_q_num.is_some() {
                if let Some(expl) = cur_q_expl.as_mut() {
                    expl.push(' ');
                    expl.push_str(line);
                } else if cur_q_opts.is_empty() {
                    cur_q_stem.push(' ');
                    cur_q_stem.push_str(line);
                }
            }
        }

        // 保存最后一题
        flush_current_question(
            &mut cur_q_num,
            &mut cur_q_stem,
            &mut cur_q_opts,
            &mut cur_q_ans,
            &mut cur_q_expl,
            &mut cur_questions,
            &end_answers,
            &mut last_seen_q_num,
        );

        if !cur_questions.is_empty() {
            let title = if cur_mat_title.is_empty() {
                format!("材料 {}", groups.len() + 1)
            } else {
                cur_mat_title
            };
            groups.push((title, cur_questions));
        }

        Self::strip_leading_intro_items(&mut groups);

        if groups.is_empty() {
            return Vec::new();
        }

        let groups = mode.apply_grouping(groups, known_material_count);
        Self::build_material_exercises(groups)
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

#[cfg(test)]
#[path = "exercise_parser_tests.rs"]
mod tests;
