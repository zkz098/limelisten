//! 英文 G2P（Grapheme-to-Phoneme）前端：
//! 1. 内置 zstd 压缩的 CMUdict Misaki IPA 词典（约 12.6 万词，带重音）。
//! 2. 支持常见英语屈折词尾（-s/-es/-ed/-ing/'s）与连字符词拆分查表。
//! 3. 未登录词回退到轻量英文拼读规则（zero external dependencies）。

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

static CMUDICT_ZST: &[u8] = include_bytes!("../assets/cmudict_misaki.zst");

fn dict() -> &'static HashMap<&'static str, &'static str> {
    static DICT: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    DICT.get_or_init(|| {
        let mut decoded = String::new();
        let mut decoder = rust_zstd::DecompressReader::new(CMUDICT_ZST);
        let _ = decoder.read_to_string(&mut decoded);
        // 单块静态缓冲 + 切片索引，避免 ~25.2 万次小 String 堆分配
        let text: &'static str = Box::leak(decoded.into_boxed_str());
        let mut map = HashMap::with_capacity(130_000);
        for line in text.lines() {
            if let Some((word, ipa)) = line.split_once('\t') {
                map.insert(word, ipa);
            }
        }
        map
    })
}

/// 规范化用于查词/缓存的英文单词：去掉首尾非字母数字标点，转小写。
pub fn normalize_word(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '-')
        .to_ascii_lowercase()
}

/// 判断词是否适合作为单词带读（至少包含一个 ASCII 字母）。
pub fn is_speakable_word(raw: &str) -> bool {
    let norm = normalize_word(raw);
    !norm.is_empty() && norm.chars().any(|c| c.is_ascii_alphabetic())
}

/// 判断文本片段是否包含可朗读的英文或数字内容。
pub fn is_speakable_text(raw: &str) -> bool {
    raw.chars().any(|c| c.is_ascii_alphanumeric())
}

/// 将长段英文文本按句末标点切分为适合本地 TTS 单次合成的句子列表。
///
/// - 自动折叠段内硬换行并保留段落边界；
/// - 跳过小数点与常见英文缩写（如 `Mr.`、`Dr.`、`e.g.`、`U.S.`）；
/// - 超长句按逗号/冒号/空格拆分为不超过 `max_chars` 的意群，避免触发 510 音素上限。
pub fn split_text_into_sentences(raw: &str, max_chars: usize) -> Vec<String> {
    let limit = max_chars.max(40);
    let mut sentences = Vec::new();
    let mut paragraph = String::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush_paragraph(&mut paragraph, limit, &mut sentences);
            continue;
        }
        if !paragraph.is_empty() {
            paragraph.push(' ');
        }
        paragraph.push_str(trimmed);
    }
    flush_paragraph(&mut paragraph, limit, &mut sentences);
    sentences
}

fn flush_paragraph(paragraph: &mut String, max_chars: usize, out: &mut Vec<String>) {
    if paragraph.is_empty() {
        return;
    }
    let normalized: String = paragraph.split_whitespace().collect::<Vec<_>>().join(" ");
    paragraph.clear();

    for raw_sent in split_paragraph_by_punct(&normalized) {
        if !is_speakable_text(&raw_sent) {
            continue;
        }
        split_long_chunk(&raw_sent, max_chars, out);
    }
}

fn split_paragraph_by_punct(text: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;

    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        let is_end_punct = matches!(ch, '.' | '!' | '?' | ';' | '。' | '！' | '？' | '；');
        if !is_end_punct {
            i += 1;
            continue;
        }
        if ch == '.' && is_non_terminal_period(text, &chars, i) {
            i += 1;
            continue;
        }
        let mut end = byte_idx + ch.len_utf8();
        let mut j = i + 1;
        while j < chars.len() && matches!(chars[j].1, '"' | '\'' | '”' | '’' | ')' | ']') {
            end = chars[j].0 + chars[j].1.len_utf8();
            j += 1;
        }
        let slice = text[start..end].trim();
        if !slice.is_empty() {
            out.push(slice.to_string());
        }
        start = end;
        i = j;
    }

    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn is_non_terminal_period(text: &str, chars: &[(usize, char)], idx: usize) -> bool {
    let prev = idx.checked_sub(1).and_then(|k| chars.get(k)).map(|p| p.1);
    let next = chars.get(idx + 1).map(|p| p.1);

    // 小数点（如 3.5）或省略号（...）
    if matches!((prev, next), (Some(p), Some(n)) if p.is_ascii_digit() && n.is_ascii_digit()) {
        return true;
    }
    if next == Some('.') {
        return true;
    }
    // 缩写内部点号：如 e.g. / U.S. / A.M.（前后有字母且紧邻点号）
    if matches!(next, Some(c) if c.is_ascii_lowercase()) {
        return true;
    }
    let next2 = chars.get(idx + 2).map(|p| p.1);
    if matches!((prev, next, next2), (Some(p), Some(n), Some('.')) if p.is_ascii_alphabetic() && n.is_ascii_alphabetic())
    {
        return true;
    }

    let byte_idx = chars[idx].0;
    let prefix = &text[..byte_idx];
    let token = prefix
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_start_matches(|c: char| !c.is_ascii_alphabetic());
    let lower = token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "sr"
            | "jr"
            | "st"
            | "vs"
            | "etc"
            | "e.g"
            | "i.e"
            | "u.s"
            | "u.k"
    )
}

fn split_long_chunk(sentence: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut rest = sentence.trim();
    while rest.chars().count() > max_chars {
        let split_at = find_clause_split_byte(rest, max_chars);
        let head = rest[..split_at].trim();
        if is_speakable_text(head) {
            out.push(head.to_string());
        }
        rest = rest[split_at..].trim();
    }
    if is_speakable_text(rest) {
        out.push(rest.to_string());
    }
}

fn find_clause_split_byte(text: &str, max_chars: usize) -> usize {
    let mut limit_byte = text.len();
    for (count, (idx, _)) in text.char_indices().enumerate() {
        if count >= max_chars {
            limit_byte = idx;
            break;
        }
    }
    let window = &text[..limit_byte];
    let min_byte = limit_byte / 3;
    if let Some(pos) = window.rfind([',', ';', ':', '—']) {
        if pos >= min_byte {
            return pos + window[pos..].chars().next().map_or(1, char::len_utf8);
        }
    }
    if let Some(pos) = window.rfind(' ') {
        if pos >= min_byte {
            return pos;
        }
    }
    limit_byte
}

/// 将任意英文单词或短句转为 Misaki IPA 音素字符串。
pub fn text_to_ipa(text: &str) -> String {
    let mut out = String::new();
    let mut word_buf = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' || ch == '-' {
            word_buf.push(ch);
            continue;
        }
        if !word_buf.is_empty() {
            out.push_str(&word_to_ipa(&word_buf));
            word_buf.clear();
        }
        if matches!(
            ch,
            ' ' | ',' | '.' | '!' | '?' | ';' | ':' | '—' | '…' | '(' | ')'
        ) {
            out.push(ch);
        }
    }
    if !word_buf.is_empty() {
        out.push_str(&word_to_ipa(&word_buf));
    }
    out.trim().to_string()
}

/// 单个英文单词转 Misaki IPA。
pub fn word_to_ipa(raw: &str) -> String {
    let word = normalize_word(raw);
    if word.is_empty() {
        return String::new();
    }
    let d = dict();
    if let Some(&ipa) = d.get(word.as_str()) {
        return ipa.to_string();
    }
    if word.contains('-') {
        let parts: Vec<String> = word
            .split('-')
            .filter(|p| !p.is_empty())
            .map(word_to_ipa)
            .collect();
        if !parts.is_empty() {
            return parts.join(" ");
        }
    }
    if let Some(ipa) = lookup_inflected(&word, d) {
        return ipa;
    }
    fallback_word_to_ipa(&word)
}

fn lookup_inflected(word: &str, d: &HashMap<&'static str, &'static str>) -> Option<String> {
    if let Some(stem) = word.strip_suffix("'s") {
        if let Some(&base) = d.get(stem) {
            return Some(append_s_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if let Some(&base) = d.get(stem) {
            return Some(append_s_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if let Some(&base) = d.get(stem) {
            return Some(append_ed_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix("ing") {
        if let Some(&base) = d.get(stem) {
            return Some(format!("{base}ɪŋ"));
        }
    }
    None
}

fn append_s_sound(base: &str) -> String {
    let last = base.chars().last().unwrap_or(' ');
    if matches!(last, 's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') {
        format!("{base}ɪz")
    } else if matches!(last, 'p' | 't' | 'k' | 'f' | 'θ') {
        format!("{base}s")
    } else {
        format!("{base}z")
    }
}

fn append_ed_sound(base: &str) -> String {
    let last = base.chars().last().unwrap_or(' ');
    if matches!(last, 't' | 'd') {
        format!("{base}ɪd")
    } else if matches!(last, 'p' | 'k' | 'f' | 's' | 'ʃ' | 'ʧ' | 'θ') {
        format!("{base}t")
    } else {
        format!("{base}d")
    }
}

/// 轻量英文拼读规则兜底（仅用于 CMUdict 未收录的新词/专有名词）。
fn fallback_word_to_ipa(word: &str) -> String {
    let bytes = word.as_bytes();
    let mut i = 0;
    let mut out = String::new();

    while i < bytes.len() {
        let Some(rest) = word.get(i..) else {
            break;
        };
        if let Some((step, ipa)) = match_digraph(rest, i, bytes.len()) {
            out.push_str(ipa);
            i += step;
            continue;
        }
        let ch = bytes[i] as char;
        if !ch.is_ascii() {
            let utf8_ch = rest.chars().next().unwrap();
            i += utf8_ch.len_utf8();
            continue;
        }
        let ipa = match ch {
            'a' => "æ",
            'b' => "b",
            'c' => {
                if matches!(bytes.get(i + 1), Some(b'e' | b'i' | b'y')) {
                    "s"
                } else {
                    "k"
                }
            }
            'd' => "d",
            'e' => {
                if i + 1 == bytes.len() && bytes.len() > 2 {
                    ""
                } else {
                    "ɛ"
                }
            }
            'f' => "f",
            'g' => {
                if matches!(bytes.get(i + 1), Some(b'e' | b'i' | b'y')) {
                    "ʤ"
                } else {
                    "ɡ"
                }
            }
            'h' => "h",
            'i' => "ɪ",
            'j' => "ʤ",
            'k' => "k",
            'l' => "l",
            'm' => "m",
            'n' => "n",
            'o' => "ɑ",
            'p' => "p",
            'q' => "k",
            'r' => "ɹ",
            's' => "s",
            't' => "t",
            'u' => "ʌ",
            'v' => "v",
            'w' => "w",
            'x' => "ks",
            'y' => {
                if i == 0 {
                    "j"
                } else {
                    "i"
                }
            }
            'z' => "z",
            '0' => "zˈiɹO ",
            '1' => "wˈʌn ",
            '2' => "tˈu ",
            '3' => "θɹˈi ",
            '4' => "fˈɔɹ ",
            '5' => "fˈIv ",
            '6' => "sˈɪks ",
            '7' => "sˈɛvən ",
            '8' => "ˈAt ",
            '9' => "nˈIn ",
            _ => "",
        };
        out.push_str(ipa);
        i += 1;
    }
    out
}

fn match_digraph(rest: &str, idx: usize, total: usize) -> Option<(usize, &'static str)> {
    const TABLE: &[(&str, &str)] = &[
        ("tion", "ʃən"),
        ("sion", "ʒən"),
        ("igh", "I"),
        ("sh", "ʃ"),
        ("ch", "ʧ"),
        ("th", "θ"),
        ("ph", "f"),
        ("ng", "ŋ"),
        ("qu", "kw"),
        ("ck", "k"),
        ("wh", "w"),
        ("ee", "i"),
        ("ea", "i"),
        ("oo", "u"),
        ("ai", "A"),
        ("ay", "A"),
        ("oa", "O"),
        ("ow", "O"),
        ("ou", "W"),
        ("oi", "Y"),
        ("oy", "Y"),
        ("ar", "ɑɹ"),
        ("or", "ɔɹ"),
        ("er", "ɚ"),
        ("ir", "ɜɹ"),
        ("ur", "ɜɹ"),
    ];
    for &(pat, ipa) in TABLE {
        if rest.starts_with(pat) {
            return Some((pat.len(), ipa));
        }
    }
    if idx == 0 && (rest.starts_with("kn") || rest.starts_with("wr")) && total > 2 {
        return Some((2, if rest.starts_with("kn") { "n" } else { "ɹ" }));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmudict_lookup_works() {
        let ipa = word_to_ipa("Listening,");
        assert!(ipa.contains('l'));
        assert!(ipa.contains('ˈ'));
    }

    #[test]
    fn fallback_handles_unknown_word() {
        let ipa = word_to_ipa("limelisten");
        assert!(!ipa.is_empty());
    }

    #[test]
    fn splits_paragraph_with_abbreviations_and_decimals() {
        let text =
            "Mr. Smith bought 3.5 kg of apples. How are you today? Great! Look at U.S. news.";
        let sents = split_text_into_sentences(text, 220);
        assert_eq!(
            sents,
            vec![
                "Mr. Smith bought 3.5 kg of apples.",
                "How are you today?",
                "Great!",
                "Look at U.S. news.",
            ]
        );
    }

    #[test]
    fn splits_overlong_sentence_at_clause_boundary() {
        let text = "When you walk into a new classroom on the first day of senior high school, \
                    you might feel nervous about meeting new teachers, making friends, and adapting to a faster pace.";
        let sents = split_text_into_sentences(text, 90);
        assert!(sents.len() >= 2);
        assert!(sents.iter().all(|s| s.chars().count() <= 90));
    }
}
