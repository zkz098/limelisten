//! 英文 G2P（Grapheme-to-Phoneme）前端：
//! 1. 内置 zstd 压缩的 CMUdict Misaki IPA 词典（约 12.6 万词，带重音）。
//! 2. 支持常见英语屈折词尾（-s/-es/-ed/-ing/'s）与连字符词拆分查表。
//! 3. 未登录词回退到轻量英文拼读规则（zero external dependencies）。

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

static CMUDICT_ZST: &[u8] = include_bytes!("../assets/cmudict_misaki.zst");

fn dict() -> &'static HashMap<String, String> {
    static DICT: OnceLock<HashMap<String, String>> = OnceLock::new();
    DICT.get_or_init(|| {
        let mut decoded = String::new();
        if let Ok(mut decoder) = zstd::stream::read::Decoder::new(CMUDICT_ZST) {
            let _ = decoder.read_to_string(&mut decoded);
        }
        let mut map = HashMap::with_capacity(130_000);
        for line in decoded.lines() {
            if let Some((word, ipa)) = line.split_once('\t') {
                map.insert(word.to_string(), ipa.to_string());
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

/// 将任意英文单词或短句转为 Kokoro Misaki IPA 音素字符串。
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
    if let Some(ipa) = d.get(&word) {
        return ipa.clone();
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

fn lookup_inflected(word: &str, d: &HashMap<String, String>) -> Option<String> {
    if let Some(stem) = word.strip_suffix("'s") {
        if let Some(base) = d.get(stem) {
            return Some(append_s_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if let Some(base) = d.get(stem) {
            return Some(append_s_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if let Some(base) = d.get(stem) {
            return Some(append_ed_sound(base));
        }
    }
    if let Some(stem) = word.strip_suffix("ing") {
        if let Some(base) = d.get(stem) {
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
        let rest = &word[i..];
        if let Some((step, ipa)) = match_digraph(rest, i, bytes.len()) {
            out.push_str(ipa);
            i += step;
            continue;
        }
        let ch = bytes[i] as char;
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
}
