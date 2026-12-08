//! Pure-Rust SentencePiece Unigram tokenizer for Pocket TTS (`tokenizer.json`).

use lime_core::{Error, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
struct TokenizerFile {
    model: UnigramModel,
}

#[derive(Deserialize)]
struct UnigramModel {
    #[serde(default)]
    unk_id: usize,
    #[serde(default)]
    byte_fallback: bool,
    vocab: Vec<(String, f64)>,
}

/// SentencePiece Unigram 分词器（兼容 `tokenizer.json` 的 `Prepend("▁")` + `Metaspace` + 字节回退）。
pub struct PocketTokenizer {
    pieces: HashMap<String, (usize, f64)>,
    byte_tokens: [Option<usize>; 256],
    unk_id: usize,
    byte_fallback: bool,
    max_piece_bytes: usize,
}

impl PocketTokenizer {
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            Error::Tts(format!(
                "读取 Pocket TTS 分词器失败 {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TokenizerFile = serde_json::from_str(raw)
            .map_err(|e| Error::Tts(format!("解析 tokenizer.json 失败: {e}")))?;
        let mut pieces = HashMap::with_capacity(parsed.model.vocab.len());
        let mut byte_tokens = [None; 256];
        let mut max_piece_bytes = 1usize;

        for (id, (piece, score)) in parsed.model.vocab.into_iter().enumerate() {
            if let Some(byte_val) = parse_byte_piece(&piece) {
                byte_tokens[byte_val as usize] = Some(id);
            }
            // 跳过特殊占位 token，防止普通文本误匹配 `<unk>`/`<s>` 等
            let is_special = id <= 3
                && (piece == "<unk>" || piece == "<s>" || piece == "</s>" || piece == "<pad>");
            if !is_special && parse_byte_piece(&piece).is_none() {
                max_piece_bytes = max_piece_bytes.max(piece.len());
                pieces.insert(piece, (id, score));
            }
        }

        if pieces.is_empty() {
            return Err(Error::Tts("tokenizer.json 词表为空".into()));
        }

        Ok(Self {
            pieces,
            byte_tokens,
            unk_id: parsed.model.unk_id,
            byte_fallback: parsed.model.byte_fallback,
            max_piece_bytes,
        })
    }

    /// 使用 Viterbi 最大对数似然将英文文本切分为 SentencePiece token ID。
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let normalized = normalize_sentencepiece(text);
        if normalized.is_empty() {
            return Vec::new();
        }
        let n = normalized.len();
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back_len = vec![0usize; n + 1];
        let mut back_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !normalized.is_char_boundary(i) || !best_score[i].is_finite() {
                continue;
            }
            let ch = normalized[i..].chars().next().unwrap();
            let ch_end = i + ch.len_utf8();
            let max_end = (i + self.max_piece_bytes).min(n);

            // 尝试所有合法 UTF-8 结尾的词表前缀
            let mut matched_any = false;
            for end in (ch_end..=max_end).filter(|&e| normalized.is_char_boundary(e)) {
                if let Some(&(id, score)) = self.pieces.get(&normalized[i..end]) {
                    matched_any = true;
                    let cand = best_score[i] + score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        back_len[end] = end - i;
                        back_id[end] = id;
                    }
                }
            }

            // 单字符未登录时使用未知字符惩罚（或随后按字节展开）
            if !matched_any || !best_score[ch_end].is_finite() {
                let fallback_score = best_score[i] - 20.0;
                if fallback_score > best_score[ch_end] {
                    best_score[ch_end] = fallback_score;
                    back_len[ch_end] = ch_end - i;
                    back_id[ch_end] = usize::MAX;
                }
            }
        }

        // 回溯得到正向分段并按需展开字节回退
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let len = back_len[pos].max(1);
            let start = pos - len;
            spans.push((start, pos, back_id[pos]));
            pos = start;
        }
        spans.reverse();

        let mut out = Vec::with_capacity(spans.len() + 4);
        for (start, end, id) in spans {
            if id != usize::MAX {
                out.push(id as i64);
            } else {
                self.push_unknown_bytes(&normalized[start..end], &mut out);
            }
        }
        out
    }

    fn push_unknown_bytes(&self, slice: &str, out: &mut Vec<i64>) {
        if !self.byte_fallback {
            out.push(self.unk_id as i64);
            return;
        }
        for &b in slice.as_bytes() {
            let tid = self.byte_tokens[b as usize].unwrap_or(self.unk_id);
            out.push(tid as i64);
        }
    }
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn normalize_sentencepiece(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len() + 8);
    out.push('▁');
    let mut prev_space = true;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push('▁');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_JSON: &str = r#"{
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": true,
            "vocab": [
                ["<unk>", 0.0],
                ["<s>", 0.0],
                ["</s>", 0.0],
                ["<pad>", 0.0],
                ["<0x21>", 0.0],
                ["▁", -2.8],
                ["▁Hello", -3.0],
                ["▁world", -3.2],
                ["H", -5.0],
                ["e", -5.0],
                ["l", -5.0],
                ["o", -5.0],
                [".", -3.3]
            ]
        }
    }"#;

    #[test]
    fn encodes_known_words_and_byte_fallback() {
        let tok = PocketTokenizer::from_json_str(SAMPLE_JSON).unwrap();
        assert_eq!(tok.encode("Hello world."), vec![6, 7, 12]);
        // '!' falls back to <0x21> (id = 4)
        assert_eq!(tok.encode("Hello!"), vec![6, 4]);
    }

    #[test]
    fn normalizes_whitespace_without_duplicate_metaspace() {
        assert_eq!(normalize_sentencepiece("  hello   world  "), "▁hello▁world");
        assert_eq!(normalize_sentencepiece("   "), "");
    }
}
