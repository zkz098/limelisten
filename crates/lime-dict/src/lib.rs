//! 内置离线英汉词典（基于 MIT 协议的 skywind3000/ECDICT 核心词库）。
//!
//! 采用「有序块索引 + 分块 zstd 压缩」只读格式：
//! - 查词仅解压命中的单个 64 词块，常驻内存低、单次查询 < 1ms；
//! - 内置词形还原表（不规则变形与规则词尾双层兜底）。

mod format;

use format::{decompress_block, decompress_lemmas, parse_index, parse_tsv_line, BlockMeta};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const BLOCK_CACHE_CAP: usize = 8;

static BUILTIN_BYTES: &[u8] = include_bytes!("../assets/ecdict_core.limedict");

/// 单条词典释义。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictEntry {
    pub word: String,
    pub phonetic: String,
    pub translation: String,
    pub definition: String,
    pub tags: Vec<String>,
    pub collins: u8,
    pub oxford: bool,
    pub exchange: String,
}

/// 查词命中结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupResult {
    pub entry: DictEntry,
    /// 若通过词形还原命中，记录用户原始查询词（规范化后）。
    pub queried_form: Option<String>,
}

impl DictEntry {
    /// 格式化为「单词带读」列表使用的简明备注（如 `/əˈbændən/ v. 放弃`）。
    pub fn format_brief_note(&self) -> String {
        let first_trans = self
            .translation
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let brief = truncate_chars(first_trans, 42);
        if self.phonetic.is_empty() {
            brief
        } else if brief.is_empty() {
            format!("/{}/", self.phonetic)
        } else {
            format!("/{}/ {brief}", self.phonetic)
        }
    }

    /// 格式化为中文可读的考纲与词频徽章列表。
    pub fn display_badges(&self) -> Vec<String> {
        let mut out = Vec::new();
        for t in &self.tags {
            let label = match t.as_str() {
                "zk" => "中考",
                "gk" => "高考",
                "cet4" => "四级",
                "cet6" => "六级",
                "ky" => "考研",
                "ielts" => "雅思",
                "toefl" => "托福",
                "gre" => "GRE",
                _ => continue,
            };
            out.push(label.to_string());
        }
        if self.oxford {
            out.push("牛津3000".to_string());
        }
        if self.collins > 0 {
            let stars = "★".repeat(self.collins.min(5) as usize);
            out.push(format!("柯林斯 {stars}"));
        }
        out
    }

    /// 格式化词形变化说明（如 `过去式: went · 过去分词: gone`）。
    pub fn format_exchange(&self) -> String {
        if self.exchange.is_empty() {
            return String::new();
        }
        let mut parts = Vec::new();
        for seg in self.exchange.split('/') {
            let Some((kind, val)) = seg.split_once(':') else {
                continue;
            };
            let val = val.trim();
            if val.is_empty() {
                continue;
            }
            let label = match kind {
                "p" => "过去式",
                "d" => "过去分词",
                "i" => "现在分词",
                "3" => "三单",
                "r" => "比较级",
                "t" => "最高级",
                "s" => "复数",
                _ => continue,
            };
            parts.push(format!("{label}: {val}"));
        }
        parts.join(" · ")
    }
}

/// 分块只读词典实例。
pub struct Dictionary {
    data: &'static [u8],
    entry_count: u32,
    blocks: Vec<BlockMeta>,
    lemma_offset: usize,
    lemma_len: usize,
    lemmas: OnceLock<HashMap<String, String>>,
    block_cache: Mutex<Vec<(usize, Arc<str>)>>,
}

impl Dictionary {
    /// 从静态字节切片加载词典索引。
    pub fn from_static(data: &'static [u8]) -> Result<Self, String> {
        let idx = parse_index(data)?;
        Ok(Self {
            data,
            entry_count: idx.entry_count,
            blocks: idx.blocks,
            lemma_offset: idx.lemma_offset,
            lemma_len: idx.lemma_len,
            lemmas: OnceLock::new(),
            block_cache: Mutex::new(Vec::with_capacity(BLOCK_CACHE_CAP)),
        })
    }

    fn get_block(&self, block_idx: usize) -> Option<Arc<str>> {
        if let Ok(mut cache) = self.block_cache.lock() {
            if let Some(pos) = cache.iter().position(|(idx, _)| *idx == block_idx) {
                let entry = cache.remove(pos);
                let text = Arc::clone(&entry.1);
                cache.push(entry);
                return Some(text);
            }
        }
        let decompressed: Arc<str> =
            Arc::from(decompress_block(self.data, &self.blocks[block_idx])?);
        if let Ok(mut cache) = self.block_cache.lock() {
            if let Some(pos) = cache.iter().position(|(idx, _)| *idx == block_idx) {
                cache.remove(pos);
            } else if cache.len() >= BLOCK_CACHE_CAP {
                cache.remove(0);
            }
            cache.push((block_idx, Arc::clone(&decompressed)));
        }
        Some(decompressed)
    }

    /// 词条总数。
    pub fn len(&self) -> usize {
        self.entry_count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    fn lemma_map(&self) -> &HashMap<String, String> {
        self.lemmas
            .get_or_init(|| decompress_lemmas(self.data, self.lemma_offset, self.lemma_len))
    }

    /// 精确查找规范化后的小写词头。
    pub fn lookup_exact(&self, key: &str) -> Option<DictEntry> {
        if key.is_empty() || self.blocks.is_empty() {
            return None;
        }
        let block_idx = match self
            .blocks
            .binary_search_by(|b| b.first_key.as_str().cmp(key))
        {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let block_text = self.get_block(block_idx)?;
        for line in block_text.lines() {
            let word = line.split('\t').next().unwrap_or("");
            if word.eq_ignore_ascii_case(key) {
                return parse_tsv_line(line);
            }
        }
        None
    }

    /// 智能查词：支持标点清理、不规则词形还原、常见屈折词尾回退与所有格剥离。
    pub fn lookup(&self, raw: &str) -> Option<LookupResult> {
        let norm = normalize_query(raw);
        if norm.is_empty() {
            return None;
        }
        if let Some(entry) = self.lookup_exact(&norm) {
            return Some(LookupResult {
                entry,
                queried_form: None,
            });
        }
        // 所有格剥离（如 student's -> student）
        if let Some(base) = norm.strip_suffix("'s").or_else(|| norm.strip_suffix("’s")) {
            if let Some(res) = self.lookup_via_base(base, &norm) {
                return Some(res);
            }
        }
        // 内置 ECDICT exchange 词形还原表
        if let Some(lemma) = self.lemma_map().get(&norm) {
            if let Some(entry) = self.lookup_exact(lemma) {
                return Some(LookupResult {
                    entry,
                    queried_form: Some(norm),
                });
            }
        }
        // 规则词尾兜底
        for cand in rule_based_lemmas(&norm) {
            if let Some(entry) = self.lookup_exact(&cand) {
                return Some(LookupResult {
                    entry,
                    queried_form: Some(norm),
                });
            }
        }
        None
    }

    fn lookup_via_base(&self, base: &str, original: &str) -> Option<LookupResult> {
        if base.is_empty() {
            return None;
        }
        if let Some(entry) = self.lookup_exact(base) {
            return Some(LookupResult {
                entry,
                queried_form: Some(original.to_string()),
            });
        }
        if let Some(lemma) = self.lemma_map().get(base) {
            if let Some(entry) = self.lookup_exact(lemma) {
                return Some(LookupResult {
                    entry,
                    queried_form: Some(original.to_string()),
                });
            }
        }
        None
    }

    /// 前缀联想，返回最多 `limit` 条匹配词头。
    pub fn suggest(&self, raw_prefix: &str, limit: usize) -> Vec<String> {
        let prefix = normalize_query(raw_prefix);
        if prefix.is_empty() || limit == 0 || self.blocks.is_empty() {
            return Vec::new();
        }
        let start_block = match self
            .blocks
            .binary_search_by(|b| b.first_key.as_str().cmp(prefix.as_str()))
        {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        let mut out = Vec::with_capacity(limit);
        for block_idx in start_block..self.blocks.len() {
            let block = &self.blocks[block_idx];
            if !block.first_key.starts_with(&prefix) && block.first_key.as_str() > prefix.as_str() {
                break;
            }
            let Some(text) = self.get_block(block_idx) else {
                break;
            };
            for line in text.lines() {
                let word = line.split('\t').next().unwrap_or("");
                let lower = word.to_ascii_lowercase();
                if lower.starts_with(&prefix) {
                    out.push(word.to_string());
                    if out.len() >= limit {
                        return out;
                    }
                } else if lower > prefix {
                    return out;
                }
            }
        }
        out
    }
}

/// 获取全局内置核心词典单例。
pub fn builtin() -> &'static Dictionary {
    static DICT: OnceLock<Dictionary> = OnceLock::new();
    DICT.get_or_init(|| {
        Dictionary::from_static(BUILTIN_BYTES).expect("embedded ecdict_core.limedict is valid")
    })
}

/// 快捷查词入口。
pub fn lookup(raw: &str) -> Option<LookupResult> {
    builtin().lookup(raw)
}

/// 快捷获取「单词带读」简明音标与中文释义。
pub fn brief_note(raw: &str) -> Option<String> {
    let res = builtin().lookup(raw)?;
    let note = res.entry.format_brief_note();
    (!note.is_empty()).then_some(note)
}

/// 规范化查询词：去掉首尾标点，保留内部连字符/撇号/空格，统一小写。
pub fn normalize_query(raw: &str) -> String {
    let trimmed = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    trimmed.to_ascii_lowercase()
}

fn rule_based_lemmas(word: &str) -> Vec<String> {
    let mut out = Vec::new();
    if word.len() <= 3 {
        return out;
    }
    if let Some(stem) = word.strip_suffix("ies") {
        if stem.len() >= 2 {
            out.push(format!("{stem}y"));
        }
    }
    if let Some(stem) = word.strip_suffix("es") {
        if stem.len() >= 2 {
            out.push(stem.to_string());
        }
    }
    if let Some(stem) = word.strip_suffix('s') {
        if !word.ends_with("ss") && stem.len() >= 2 {
            out.push(stem.to_string());
        }
    }
    if let Some(stem) = word.strip_suffix("ied") {
        if stem.len() >= 2 {
            out.push(format!("{stem}y"));
        }
    }
    if let Some(stem) = word.strip_suffix("ed") {
        if stem.len() >= 2 {
            out.push(stem.to_string());
            out.push(format!("{stem}e"));
        }
    }
    if let Some(stem) = word.strip_suffix("ing") {
        if stem.len() >= 2 {
            out.push(stem.to_string());
            out.push(format!("{stem}e"));
        }
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_dict_loads_and_looks_up_common_words() {
        let dict = builtin();
        assert!(
            dict.len() > 40_000,
            "expected >40k words, got {}",
            dict.len()
        );

        let res = dict.lookup("Abandon!").expect("abandon should exist");
        assert_eq!(res.entry.word, "abandon");
        assert!(res.queried_form.is_none());
        assert!(!res.entry.translation.is_empty());
        assert!(!res.entry.display_badges().is_empty());
    }

    #[test]
    fn irregular_and_inflected_lemmas_resolve() {
        let dict = builtin();
        let went = dict.lookup("went").expect("went should resolve");
        assert!(went.entry.word == "go" || went.entry.word == "went");

        let studying = dict.lookup("studying").expect("studying should resolve");
        assert!(!studying.entry.translation.is_empty());

        let poss = dict.lookup("teacher's").expect("possessive should resolve");
        assert_eq!(poss.entry.word, "teacher");
        assert_eq!(poss.queried_form.as_deref(), Some("teacher's"));
    }

    #[test]
    fn brief_note_formats_phonetic_and_chinese() {
        let note = brief_note("apple").expect("apple note");
        assert!(note.contains('/'));
        assert!(note.contains("苹果"));
    }

    #[test]
    fn suggest_returns_sorted_prefix_matches() {
        let dict = builtin();
        let hits = dict.suggest("listen", 5);
        assert!(!hits.is_empty());
        assert!(hits
            .iter()
            .all(|w| w.to_ascii_lowercase().starts_with("listen")));
        // Repeat calls should hit the LRU block cache and produce identical results
        assert_eq!(dict.suggest("listen", 5), hits);
        assert_eq!(
            dict.lookup_exact("listen").map(|e| e.word),
            Some("listen".into())
        );
    }

    #[test]
    fn roundtrip_encode_and_decode() {
        let entries = vec![
            DictEntry {
                word: "apple".into(),
                phonetic: "ˈæpl".into(),
                translation: "n. 苹果".into(),
                definition: "fruit".into(),
                tags: vec!["zk".into(), "gk".into()],
                collins: 4,
                oxford: true,
                exchange: "s:apples".into(),
            },
            DictEntry {
                word: "go".into(),
                phonetic: "gəʊ".into(),
                translation: "v. 去".into(),
                definition: "move".into(),
                tags: vec!["zk".into()],
                collins: 5,
                oxford: true,
                exchange: "p:went/d:gone/i:going".into(),
            },
        ];
        let encoded = format::encode_for_test(&entries, &[("went", "go")], 1);
        let leaked: &'static [u8] = Box::leak(encoded.into_boxed_slice());
        let dict = Dictionary::from_static(leaked).expect("parse test dict");
        assert_eq!(dict.len(), 2);

        let r = dict.lookup("went").expect("lemma lookup");
        assert_eq!(r.entry.word, "go");
        assert_eq!(r.queried_form.as_deref(), Some("went"));
        assert!(r.entry.format_exchange().contains("过去式: went"));
    }
}
