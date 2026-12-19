//! `.limedict` 分块 zstd 二进制词典格式解析与编码。
//!
//! 二进制布局（Little-Endian）：
//! - Header (28 bytes):
//!   - `[0..8]`: Magic `b"LIMEDICT"`
//!   - `[8..10]`: `u16` version (`1`)
//!   - `[10..14]`: `u32` entry_count
//!   - `[14..16]`: `u16` block_size
//!   - `[16..20]`: `u32` block_count
//!   - `[20..24]`: `u32` lemma_offset
//!   - `[24..28]`: `u32` lemma_len
//! - Block Index (`block_count` 条):
//!   - `u16` first_key_len
//!   - `[u8; first_key_len]` first_key (UTF-8 小写)
//!   - `u32` data_offset
//!   - `u32` compressed_len
//! - Compressed Blocks: 每个块为 zstd 压缩的 UTF-8 TSV（最多 `block_size` 行）
//! - Compressed Lemma Table: zstd 压缩的 UTF-8 TSV（`inflected\tlemma\n`）

use crate::DictEntry;
use std::collections::HashMap;
use std::io::Read;

pub const MAGIC: &[u8; 8] = b"LIMEDICT";
pub const VERSION: u16 = 1;
const HEADER_LEN: usize = 28;
const MAX_BLOCK_UNCOMPRESSED: usize = 512 * 1024;
const MAX_LEMMA_UNCOMPRESSED: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct BlockMeta {
    pub first_key: String,
    pub offset: usize,
    pub len: usize,
}

#[derive(Debug)]
pub(crate) struct ParsedIndex {
    pub entry_count: u32,
    pub blocks: Vec<BlockMeta>,
    pub lemma_offset: usize,
    pub lemma_len: usize,
}

pub(crate) fn parse_index(data: &[u8]) -> Result<ParsedIndex, String> {
    if data.len() < HEADER_LEN {
        return Err("limedict header truncated".into());
    }
    if &data[..8] != MAGIC {
        return Err("invalid limedict magic".into());
    }
    let version = read_u16(data, 8)?;
    if version != VERSION {
        return Err(format!("unsupported limedict version: {version}"));
    }
    let entry_count = read_u32(data, 10)?;
    let _block_size = read_u16(data, 14)?;
    let block_count = read_u32(data, 16)? as usize;
    let lemma_offset = read_u32(data, 20)? as usize;
    let lemma_len = read_u32(data, 24)? as usize;

    if lemma_offset.saturating_add(lemma_len) > data.len() {
        return Err("limedict lemma section out of bounds".into());
    }

    let mut pos = HEADER_LEN;
    let mut blocks = Vec::with_capacity(block_count);
    for _ in 0..block_count {
        let key_len = read_u16(data, pos)? as usize;
        pos += 2;
        if pos + key_len + 8 > data.len() {
            return Err("limedict block index truncated".into());
        }
        let key = std::str::from_utf8(&data[pos..pos + key_len])
            .map_err(|_| "invalid utf8 in block index".to_string())?
            .to_string();
        pos += key_len;
        let offset = read_u32(data, pos)? as usize;
        let len = read_u32(data, pos + 4)? as usize;
        pos += 8;
        if offset.saturating_add(len) > data.len() {
            return Err("limedict block slice out of bounds".into());
        }
        blocks.push(BlockMeta {
            first_key: key,
            offset,
            len,
        });
    }

    Ok(ParsedIndex {
        entry_count,
        blocks,
        lemma_offset,
        lemma_len,
    })
}

pub(crate) fn decompress_block(data: &[u8], meta: &BlockMeta) -> Option<String> {
    let slice = data.get(meta.offset..meta.offset + meta.len)?;
    decompress_zstd_str(slice, MAX_BLOCK_UNCOMPRESSED)
}

pub(crate) fn decompress_lemmas(data: &[u8], offset: usize, len: usize) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(slice) = data.get(offset..offset + len) else {
        return map;
    };
    let Some(text) = decompress_zstd_str(slice, MAX_LEMMA_UNCOMPRESSED) else {
        return map;
    };
    map.reserve(text.lines().count());
    for line in text.lines() {
        if let Some((inflected, lemma)) = line.split_once('\t') {
            if !inflected.is_empty() && !lemma.is_empty() {
                map.insert(inflected.to_string(), lemma.to_string());
            }
        }
    }
    map
}

fn decompress_zstd_str(input: &[u8], limit: usize) -> Option<String> {
    let dec = rust_zstd::DecompressReader::new(input);
    let mut out = Vec::new();
    dec.take((limit + 1) as u64).read_to_end(&mut out).ok()?;
    if out.len() > limit {
        return None;
    }
    String::from_utf8(out).ok()
}

pub(crate) fn parse_tsv_line(line: &str) -> Option<DictEntry> {
    let mut cols = line.split('\t');
    let word = cols.next()?.trim();
    if word.is_empty() {
        return None;
    }
    let phonetic = cols.next().unwrap_or("").trim().to_string();
    let translation = unescape_newlines(cols.next().unwrap_or(""));
    let definition = unescape_newlines(cols.next().unwrap_or(""));
    let tag_raw = cols.next().unwrap_or("").trim();
    let tags = tag_raw
        .split_whitespace()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let collins = cols.next().unwrap_or("").trim().parse::<u8>().unwrap_or(0);
    let oxford = cols.next().unwrap_or("").trim() == "1";
    let exchange = cols.next().unwrap_or("").trim().to_string();

    Some(DictEntry {
        word: word.to_string(),
        phonetic,
        translation,
        definition,
        tags,
        collins,
        oxford,
        exchange,
    })
}

fn unescape_newlines(s: &str) -> String {
    s.replace("\\n", "\n")
}

fn read_u16(data: &[u8], offset: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = data
        .get(offset..offset + 2)
        .ok_or_else(|| "unexpected eof reading u16".to_string())?
        .try_into()
        .map_err(|_| "slice length mismatch".to_string())?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = data
        .get(offset..offset + 4)
        .ok_or_else(|| "unexpected eof reading u32".to_string())?
        .try_into()
        .map_err(|_| "slice length mismatch".to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

#[cfg(test)]
pub(crate) fn encode_for_test(
    entries: &[DictEntry],
    lemmas: &[(&str, &str)],
    block_size: u16,
) -> Vec<u8> {
    let mut sorted: Vec<&DictEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| {
        a.word
            .to_ascii_lowercase()
            .cmp(&b.word.to_ascii_lowercase())
    });

    let mut first_keys: Vec<Vec<u8>> = Vec::new();
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    for chunk in sorted.chunks(block_size.max(1) as usize) {
        first_keys.push(chunk[0].word.to_ascii_lowercase().into_bytes());
        let mut raw = String::new();
        for e in chunk {
            let trans = e.translation.replace('\n', "\\n");
            let def = e.definition.replace('\n', "\\n");
            let tag = e.tags.join(" ");
            let col = if e.collins > 0 {
                e.collins.to_string()
            } else {
                String::new()
            };
            let ox = if e.oxford { "1" } else { "" };
            raw.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                e.word, e.phonetic, trans, def, tag, col, ox, e.exchange
            ));
        }
        blocks.push(rust_zstd::compress(raw.as_bytes(), 6));
    }

    let mut lemma_raw = String::new();
    for (k, v) in lemmas {
        lemma_raw.push_str(&format!("{k}\t{v}\n"));
    }
    let lemma_zst = rust_zstd::compress(lemma_raw.as_bytes(), 6);

    let index_size: usize = first_keys.iter().map(|k| 2 + k.len() + 8).sum();
    let mut cur = HEADER_LEN + index_size;
    let mut offsets = Vec::with_capacity(blocks.len());
    for b in &blocks {
        offsets.push(cur as u32);
        cur += b.len();
    }
    let lemma_offset = cur as u32;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    out.extend_from_slice(&block_size.to_le_bytes());
    out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
    out.extend_from_slice(&lemma_offset.to_le_bytes());
    out.extend_from_slice(&(lemma_zst.len() as u32).to_le_bytes());

    for ((k, off), b) in first_keys.iter().zip(offsets).zip(&blocks) {
        out.extend_from_slice(&(k.len() as u16).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    for b in blocks {
        out.extend_from_slice(&b);
    }
    out.extend_from_slice(&lemma_zst);
    out
}
