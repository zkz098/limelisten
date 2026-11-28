//! `.limeword` 预推理单词带读词库包格式。
//!
//! 格式规范：
//! - 16 字节文件头：
//!   - `0..8`: `b"LIMEWORD"` 魔数
//!   - `8`: `0x01` 主版本号
//!   - `9`: `0x01` 压缩算法（1 = zstd, 0 = 无压缩）
//!   - `10..14`: `sample_rate: u32` (little-endian, 默认 24000)
//!   - `14..16`: 保留字节 (`0x00, 0x00`)
//! - `16..`: Payload（zstd 压缩或原始字节）：
//!   - `meta_len: u32` LE + UTF-8 JSON (`LimeWordMeta`)
//!   - `entry_count: u32` LE
//!   - 重复 `entry_count` 次：
//!     - `word_len: u16` LE + UTF-8 规范化单词
//!     - `sample_count: u32` LE + `i16` LE 单声道 PCM 采样

use crate::g2p::normalize_word;
use lime_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;

pub const LIMEWORD_MAGIC: &[u8; 8] = b"LIMEWORD";
pub const LIMEWORD_VERSION: u8 = 1;
pub const COMPRESSION_NONE: u8 = 0;
pub const COMPRESSION_ZSTD: u8 = 1;
pub const HEADER_LEN: usize = 16;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimeWordMeta {
    pub voice_id: String,
    pub speed_milli: u32,
    pub word_count: usize,
    #[serde(default)]
    pub created_at: u64,
    #[serde(default = "default_generator")]
    pub generator: String,
}

fn default_generator() -> String {
    "limelisten".to_string()
}

/// 内存中的预推理词库包（以 `i16` 存储节省 50% 内存，播放时即时转 `f32`）。
#[derive(Debug, Clone)]
pub struct LimeWordPack {
    pub meta: LimeWordMeta,
    pub sample_rate: u32,
    entries: HashMap<String, Vec<i16>>,
}

impl LimeWordPack {
    pub fn new(voice_id: impl Into<String>, speed: f32, sample_rate: u32) -> Self {
        Self {
            meta: LimeWordMeta {
                voice_id: voice_id.into(),
                speed_milli: (speed * 1000.0).round() as u32,
                word_count: 0,
                created_at: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
                generator: default_generator(),
            },
            sample_rate,
            entries: HashMap::new(),
        }
    }

    pub fn insert_f32(&mut self, raw_word: &str, samples: &[f32]) {
        let key = normalize_word(raw_word);
        if key.is_empty() || samples.is_empty() {
            return;
        }
        let pcm_i16: Vec<i16> = samples
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        self.entries.insert(key, pcm_i16);
        self.meta.word_count = self.entries.len();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_f32(&self, raw_word: &str) -> Option<(Vec<f32>, u32)> {
        let key = normalize_word(raw_word);
        let pcm = self.entries.get(&key)?;
        let out: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32767.0).collect();
        Some((out, self.sample_rate))
    }

    /// 合并另一个词库包（用于多文件词库叠加；同词保留已有条目或按需覆盖）。
    pub fn merge_from(&mut self, other: LimeWordPack) {
        if self.sample_rate == other.sample_rate {
            for (k, v) in other.entries {
                self.entries.entry(k).or_insert(v);
            }
            self.meta.word_count = self.entries.len();
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut payload = Vec::new();
        let meta_json = serde_json::to_vec(&self.meta)
            .map_err(|e| Error::Tts(format!("序列化 limeword 元数据失败: {e}")))?;
        payload
            .write_all(&(meta_json.len() as u32).to_le_bytes())
            .map_err(|e| Error::Io(e.to_string()))?;
        payload
            .write_all(&meta_json)
            .map_err(|e| Error::Io(e.to_string()))?;
        payload
            .write_all(&(self.entries.len() as u32).to_le_bytes())
            .map_err(|e| Error::Io(e.to_string()))?;

        let mut keys: Vec<&String> = self.entries.keys().collect();
        keys.sort();
        for key in keys {
            let pcm = &self.entries[key];
            let key_bytes = key.as_bytes();
            let klen = u16::try_from(key_bytes.len())
                .map_err(|_| Error::Tts(format!("单词过长: {key}")))?;
            payload
                .write_all(&klen.to_le_bytes())
                .map_err(|e| Error::Io(e.to_string()))?;
            payload
                .write_all(key_bytes)
                .map_err(|e| Error::Io(e.to_string()))?;
            payload
                .write_all(&(pcm.len() as u32).to_le_bytes())
                .map_err(|e| Error::Io(e.to_string()))?;
            for &s in pcm {
                payload
                    .write_all(&s.to_le_bytes())
                    .map_err(|e| Error::Io(e.to_string()))?;
            }
        }

        let compressed = zstd::encode_all(&payload[..], 3)
            .map_err(|e| Error::Tts(format!("zstd 压缩 limeword 失败: {e}")))?;

        let mut out = Vec::with_capacity(HEADER_LEN + compressed.len());
        out.extend_from_slice(LIMEWORD_MAGIC);
        out.push(LIMEWORD_VERSION);
        out.push(COMPRESSION_ZSTD);
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&[0u8; 2]);
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_LEN || &bytes[0..8] != LIMEWORD_MAGIC {
            return Err(Error::Tts("非法的 .limeword 文件头".into()));
        }
        let ver = bytes[8];
        if ver != LIMEWORD_VERSION {
            return Err(Error::Tts(format!("不支持的 .limeword 版本: {ver}")));
        }
        let comp = bytes[9];
        let sample_rate = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);

        let payload = match comp {
            COMPRESSION_ZSTD => zstd::decode_all(&bytes[HEADER_LEN..])
                .map_err(|e| Error::Tts(format!("zstd 解压 limeword 失败: {e}")))?,
            COMPRESSION_NONE => bytes[HEADER_LEN..].to_vec(),
            _ => return Err(Error::Tts(format!("不支持的压缩格式: {comp}"))),
        };

        let mut cur = Cursor::new(&payload);
        let meta_len = read_u32_le(&mut cur)? as usize;
        let mut meta_buf = vec![0u8; meta_len];
        cur.read_exact(&mut meta_buf)
            .map_err(|e| Error::Tts(format!("读取 limeword 元数据失败: {e}")))?;
        let mut meta: LimeWordMeta = serde_json::from_slice(&meta_buf)
            .map_err(|e| Error::Tts(format!("解析 limeword 元数据失败: {e}")))?;

        let entry_count = read_u32_le(&mut cur)? as usize;
        let mut entries = HashMap::with_capacity(entry_count);
        for _ in 0..entry_count {
            let klen = read_u16_le(&mut cur)? as usize;
            let mut kbuf = vec![0u8; klen];
            cur.read_exact(&mut kbuf)
                .map_err(|e| Error::Tts(format!("读取词条失败: {e}")))?;
            let word =
                String::from_utf8(kbuf).map_err(|_| Error::Tts("词条非有效 UTF-8".into()))?;

            let sample_count = read_u32_le(&mut cur)? as usize;
            let mut pcm_bytes = vec![0u8; sample_count * 2];
            cur.read_exact(&mut pcm_bytes)
                .map_err(|e| Error::Tts(format!("读取音频采样失败: {e}")))?;
            let pcm: Vec<i16> = pcm_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            entries.insert(word, pcm);
        }
        meta.word_count = entries.len();
        Ok(Self {
            meta,
            sample_rate,
            entries,
        })
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let encoded = self.encode()?;
        std::fs::write(path, encoded).map_err(|e| Error::Io(e.to_string()))
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::Io(e.to_string()))?;
        Self::decode(&bytes)
    }
}

fn read_u16_le(cur: &mut Cursor<&Vec<u8>>) -> Result<u16> {
    let mut buf = [0u8; 2];
    cur.read_exact(&mut buf)
        .map_err(|e| Error::Tts(format!("读取 u16 失败: {e}")))?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32_le(cur: &mut Cursor<&Vec<u8>>) -> Result<u32> {
    let mut buf = [0u8; 4];
    cur.read_exact(&mut buf)
        .map_err(|e| Error::Tts(format!("读取 u32 失败: {e}")))?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_decode() {
        let mut pack = LimeWordPack::new("af_heart", 0.95, 24_000);
        pack.insert_f32("Listening,", &[0.0, 0.5, -0.5, 0.25]);
        pack.insert_f32("apple", &[0.1, -0.1, 0.2]);

        let raw = pack.encode().unwrap();
        let decoded = LimeWordPack::decode(&raw).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.meta.voice_id, "af_heart");

        let (samples, sr) = decoded.get_f32("listening").unwrap();
        assert_eq!(sr, 24_000);
        assert_eq!(samples.len(), 4);
        assert!((samples[1] - 0.5).abs() < 1e-4);
    }
}
