//! Kokoro-82M 音色嵌入（style vector）加载与预设音色表。
//!
//! 同时支持两种常见分发格式：
//! 1. `voices-v1.0.bin`（NumPy `.npz` 压缩包，内含 `<voice_id>.npy`）。
//! 2. 单音色 `<voice_id>.bin`（原始 little-endian `f32` 数组，每槽位 256 维）。

use lime_core::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const STYLE_DIM: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub accent: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsEngineKind {
    Pocket,
    Kokoro,
}

/// Pocket TTS 预设音色表（4 个官方英文说话人，预计算 `.safetensors`）。
pub const POCKET_PRESET_VOICES: &[VoiceMeta] = &[
    VoiceMeta {
        id: "alba",
        label: "Alba (自然女声·推荐)",
        accent: "en",
    },
    VoiceMeta {
        id: "cosette",
        label: "Cosette (清晰女声)",
        accent: "en",
    },
    VoiceMeta {
        id: "marius",
        label: "Marius (沉稳男声)",
        accent: "en",
    },
    VoiceMeta {
        id: "javert",
        label: "Javert (浑厚男声)",
        accent: "en",
    },
];

pub const POCKET_DEFAULT_VOICE_ID: &str = "alba";

pub fn preset_voices_for(kind: TtsEngineKind) -> &'static [VoiceMeta] {
    match kind {
        TtsEngineKind::Pocket => POCKET_PRESET_VOICES,
        TtsEngineKind::Kokoro => PRESET_VOICES,
    }
}

pub fn default_voice_for(kind: TtsEngineKind) -> &'static str {
    match kind {
        TtsEngineKind::Pocket => POCKET_DEFAULT_VOICE_ID,
        TtsEngineKind::Kokoro => DEFAULT_VOICE_ID,
    }
}

/// 英语听力带读推荐预设音色（Kokoro-82M 兼容音色表）。
pub const PRESET_VOICES: &[VoiceMeta] = &[
    VoiceMeta {
        id: "af_heart",
        label: "Heart (美音女声·推荐)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "af_bella",
        label: "Bella (美音女声·清晰)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "am_adam",
        label: "Adam (美音男声)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "am_michael",
        label: "Michael (美音男声·沉稳)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "bf_emma",
        label: "Emma (英音女声)",
        accent: "en-GB",
    },
    VoiceMeta {
        id: "bm_george",
        label: "George (英音男声)",
        accent: "en-GB",
    },
];

pub const DEFAULT_VOICE_ID: &str = "af_heart";

/// 已加载的音色矩阵：`[slots, 256]` 展平为一维 `Vec<f32>`。
#[derive(Debug, Clone)]
pub struct VoiceBank {
    voices: HashMap<String, Vec<f32>>,
}

impl VoiceBank {
    /// 从 `.bin`（`.npz` 打包或单音色 raw f32）加载音色库。
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| Error::Tts(format!("读取音色文件失败 {}: {e}", path.display())))?;

        // ZIP 魔数 `PK\x03\x04` -> `.npz` 多音色包
        if bytes.starts_with(b"PK\x03\x04") {
            return Self::load_npz(&bytes);
        }

        // 单音色 raw float32 文件（例如 af_heart.bin）
        let voice_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(DEFAULT_VOICE_ID)
            .to_string();
        let floats = bytes_to_f32_le(&bytes)?;
        if floats.len() < STYLE_DIM || floats.len() % STYLE_DIM != 0 {
            return Err(Error::Tts(format!(
                "单音色文件长度异常: {} floats",
                floats.len()
            )));
        }
        let mut voices = HashMap::new();
        voices.insert(voice_id, floats);
        Ok(Self { voices })
    }

    fn load_npz(bytes: &[u8]) -> Result<Self> {
        let cursor = std::io::Cursor::new(bytes);
        let mut archive = zip::ZipArchive::new(cursor)
            .map_err(|e| Error::Tts(format!("解析 voices npz 失败: {e}")))?;

        let mut voices = HashMap::new();
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .map_err(|e| Error::Tts(format!("读取 npz 条目失败: {e}")))?;
            let Ok(name) = entry.name().map(|s| s.to_string()) else {
                continue;
            };
            let Some(stem) = name.strip_suffix(".npy") else {
                continue;
            };
            // 只保留英语预设或 en-US/en-GB (`a`/`b` 开头) 音色以节省内存
            if !stem.starts_with('a') && !stem.starts_with('b') {
                continue;
            }
            let mut raw = Vec::new();
            entry
                .read_to_end(&mut raw)
                .map_err(|e| Error::Tts(format!("读取 {name} 失败: {e}")))?;
            if let Ok(floats) = parse_npy_f32(&raw) {
                if floats.len() >= STYLE_DIM && floats.len() % STYLE_DIM == 0 {
                    voices.insert(stem.to_string(), floats);
                }
            }
        }
        if voices.is_empty() {
            return Err(Error::Tts("npz 中未找到有效的英语音色".into()));
        }
        Ok(Self { voices })
    }

    pub fn has_voice(&self, voice_id: &str) -> bool {
        self.voices.contains_key(voice_id)
    }

    pub fn available_voices(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.voices.keys().cloned().collect();
        keys.sort();
        keys
    }

    /// 按 phoneme token 长度获取对应 `[1, 256]` 风格向量。
    pub fn style_for(&self, voice_id: &str, phoneme_len: usize) -> Result<[f32; STYLE_DIM]> {
        let data = self
            .voices
            .get(voice_id)
            .or_else(|| self.voices.get(DEFAULT_VOICE_ID))
            .or_else(|| self.voices.values().next())
            .ok_or_else(|| Error::Tts("音色库为空".into()))?;
        let slots = data.len() / STYLE_DIM;
        let idx = phoneme_len.min(slots.saturating_sub(1));
        let start = idx * STYLE_DIM;
        let mut out = [0.0f32; STYLE_DIM];
        out.copy_from_slice(&data[start..start + STYLE_DIM]);
        Ok(out)
    }
}

fn bytes_to_f32_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::Tts("float32 字节流长度不是 4 的倍数".into()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// 解析标准 NumPy `.npy` (v1/v2) little-endian `<f4` 数组。
fn parse_npy_f32(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        return Err(Error::Tts("非法的 .npy 文件头".into()));
    }
    let major = raw[6];
    let (header_len, data_offset) = if major == 1 {
        let len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
        (len, 10 + len)
    } else if major == 2 || major == 3 {
        if raw.len() < 12 {
            return Err(Error::Tts("非法的 .npy v2 文件头".into()));
        }
        let len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        (len, 12 + len)
    } else {
        return Err(Error::Tts(format!("不支持的 .npy 版本: {major}")));
    };
    let header_end = data_offset.min(raw.len());
    let header = std::str::from_utf8(&raw[data_offset - header_len..header_end])
        .map_err(|_| Error::Tts(".npy 头非 UTF-8".into()))?;
    if !header.contains("'<f4'") && !header.contains("\"<f4\"") {
        return Err(Error::Tts(format!("不支持的 .npy dtype: {header}")));
    }
    bytes_to_f32_le(&raw[header_end..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_npy_v1_f32() {
        let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }          \n";
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\x93NUMPY\x01\x00");
        raw.extend_from_slice(&(header.len() as u16).to_le_bytes());
        raw.extend_from_slice(header);
        raw.extend_from_slice(&1.5f32.to_le_bytes());
        raw.extend_from_slice(&(-2.25f32).to_le_bytes());
        let parsed = parse_npy_f32(&raw).unwrap();
        assert_eq!(parsed, vec![1.5, -2.25]);
    }
}
