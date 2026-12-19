//! 音频输入抽象：同时支持裸音频文件与 `.limepack` 课包内的零落盘字节切片直读。

use lime_core::{is_pack_path, split_pack_track_path, Error, LimePack, Result};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use symphonia::core::io::MediaSource;

/// 统一的音频输入源。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioInput {
    /// 普通磁盘音频文件。
    File(PathBuf),
    /// `.limepack`（ZIP `Stored`）内连续字节区间，零落盘直读。
    Slice {
        path: PathBuf,
        offset: u64,
        len: u64,
        ext: String,
    },
    /// 被外部工具重压缩的 `.limepack` 音频条目，回退到内存流解码。
    CompressedPackEntry {
        path: PathBuf,
        entry_name: String,
        ext: String,
    },
}

impl AudioInput {
    /// 从文件路径解析音频输入源：
    /// - 支持普通音频文件；
    /// - 支持 `.limepack`（默认第 1 轨）与 `<pack_path>#<track_id>` 虚拟轨定位符，自动零落盘切片直读。
    pub fn from_path(path: &Path) -> Result<Self> {
        let (base_path, track_id) = split_pack_track_path(path);
        if !is_pack_path(&base_path) {
            return Ok(Self::File(path.to_path_buf()));
        }
        Self::from_pack_slice(&base_path, track_id.as_deref())
    }

    /// 从 `.limepack` 指定轨解析音频输入源。
    pub fn from_pack_track(pack_path: &Path, track_id: &str) -> Result<Self> {
        Self::from_pack_slice(pack_path, Some(track_id))
    }

    fn from_pack_slice(pack_path: &Path, track_id: Option<&str>) -> Result<Self> {
        let slice = LimePack::inspect_track_audio_slice(pack_path, track_id)?;
        if slice.compressed {
            Ok(Self::CompressedPackEntry {
                path: pack_path.to_path_buf(),
                entry_name: slice.entry_name,
                ext: slice.ext,
            })
        } else {
            Ok(Self::Slice {
                path: pack_path.to_path_buf(),
                offset: slice.offset,
                len: slice.len,
                ext: slice.ext,
            })
        }
    }

    /// 打开供 `symphonia` 使用的 `MediaSource` 以及格式扩展名提示。
    pub fn open_media_source(&self) -> Result<(Box<dyn MediaSource>, Option<String>)> {
        match self {
            Self::File(path) => {
                let file = File::open(path).map_err(|e| Error::Io(e.to_string()))?;
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_string());
                Ok((Box::new(file), ext))
            }
            Self::Slice {
                path,
                offset,
                len,
                ext,
            } => {
                let sub = SubFileMediaSource::open(path, *offset, *len)?;
                Ok((Box::new(sub), Some(ext.clone())))
            }
            Self::CompressedPackEntry {
                path,
                entry_name,
                ext,
            } => {
                let bytes = LimePack::read_audio_bytes(path, entry_name)?;
                Ok((Box::new(Cursor::new(bytes)), Some(ext.clone())))
            }
        }
    }
}

/// 将底层 `std::fs::File` 逻辑截断在 `[offset, offset + len)` 区间的 `MediaSource`。
pub struct SubFileMediaSource {
    file: File,
    offset: u64,
    len: u64,
    pos: u64,
}

impl SubFileMediaSource {
    pub fn open(path: &Path, offset: u64, len: u64) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| Error::Io(e.to_string()))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| Error::Io(e.to_string()))?;
        Ok(Self {
            file,
            offset,
            len,
            pos: 0,
        })
    }
}

impl Read for SubFileMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let remaining = (self.len - self.pos) as usize;
        let to_read = buf.len().min(remaining);
        let n = self.file.read(&mut buf[..to_read])?;
        self.pos = self.pos.saturating_add(n as u64);
        Ok(n)
    }
}

impl Seek for SubFileMediaSource {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        let target: i128 = match from {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::End(delta) => self.len as i128 + delta as i128,
            SeekFrom::Current(delta) => self.pos as i128 + delta as i128,
        };
        if target < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before start of audio slice",
            ));
        }
        let clamped = (target as u64).min(self.len);
        self.file.seek(SeekFrom::Start(self.offset + clamped))?;
        self.pos = clamped;
        Ok(clamped)
    }
}

impl MediaSource for SubFileMediaSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Decoder;
    use lime_core::{LimedFile, LimedMeta};

    fn make_test_wav(path: &Path, sr: u32, seconds: f32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        let total = (sr as f32 * seconds) as usize;
        for i in 0..total {
            let t = i as f32 / sr as f32;
            let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            writer.write_sample((s * 16000.0) as i16).unwrap();
        }
        writer.finalize().unwrap();
    }

    fn decode_all(path: &Path) -> Vec<f32> {
        let mut dec = Decoder::open(path).unwrap();
        let mut out = Vec::new();
        while let Some(buf) = dec.next_packet().unwrap() {
            out.extend_from_slice(buf);
        }
        out
    }

    #[test]
    fn subfile_clamps_reads_and_seeks() {
        let dir = std::env::temp_dir().join(format!("lime_subfile_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("blob.bin");
        std::fs::write(&p, b"HEADER_0123456789_TRAILER").unwrap();

        let mut src = SubFileMediaSource::open(&p, 7, 10).unwrap();
        assert_eq!(src.byte_len(), Some(10));
        assert!(src.is_seekable());

        let mut buf = [0u8; 32];
        let n = src.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"0123456789");
        assert_eq!(src.read(&mut buf).unwrap(), 0);

        assert_eq!(src.seek(SeekFrom::End(-4)).unwrap(), 6);
        let n = src.read(&mut buf[..4]).unwrap();
        assert_eq!(&buf[..n], b"6789");

        assert!(src.seek(SeekFrom::Current(-100)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_decode_and_seek_directly_from_limepack() {
        let dir = std::env::temp_dir().join(format!("lime_pack_audio_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let wav_path = dir.join("tone.wav");
        make_test_wav(&wav_path, 16_000, 1.0);

        let raw_info = crate::probe(&wav_path).unwrap();
        let meta = LimedMeta {
            audio_filename: "tone.wav".into(),
            duration_ms: raw_info.duration_ms,
            sample_rate: raw_info.sample_rate,
            channels: raw_info.channels,
            file_size: std::fs::metadata(&wav_path).unwrap().len(),
            created_at: 0,
            version: 1,
            generator: "test".into(),
            asr_fp: String::new(),
        };
        let limed = LimedFile::new(meta, vec![], vec![]);
        let pack_path = dir.join("tone.limepack");
        LimePack::create(&pack_path, &wav_path, &limed, None).unwrap();

        // 1) probe 一致
        let pack_info = crate::probe(&pack_path).unwrap();
        assert_eq!(pack_info, raw_info);

        // 2) 全量解码与原 WAV 逐样本一致
        let raw_pcm = decode_all(&wav_path);
        let pack_pcm = decode_all(&pack_path);
        assert_eq!(pack_pcm, raw_pcm);

        // 3) seek_ms 与原 WAV 行为完全一致
        let mut raw_dec = Decoder::open(&wav_path).unwrap();
        raw_dec.seek_ms(500).unwrap();
        let mut raw_tail = Vec::new();
        while let Some(buf) = raw_dec.next_packet().unwrap() {
            raw_tail.extend_from_slice(buf);
        }

        let mut pack_dec = Decoder::open(&pack_path).unwrap();
        pack_dec.seek_ms(500).unwrap();
        let mut pack_tail = Vec::new();
        while let Some(buf) = pack_dec.next_packet().unwrap() {
            pack_tail.extend_from_slice(buf);
        }
        assert_eq!(pack_tail, raw_tail);
        assert!(!pack_tail.is_empty() && pack_tail.len() < raw_pcm.len());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_and_decode_multi_track_limepack_by_virtual_path() {
        use lime_core::{format_pack_track_path, PackAudioSource, PackTrackInput};

        let dir =
            std::env::temp_dir().join(format!("lime_pack_multi_audio_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let wav1 = dir.join("t1.wav");
        let wav2 = dir.join("t2.wav");
        make_test_wav(&wav1, 16_000, 0.5);
        make_test_wav(&wav2, 16_000, 1.0);

        let info1 = crate::probe(&wav1).unwrap();
        let info2 = crate::probe(&wav2).unwrap();
        let make_limed = |name: &str, info: crate::AudioInfo, p: &Path| {
            LimedFile::new(
                LimedMeta {
                    audio_filename: name.into(),
                    duration_ms: info.duration_ms,
                    sample_rate: info.sample_rate,
                    channels: info.channels,
                    file_size: std::fs::metadata(p).unwrap().len(),
                    created_at: 0,
                    version: 1,
                    generator: "test".into(),
                    asr_fp: String::new(),
                },
                vec![],
                vec![],
            )
        };
        let l1 = make_limed("t1.wav", info1, &wav1);
        let l2 = make_limed("t2.wav", info2, &wav2);

        let pack_path = dir.join("multi.limepack");
        let inputs = vec![
            PackTrackInput {
                id: Some("01".into()),
                title: Some("第一套".into()),
                audio: PackAudioSource::File(&wav1),
                limed: &l1,
            },
            PackTrackInput {
                id: Some("02".into()),
                title: Some("第二套".into()),
                audio: PackAudioSource::File(&wav2),
                limed: &l2,
            },
        ];
        LimePack::create_multi(&pack_path, Some("多轨测试"), &inputs, None).unwrap();

        let ref1 = format_pack_track_path(&pack_path, "01");
        let ref2 = format_pack_track_path(&pack_path, "02");

        assert_eq!(crate::probe(&ref1).unwrap(), info1);
        assert_eq!(crate::probe(&ref2).unwrap(), info2);
        assert_eq!(decode_all(&ref1), decode_all(&wav1));
        assert_eq!(decode_all(&ref2), decode_all(&wav2));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
