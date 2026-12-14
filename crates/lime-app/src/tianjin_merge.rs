//! 天津高考模式下的试题解析与无 Whisper 自动材料合并。
//!
//! 当提取到的非引言材料数多于试题材料组数且大于 5 时，利用 16 kHz WAV 缓存
//! 计算材料 5 之后相邻段的 Log-Mel DTW 声学相似度并尝试两两合并。

use crate::cli::{export_16k_wav, wav_16k_path};
use lime_analyze::{merge_tianjin_excess_materials, AcousticMergeParams, RepeatMerge};
use lime_core::{Chapter, ExerciseMode, ExerciseParser, MaterialExercise};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// 按模式解析试题：天津高考模式下若音频材料数大于 5，先按标准结构解析出目标材料组数，
/// 避免因音频重读多切而误导平铺题目的分组。
pub fn parse_exercises_for_mode(
    text: &str,
    material_count: usize,
    mode: ExerciseMode,
) -> Vec<MaterialExercise> {
    if mode == ExerciseMode::TianjinGaokao && material_count > 5 {
        let standard = ExerciseParser::parse_with_mode(text, 0, mode);
        if !standard.is_empty() && material_count > standard.len() {
            return standard;
        }
    }
    ExerciseParser::parse_with_mode(text, material_count, mode)
}

/// 当天津高考模式下音频材料数多于试题组数时，尝试对材料 5 之后的材料两两合并。
pub fn merge_excess_tianjin_chapters(
    chapters: &[Chapter],
    target_count: usize,
    audio_path: Option<&Path>,
) -> RepeatMerge {
    let mut reader = audio_path.and_then(open_or_export_16k_wav);
    let sample_rate = reader.as_ref().map(|r| r.sample_rate).unwrap_or(16_000);
    merge_tianjin_excess_materials(
        chapters,
        target_count,
        sample_rate,
        |start_ms, end_ms| reader.as_mut()?.read_slice_ms(start_ms, end_ms),
        &AcousticMergeParams::default(),
    )
}

/// 仅在天津高考模式且音频材料数超过试题组数与 5 时执行合并，无合并则返回 `None`。
pub fn maybe_merge_tianjin_chapters(
    chapters: &[Chapter],
    target_count: usize,
    audio_path: Option<&Path>,
    mode: ExerciseMode,
    material_count: usize,
) -> Option<RepeatMerge> {
    if mode != ExerciseMode::TianjinGaokao || material_count <= target_count || material_count <= 5
    {
        return None;
    }
    let rep = merge_excess_tianjin_chapters(chapters, target_count, audio_path);
    (rep.merged > 0).then_some(rep)
}

/// 统计非引言材料数量。
pub fn count_non_intro_materials(chapters: &[Chapter]) -> usize {
    chapters
        .iter()
        .filter(|ch| ch.is_material() && ch.title != lime_core::INTRO_TITLE)
        .count()
}

/// 生成导入试题后的状态栏提示文案。
pub fn format_import_status(total_q: usize, merged_count: usize, incomplete: bool) -> String {
    match (merged_count > 0, incomplete) {
        (true, true) => {
            format!("已导入 {total_q} 题（题目疑似不完整，已自动合并 {merged_count} 处重读材料）")
        }
        (false, true) => format!("已导入 {total_q} 题（题目疑似不完整，请检查）"),
        (true, false) => {
            format!("成功导入试题：共 {total_q} 题（已自动合并 {merged_count} 处重读材料）")
        }
        (false, false) => format!("成功导入试题：共 {total_q} 题"),
    }
}

/// 汇总导入结果，返回 `(题目疑似不完整警告, 状态栏文案)`。
pub fn summarize_import_result(
    mode: ExerciseMode,
    parsed: &[MaterialExercise],
    material_count: usize,
    merged_count: usize,
) -> (String, String) {
    let total_q: usize = parsed.iter().map(|m| m.questions.len()).sum();
    let warning = mode
        .check_completeness_warning(parsed, material_count)
        .unwrap_or_default();
    let status = format_import_status(total_q, merged_count, !warning.is_empty());
    (warning, status)
}

/// 试题导入的纯逻辑结果（解析、可选天津重读合并、完整性警告与状态栏文案）。
pub struct ImportOutcome {
    pub parsed: Vec<MaterialExercise>,
    pub merged_chapters: Option<Vec<Chapter>>,
    pub warning: String,
    pub status: String,
}

/// 解析试题文本、按需执行天津高考重读材料合并，并生成完整性警告与状态栏文案。
pub fn prepare_exercise_import(
    text: &str,
    chapters: Option<&[Chapter]>,
    audio_path: Option<&Path>,
    mode: ExerciseMode,
) -> Option<ImportOutcome> {
    let material_count = chapters.map(count_non_intro_materials).unwrap_or(1);
    let parsed = parse_exercises_for_mode(text, material_count, mode);
    if parsed.is_empty() {
        return None;
    }
    let rep = chapters.and_then(|chs| {
        maybe_merge_tianjin_chapters(chs, parsed.len(), audio_path, mode, material_count)
    });
    let merged_count = rep.as_ref().map(|r| r.merged).unwrap_or(0);
    let (warning, status) = summarize_import_result(mode, &parsed, material_count, merged_count);
    Some(ImportOutcome {
        parsed,
        merged_chapters: rep.map(|r| r.chapters),
        warning,
        status,
    })
}

/// 试题导入成功后收尾弹窗与主界面提示状态。
pub fn finish_import_modal_ui(ui: &crate::MainWindow, warning: &str, status: &str) {
    ui.set_show_exercise_modal(false);
    ui.set_exercise_import_error("".into());
    ui.set_exercise_import_notice("".into());
    ui.set_exercise_import_warning(warning.into());
    ui.set_exercise_import_text("".into());
    ui.set_exercise_import_loading(false);
    ui.set_main_tab(1);
    ui.set_status(status.into());
}

fn open_or_export_16k_wav(audio_path: &Path) -> Option<Wav16kReader> {
    let wav = wav_16k_path(audio_path);
    if !wav.is_file() {
        let _ = export_16k_wav(audio_path, &wav);
    }
    Wav16kReader::open(&wav).ok()
}

struct Wav16kReader {
    file: File,
    sample_rate: u32,
    channels: u16,
    data_offset: u64,
    data_bytes: u64,
}

impl Wav16kReader {
    fn open(path: &Path) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let mut hdr = [0u8; 12];
        file.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a WAVE file",
            ));
        }

        let mut sample_rate = 16_000u32;
        let mut channels = 1u16;
        let mut bits_per_sample = 16u16;
        let mut data_offset = 0u64;
        let mut data_bytes = 0u64;

        loop {
            let mut chunk_hdr = [0u8; 8];
            if file.read_exact(&mut chunk_hdr).is_err() {
                break;
            }
            let size = u32::from_le_bytes(chunk_hdr[4..8].try_into().unwrap()) as u64;
            let payload_pos = file.stream_position()?;
            match &chunk_hdr[0..4] {
                b"fmt " if size >= 16 => {
                    let mut fmt = [0u8; 16];
                    file.read_exact(&mut fmt)?;
                    let audio_fmt = u16::from_le_bytes([fmt[0], fmt[1]]);
                    channels = u16::from_le_bytes([fmt[2], fmt[3]]).max(1);
                    sample_rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap()).max(1);
                    bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
                    if audio_fmt != 1 || bits_per_sample != 16 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "unsupported WAV format",
                        ));
                    }
                    file.seek(SeekFrom::Start(payload_pos + size + (size & 1)))?;
                }
                b"data" => {
                    data_offset = payload_pos;
                    data_bytes = size;
                    break;
                }
                _ => {
                    file.seek(SeekFrom::Start(payload_pos + size + (size & 1)))?;
                }
            }
        }

        if data_offset == 0 || data_bytes == 0 || bits_per_sample != 16 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing PCM data chunk",
            ));
        }

        Ok(Self {
            file,
            sample_rate,
            channels,
            data_offset,
            data_bytes,
        })
    }

    fn read_slice_ms(&mut self, start_ms: u64, end_ms: u64) -> Option<Vec<f32>> {
        if end_ms <= start_ms {
            return None;
        }
        let frame_bytes = self.channels as u64 * 2;
        let total_frames = self.data_bytes / frame_bytes;
        let start_frame = (start_ms * self.sample_rate as u64 / 1000).min(total_frames);
        let end_frame = (end_ms * self.sample_rate as u64 / 1000).min(total_frames);
        if end_frame <= start_frame {
            return None;
        }

        let frames = (end_frame - start_frame) as usize;
        let byte_len = frames * frame_bytes as usize;
        let mut buf = vec![0u8; byte_len];
        self.file
            .seek(SeekFrom::Start(
                self.data_offset + start_frame * frame_bytes,
            ))
            .ok()?;
        self.file.read_exact(&mut buf).ok()?;

        let ch = self.channels as usize;
        let mut out = Vec::with_capacity(frames);
        for frame in buf.chunks_exact(ch * 2) {
            let mut sum = 0.0f32;
            for s in frame.as_chunks::<2>().0 {
                let v = i16::from_le_bytes(*s) as f32 / 32768.0;
                sum += v;
            }
            out.push(sum / ch as f32);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tianjin_parse_prefers_standard_8_groups_when_audio_over_split() {
        let mut text = String::new();
        for i in 1..=15 {
            text.push_str(&format!("{i}. Question {i}?\nA. Yes\nB. No\nC. Maybe\n"));
        }
        // 音频切出 11 份材料（标准 8 份 + 第二节 3 段重读被拆开）
        let parsed = parse_exercises_for_mode(&text, 11, ExerciseMode::TianjinGaokao);
        assert_eq!(parsed.len(), 8);
        assert_eq!(parsed[5].questions.len(), 3);
        assert_eq!(parsed[6].questions.len(), 3);
        assert_eq!(parsed[7].questions.len(), 4);
    }
}
