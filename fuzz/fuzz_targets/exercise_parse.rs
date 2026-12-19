#![no_main]

use libfuzzer_sys::fuzz_target;
use lime_core::{exercise_ocr, ExerciseMode, ExerciseParser};

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        let normalized = exercise_ocr::normalize_ocr_exercise_text(text);
        let _ = ExerciseParser::parse_with_mode(&normalized, 5, ExerciseMode::Auto);
        let _ = ExerciseParser::parse_with_mode(&normalized, 5, ExerciseMode::TianjinGaokao);
        let _ = ExerciseParser::parse_with_mode(&normalized, 5, ExerciseMode::Cet);
    }
});
