#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = lime_core::pdf::extract_pdf_jpeg_spans(data);
});
