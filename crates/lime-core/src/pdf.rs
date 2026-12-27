//! 扫描版 PDF 内嵌高清 JPEG 页面图像提取器（零外部依赖）。
//!
//! 针对扫描版试卷/题库 PDF（无内嵌文本层，每页包含一张高分辨率 `/DCTDecode` JPEG），
//! 直接提取原始 JPEG 流供 OCR 识别，无需完整 PDF 光栅化渲染。

use thiserror::Error;

/// 提取到的单页扫描图像字节范围（零拷贝索引）。
#[derive(Debug, Clone)]
pub struct PdfPageSpan {
    pub width: u32,
    pub height: u32,
    pub range: std::ops::Range<usize>,
}

/// 提取到的单页扫描图像。
#[derive(Debug, Clone)]
pub struct PdfPageImage {
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
}

#[derive(Debug, Error)]
pub enum PdfError {
    #[error("不是有效的 PDF 文件")]
    InvalidPdf,
    #[error("未在 PDF 中检测到扫描页面图像（可能为纯矢量/加密 PDF）")]
    NoScanImages,
}

const MIN_PAGE_IMAGE_SIDE: u32 = 400;

/// 从 PDF 字节中按顺序提取所有高分辨率（宽高均 >= 400 px）`/DCTDecode` JPEG 的字节区间（零拷贝）。
pub fn extract_pdf_jpeg_spans(bytes: &[u8]) -> Result<Vec<PdfPageSpan>, PdfError> {
    if !bytes.starts_with(b"%PDF-") && !bytes.windows(5).take(1024).any(|w| w == b"%PDF-") {
        return Err(PdfError::InvalidPdf);
    }

    let mut pages = Vec::new();
    let mut pos = 0usize;

    while let Some(stream_rel) = find_bytes(&bytes[pos..], b"stream") {
        let stream_kw = pos + stream_rel;
        let dict_start = find_dict_start(bytes, stream_kw);
        let after_kw = stream_kw + b"stream".len();
        let data_start = if bytes.get(after_kw..after_kw + 2) == Some(b"\r\n") {
            after_kw + 2
        } else if bytes.get(after_kw) == Some(&b'\n') || bytes.get(after_kw) == Some(&b'\r') {
            after_kw + 1
        } else {
            pos = after_kw;
            continue;
        };

        let dict = dict_start.map(|d_start| &bytes[d_start..stream_kw]);
        let Some(end_pos) = find_stream_end(bytes, dict, data_start) else {
            break;
        };
        let mut data_end = end_pos;
        pos = end_pos + b"endstream".len();

        let Some(dict) = dict else {
            continue;
        };
        if !is_jpeg_image_dict(dict) {
            continue;
        }
        let width = parse_pdf_uint(dict, b"/Width").unwrap_or(0);
        let height = parse_pdf_uint(dict, b"/Height").unwrap_or(0);
        if width < MIN_PAGE_IMAGE_SIDE || height < MIN_PAGE_IMAGE_SIDE {
            continue;
        }

        // 剥离 `endstream` 前的换行符，或按 JPEG EOI (`FF D9`) / SOI (`FF D8`) 校验
        while data_end > data_start && matches!(bytes[data_end - 1], b'\n' | b'\r') {
            data_end -= 1;
        }
        let slice = &bytes[data_start..data_end];
        if slice.len() >= 4 && slice[0] == 0xFF && slice[1] == 0xD8 {
            pages.push(PdfPageSpan {
                width,
                height,
                range: data_start..data_end,
            });
        }
    }

    if pages.is_empty() {
        return Err(PdfError::NoScanImages);
    }
    Ok(pages)
}

/// 从 PDF 字节中按顺序提取所有高分辨率（宽高均 >= 400 px）`/DCTDecode` JPEG 图像。
pub fn extract_pdf_jpegs(bytes: &[u8]) -> Result<Vec<PdfPageImage>, PdfError> {
    let spans = extract_pdf_jpeg_spans(bytes)?;
    Ok(spans
        .into_iter()
        .map(|s| PdfPageImage {
            width: s.width,
            height: s.height,
            jpeg: bytes[s.range].to_vec(),
        })
        .collect())
}

fn find_stream_end(bytes: &[u8], dict: Option<&[u8]>, data_start: usize) -> Option<usize> {
    if let Some(d) = dict {
        if let Some(len) = parse_pdf_uint(d, b"/Length") {
            if let Some(base) = data_start.checked_add(len as usize) {
                if base <= bytes.len() {
                    let mut p = base;
                    let limit = (base + 4).min(bytes.len());
                    while p < limit && matches!(bytes[p], b'\r' | b'\n') {
                        p += 1;
                    }
                    if bytes[p..].starts_with(b"endstream") {
                        return Some(p);
                    }
                }
            }
        }
    }
    find_bytes(&bytes[data_start..], b"endstream").map(|rel| data_start + rel)
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let Some(&first) = needle.first() else {
        return Some(0);
    };
    let nlen = needle.len();
    if haystack.len() < nlen {
        return None;
    }
    let limit = haystack.len() - nlen;
    let mut i = 0;
    while i <= limit {
        let rel = haystack[i..=limit].iter().position(|&b| b == first)?;
        let idx = i + rel;
        if &haystack[idx..idx + nlen] == needle {
            return Some(idx);
        }
        i = idx + 1;
    }
    None
}

fn find_dict_start(bytes: &[u8], stream_kw: usize) -> Option<usize> {
    let search_lo = stream_kw.saturating_sub(1024);
    let window = &bytes[search_lo..stream_kw];
    let rel = window.windows(2).rposition(|w| w == b"<<")?;
    Some(search_lo + rel)
}

fn is_jpeg_image_dict(dict: &[u8]) -> bool {
    find_bytes(dict, b"/Image").is_some() && find_bytes(dict, b"/DCTDecode").is_some()
}

fn parse_pdf_uint(dict: &[u8], key: &[u8]) -> Option<u32> {
    let pos = find_bytes(dict, key)?;
    let rest = &dict[pos + key.len()..];
    let mut idx = 0usize;
    while idx < rest.len() && rest[idx].is_ascii_whitespace() {
        idx += 1;
    }
    let start = idx;
    while idx < rest.len() && rest[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == start {
        return None;
    }
    std::str::from_utf8(&rest[start..idx]).ok()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_large_jpeg_and_skips_small_logo() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /XObject /Subtype /Image /Width 221 /Height 75 /Filter /DCTDecode >>\nstream\n",
        );
        pdf.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(
            b"2 0 obj\n<< /Type /XObject /Subtype /Image /Width 2116 /Height 3504 /Filter [ /DCTDecode ] >>\nstream\n",
        );
        pdf.extend_from_slice(&[0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9]);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let pages = extract_pdf_jpegs(&pdf).expect("extract");
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].width, 2116);
        assert_eq!(pages[0].height, 3504);
        assert_eq!(pages[0].jpeg, vec![0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9]);

        let spans = extract_pdf_jpeg_spans(&pdf).expect("spans");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].width, 2116);
        assert_eq!(spans[0].height, 3504);
        assert_eq!(&pdf[spans[0].range.clone()], pages[0].jpeg.as_slice());
    }

    #[test]
    fn length_fast_skip_handles_embedded_endstream_and_fallbacks() {
        // 1) Direct /Length skips literal "endstream" inside the stream payload
        let payload = b"\xFF\xD8abcendstreamxyz\xFF\xD9";
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image /Width 800 /Height 600 /Filter /DCTDecode /Length ");
        pdf.extend_from_slice(payload.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(payload);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let spans = extract_pdf_jpeg_spans(&pdf).expect("direct length");
        assert_eq!(spans.len(), 1);
        assert_eq!(&pdf[spans[0].range.clone()], payload.as_slice());

        // 2) Indirect /Length falls back to scanning for endstream
        let payload2 = b"\xFF\xD8\x11\x22\x33\xFF\xD9";
        let mut pdf2 = Vec::new();
        pdf2.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image /Width 800 /Height 600 /Filter /DCTDecode /Length 9 0 R >>\nstream\n");
        pdf2.extend_from_slice(payload2);
        pdf2.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let spans2 = extract_pdf_jpeg_spans(&pdf2).expect("indirect length fallback");
        assert_eq!(spans2.len(), 1);
        assert_eq!(&pdf2[spans2[0].range.clone()], payload2.as_slice());

        // 3) Mismatched /Length falls back to scanning for endstream
        let mut pdf3 = Vec::new();
        pdf3.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image /Width 800 /Height 600 /Filter /DCTDecode /Length 2 >>\nstream\n");
        pdf3.extend_from_slice(payload2);
        pdf3.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        let spans3 = extract_pdf_jpeg_spans(&pdf3).expect("mismatched length fallback");
        assert_eq!(spans3.len(), 1);
        assert_eq!(&pdf3[spans3[0].range.clone()], payload2.as_slice());
    }
}
