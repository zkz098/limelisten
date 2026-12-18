//! 音频后处理工具：静音裁剪。

/// 裁剪首尾多余静音（保留 25ms 缓冲并做 5ms 淡入淡出避免爆音）。
pub(crate) fn trim_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let threshold = 0.004_f32;
    let first = samples.iter().position(|&s| s.abs() > threshold);
    let last = samples.iter().rposition(|&s| s.abs() > threshold);
    let (Some(s), Some(e)) = (first, last) else {
        return samples.to_vec();
    };
    let pad = (sample_rate as usize) / 40; // 25ms
    let start = s.saturating_sub(pad);
    let end = (e + 1 + pad).min(samples.len());
    let mut out = samples[start..end].to_vec();

    let fade = ((sample_rate as usize) / 200).min(out.len() / 2); // 5ms
    for i in 0..fade {
        let g = i as f32 / fade.max(1) as f32;
        out[i] *= g;
        let tail = out.len() - 1 - i;
        out[tail] *= g;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_silence_preserves_signal_and_fades() {
        let mut sig = vec![0.0; 2400];
        sig.extend(vec![0.25; 2400]);
        sig.extend(vec![0.0; 2400]);
        let trimmed = trim_silence(&sig, 24_000);
        assert!(trimmed.len() < sig.len());
        assert!(trimmed.len() >= 2400);
        assert!(trimmed[0].abs() < 0.01);
    }
}
