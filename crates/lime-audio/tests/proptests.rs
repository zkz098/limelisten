use lime_audio::resample::LinearResampler;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn linear_resampler_streaming_matches_oneshot_and_is_finite(
        src_rate in 8_000u32..=96_000,
        dst_rate in 8_000u32..=96_000,
        channels in 1usize..=6,
        frames in 2usize..=512,
        chunk_frames in proptest::collection::vec(1usize..=128, 1..16),
    ) {
        let input: Vec<f32> = (0..frames * channels)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();

        // 一次性处理
        let mut r_once = LinearResampler::new(src_rate, dst_rate, channels);
        let mut pending_once = Vec::new();
        let mut out_once = Vec::new();
        r_once.process_streaming(&mut pending_once, &input, &mut out_once);

        // 分块流式处理
        let mut r_stream = LinearResampler::new(src_rate, dst_rate, channels);
        let mut pending_stream = Vec::new();
        let mut scratch = Vec::new();
        let mut out_stream = Vec::new();

        let mut frame_pos = 0usize;
        let mut ci = 0usize;
        while frame_pos < frames {
            let take = chunk_frames[ci % chunk_frames.len()].min(frames - frame_pos);
            let slice = &input[frame_pos * channels..(frame_pos + take) * channels];
            r_stream.process_streaming(&mut pending_stream, slice, &mut scratch);
            prop_assert_eq!(scratch.len() % channels, 0);
            out_stream.extend_from_slice(&scratch);
            frame_pos += take;
            ci += 1;
        }

        prop_assert_eq!(out_once.len() % channels, 0);
        prop_assert_eq!(out_stream.len() % channels, 0);
        prop_assert!(out_once.iter().all(|s| s.is_finite()));
        prop_assert!(out_stream.iter().all(|s| s.is_finite()));

        // 分块流式结果在公共前缀上应与一次性处理接近；线性插值在逐帧分块时
        // `process` 每次结束会做 `self.pos -= consumed as f64` 截断累积，因此允许较小帧数差与逐样容差
        let min_len = out_once.len().min(out_stream.len());
        let diff_frames = out_once.len().abs_diff(out_stream.len()) / channels;
        prop_assert!(
            diff_frames <= 6,
            "src={src_rate} dst={dst_rate} ch={channels} once={} stream={}",
            out_once.len() / channels,
            out_stream.len() / channels
        );
        for i in 0..min_len {
            prop_assert!(
                (out_once[i] - out_stream[i]).abs() < 0.15,
                "mismatch at sample {i}: once={} stream={}",
                out_once[i],
                out_stream[i]
            );
        }
    }

    #[test]
    fn max_output_frames_never_exceeds_needed_input_frames(
        src_rate in 8_000u32..=96_000,
        dst_rate in 8_000u32..=96_000,
        channels in 1usize..=6,
        in_frames in 0usize..=2048,
    ) {
        let r = LinearResampler::new(src_rate, dst_rate, channels);
        let out_frames = r.max_output_frames(in_frames);
        if out_frames >= 2 {
            prop_assert!(r.needed_input_frames(out_frames) <= in_frames);
        }
    }
}
