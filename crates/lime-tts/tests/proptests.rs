use lime_tts::g2p::{
    is_speakable_text, normalize_word, split_text_into_sentences, text_to_ipa, word_to_ipa,
};
use lime_tts::limeword::{
    LimeWordPack, COMPRESSION_NONE, HEADER_LEN, LIMEWORD_MAGIC, LIMEWORD_VERSION,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn g2p_and_sentence_splitter_never_panic_on_arbitrary_utf8(
        raw in "\\PC{0,300}",
        max_chars in 0usize..240,
    ) {
        let _ = normalize_word(&raw);
        let _ = word_to_ipa(&raw);
        let _ = text_to_ipa(&raw);
        let sentences = split_text_into_sentences(&raw, max_chars);
        for s in sentences {
            prop_assert!(!s.is_empty());
            prop_assert!(is_speakable_text(&s));
        }
    }

    #[test]
    fn limeword_roundtrip_preserves_entries(
        voice_id in "[a-zA-Z0-9_\\-]{1,16}",
        speed in 0.5f32..=2.0f32,
        sample_rate in prop_oneof![Just(16_000u32), Just(24_000u32), Just(48_000u32)],
        entries in proptest::collection::vec(
            ("[a-zA-Z]{1,12}", proptest::collection::vec(-1.0f32..=1.0f32, 1..64)),
            0..16,
        ),
    ) {
        let mut pack = LimeWordPack::new(voice_id.clone(), speed, sample_rate);
        for (word, pcm) in &entries {
            pack.insert_f32(word, pcm);
        }
        let encoded = pack.encode().expect("encode limeword");
        let decoded = LimeWordPack::decode(&encoded).expect("decode limeword");
        prop_assert_eq!(decoded.sample_rate, sample_rate);
        prop_assert_eq!(&decoded.meta.voice_id, &voice_id);
        prop_assert_eq!(decoded.len(), pack.len());

        for (word, _) in &entries {
            let expected = pack.get_f32(word);
            let actual = decoded.get_f32(word);
            prop_assert_eq!(expected.is_some(), actual.is_some());
            if let (Some((e_pcm, e_sr)), Some((a_pcm, a_sr))) = (expected, actual) {
                prop_assert_eq!(e_sr, a_sr);
                prop_assert_eq!(e_pcm.len(), a_pcm.len());
                for (a, b) in e_pcm.iter().zip(a_pcm.iter()) {
                    prop_assert!((a - b).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn limeword_decode_rejects_arbitrary_bytes_without_panic_or_oom(
        noise in proptest::collection::vec(any::<u8>(), 0..512),
    ) {
        let _ = LimeWordPack::decode(&noise);
    }

    #[test]
    fn limeword_decode_rejects_malicious_lengths_safely(
        bad_meta_len in 1_000_000u32..=u32::MAX,
        bad_entry_count in 1_000_000u32..=u32::MAX,
        bad_sample_count in 1_000_000u32..=u32::MAX,
    ) {
        // 1) 超大 meta_len
        let mut raw1 = Vec::with_capacity(HEADER_LEN + 4);
        raw1.extend_from_slice(LIMEWORD_MAGIC);
        raw1.push(LIMEWORD_VERSION);
        raw1.push(COMPRESSION_NONE);
        raw1.extend_from_slice(&24_000u32.to_le_bytes());
        raw1.extend_from_slice(&[0u8; 2]);
        raw1.extend_from_slice(&bad_meta_len.to_le_bytes());
        prop_assert!(LimeWordPack::decode(&raw1).is_err());

        // 2) 合法 meta + 超大 entry_count
        let meta = br#"{"voice_id":"v","speed_milli":1000,"word_count":0}"#;
        let mut raw2 = Vec::new();
        raw2.extend_from_slice(LIMEWORD_MAGIC);
        raw2.push(LIMEWORD_VERSION);
        raw2.push(COMPRESSION_NONE);
        raw2.extend_from_slice(&24_000u32.to_le_bytes());
        raw2.extend_from_slice(&[0u8; 2]);
        raw2.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw2.extend_from_slice(meta);
        raw2.extend_from_slice(&bad_entry_count.to_le_bytes());
        prop_assert!(LimeWordPack::decode(&raw2).is_err());

        // 3) 合法 meta + 1 条记录 + 超大 sample_count（含 u32::MAX 溢出路径）
        let mut raw3 = Vec::new();
        raw3.extend_from_slice(LIMEWORD_MAGIC);
        raw3.push(LIMEWORD_VERSION);
        raw3.push(COMPRESSION_NONE);
        raw3.extend_from_slice(&24_000u32.to_le_bytes());
        raw3.extend_from_slice(&[0u8; 2]);
        raw3.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        raw3.extend_from_slice(meta);
        raw3.extend_from_slice(&1u32.to_le_bytes());
        raw3.extend_from_slice(&3u16.to_le_bytes());
        raw3.extend_from_slice(b"cat");
        raw3.extend_from_slice(&bad_sample_count.to_le_bytes());
        prop_assert!(LimeWordPack::decode(&raw3).is_err());
    }
}
