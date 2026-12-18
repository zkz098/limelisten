//! Phonon 31M 预设音色表。

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub accent: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsEngineKind {
    Phonon,
}

/// Phonon 31M 预设音色表（4 个官方英文说话人，美音/英音各 1 女 1 男，预计算 `.safetensors`）。
pub const PHONON_PRESET_VOICES: &[VoiceMeta] = &[
    VoiceMeta {
        id: "harper",
        label: "Harper (美音女声·推荐)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "miles",
        label: "Miles (美音男声·沉稳)",
        accent: "en-US",
    },
    VoiceMeta {
        id: "maeve",
        label: "Maeve (英音女声·清晰)",
        accent: "en-GB",
    },
    VoiceMeta {
        id: "edwin",
        label: "Edwin (英音男声·清晰)",
        accent: "en-GB",
    },
];

pub const PHONON_DEFAULT_VOICE_ID: &str = "harper";

pub fn preset_voices_for(kind: TtsEngineKind) -> &'static [VoiceMeta] {
    match kind {
        TtsEngineKind::Phonon => PHONON_PRESET_VOICES,
    }
}

pub fn default_voice_for(kind: TtsEngineKind) -> &'static str {
    match kind {
        TtsEngineKind::Phonon => PHONON_DEFAULT_VOICE_ID,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonon_presets_resolve_default_voice() {
        let voices = preset_voices_for(TtsEngineKind::Phonon);
        assert_eq!(voices.len(), 4);
        assert_eq!(
            default_voice_for(TtsEngineKind::Phonon),
            PHONON_DEFAULT_VOICE_ID
        );
        assert!(voices.iter().any(|v| v.id == PHONON_DEFAULT_VOICE_ID));
    }
}
