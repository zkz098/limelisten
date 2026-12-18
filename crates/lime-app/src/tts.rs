//! 单词带读控制器：管理 Kokoro-82M 本地 TTS 推理线程、短音频输出与模型一键下载。

use crate::tts_session::{worker_loop, TtsCmd, WordReadConfig};
use crate::{paths, MainWindow};
use crossbeam_channel::{bounded, Sender};
use lime_tts::{
    default_voice_for, preset_voices_for, LimeWordPack, TtsConfig, TtsEngineKind, TtsService,
    POCKET_DEFAULT_VOICE_ID, POCKET_PRESET_VOICES, POCKET_SAMPLE_RATE, PRESET_VOICES,
};
use slint::ComponentHandle as _;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct TtsController {
    tx: Sender<TtsCmd>,
    downloading: Arc<AtomicBool>,
}

impl TtsController {
    pub fn spawn(ui_weak: slint::Weak<MainWindow>) -> Self {
        let (tx, rx) = bounded::<TtsCmd>(32);
        std::thread::Builder::new()
            .name("lime-tts-worker".into())
            .spawn(move || worker_loop(rx, ui_weak))
            .ok();
        Self {
            tx,
            downloading: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn speak_word(&self, ui: &MainWindow, raw_word: &str) {
        if !lime_tts::g2p::is_speakable_word(raw_word) {
            return;
        }
        if !paths::tts_ready() {
            ui.set_status("请先下载单词带读引擎或放入 .limeword 词库包".into());
            ui.set_settings_tab(2);
            ui.set_show_bench_modal(true);
            return;
        }
        if paths::tts_installed()
            && !lime_tts::vc_runtime_available()
            && paths::find_limeword_packs().is_empty()
        {
            ui.set_status(lime_tts::vc_runtime_missing_message().into());
            refresh_tts_ui(ui);
            ui.set_settings_tab(2);
            ui.set_show_bench_modal(true);
            crate::tts_session::prompt_vc_runtime_once(&ui.as_weak());
            return;
        }
        let clean = lime_tts::g2p::normalize_word(raw_word);
        let voice_id = resolved_voice_id(&ui.get_tts_voice());
        ui.set_status(format!("带读: {clean}").into());
        let _ = self.tx.try_send(TtsCmd::SpeakOnce {
            text: clean,
            voice_id,
            speed: 0.95,
        });
    }

    pub fn start_read_list(&self, words: Vec<String>, start_idx: usize, config: WordReadConfig) {
        let _ = self.tx.try_send(TtsCmd::StartReadList {
            words,
            start_idx,
            config,
        });
    }

    pub fn pause_read_list(&self) {
        let _ = self.tx.try_send(TtsCmd::PauseRead);
    }

    pub fn resume_read_list(&self) {
        let _ = self.tx.try_send(TtsCmd::ResumeRead);
    }

    pub fn stop_read_list(&self) {
        let _ = self.tx.try_send(TtsCmd::StopRead);
    }

    pub fn next_read_word(&self) {
        let _ = self.tx.try_send(TtsCmd::NextWord);
    }

    pub fn prev_read_word(&self) {
        let _ = self.tx.try_send(TtsCmd::PrevWord);
    }

    pub fn jump_read_word(&self, idx: usize) {
        let _ = self.tx.try_send(TtsCmd::JumpWord(idx));
    }

    pub fn update_read_config(&self, config: WordReadConfig) {
        let _ = self.tx.try_send(TtsCmd::UpdateReadConfig(config));
    }

    pub fn set_voice(&self, voice_id: String) {
        let _ = self.tx.try_send(TtsCmd::SetVoice(voice_id));
    }

    pub fn start_download(&self, ui: &MainWindow) {
        if self.downloading.swap(true, Ordering::SeqCst) {
            ui.set_status("单词带读任务正在进行中…".into());
            return;
        }
        ui.set_tts_downloading(true);
        ui.set_tts_download_status("准备下载…".into());
        let ui_weak = ui.as_weak();
        let flag = self.downloading.clone();
        std::thread::spawn(move || {
            let res = download_all_tts_assets(&ui_weak);
            flag.store(false, Ordering::SeqCst);
            let _ = slint::invoke_from_event_loop(move || {
                let Some(ui) = ui_weak.upgrade() else { return };
                ui.set_tts_downloading(false);
                refresh_tts_ui(&ui);
                match res {
                    Ok(()) => {
                        ui.set_tts_download_status("已就绪".into());
                        ui.set_status("单词带读引擎已就绪".into());
                    }
                    Err(e) => {
                        ui.set_tts_download_status(format!("失败: {e}").into());
                        ui.set_status(format!("单词带读引擎下载失败: {e}").into());
                    }
                }
            });
        });
    }

    pub fn export_limeword_from_words(
        &self,
        ui: &MainWindow,
        words: &[lime_core::Word],
        default_stem: &str,
    ) {
        let texts: Vec<String> = words.iter().map(|w| w.text.clone()).collect();
        self.export_limeword_from_texts(ui, &texts, default_stem);
    }

    /// 从任意英文词条/短语/句子列表提取可朗读单词，预推理并保存为 `.limeword` 离线词库。
    pub fn export_limeword_from_texts(
        &self,
        ui: &MainWindow,
        texts: &[String],
        default_stem: &str,
    ) {
        if !paths::tts_installed() {
            ui.set_status("请先下载本地带读推理引擎后再导出 .limeword".into());
            return;
        }
        let mut set = std::collections::BTreeSet::new();
        for item in texts {
            for tok in item.split_whitespace() {
                if lime_tts::g2p::is_speakable_word(tok) {
                    set.insert(lime_tts::g2p::normalize_word(tok));
                }
            }
        }
        let unique_words: Vec<String> = set.into_iter().collect();
        if unique_words.is_empty() {
            ui.set_status("当前内容中没有可导出的英文单词".into());
            return;
        }
        let stem = if default_stem.trim().is_empty() {
            "vocab"
        } else {
            default_stem.trim()
        };
        let Some(save_path) = rfd::FileDialog::new()
            .set_directory(paths::tts_models_dir())
            .set_file_name(format!("{stem}.limeword"))
            .add_filter("LimeWord 离线词库", &["limeword"])
            .save_file()
        else {
            return;
        };
        if self.downloading.swap(true, Ordering::SeqCst) {
            ui.set_status("单词带读任务正在进行中…".into());
            return;
        }

        let voice_id = resolved_voice_id(&ui.get_tts_voice());
        ui.set_tts_downloading(true);
        ui.set_tts_download_status(format!("准备预推理 {} 词…", unique_words.len()).into());

        let ui_weak = ui.as_weak();
        let flag = self.downloading.clone();
        std::thread::spawn(move || {
            let res =
                build_limeword_from_list(&ui_weak, &unique_words, &save_path, &voice_id, 0.95);
            flag.store(false, Ordering::SeqCst);
            let _ = slint::invoke_from_event_loop(move || {
                let Some(ui) = ui_weak.upgrade() else { return };
                ui.set_tts_downloading(false);
                refresh_tts_ui(&ui);
                match res {
                    Ok(count) => {
                        ui.set_tts_download_status(format!("已导出 {count} 词").into());
                        ui.set_status(
                            format!("已预推理导出 .limeword 词库（共 {count} 词）").into(),
                        );
                    }
                    Err(e) => {
                        ui.set_tts_download_status(format!("导出失败: {e}").into());
                        ui.set_status(format!("导出 .limeword 失败: {e}").into());
                    }
                }
            });
        });
    }
}

fn push_dl_status(ui_weak: &slint::Weak<MainWindow>, msg: String) {
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_tts_download_status(msg.into());
        }
    });
}

pub fn refresh_tts_ui(ui: &MainWindow) {
    let active_engine = paths::active_tts_engine();
    let installed = active_engine.is_some();
    let vc_ok = lime_tts::vc_runtime_available();
    let vc_missing = installed && !vc_ok;
    let pack_count = paths::find_limeword_packs().len();
    ui.set_tts_vc_missing(vc_missing);
    ui.set_tts_installed(installed && vc_ok);
    ui.set_tts_ready((installed && vc_ok) || pack_count > 0);
    if vc_missing {
        let msg = if pack_count > 0 {
            format!("缺少 VC++ 运行库 (x64) · 仅 {pack_count} 个离线词库可用，实时朗读需安装 VC_redist.x64")
        } else {
            "缺少 VC++ 运行库 (x64) · 需安装 VC_redist.x64".to_string()
        };
        ui.set_tts_status(msg.into());
    } else if let Some(kind) = active_engine {
        let name = match kind {
            TtsEngineKind::Pocket => "Pocket TTS (~100M 本地 ONNX)",
            TtsEngineKind::Kokoro => "Kokoro-82M (本地 ONNX)",
        };
        let msg = if pack_count > 0 {
            format!("{name} + {pack_count} 个离线 .limeword 词库就绪")
        } else {
            format!("{name} 已就绪")
        };
        ui.set_tts_status(msg.into());
    } else if pack_count > 0 {
        ui.set_tts_status(format!("已加载 {pack_count} 个离线 .limeword 词库 (免模型秒播)").into());
    } else {
        let mut missing = Vec::new();
        if paths::find_onnxruntime_dylib().is_none() {
            missing.push("ONNX Runtime");
        }
        if paths::find_pocket_bundle_dir().is_none() {
            missing.push("Pocket TTS 模型");
        }
        ui.set_tts_status(
            format!(
                "未就绪 · 缺少 {} (或放入 .limeword 词库)",
                missing.join(" / ")
            )
            .into(),
        );
    }

    let kind = active_engine.unwrap_or(TtsEngineKind::Pocket);
    let voices = preset_voices_for(kind);
    let cur = ui.get_tts_voice().to_string();
    if !voices.iter().any(|v| v.id == cur) {
        ui.set_tts_voice(default_voice_for(kind).into());
    }
    ui.set_tts_voice_label(voice_label_for(&ui.get_tts_voice()).into());
}

fn resolved_voice_id(raw: &str) -> String {
    if !raw.is_empty() {
        return raw.to_string();
    }
    paths::active_tts_engine()
        .map(default_voice_for)
        .unwrap_or(POCKET_DEFAULT_VOICE_ID)
        .to_string()
}

fn create_export_service(voice_id: &str, speed: f32) -> Result<TtsService, String> {
    let Some(dylib) = paths::find_onnxruntime_dylib() else {
        return Err("请先安装 ONNX Runtime 到 tools/tts".into());
    };
    let pocket_dir = paths::find_pocket_bundle_dir();
    let model = paths::find_tts_model();
    let voices = paths::find_tts_voices();
    if pocket_dir.is_none() && (model.is_none() || voices.is_none()) {
        return Err("请先下载 Pocket TTS 模型到 models/tts/pocket".into());
    }
    Ok(TtsService::new(TtsConfig {
        dylib_path: Some(dylib),
        pocket_dir,
        model_path: model,
        voices_path: voices,
        voice_id: voice_id.to_string(),
        speed,
        threads: 4,
    }))
}

/// 预推理生成 `.limeword` 词库包（输入支持 `.limed` 缓存或普通英文 `.txt` 词表/文章）。
pub fn build_limeword_pack(
    input_path: &Path,
    output_path: &Path,
    voice_id: &str,
    speed: f32,
) -> anyhow::Result<usize> {
    let mut svc = create_export_service(voice_id, speed).map_err(anyhow::Error::msg)?;
    let words = extract_unique_words(input_path)?;
    if words.is_empty() {
        anyhow::bail!("输入文件中未提取到任何有效英文单词");
    }

    let mut pack = LimeWordPack::new(voice_id, speed, POCKET_SAMPLE_RATE);
    let total = words.len();
    for (idx, word) in words.iter().enumerate() {
        match svc.synthesize_uncached(word) {
            Ok((pcm, _sr)) => pack.insert_f32(word, &pcm),
            Err(e) => eprintln!("[limeword] 跳过 `{word}`: {e}"),
        }
        if (idx + 1) % 50 == 0 || idx + 1 == total {
            println!("预推理进度: {}/{} ({})", idx + 1, total, word);
        }
    }
    pack.save_to_path(output_path)?;
    Ok(pack.len())
}

fn extract_unique_words(input_path: &Path) -> anyhow::Result<Vec<String>> {
    let mut set = std::collections::BTreeSet::new();
    let is_limed = input_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("limed"));

    if is_limed {
        let limed = lime_core::LimedFile::load(input_path)?;
        for s in &limed.sentences {
            for w in &s.words {
                if lime_tts::g2p::is_speakable_word(&w.text) {
                    set.insert(lime_tts::g2p::normalize_word(&w.text));
                }
            }
        }
    } else {
        let text = std::fs::read_to_string(input_path)?;
        for token in text.split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '(' | ')')
        }) {
            if lime_tts::g2p::is_speakable_word(token) {
                set.insert(lime_tts::g2p::normalize_word(token));
            }
        }
    }
    Ok(set.into_iter().collect())
}

pub fn voice_label_for(id: &str) -> &'static str {
    POCKET_PRESET_VOICES
        .iter()
        .chain(PRESET_VOICES.iter())
        .find(|v| v.id == id)
        .map(|v| v.label)
        .unwrap_or("Alba (自然女声·推荐)")
}

/// 统一处理字幕单词点击：开启带读模式时暂停主播放并朗读单词，否则跳转播放位置。
pub fn handle_word_click(
    ui: &MainWindow,
    engine: Option<&lime_audio::Engine>,
    ctrl: &TtsController,
    start_ms: u64,
    word_text: &str,
) {
    if ui.get_word_read_mode() {
        if let Some(eng) = engine {
            if eng.shared().playing() {
                eng.pause();
                ui.set_playing(false);
            }
        }
        ctrl.speak_word(ui, word_text);
    } else {
        if let Some(eng) = engine {
            eng.seek_ms(start_ms);
        }
        ui.set_position(start_ms as f32);
    }
}

pub fn wire_tts(ui: &MainWindow, ctrl: &TtsController) {
    refresh_tts_ui(ui);

    let ui_weak = ui.as_weak();
    ui.on_toggle_word_read(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let next = !ui.get_word_read_mode();
        ui.set_word_read_mode(next);
        ui.set_status(
            if next {
                "已开启单词带读：点击字幕单词即可本地发音"
            } else {
                "已关闭单词带读：点击字幕单词将跳转播放位置"
            }
            .into(),
        );
    });

    let ui_weak = ui.as_weak();
    let ctrl_voice = ctrl.clone();
    ui.on_cycle_tts_voice(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let kind = paths::active_tts_engine().unwrap_or(TtsEngineKind::Pocket);
        let voices = preset_voices_for(kind);
        let cur = ui.get_tts_voice().to_string();
        let idx = voices
            .iter()
            .position(|v| v.id == cur)
            .map(|i| (i + 1) % voices.len())
            .unwrap_or(0);
        let next = &voices[idx];
        ui.set_tts_voice(next.id.into());
        ui.set_tts_voice_label(next.label.into());
        ctrl_voice.set_voice(next.id.to_string());
        ui.set_status(format!("带读音色切换为: {}", next.label).into());
    });

    let ui_weak = ui.as_weak();
    let ctrl_dl = ctrl.clone();
    ui.on_download_tts(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        ctrl_dl.start_download(&ui);
    });

    let ui_weak = ui.as_weak();
    ui.on_import_limeword(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        import_limeword_dialog(&ui);
    });
}

fn import_limeword_dialog(ui: &MainWindow) {
    let Some(src) = rfd::FileDialog::new()
        .add_filter("LimeWord 离线词库", &["limeword"])
        .pick_file()
    else {
        return;
    };
    let pack = match LimeWordPack::load_from_path(&src) {
        Ok(p) => p,
        Err(e) => {
            ui.set_status(format!("无效的 .limeword 文件: {e}").into());
            return;
        }
    };
    let Some(file_name) = src.file_name() else {
        return;
    };
    let dest = paths::tts_models_dir().join(file_name);
    if src != dest {
        if let Err(e) = std::fs::copy(&src, &dest) {
            ui.set_status(format!("导入 .limeword 失败: {e}").into());
            return;
        }
    }
    refresh_tts_ui(ui);
    ui.set_status(
        format!(
            "已导入离线词库: {}（共 {} 词）",
            file_name.to_string_lossy(),
            pack.len()
        )
        .into(),
    );
}

fn build_limeword_from_list(
    ui_weak: &slint::Weak<MainWindow>,
    words: &[String],
    output_path: &Path,
    voice_id: &str,
    speed: f32,
) -> Result<usize, String> {
    let mut svc = create_export_service(voice_id, speed)?;
    let mut pack = LimeWordPack::new(voice_id, speed, POCKET_SAMPLE_RATE);
    let total = words.len();
    for (idx, word) in words.iter().enumerate() {
        if let Ok((pcm, _sr)) = svc.synthesize_uncached(word) {
            pack.insert_f32(word, &pcm);
        }
        if (idx + 1) % 10 == 0 || idx + 1 == total {
            let pct = ((idx + 1) * 100) / total.max(1);
            push_dl_status(ui_weak, format!("预推理导出: {}/{total} ({pct}%)", idx + 1));
        }
    }
    if pack.is_empty() {
        return Err("未能成功合成任何单词音频，请检查本地 TTS 引擎状态".into());
    }
    pack.save_to_path(output_path).map_err(|e| e.to_string())?;
    Ok(pack.len())
}

struct PocketAssetSpec {
    rel_path: &'static str,
    label: &'static str,
    expected_bytes: u64,
    urls: &'static [&'static str],
}

const POCKET_ASSETS: &[PocketAssetSpec] = &[
    PocketAssetSpec {
        rel_path: "bundle.json",
        label: "Pocket 配置",
        expected_bytes: 24_381,
        urls: &[
            "https://hf-mirror.com/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/bundle.json",
            "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/bundle.json",
        ],
    },
    PocketAssetSpec {
        rel_path: "tokenizer.json",
        label: "Pocket 分词器",
        expected_bytes: 245_020,
        urls: &[
            "https://hf-mirror.com/kyutai/pocket-tts-without-voice-cloning/resolve/main/tokenizer.json",
            "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/tokenizer.json",
        ],
    },
    PocketAssetSpec {
        rel_path: "text_conditioner.onnx",
        label: "Text Conditioner",
        expected_bytes: 16_388_344,
        urls: &[
            "https://hf-mirror.com/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/text_conditioner.onnx",
            "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/text_conditioner.onnx",
        ],
    },
    PocketAssetSpec {
        rel_path: "flow_lm_main_int8.onnx",
        label: "Flow LM 主干",
        expected_bytes: 76_341_079,
        urls: &[
            "https://hf-mirror.com/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/flow_lm_main_int8.onnx",
            "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/flow_lm_main_int8.onnx",
        ],
    },
    PocketAssetSpec {
        rel_path: "flow_lm_flow_int8.onnx",
        label: "Flow 采样头",
        expected_bytes: 9_962_530,
        urls: &[
            "https://hf-mirror.com/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/flow_lm_flow_int8.onnx",
            "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/flow_lm_flow_int8.onnx",
        ],
    },
    PocketAssetSpec {
        rel_path: "mimi_decoder.onnx",
        label: "Mimi 声码器",
        expected_bytes: 41_471_926,
        urls: &[
            "https://hf-mirror.com/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/mimi_decoder.onnx",
            "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/english_2026-04/mimi_decoder.onnx",
        ],
    },
    PocketAssetSpec {
        rel_path: "voices/alba.safetensors",
        label: "音色 Alba",
        expected_bytes: 6_244_152,
        urls: &[
            "https://hf-mirror.com/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/alba.safetensors",
            "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/alba.safetensors",
        ],
    },
    PocketAssetSpec {
        rel_path: "voices/cosette.safetensors",
        label: "音色 Cosette",
        expected_bytes: 6_244_152,
        urls: &[
            "https://hf-mirror.com/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/cosette.safetensors",
            "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/cosette.safetensors",
        ],
    },
    PocketAssetSpec {
        rel_path: "voices/marius.safetensors",
        label: "音色 Marius",
        expected_bytes: 6_244_152,
        urls: &[
            "https://hf-mirror.com/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/marius.safetensors",
            "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/marius.safetensors",
        ],
    },
    PocketAssetSpec {
        rel_path: "voices/javert.safetensors",
        label: "音色 Javert",
        expected_bytes: 6_145_848,
        urls: &[
            "https://hf-mirror.com/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/javert.safetensors",
            "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/main/languages/english_2026-04/embeddings/javert.safetensors",
        ],
    },
];

fn download_all_tts_assets(ui_weak: &slint::Weak<MainWindow>) -> Result<(), String> {
    let need_ort = paths::find_onnxruntime_dylib().is_none();
    let total_steps = POCKET_ASSETS.len() + usize::from(need_ort);
    let mut step = 0usize;

    if need_ort {
        step += 1;
        push_dl_status(
            ui_weak,
            format!("ONNX Runtime ({step}/{total_steps}): 连接中…"),
        );
        download_and_extract_ort(ui_weak)?;
    }

    let pocket_dir = paths::pocket_models_dir();
    for spec in POCKET_ASSETS {
        step += 1;
        let dest = pocket_dir.join(spec.rel_path);
        let min_bytes = crate::download::min_valid_download_bytes(spec.expected_bytes);
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() >= min_bytes) {
            continue;
        }
        download_with_mirrors(
            ui_weak,
            &format!("{} ({step}/{total_steps})", spec.label),
            spec.urls,
            &dest,
            spec.expected_bytes,
        )?;
    }
    Ok(())
}

pub(crate) fn download_with_mirrors(
    ui_weak: &slint::Weak<MainWindow>,
    label: &str,
    urls: &[&str],
    dest: &Path,
    expected_bytes: u64,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = dest.with_extension("downloading");
    let _ = std::fs::remove_file(&tmp);

    let last_progress = Arc::new(Mutex::new(String::new()));
    let mut last_err = String::new();
    for url in urls {
        push_dl_status(ui_weak, format!("{label}: 连接中…"));
        let ui_cb = ui_weak.clone();
        let label_owned = label.to_string();
        let lp = last_progress.clone();
        let res = crate::download::curl_download(url, &tmp, expected_bytes, move |prog, msg| {
            let text = format!(
                "{label_owned}: {:.0}% ({msg})",
                (prog * 100.0).clamp(0.0, 99.0)
            );
            if let Ok(mut g) = lp.lock() {
                if *g == text {
                    return;
                }
                *g = text.clone();
            }
            push_dl_status(&ui_cb, text);
        });
        match res {
            Ok(()) => {
                std::fs::rename(&tmp, dest).map_err(|e| format!("保存文件失败: {e}"))?;
                return Ok(());
            }
            Err(e) => {
                last_err = e;
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    Err(last_err)
}

pub(crate) fn download_and_extract_ort(ui_weak: &slint::Weak<MainWindow>) -> Result<(), String> {
    let dir = paths::tts_tools_dir();
    let archive_path = dir.join("ort.whl");
    download_with_mirrors(
        ui_weak,
        "ONNX Runtime",
        paths::ORT_ARCHIVE_URLS,
        &archive_path,
        paths::ORT_ARCHIVE_BYTES,
    )?;
    push_dl_status(ui_weak, "正在解压 ONNX Runtime…".into());
    let dest = dir.join(paths::ORT_DYLIB_NAME);
    let res = extract_ort_dylib(&archive_path, &dest);
    let _ = std::fs::remove_file(&archive_path);
    res
}

pub(crate) fn extract_ort_dylib(archive: &Path, dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive).map_err(|e| format!("打开压缩包失败: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("解析 whl 失败: {e}"))?;
    let mut found_main = false;
    let dest_dir = dest.parent().unwrap_or_else(|| Path::new("."));

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("读取条目失败: {e}"))?;
        let Ok(name) = entry.name().map(|s| s.to_string()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_main = if cfg!(windows) {
            lower.ends_with("/onnxruntime.dll") || lower == "onnxruntime.dll"
        } else {
            name.contains("onnxruntime/capi/libonnxruntime.so")
        };
        let is_companion_lib = lower.ends_with("onnxruntime_providers_shared.dll")
            || lower.ends_with("libonnxruntime_providers_shared.so")
            || lower.ends_with("/directml.dll")
            || lower == "directml.dll";

        if !is_main && !is_companion_lib {
            continue;
        }
        let target = if is_main {
            found_main = true;
            dest.to_path_buf()
        } else {
            let fname = Path::new(&name)
                .file_name()
                .unwrap_or_default()
                .to_os_string();
            dest_dir.join(fname)
        };
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("解压失败: {e}"))?;
        crate::download::write_bytes_atomic(&target, &buf)?;
    }
    if found_main {
        Ok(())
    } else {
        Err(format!("压缩包内未找到 {}", paths::ORT_DYLIB_NAME))
    }
}
