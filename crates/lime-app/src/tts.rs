//! 单词带读控制器：管理 Kokoro-82M 本地 TTS 推理线程、短音频输出与模型一键下载。

use crate::{paths, MainWindow};
use crossbeam_channel::{bounded, Sender};
use lime_audio::OneShotPlayer;
use lime_tts::engine::KokoroEngine;
use lime_tts::{
    LimeWordPack, TtsConfig, TtsService, DEFAULT_VOICE_ID, KOKORO_SAMPLE_RATE, PRESET_VOICES,
};
use slint::ComponentHandle as _;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct SpeakJob {
    text: String,
    voice_id: String,
    speed: f32,
}

#[derive(Clone)]
pub struct TtsController {
    tx: Sender<SpeakJob>,
    downloading: Arc<AtomicBool>,
}

impl TtsController {
    pub fn spawn(ui_weak: slint::Weak<MainWindow>) -> Self {
        let (tx, rx) = bounded::<SpeakJob>(16);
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
            ui.set_show_bench_modal(true);
            return;
        }
        let clean = lime_tts::g2p::normalize_word(raw_word);
        let voice_id = ui.get_tts_voice().to_string();
        let voice_id = if voice_id.is_empty() {
            DEFAULT_VOICE_ID.to_string()
        } else {
            voice_id
        };
        ui.set_status(format!("带读: {clean}").into());
        let _ = self.tx.try_send(SpeakJob {
            text: clean,
            voice_id,
            speed: 0.95,
        });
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
        if !paths::tts_installed() {
            ui.set_status("请先安装 Kokoro-82M 推理引擎后再导出 .limeword".into());
            return;
        }
        let mut set = std::collections::BTreeSet::new();
        for w in words {
            if lime_tts::g2p::is_speakable_word(&w.text) {
                set.insert(lime_tts::g2p::normalize_word(&w.text));
            }
        }
        let unique_words: Vec<String> = set.into_iter().collect();
        if unique_words.is_empty() {
            ui.set_status("当前字幕中没有可导出的英文单词".into());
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

        let voice_id = ui.get_tts_voice().to_string();
        let voice_id = if voice_id.is_empty() {
            DEFAULT_VOICE_ID.to_string()
        } else {
            voice_id
        };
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

fn worker_loop(rx: crossbeam_channel::Receiver<SpeakJob>, ui_weak: slint::Weak<MainWindow>) {
    let mut service: Option<TtsService> = None;
    let mut player: Option<Arc<OneShotPlayer>> = None;

    while let Ok(mut job) = rx.recv() {
        // 连续快速点击时，只保留队列中最新一个单词，避免排队积压。
        while let Ok(newer) = rx.try_recv() {
            job = newer;
        }
        let dylib = paths::find_onnxruntime_dylib();
        let model = paths::find_tts_model();
        let voices = paths::find_tts_voices();
        let packs = paths::find_limeword_packs();
        if packs.is_empty() && (dylib.is_none() || model.is_none() || voices.is_none()) {
            continue;
        }

        let svc = service.get_or_insert_with(|| {
            TtsService::new(TtsConfig {
                dylib_path: dylib.clone(),
                model_path: model.clone(),
                voices_path: voices.clone(),
                voice_id: job.voice_id.clone(),
                speed: job.speed,
                threads: 2,
            })
        });
        svc.update_paths(dylib, model, voices);
        svc.ensure_limeword_packs(&packs);
        svc.update_voice(&job.voice_id);
        svc.update_speed(job.speed);

        match svc.speak_samples(&job.text) {
            Ok((samples, rate)) => {
                if player.is_none() {
                    match OneShotPlayer::new() {
                        Ok(p) => player = Some(Arc::new(p)),
                        Err(e) => {
                            push_status(&ui_weak, format!("音频设备打开失败: {e}"));
                            continue;
                        }
                    }
                }
                if let Some(p) = &player {
                    p.play_mono(&samples, rate);
                }
            }
            Err(e) => {
                push_status(&ui_weak, format!("带读失败: {e}"));
            }
        }
    }
}

fn push_status(ui_weak: &slint::Weak<MainWindow>, msg: String) {
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_status(msg.into());
        }
    });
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
    let installed = paths::tts_installed();
    let pack_count = paths::find_limeword_packs().len();
    ui.set_tts_installed(installed);
    ui.set_tts_ready(installed || pack_count > 0);
    if installed && pack_count > 0 {
        ui.set_tts_status(format!("Kokoro-82M + {pack_count} 个离线 .limeword 词库就绪").into());
    } else if installed {
        ui.set_tts_status("Kokoro-82M (本地 ONNX) 已就绪".into());
    } else if pack_count > 0 {
        ui.set_tts_status(format!("已加载 {pack_count} 个离线 .limeword 词库 (免模型秒播)").into());
    } else {
        let mut missing = Vec::new();
        if paths::find_onnxruntime_dylib().is_none() {
            missing.push("ONNX Runtime");
        }
        if paths::find_tts_model().is_none() {
            missing.push("Kokoro 模型");
        }
        if paths::find_tts_voices().is_none() {
            missing.push("音色库");
        }
        ui.set_tts_status(
            format!(
                "未就绪 · 缺少 {} (或放入 .limeword 词库)",
                missing.join(" / ")
            )
            .into(),
        );
    }
    if ui.get_tts_voice().is_empty() {
        ui.set_tts_voice(DEFAULT_VOICE_ID.into());
    }
    if ui.get_tts_voice_label().is_empty() {
        ui.set_tts_voice_label(voice_label_for(DEFAULT_VOICE_ID).into());
    }
}

/// 预推理生成 `.limeword` 词库包（输入支持 `.limed` 缓存或普通英文 `.txt` 词表/文章）。
pub fn build_limeword_pack(
    input_path: &Path,
    output_path: &Path,
    voice_id: &str,
    speed: f32,
) -> anyhow::Result<usize> {
    let (Some(dylib), Some(model), Some(voices)) = (
        paths::find_onnxruntime_dylib(),
        paths::find_tts_model(),
        paths::find_tts_voices(),
    ) else {
        anyhow::bail!("请先安装 ONNX Runtime 与 Kokoro-82M 模型到 tools/tts 与 models/tts");
    };

    let words = extract_unique_words(input_path)?;
    if words.is_empty() {
        anyhow::bail!("输入文件中未提取到任何有效英文单词");
    }

    let mut engine = KokoroEngine::load(&dylib, &model, &voices, 4)?;
    let mut pack = LimeWordPack::new(voice_id, speed, KOKORO_SAMPLE_RATE);
    let total = words.len();
    for (idx, word) in words.iter().enumerate() {
        match engine.synthesize(word, voice_id, speed) {
            Ok(pcm) => pack.insert_f32(word, &pcm),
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
    PRESET_VOICES
        .iter()
        .find(|v| v.id == id)
        .map(|v| v.label)
        .unwrap_or("Heart (美音女声·推荐)")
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
    ui.on_cycle_tts_voice(move || {
        let Some(ui) = ui_weak.upgrade() else { return };
        let cur = ui.get_tts_voice().to_string();
        let idx = PRESET_VOICES
            .iter()
            .position(|v| v.id == cur)
            .map(|i| (i + 1) % PRESET_VOICES.len())
            .unwrap_or(0);
        let next = &PRESET_VOICES[idx];
        ui.set_tts_voice(next.id.into());
        ui.set_tts_voice_label(next.label.into());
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
    let (Some(dylib), Some(model), Some(voices)) = (
        paths::find_onnxruntime_dylib(),
        paths::find_tts_model(),
        paths::find_tts_voices(),
    ) else {
        return Err("缺少 ONNX Runtime 或 Kokoro-82M 模型".into());
    };
    let mut engine = KokoroEngine::load(&dylib, &model, &voices, 4).map_err(|e| e.to_string())?;
    let mut pack = LimeWordPack::new(voice_id, speed, KOKORO_SAMPLE_RATE);
    let total = words.len();
    for (idx, word) in words.iter().enumerate() {
        if let Ok(pcm) = engine.synthesize(word, voice_id, speed) {
            pack.insert_f32(word, &pcm);
        }
        if (idx + 1) % 10 == 0 || idx + 1 == total {
            let pct = ((idx + 1) * 100) / total.max(1);
            push_dl_status(ui_weak, format!("预推理导出: {}/{total} ({pct}%)", idx + 1));
        }
    }
    pack.save_to_path(output_path).map_err(|e| e.to_string())?;
    Ok(pack.len())
}

fn download_all_tts_assets(ui_weak: &slint::Weak<MainWindow>) -> Result<(), String> {
    if paths::find_onnxruntime_dylib().is_none() {
        download_and_extract_ort(ui_weak)?;
    }
    if paths::find_tts_model().is_none() {
        let dest = paths::tts_models_dir().join(paths::KOKORO_MODEL_FILENAME);
        download_with_mirrors(
            ui_weak,
            "Kokoro-82M 模型 (2/3)",
            paths::KOKORO_MODEL_URLS,
            &dest,
            paths::KOKORO_MODEL_BYTES,
        )?;
    }
    if paths::find_tts_voices().is_none() {
        let dest = paths::tts_models_dir().join(paths::KOKORO_VOICES_FILENAME);
        download_with_mirrors(
            ui_weak,
            "Kokoro 音色库 (3/3)",
            paths::KOKORO_VOICES_URLS,
            &dest,
            paths::KOKORO_VOICES_BYTES,
        )?;
    }
    Ok(())
}

fn download_with_mirrors(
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

fn download_and_extract_ort(ui_weak: &slint::Weak<MainWindow>) -> Result<(), String> {
    let dir = paths::tts_tools_dir();
    let archive_path = dir.join("ort.whl");
    download_with_mirrors(
        ui_weak,
        "ONNX Runtime (1/3)",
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

fn extract_ort_dylib(archive: &Path, dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive).map_err(|e| format!("打开压缩包失败: {e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("解析 whl 失败: {e}"))?;
    let mut found_main = false;
    let dest_dir = dest.parent().unwrap_or_else(|| Path::new("."));

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("读取条目失败: {e}"))?;
        let Ok(name) = entry.name().map(|s| s.to_string()) else {
            continue;
        };
        let is_main = if cfg!(windows) {
            name.ends_with("/onnxruntime.dll") || name == "onnxruntime.dll"
        } else {
            name.contains("onnxruntime/capi/libonnxruntime.so")
        };
        let is_shared_provider = name.ends_with("onnxruntime_providers_shared.dll")
            || name.ends_with("libonnxruntime_providers_shared.so");

        if !is_main && !is_shared_provider {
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
        let mut out =
            std::fs::File::create(&target).map_err(|e| format!("创建目标文件失败: {e}"))?;
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .map_err(|e| format!("解压失败: {e}"))?;
        out.write_all(&buf).map_err(|e| format!("写入失败: {e}"))?;
    }
    if found_main {
        Ok(())
    } else {
        Err(format!("压缩包内未找到 {}", paths::ORT_DYLIB_NAME))
    }
}
