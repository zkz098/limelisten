//! Kokoro-82M ONNX 推理引擎（基于 `ort` `load-dynamic` 运行时动态加载）。

use crate::g2p;
use crate::vocab::{encode_phonemes, KOKORO_SAMPLE_RATE};
use crate::voices::{VoiceBank, STYLE_DIM};
use lime_core::{Error, Result};
use ndarray::{Array1, Array2};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub const VC_REDIST_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

/// 检测系统是否具备运行 ONNX Runtime 所需的 Microsoft Visual C++ 2015-2022 运行库 (x64)。
pub fn vc_runtime_available() -> bool {
    #[cfg(windows)]
    {
        extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
            fn FreeLibrary(h_lib_module: *mut std::ffi::c_void) -> i32;
        }
        for dll in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"] {
            let wide: Vec<u16> = dll.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: 传入 NUL 结尾的 UTF-16 DLL 名称，若加载成功立即释放句柄。
            let h = unsafe { LoadLibraryW(wide.as_ptr()) };
            if h.is_null() {
                return false;
            }
            unsafe {
                FreeLibrary(h);
            }
        }
        true
    }
    #[cfg(not(windows))]
    {
        true
    }
}

pub fn vc_runtime_missing_message() -> String {
    "缺少 Microsoft Visual C++ 2015-2022 运行库 (x64)，无法加载本地推理引擎 (ONNX Runtime)。请安装 vc_redist.x64.exe 后重试。".to_string()
}

pub fn is_vc_runtime_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("vc++")
        || lower.contains("visual c++")
        || lower.contains("vc_redist")
        || lower.contains("vcruntime140")
        || lower.contains("msvcp140")
        || lower.contains("os error 126")
        || lower.contains("os error 127")
        || lower.contains("module could not be found")
        || msg.contains("找不到指定的模块")
        || msg.contains("找不到指定的程序")
}

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_ENV_INIT: Mutex<()> = Mutex::new(());

#[cfg(windows)]
fn preload_companion_dlls(dylib_path: &Path) {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
    }
    let Some(dir) = dylib_path.parent() else {
        return;
    };
    for name in ["DirectML.dll", "onnxruntime_providers_shared.dll"] {
        let p = dir.join(name);
        if !p.is_file() {
            continue;
        }
        let wide: Vec<u16> = p
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: NUL-terminated UTF-16 absolute path; module stays loaded for process lifetime
        // so onnxruntime.dll resolves our bundled DirectML.dll instead of an outdated System32 copy.
        unsafe {
            let _ = LoadLibraryW(wide.as_ptr());
        }
    }
}

pub fn ensure_ort_env(dylib_path: &Path) -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let _guard = ORT_ENV_INIT
        .lock()
        .map_err(|e| Error::Tts(format!("初始化 ONNX Runtime 锁失败: {e}")))?;
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    if !dylib_path.is_file() {
        return Err(Error::Tts(format!(
            "未找到 ONNX Runtime 动态库: {}",
            dylib_path.display()
        )));
    }
    if !vc_runtime_available() {
        return Err(Error::Tts(vc_runtime_missing_message()));
    }
    #[cfg(windows)]
    preload_companion_dlls(dylib_path);
    let builder = ort::init_from(dylib_path).map_err(|e| {
        let msg = e.to_string();
        if is_vc_runtime_error(&msg) {
            Error::Tts(vc_runtime_missing_message())
        } else {
            Error::Tts(format!("加载 ONNX Runtime 失败: {msg}"))
        }
    })?;
    let env = builder.build().map_err(|e| {
        let msg = e.to_string();
        if is_vc_runtime_error(&msg) {
            Error::Tts(vc_runtime_missing_message())
        } else {
            Error::Tts(format!("初始化 ONNX Runtime 环境失败: {msg}"))
        }
    })?;
    Ok(ORT_ENV.get_or_init(|| env))
}

pub struct KokoroEngine {
    session: Session,
    input_ids_name: String,
    voices: VoiceBank,
}

impl KokoroEngine {
    /// 加载 ONNX Runtime 动态库、Kokoro 模型与音色库。
    pub fn load(
        dylib_path: &Path,
        model_path: &Path,
        voices_path: &Path,
        threads: usize,
    ) -> Result<Self> {
        let env = ensure_ort_env(dylib_path)?;
        if !model_path.is_file() {
            return Err(Error::Tts(format!(
                "未找到 Kokoro 模型文件: {}",
                model_path.display()
            )));
        }
        let session = Session::builder(env)
            .map_err(|e| Error::Tts(format!("创建 ONNX SessionBuilder 失败: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::Tts(format!("设置 ONNX 优化等级失败: {e}")))?
            .with_intra_threads(threads.clamp(1, 6))
            .map_err(|e| Error::Tts(format!("设置 ONNX 线程数失败: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| Error::Tts(format!("设置 ONNX inter 线程失败: {e}")))?
            .with_parallel_execution(false)
            .map_err(|e| Error::Tts(format!("设置 ONNX 并行模式失败: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| Error::Tts(format!("加载 Kokoro 模型失败: {e}")))?;

        let input_ids_name = session
            .inputs()
            .iter()
            .find(|inp| inp.name() == "tokens" || inp.name() == "input_ids")
            .map(|inp| inp.name().to_string())
            .unwrap_or_else(|| "input_ids".to_string());

        let voices = VoiceBank::load_from_path(voices_path)?;

        Ok(Self {
            session,
            input_ids_name,
            voices,
        })
    }

    pub fn voices(&self) -> &VoiceBank {
        &self.voices
    }

    /// 合成单个英文单词或短语为 24kHz 单声道 `f32` PCM。
    pub fn synthesize(&mut self, text: &str, voice_id: &str, speed: f32) -> Result<Vec<f32>> {
        let prepared = prepare_prompt(text);
        let ipa = g2p::text_to_ipa(&prepared);
        if ipa.is_empty() {
            return Err(Error::Tts(format!("无法为文本生成音素: {text}")));
        }

        let token_ids = encode_phonemes(&ipa);
        let phoneme_len = token_ids.len().saturating_sub(2);
        let style_vec = self.voices.style_for(voice_id, phoneme_len)?;

        let input_ids_arr = Array2::from_shape_vec((1, token_ids.len()), token_ids)
            .map_err(|e| Error::Tts(format!("构建 input_ids 张量失败: {e}")))?;
        let style_arr = Array2::from_shape_vec((1, STYLE_DIM), style_vec.to_vec())
            .map_err(|e| Error::Tts(format!("构建 style 张量失败: {e}")))?;
        let speed_arr = Array1::from_vec(vec![speed.clamp(0.5, 2.0)]);

        let input_ids_tensor = TensorRef::from_array_view(input_ids_arr.view())
            .map_err(|e| Error::Tts(format!("包装 input_ids 失败: {e}")))?;
        let style_tensor = TensorRef::from_array_view(style_arr.view())
            .map_err(|e| Error::Tts(format!("包装 style 失败: {e}")))?;
        let speed_tensor = TensorRef::from_array_view(speed_arr.view())
            .map_err(|e| Error::Tts(format!("包装 speed 失败: {e}")))?;

        let outputs = self
            .session
            .run(ort::inputs![
                self.input_ids_name.as_str() => input_ids_tensor,
                "style" => style_tensor,
                "speed" => speed_tensor,
            ])
            .map_err(|e| Error::Tts(format!("Kokoro 推理失败: {e}")))?;

        let (_shape, audio_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Tts(format!("提取音频输出失败: {e}")))?;

        Ok(trim_silence(audio_slice, KOKORO_SAMPLE_RATE))
    }
}

/// 孤立单词补充句末句号，防止 Kokoro 短词长度调节器吞音或截断尾音。
fn prepare_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with(['.', '!', '?', ',', ';', ':']) {
        trimmed.to_string()
    } else {
        format!("{trimmed}.")
    }
}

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
    fn prompt_adds_terminal_period() {
        assert_eq!(prepare_prompt("hello"), "hello.");
        assert_eq!(prepare_prompt("world!"), "world!");
    }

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

    #[test]
    fn ensure_ort_env_does_not_cache_missing_dylib_error() {
        let p1 = Path::new("/nonexistent/limelisten_test_ort_1.so");
        let p2 = Path::new("/nonexistent/limelisten_test_ort_2.so");
        let e1 = ensure_ort_env(p1).expect_err("first missing path should fail");
        let e2 =
            ensure_ort_env(p2).expect_err("second missing path should retry and reflect new path");
        assert!(e1.to_string().contains("limelisten_test_ort_1"));
        assert!(e2.to_string().contains("limelisten_test_ort_2"));
    }

    #[test]
    fn vc_runtime_error_detection_matches_missing_module_errors() {
        assert!(is_vc_runtime_error(
            "LoadLibrary failed (os error 126): The specified module could not be found."
        ));
        assert!(is_vc_runtime_error(
            "加载 ONNX Runtime 失败: 找不到指定的模块。"
        ));
        assert!(is_vc_runtime_error(&vc_runtime_missing_message()));
        assert!(!is_vc_runtime_error("句子中不包含可朗读的英文内容"));
    }
}
