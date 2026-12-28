//! ASR 模块：基于内置 Parakeet-TDT（ONNX Runtime CPU，INT8 量化）执行离线词级转写，
//! 并提供句子重组、语义锚点提取与 Windows VC++ 2015-2022 (x64) 运行库检测。

pub mod parakeet;
pub use parakeet::{parakeet_pipeline_fingerprint, ParakeetTdt};

use lime_analyze::{Anchor, AnchorKind};
use lime_core::Word;
use regex::Regex;
use std::path::Path;
use std::sync::OnceLock;

/// 默认转写语言标识（指纹计算共用）。
pub const DEFAULT_LANGUAGE: &str = "en";

/// VC++ 2015-2022 (x64) 运行库官方下载地址。
pub const VC_REDIST_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

/// 转写线程数策略：4 核及以上留一个核给 UI/音频；2 核机型用满 2 线程。
fn threads_for_cores(cores: usize) -> usize {
    if cores <= 2 {
        cores.max(1)
    } else {
        cores - 1
    }
}

/// 转写线程数（按本机核数）。
pub fn default_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    threads_for_cores(cores)
}

/// 把**当前线程**降到 Below Normal 优先级（仅 Windows 生效，其它平台无操作）。
///
/// 切分 / 转写都是长任务，在派生的分析线程入口调用它，避免把 UI 与音频回调抢卡。
pub fn set_current_thread_below_normal() {
    #[cfg(windows)]
    unsafe {
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadPriority(h_thread: *mut std::ffi::c_void, n_priority: i32) -> i32;
        }
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// 屏蔽 Windows 系统的关键错误弹窗（如缺少 VCRUNTIME140.dll / MSVCP140.dll 时的系统弹窗）。
///
/// 非 Windows 平台无操作。
pub fn suppress_critical_error_dialogs() {
    #[cfg(windows)]
    {
        use std::sync::Once;
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            extern "system" {
                fn GetErrorMode() -> u32;
                fn SetErrorMode(u_mode: u32) -> u32;
            }
            const SEM_FAILCRITICALERRORS: u32 = 0x0001;
            const SEM_NOOPENFILEERRORBOX: u32 = 0x8000;
            // SAFETY: GetErrorMode / SetErrorMode 为进程级 Win32 API，通过 Once 仅初始化一次。
            unsafe {
                let cur = GetErrorMode();
                SetErrorMode(cur | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
            }
        });
    }
}

/// 检测 Windows 系统是否已安装 Microsoft Visual C++ 2015-2022 运行库 (x64)。
///
/// 内置 ONNX Runtime 依赖 `vcruntime140.dll`、`vcruntime140_1.dll`、`msvcp140.dll`；
/// 非 Windows 平台直接返回 `Ok(())`。
pub fn check_vc_redist_x64() -> std::result::Result<(), &'static str> {
    #[cfg(windows)]
    {
        extern "system" {
            fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
            fn FreeLibrary(h_lib_module: *mut std::ffi::c_void) -> i32;
        }
        suppress_critical_error_dialogs();
        const DLLS: &[&str] = &["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"];
        for dll in DLLS {
            let wide: Vec<u16> = dll.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: LoadLibraryW 仅探测系统标准 VC++ 运行库 DLL 是否可加载，并立即释放句柄。
            unsafe {
                let handle = LoadLibraryW(wide.as_ptr());
                if handle.is_null() {
                    return Err("缺少 Microsoft Visual C++ 2015-2022 运行库 (x64)");
                }
                FreeLibrary(handle);
            }
        }
    }
    Ok(())
}

/// 解码参数 + 语言（**不含模型**）的指纹。
///
/// `.limed` 这类可拷贝分享的预生成缓存放的是它。
pub fn pipeline_params_fingerprint(language: &str) -> String {
    const FORMAT: &str = "asr-pipeline/parakeet-tdt-1";
    format!("{FORMAT}|lang={language}")
}

/// 转写管线完整指纹（管线版本 + 语言 + 模型目录名）：本机字幕缓存按它判有效。
pub fn pipeline_fingerprint(model_dir: Option<&Path>, language: &str) -> String {
    let model_desc = match model_dir {
        Some(p) => p
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".into()),
        None => "none".into(),
    };
    format!(
        "{}|model={model_desc}",
        pipeline_params_fingerprint(language)
    )
}

/// 句子重组：标点 + 词间停顿（默认 0.4 s）切句，单句 ≤ max_words / ≤ max_ms。
pub fn group_sentences(
    words: &[Word],
    gap_s: f32,
    max_words: usize,
    max_ms: u64,
) -> Vec<Vec<usize>> {
    let gap_ms = (gap_s * 1000.0) as u64;
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let text = w.text.trim();
        if text.is_empty() {
            continue;
        }
        let prev_end = cur.last().map(|&j| words[j].end_ms).unwrap_or(w.start_ms);
        let pause = w.start_ms.saturating_sub(prev_end);
        let long_pause = !cur.is_empty() && pause >= gap_ms;
        let too_long = cur.len() >= max_words
            || (!cur.is_empty() && w.end_ms - words[cur[0]].start_ms > max_ms);
        let ends_sentence = text.ends_with('.')
            || text.ends_with('?')
            || text.ends_with('!')
            || text.ends_with('。');
        if !cur.is_empty() && (long_pause || too_long) {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(i);
        if ends_sentence || cur.len() >= max_words {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn re_material() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(text|unit|lesson|passage)\s*(?:number\s*)?(\d+|[a-d]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
        )
        .expect("valid material regex")
    })
}

fn re_question() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bquestion\s*(?:number\s*)?(\d+)\b").expect("valid question regex")
    })
}

fn re_cn_question() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"第\s*(\d+)\s*题").expect("valid cn question regex"))
}

/// 语义锚点（**仅作提示/命名**，不作为主依据 —— 主依据是静音结构 + 叮咚检测）。
pub fn anchors_from_words(words: &[Word]) -> Vec<Anchor> {
    const MAX_WINDOW_WORDS: usize = 4;
    const MAX_WORD_GAP_MS: u64 = 1500;

    let entries: Vec<(u64, u64, &str)> = words
        .iter()
        .filter_map(|w| {
            let t = w.text.trim();
            (!t.is_empty()).then_some((w.start_ms, w.end_ms, t))
        })
        .collect();

    let re_mat = re_material();
    let re_q = re_question();
    let re_cn_q = re_cn_question();
    let mut out = Vec::new();
    let mut window = String::with_capacity(64);

    for i in 0..entries.len() {
        let start_ms = entries[i].0;
        window.clear();
        for j in i..(i + MAX_WINDOW_WORDS).min(entries.len()) {
            if j > i && entries[j].0.saturating_sub(entries[j - 1].1) > MAX_WORD_GAP_MS {
                break;
            }
            if !window.is_empty() {
                window.push(' ');
            }
            window.push_str(entries[j].2);

            if let Some(c) = re_mat.captures(&window) {
                push_unique(
                    &mut out,
                    Anchor {
                        time_ms: start_ms,
                        kind: AnchorKind::SpokenMaterial,
                        capture: c.get(2).map(|m| m.as_str().to_string()),
                    },
                );
            }
            for re in [re_q, re_cn_q] {
                if let Some(c) = re.captures(&window) {
                    push_unique(
                        &mut out,
                        Anchor {
                            time_ms: start_ms,
                            kind: AnchorKind::SpokenQuestion,
                            capture: c.get(1).map(|m| m.as_str().to_string()),
                        },
                    );
                }
            }
        }
    }
    out.sort_by_key(|a| a.time_ms);
    out
}

fn push_unique(out: &mut Vec<Anchor>, a: Anchor) {
    if out
        .last()
        .map(|l| l.kind == a.kind && a.time_ms.saturating_sub(l.time_ms) < 1500)
        .unwrap_or(false)
    {
        return;
    }
    out.push(a);
}

/// 空白长词段（用于辅助诊断静音区间）。
pub fn blank_spans(words: &[Word], min_ms: u64) -> Vec<(u64, u64)> {
    words
        .iter()
        .filter(|w| w.text.trim().is_empty() && w.end_ms.saturating_sub(w.start_ms) >= min_ms)
        .map(|w| (w.start_ms, w.end_ms))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_fingerprint_covers_params_lang_model() {
        let no_model = pipeline_fingerprint(None, "en");
        assert!(no_model.contains("parakeet-tdt-1"), "got: {no_model}");
        assert!(no_model.contains("lang=en"));
        assert!(no_model.contains("model=none"));

        assert_ne!(no_model, pipeline_fingerprint(None, "zh"));
        let p = Path::new("/models/parakeet-tdt-v2-int8");
        let with_model = pipeline_fingerprint(Some(p), "en");
        assert!(with_model.contains("model=parakeet-tdt-v2-int8"));
        assert_ne!(no_model, with_model);

        let params = pipeline_params_fingerprint("en");
        assert!(no_model.starts_with(&params));
        assert!(with_model.starts_with(&params));
    }

    #[test]
    fn thread_policy_reserves_a_core_only_on_bigger_machines() {
        assert_eq!(threads_for_cores(1), 1);
        assert_eq!(threads_for_cores(2), 2);
        assert_eq!(threads_for_cores(4), 3);
        assert_eq!(threads_for_cores(8), 7);

        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let t = default_threads();
        assert!(t >= 1, "至少要能跑（1 核机器）");
        assert!(t <= cores, "不能超过可用核数");
    }

    #[test]
    fn anchors_from_words_tracks_actual_timestamps_and_splits() {
        let words = vec![
            Word {
                start_ms: 100,
                end_ms: 400,
                text: "Hello".into(),
            },
            Word {
                start_ms: 5_000,
                end_ms: 5_300,
                text: "Text".into(),
            },
            Word {
                start_ms: 5_350,
                end_ms: 5_700,
                text: "2".into(),
            },
            Word {
                start_ms: 12_000,
                end_ms: 12_300,
                text: "Question".into(),
            },
            Word {
                start_ms: 12_350,
                end_ms: 12_600,
                text: "5".into(),
            },
            Word {
                start_ms: 20_000,
                end_ms: 20_400,
                text: "第3题".into(),
            },
        ];
        let anchors = anchors_from_words(&words);
        assert_eq!(anchors.len(), 3);
        assert_eq!(anchors[0].kind, AnchorKind::SpokenMaterial);
        assert_eq!(anchors[0].time_ms, 5_000);
        assert_eq!(anchors[0].capture.as_deref(), Some("2"));
        assert_eq!(anchors[1].kind, AnchorKind::SpokenQuestion);
        assert_eq!(anchors[1].time_ms, 12_000);
        assert_eq!(anchors[1].capture.as_deref(), Some("5"));
        assert_eq!(anchors[2].kind, AnchorKind::SpokenQuestion);
        assert_eq!(anchors[2].time_ms, 20_000);
        assert_eq!(anchors[2].capture.as_deref(), Some("3"));
    }

    #[test]
    fn vc_redist_check_compiles_and_passes_on_non_windows() {
        #[cfg(not(windows))]
        assert!(check_vc_redist_x64().is_ok());
    }
}
