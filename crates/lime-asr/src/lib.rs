//! Whisper 驱动：调用 whisper-cli.exe（子进程）→ 解析 JSON → 词级时间戳 → 句子重组。
//!
//! 关键实测结论（docs/GRILLING.md §2.5/§2.4/§2.8 与 U1）：
//! - 必须用 `-ml 1 -sow` 逐词模式：普通模式时间戳只有 1 s 粒度，逐词模式 10 ms。
//! - 不要用 `-dtw`：会关闭 flash attention 并让时间戳退化成整秒。
//! - **必须 `-mc 0`（关闭跨窗口上下文）**：默认 `-mc -1` 会把上一段的解码文本当
//!   下一段的提示，遇到答题静音就陷入整句重复循环（9.2听力练习一 实测：
//!   "三个月之后…"×43 吃掉 80.8→194.1 s、"听话"×38 吃掉 268.1→374.1 s；
//!   训练1 出现 "the last chapter of the month."×17）。`-mc 64` 仍会循环，
//!   只有 0 能根治；顺带把 944 s 的转写从 43 s 压到 9 s（不再有 prompt 阶段）。
//! - `(bell chimes)` 标签**不可靠**（同一段音频单独转写时不再出现，被并入整句），
//!   因此标记识别的主信号是"空白长词段 + 静音结构"，文本标签仅作可选提示。

use lime_analyze::{Anchor, AnchorKind};
use lime_core::{Error, Result, Word};
use regex::Regex;
use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone)]
pub struct WhisperCli {
    pub exe: PathBuf,
    pub model: PathBuf,
    pub threads: usize,
    pub language: String,
}

/// 默认转写语言：应用面向英文听力材料（中文提示语模型也能正确转写）。
/// 指纹计算与 `WhisperCli::new` 共用这个常量，避免两处漂移。
pub const DEFAULT_LANGUAGE: &str = "en";

/// 转写线程数策略：4 核及以上留一个核给 UI/音频；2 核机型用满 2 线程。
///
/// whisper.cpp 默认吃满所有核，4 核以上确实会抢 UI；但 2 核机器上只给 1 线程
/// 会让转写时间直接翻倍，而 UI 渲染和音频回调本身占用的 CPU 很少，且整个
/// whisper 进程已经是 BelowNormal/CREATE_NO_WINDOW，优先保障 UI 的代价太大。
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

/// 屏蔽 Windows 系统的关键错误弹窗（如子进程缺少 VCRUNTIME140.dll / MSVCP140.dll 时的系统弹窗）。
///
/// 子进程默认继承父进程的 ErrorMode；设置 `SEM_FAILCRITICALERRORS` 后，
/// 缺 DLL 会直接以 `0xC0000135` 退出码返回给调用方，由应用统一提示安装 VC++ 运行库，
/// 而不会连续弹出多个系统缺少 DLL 对话框。非 Windows 平台无操作。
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

/// 判断 Windows 子进程退出码是否表示缺少运行库 DLL（`STATUS_DLL_NOT_FOUND` / `STATUS_ENTRYPOINT_NOT_FOUND`）。
#[cfg(windows)]
pub fn is_dll_load_error(code: i32) -> bool {
    const STATUS_DLL_NOT_FOUND: i32 = 0xC0000135_u32 as i32;
    const STATUS_ENTRYPOINT_NOT_FOUND: i32 = 0xC0000139_u32 as i32;
    code == STATUS_DLL_NOT_FOUND || code == STATUS_ENTRYPOINT_NOT_FOUND
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub percent: f32,
}

impl WhisperCli {
    pub fn new(exe: impl Into<PathBuf>, model: impl Into<PathBuf>) -> Self {
        Self {
            exe: exe.into(),
            model: model.into(),
            threads: default_threads(),
            language: DEFAULT_LANGUAGE.into(),
        }
    }

    /// 逐词转写。`out_base` 为输出文件前缀（生成 `<base>.json`）。
    /// `cancel` 置位时杀死子进程并返回已取消错误。
    pub fn transcribe_words(
        &self,
        wav: &Path,
        out_base: &Path,
        cancel: Arc<AtomicBool>,
        mut on_progress: impl FnMut(f32),
    ) -> Result<Vec<Word>> {
        // 注意：whisper-cli 是**追加** .json（x.asr → x.asr.json），
        // 而 Path::with_extension 是**替换**扩展名（x.asr → x.json）—— 用错就会找不到文件。
        let json_path = |base: &Path| -> PathBuf {
            let mut s = base.as_os_str().to_os_string();
            s.push(".json");
            PathBuf::from(s)
        };
        let _ = std::fs::remove_file(json_path(out_base));
        let mut cmd = Command::new(&self.exe);
        cmd.arg("-m")
            .arg(&self.model)
            .arg("-f")
            .arg(wav)
            .arg("-l")
            .arg(&self.language)
            .arg("-t")
            .arg(self.threads.to_string())
            .arg("-oj")
            .arg("-ml")
            .arg("1")
            .arg("-sow")
            // 关闭跨窗口上下文：默认 -1 会拿上一段文本当提示，长静音上必然滚出
            // 整段重复幻觉（见模块头 §2.8 实测）。
            .arg("-mc")
            .arg("0")
            .arg("-pp")
            .arg("-of")
            .arg(out_base)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            suppress_critical_error_dialogs();
            // CREATE_NO_WINDOW (0x0800_0000): 彻底避免 Windows GUI 模式下转写时弹出黑框终端窗口
            // BELOW_NORMAL_PRIORITY_CLASS (0x0000_4000): 低端机上别让转写把 UI 渲染 / 音频回调抢死
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
        }
        let child = cmd
            .spawn()
            .map_err(|e| Error::Asr(format!("spawn {}: {e}", self.exe.display())))?;
        let status = wait_whisper_with_cancel(child, cancel.clone(), &mut on_progress)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Asr("cancelled".into()));
        }
        if !status.success() {
            #[cfg(windows)]
            if let Some(code) = status.code() {
                if is_dll_load_error(code) {
                    return Err(Error::Asr(
                        "whisper-cli 启动失败 (0xC0000135: 找不到指定模块)。当前系统未安装 Microsoft Visual C++ 2015-2022 运行库 (x64)，请访问 https://aka.ms/vs/17/release/vc_redist.x64.exe 下载安装后重试。".into(),
                    ));
                }
            }
            return Err(Error::Asr(format!("whisper-cli exited with {status}")));
        }
        let json = json_path(out_base);
        let raw = std::fs::read_to_string(&json)
            .map_err(|e| Error::Asr(format!("read {}: {e}", json.display())))?;
        parse_words_json(&raw)
    }
}

fn wait_whisper_with_cancel(
    mut child: std::process::Child,
    cancel: Arc<AtomicBool>,
    on_progress: &mut impl FnMut(f32),
) -> Result<std::process::ExitStatus> {
    let stderr = child.stderr.take();
    let child = Arc::new(std::sync::Mutex::new(child));
    let done = Arc::new(AtomicBool::new(false));
    let watcher = {
        let child = child.clone();
        let cancel = cancel.clone();
        let done = done.clone();
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = child.lock() {
                        let _ = guard.kill();
                    }
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        })
    };

    if let Some(stderr) = stderr {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if cancel.load(Ordering::Relaxed) {
                if let Ok(mut guard) = child.lock() {
                    let _ = guard.kill();
                }
                break;
            }
            if let Some(p) = parse_progress(&line) {
                on_progress(p);
            }
        }
    }
    done.store(true, Ordering::Relaxed);
    let _ = watcher.join();
    let status = child
        .lock()
        .map_err(|_| Error::Asr("whisper child lock poisoned".into()))?
        .wait()
        .map_err(|e| Error::Asr(e.to_string()))?;
    Ok(status)
}

/// 解码参数 + 语言（**不含模型**）的指纹。
///
/// `.limed` 这类可拷贝分享的预生成缓存放的是它：模型只是"谁转写的"，
/// 解码参数才是"字幕会不会是旧幻觉"的判定依据。
pub fn pipeline_params_fingerprint(language: &str) -> String {
    const FORMAT: &str = "asr-pipeline/2|ml=1|sow=1|mc=0";
    format!("{FORMAT}|lang={language}")
}

/// 转写管线完整指纹（解码参数 + 语言 + 模型）：本机 SQLite 字幕缓存按它判有效。
///
/// 用来让**旧字幕缓存自动失效**（SQLite `analysis.params_hash`）：否则用户升级后
/// 重新打开文件，看到的仍是旧参数产生的字幕——比如 `-mc -1` 时代那些整句重复的
/// 幻觉文本。
///
/// `FORMAT` 里的版本号在**解码参数变更时手动递增**，与模型/语言解耦。
pub fn pipeline_fingerprint(model: Option<&Path>, language: &str) -> String {
    let model_desc = match model {
        Some(p) => {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            format!("{name}:{size}")
        }
        None => "none".into(),
    };
    format!(
        "{}|model={model_desc}",
        pipeline_params_fingerprint(language)
    )
}

/// 解析 `whisper_print_progress_callback: progress = 42%` 这类进度行。
fn parse_progress(line: &str) -> Option<f32> {
    let idx = line.find("progress")?;
    let rest = &line[idx..];
    let pct_idx = rest.find('=')?;
    let num: String = rest[pct_idx + 1..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num.parse::<f32>().ok().map(|p| p / 100.0)
}

#[derive(Deserialize)]
struct WhisperTranscript {
    transcription: Vec<WhisperItem>,
}

#[derive(Deserialize)]
struct WhisperItem {
    #[serde(default)]
    offsets: WhisperOffsets,
    #[serde(default)]
    text: String,
}

#[derive(Default, Deserialize)]
struct WhisperOffsets {
    #[serde(default)]
    from: u64,
    #[serde(default)]
    to: Option<u64>,
}

/// 解析 whisper.cpp `-oj` 输出（顶层 `transcription` 数组，`offsets` 为毫秒）。
pub fn parse_words_json(raw: &str) -> Result<Vec<Word>> {
    let parsed: WhisperTranscript =
        serde_json::from_str(raw).map_err(|e| Error::Asr(format!("json: {e}")))?;
    Ok(parsed
        .transcription
        .into_iter()
        .map(|item| {
            let from = item.offsets.from;
            Word {
                start_ms: from,
                end_ms: item.offsets.to.unwrap_or(from),
                text: item.text,
            }
        })
        .collect())
}

/// 句子重组：标点 + 词间停顿（默认 0.4 s）切句，单句 ≤ max_words / ≤ max_ms。
/// 依据 docs/PLAN.md §4-⑧。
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
/// 注：实测 `(bell chimes)` 是数字静音上的幻觉（GRILLING §2.2），故不在此处采用。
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

/// 空白长词段（whisper 把嘀声/间隔标成空文本的长段）—— 实测的可靠标记信号。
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

    /// 指纹必须把"参数格式、语言、模型"三者都带上：少任何一项，缓存失效都会漏网。
    #[test]
    fn pipeline_fingerprint_covers_params_lang_model() {
        let no_model = pipeline_fingerprint(None, "en");
        assert!(
            no_model.contains("mc=0"),
            "指纹要能反映重复幻觉的修复: {no_model}"
        );
        assert!(no_model.contains("lang=en"));
        assert!(no_model.contains("model=none"));

        // 换语言 / 换模型都要得到不同指纹
        assert_ne!(no_model, pipeline_fingerprint(None, "zh"));
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let with_model = pipeline_fingerprint(Some(&p), "en");
        assert!(with_model.contains("Cargo.toml:"));
        assert_ne!(no_model, with_model);

        // 参数指纹不带模型：`--limed` 预生成缓存换机器播放不应失效
        let params = pipeline_params_fingerprint("en");
        assert!(no_model.starts_with(&params));
        assert!(with_model.starts_with(&params));
    }

    /// 逐词 JSON 解析：whisper-cli 的 `-oj` 顶层是 `transcription`，偏移是毫秒。
    #[test]
    fn parse_words_json_reads_offsets() {
        let raw = r#"{"transcription":[
            {"offsets":{"from":0,"to":120},"text":" Hi"},
            {"offsets":{"from":120,"to":540},"text":" there."}
        ]}"#;
        let words = parse_words_json(raw).expect("parse");
        assert_eq!(words.len(), 2);
        assert_eq!((words[0].start_ms, words[0].end_ms), (0, 120));
        assert_eq!((words[1].start_ms, words[1].end_ms), (120, 540));
    }

    /// 4 核以上留一个核给 UI/音频；2 核及以下用满，避免转写时间翻倍。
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
}
