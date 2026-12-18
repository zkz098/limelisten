//! 工具/模型/数据目录的定位（绿色便携优先，开发目录兜底）。

use std::path::{Path, PathBuf};

/// 项目根（开发态）：`<manifest>/../../`
fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// exe 所在目录（便携态）
fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn candidates(rel: &str) -> Vec<PathBuf> {
    vec![
        product_root().join(rel),
        project_root().join(rel),
        exe_dir().join(rel),
    ]
}

/// 运行时的“产品根目录”：优先 exe 旁边的 portable 目录结构，其次开发项目根。
fn product_root() -> PathBuf {
    let exe = exe_dir();
    // 便携结构：<root>/limelisten.exe + <root>/tools + <root>/models
    if exe.join("tools").is_dir() || exe.join("models").is_dir() {
        return exe;
    }
    // 开发态（cargo run）：exe 在 target/… 下，项目根里有 Cargo.toml，用项目根；
    // 发布包拷到别的机器时该路径不存在，退回 exe 目录，保证下载的模型/工具落在自己旁边。
    let proj = project_root();
    if proj.join("Cargo.toml").is_file() {
        proj
    } else {
        exe
    }
}

/// 找 whisper-cli.exe（cublas 优先，其次 blas/纯 CPU）
pub fn find_whisper_exe() -> Option<PathBuf> {
    const RELS: &[&str] = &[
        "tools/whisper/cuda/Release/whisper-cli.exe",
        "tools/whisper/cublas12.4/Release/whisper-cli.exe",
        "tools/whisper/cublas/Release/whisper-cli.exe",
        "tools/whisper/vulkan/Release/whisper-cli.exe",
        "tools/whisper/blas/Release/whisper-cli.exe",
        "tools/whisper/cpu/Release/whisper-cli.exe",
        // 开发期实际下载位置
        ".tools/cublas12.4/Release/whisper-cli.exe",
        ".tools/vulkan/Release/whisper-cli.exe",
        ".tools/blas/Release/whisper-cli.exe",
    ];
    for rel in RELS {
        for c in candidates(rel) {
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

/// 找 ggml 模型：优先已下载的大模型，其次小模型。
pub fn find_model(prefer: &[&str]) -> Option<PathBuf> {
    let models_dir_candidates = [
        product_root().join("models"),
        project_root().join("models"),
        project_root().join(".tools/models"),
    ];
    for dir in models_dir_candidates.iter() {
        if !dir.is_dir() {
            continue;
        }
        for name in prefer {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    // 兜底：目录里任意 ggml-*.bin
    for dir in models_dir_candidates.iter() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut found: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("ggml-") && n.ends_with(".bin"))
                        .unwrap_or(false)
                })
                .collect();
            found.sort();
            if let Some(p) = found.into_iter().next() {
                return Some(p);
            }
        }
    }
    None
}

/// 物理内存（MB）。用于在低配一体机上自动避开大模型。
#[cfg(windows)]
fn total_ram_mb() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0).then(|| status.ull_total_phys / 1_048_576)
}

#[cfg(target_os = "linux")]
fn total_ram_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = text
        .lines()
        .find(|l| l.starts_with("MemTotal:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kb / 1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn total_ram_mb() -> Option<u64> {
    None
}

/// 默认优先模型：低配（≤4 核或 ≤8GB）优先 small/base，避免 547MB 级别的
/// turbo 模型在 4GB 一体机上把内存和 CPU 拖死；高配仍以 turbo q5_0 为准。
pub fn default_model() -> Option<PathBuf> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let low_spec = cores <= 4 || total_ram_mb().map(|mb| mb <= 8 * 1024).unwrap_or(false);
    let prefer: &[&str] = if low_spec {
        &[
            "ggml-small.en.bin",
            "ggml-small.bin",
            "ggml-base.en.bin",
            "ggml-base.bin",
            "ggml-tiny.en.bin",
            "ggml-tiny.bin",
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo.bin",
            "ggml-medium.en.bin",
            "ggml-medium.bin",
        ]
    } else {
        &[
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo.bin",
            "ggml-medium.en.bin",
            "ggml-medium.bin",
            "ggml-small.en.bin",
            "ggml-small.bin",
            "ggml-base.en.bin",
            "ggml-base.bin",
            "ggml-tiny.en.bin",
            "ggml-tiny.bin",
        ]
    };
    find_model(prefer)
}

/// 按规格名称查找模型 (turbo, small, base, tiny)
#[allow(dead_code)]
pub fn find_model_by_spec(spec: &str) -> Option<PathBuf> {
    let prefer: &[&str] = match spec {
        "turbo" => &[
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo.bin",
            "ggml-turbo.bin",
        ],
        "small" => &["ggml-small.en.bin", "ggml-small.bin"],
        "base" => &["ggml-base.en.bin", "ggml-base.bin"],
        "tiny" => &["ggml-tiny.en.bin", "ggml-tiny.bin"],
        _ => return None,
    };
    let models_dir_candidates = [
        product_root().join("models"),
        project_root().join("models"),
        project_root().join(".tools/models"),
    ];
    for dir in models_dir_candidates.iter() {
        if !dir.is_dir() {
            continue;
        }
        for name in prefer {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// 模型存放主目录（新建模型下载位置）
pub fn models_dir() -> PathBuf {
    let d = product_root().join("models");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub struct ModelSpecMeta {
    pub spec: &'static str,
    pub name: &'static str,
    pub filename: &'static str,
    pub desc: &'static str,
    pub approx_size_mb: u32,
    pub size_bytes: u64,
    pub primary_url: &'static str,
    pub fallback_url: &'static str,
}

/// 支持的 4 款测速与下载模型规格定义
pub const MODEL_SPECS: &[ModelSpecMeta] = &[
    ModelSpecMeta {
        spec: "turbo",
        name: "Large-v3-Turbo",
        // 必须是 q5_0 量化版：同名非量化 ggml-large-v3-turbo.bin 实际约 1.62GB，
        // 在 4GB 教室里光加载就接近 OOM；574MB 对应的是 q5_0 文件。
        filename: "ggml-large-v3-turbo-q5_0.bin",
        desc: "高精度",
        approx_size_mb: 547,
        size_bytes: 574_041_195,
        primary_url:
            "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        fallback_url:
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
    },
    ModelSpecMeta {
        spec: "small",
        name: "Small",
        filename: "ggml-small.bin",
        desc: "均衡",
        approx_size_mb: 466,
        size_bytes: 487_614_201,
        primary_url: "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        fallback_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    },
    ModelSpecMeta {
        spec: "base",
        name: "Base",
        filename: "ggml-base.bin",
        desc: "轻量",
        approx_size_mb: 142,
        size_bytes: 147_964_211,
        primary_url: "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        fallback_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    },
    ModelSpecMeta {
        spec: "tiny",
        name: "Tiny",
        filename: "ggml-tiny.bin",
        desc: "极轻",
        approx_size_mb: 75,
        size_bytes: 77_691_713,
        primary_url: "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        fallback_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    },
];

pub fn get_spec_meta(spec: &str) -> Option<&'static ModelSpecMeta> {
    MODEL_SPECS.iter().find(|m| m.spec == spec)
}

// ---------------------------------------------------------------------------
// whisper-cli 转写引擎：软件内一键下载（官方 Windows 预编译包，解压即用）
// ---------------------------------------------------------------------------

/// 转写引擎根目录：`<产品根>/tools/whisper`
pub fn whisper_dir() -> PathBuf {
    let d = product_root().join("tools").join("whisper");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub struct WhisperBuildMeta {
    /// 目录/标识：`cpu` / `blas` / `cublas12.4`（与 `find_whisper_exe` 的搜索路径对应）
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    /// 官方发布包文件名（zip 内为 `Release/whisper-cli.exe` + DLL）
    pub asset: &'static str,
    pub size_bytes: u64,
    /// 依次尝试的下载地址（国内镜像优先，GitHub 直连兜底）
    pub urls: &'static [&'static str],
}

/// 三种 x64 运行包。zip 解压后落在 `tools/whisper/<id>/Release/`，与 `find_whisper_exe` 对齐。
pub const WHISPER_BUILDS: &[WhisperBuildMeta] = &[
    WhisperBuildMeta {
        id: "cpu",
        name: "CPU 通用版",
        desc: "纯 CPU",
        asset: "whisper-bin-x64.zip",
        size_bytes: 7_982_101,
        urls: &[
            "https://v6.gh-proxy.org/https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-bin-x64.zip",
            "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-bin-x64.zip",
        ],
    },
    WhisperBuildMeta {
        id: "blas",
        name: "OpenBLAS 加速版",
        desc: "OpenBLAS 加速",
        asset: "whisper-blas-bin-x64.zip",
        size_bytes: 20_769_031,
        urls: &[
            "https://v6.gh-proxy.org/https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-blas-bin-x64.zip",
            "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-blas-bin-x64.zip",
        ],
    },
    WhisperBuildMeta {
        id: "cublas12.4",
        name: "NVIDIA CUDA 12.4 版",
        desc: "CUDA 加速",
        asset: "whisper-cublas-12.4.0-bin-x64.zip",
        size_bytes: 677_887_125,
        urls: &[
            "https://v6.gh-proxy.org/https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-cublas-12.4.0-bin-x64.zip",
            "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-cublas-12.4.0-bin-x64.zip",
        ],
    },
];

pub fn get_whisper_build(id: &str) -> Option<&'static WhisperBuildMeta> {
    WHISPER_BUILDS.iter().find(|b| b.id == id)
}

/// 某个构建包的 `whisper-cli.exe` 是否已就位
pub fn whisper_build_installed(id: &str) -> bool {
    whisper_dir()
        .join(id)
        .join("Release")
        .join("whisper-cli.exe")
        .is_file()
}

// ---------------------------------------------------------------------------
// 本地 TTS（Kokoro-82M + ONNX Runtime）：绿色便携路径与一键下载配置
// ---------------------------------------------------------------------------

/// TTS 运行时动态库目录：`<产品根>/tools/tts`
pub fn tts_tools_dir() -> PathBuf {
    let d = product_root().join("tools").join("tts");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// TTS 模型存放目录：`<产品根>/models/tts`
pub fn tts_models_dir() -> PathBuf {
    let d = product_root().join("models").join("tts");
    let _ = std::fs::create_dir_all(&d);
    d
}

#[cfg(windows)]
pub const ORT_DYLIB_NAME: &str = "onnxruntime.dll";
#[cfg(not(windows))]
pub const ORT_DYLIB_NAME: &str = "libonnxruntime.so";

pub const KOKORO_MODEL_FILENAME: &str = "kokoro-v1.0.int8.onnx";
pub const KOKORO_VOICES_FILENAME: &str = "voices-v1.0.bin";
pub const OCR_DET_FILENAME: &str = "ch_PP-OCRv4_det_infer.onnx";
pub const OCR_REC_FILENAME: &str = "ch_PP-OCRv4_rec_infer.onnx";

/// 离线 OCR 模型档位（轻量默认 / 目录档与按需高精度档）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OcrModelTier {
    V6Small,
    V6Medium,
    V4Mobile,
}

impl OcrModelTier {
    pub fn id(self) -> &'static str {
        match self {
            Self::V6Small => "v6-small",
            Self::V6Medium => "v6-medium",
            Self::V4Mobile => "v4-mobile",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::V6Small => "PP-OCRv6 Small",
            Self::V6Medium => "PP-OCRv6 Medium",
            Self::V4Mobile => "PP-OCRv4 Mobile",
        }
    }

    pub fn det_filename(self) -> &'static str {
        match self {
            Self::V6Small => "PP-OCRv6_det_small.onnx",
            Self::V6Medium => "PP-OCRv6_det_medium.onnx",
            Self::V4Mobile => OCR_DET_FILENAME,
        }
    }

    pub fn rec_filename(self) -> &'static str {
        match self {
            Self::V6Small => "PP-OCRv6_rec_small.onnx",
            Self::V6Medium => "PP-OCRv6_rec_medium.onnx",
            Self::V4Mobile => OCR_REC_FILENAME,
        }
    }

    pub fn det_urls_and_bytes(self) -> (&'static [&'static str], u64) {
        const V6_SMALL_DET: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx"];
        const V6_MED_DET: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx"];
        match self {
            Self::V6Small => (V6_SMALL_DET, 9_929_594),
            Self::V6Medium => (V6_MED_DET, 62_119_454),
            Self::V4Mobile => (RAPIDOCR_WHL_URLS, RAPIDOCR_WHL_BYTES),
        }
    }

    pub fn rec_urls_and_bytes(self) -> (&'static [&'static str], u64) {
        const V6_SMALL_REC: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx"];
        const V6_MED_REC: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx"];
        match self {
            Self::V6Small => (V6_SMALL_REC, 21_234_383),
            Self::V6Medium => (V6_MED_REC, 76_629_984),
            Self::V4Mobile => (RAPIDOCR_WHL_URLS, RAPIDOCR_WHL_BYTES),
        }
    }
}

pub fn ocr_models_dir() -> PathBuf {
    let d = product_root().join("models").join("ocr");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn find_ocr_model_file(filename: &str) -> Option<PathBuf> {
    let rel = format!("models/ocr/{filename}");
    candidates(&rel).into_iter().find(|c| c.is_file())
}

pub fn find_ocr_model_pair(tier: OcrModelTier) -> Option<(PathBuf, PathBuf)> {
    Some((
        find_ocr_model_file(tier.det_filename())?,
        find_ocr_model_file(tier.rec_filename())?,
    ))
}

pub const RAPIDOCR_WHL_URLS: &[&str] = &[
    "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/rapidocr_onnxruntime-1.4.4-py3-none-any.whl",
    "https://files.pythonhosted.org/packages/ba/12/1e5497183bdbe782dbb91bad1d0d2297dba4d2831b2652657f7517bfc6df/rapidocr_onnxruntime-1.4.4-py3-none-any.whl",
];
pub const RAPIDOCR_WHL_BYTES: u64 = 15_500_000;

pub fn find_onnxruntime_dylib() -> Option<PathBuf> {
    let rel = format!("tools/tts/{ORT_DYLIB_NAME}");
    candidates(&rel).into_iter().find(|c| c.is_file())
}

pub fn find_tts_model() -> Option<PathBuf> {
    for name in [
        KOKORO_MODEL_FILENAME,
        "kokoro-v1.0.onnx",
        "model_quantized.onnx",
    ] {
        let rel = format!("models/tts/{name}");
        for c in candidates(&rel) {
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

pub fn find_tts_voices() -> Option<PathBuf> {
    for name in [KOKORO_VOICES_FILENAME, "af_heart.bin"] {
        let rel = format!("models/tts/{name}");
        for c in candidates(&rel) {
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

/// Pocket TTS 英文模型包目录：`<产品根>/models/tts/pocket`
pub fn pocket_models_dir() -> PathBuf {
    let d = product_root().join("models").join("tts").join("pocket");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn is_valid_pocket_bundle(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let has_meta = dir.join("bundle.json").is_file() && dir.join("tokenizer.json").is_file();
    let has_text = dir.join("text_conditioner.onnx").is_file()
        || dir.join("text_conditioner_int8.onnx").is_file();
    let has_main =
        dir.join("flow_lm_main_int8.onnx").is_file() || dir.join("flow_lm_main.onnx").is_file();
    let has_flow =
        dir.join("flow_lm_flow_int8.onnx").is_file() || dir.join("flow_lm_flow.onnx").is_file();
    let has_dec =
        dir.join("mimi_decoder.onnx").is_file() || dir.join("mimi_decoder_int8.onnx").is_file();
    let has_voice = std::fs::read_dir(dir.join("voices"))
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        });
    has_meta && has_text && has_main && has_flow && has_dec && has_voice
}

pub fn find_pocket_bundle_dir() -> Option<PathBuf> {
    candidates("models/tts/pocket")
        .into_iter()
        .find(|dir| is_valid_pocket_bundle(dir))
}

pub fn pocket_installed() -> bool {
    find_onnxruntime_dylib().is_some() && find_pocket_bundle_dir().is_some()
}

pub fn kokoro_installed() -> bool {
    find_onnxruntime_dylib().is_some() && find_tts_model().is_some() && find_tts_voices().is_some()
}

pub fn tts_installed() -> bool {
    pocket_installed() || kokoro_installed()
}

pub fn active_tts_engine() -> Option<lime_tts::TtsEngineKind> {
    if pocket_installed() {
        Some(lime_tts::TtsEngineKind::Pocket)
    } else if kokoro_installed() {
        Some(lime_tts::TtsEngineKind::Kokoro)
    } else {
        None
    }
}

/// 扫描 `models/tts/` 下的所有 `.limeword` 预推理词库包。
pub fn find_limeword_packs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for base in [product_root(), project_root(), exe_dir()] {
        let dir = base.join("models").join("tts");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("limeword"))
                && seen.insert(p.clone())
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// 只要本地 ONNX 引擎就绪或存在 `.limeword` 预推理词库，即可启用单词带读。
pub fn tts_ready() -> bool {
    tts_installed() || !find_limeword_packs().is_empty()
}

#[cfg(windows)]
pub const ORT_ARCHIVE_URLS: &[&str] = &[
    "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl",
    "https://files.pythonhosted.org/packages/88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl",
];
#[cfg(not(windows))]
pub const ORT_ARCHIVE_URLS: &[&str] = &[
    "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
    "https://files.pythonhosted.org/packages/a3/81/55845186c20cba59f614991f4065dea148e48eeb9749893768c85ce64327/onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
];

#[cfg(windows)]
pub const ORT_ARCHIVE_BYTES: u64 = 25_111_930;
#[cfg(not(windows))]
pub const ORT_ARCHIVE_BYTES: u64 = 27_780_211;

/// 缓存/数据目录（分析中间产物：16k wav、whisper json）
pub fn data_dir() -> PathBuf {
    let d = product_root().join("data");
    let _ = std::fs::create_dir_all(&d);
    d
}

#[allow(dead_code)]
pub fn cache_dir() -> PathBuf {
    let d = data_dir().join("cache");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// 缓存上限，默认 2 GB；可用 `LIMELISTEN_CACHE_LIMIT_MB` 覆盖。
fn cache_limit_bytes() -> u64 {
    std::env::var("LIMELISTEN_CACHE_LIMIT_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(2 * 1024 * 1024 * 1024)
}

/// 按修改时间做 LRU 清理 `data/cache` 下的 16k WAV / ASR JSON / 测速中间文件。
///
/// 这些文件都能随时重新生成；不设上限时，长期使用会悄悄吃掉几个 GB。
/// 最近 5 分钟写入的文件跳过，避免误删其它实例正在写的内容。
pub fn prune_cache() -> std::io::Result<u64> {
    prune_cache_dir(&cache_dir(), cache_limit_bytes())
}

fn prune_cache_dir(dir: &Path, limit: u64) -> std::io::Result<u64> {
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let Ok(entry) = entry else { continue };
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext != "wav" && ext != "json" {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        total = total.saturating_add(meta.len());
        files.push((
            meta.modified().unwrap_or(std::time::UNIX_EPOCH),
            meta.len(),
            p,
        ));
    }
    if total <= limit {
        return Ok(0);
    }

    files.sort_by_key(|(mtime, _, _)| *mtime);
    let cutoff = std::time::SystemTime::now()
        .checked_sub(std::time::Duration::from_secs(300))
        .unwrap_or(std::time::UNIX_EPOCH);
    let mut removed = 0u64;
    for (mtime, len, p) in files {
        if total <= limit {
            break;
        }
        if mtime >= cutoff {
            // 按时间排序，之后都是新文件，不再删除。
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(len);
            removed = removed.saturating_add(len);
        }
    }
    Ok(removed)
}

/// 用文件路径（含多轨课包 `#track_id`）+ 底层文件大小与修改时间生成稳定的缓存 key
#[allow(dead_code)]
pub fn cache_key(path: &Path) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    path.to_string_lossy().hash(&mut h);
    let (real_path, _) = lime_core::split_pack_track_path(path);
    if let Ok(md) = std::fs::metadata(&real_path) {
        md.len().hash(&mut h);
        if let Ok(t) = md.modified() {
            if let Ok(d) = t.duration_since(std::time::UNIX_EPOCH) {
                d.as_secs().hash(&mut h);
            }
        }
    }
    format!("{:016x}", h.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    /// 下载条目必须是 574MB 的 q5_0 量化模型，而不是 1.62GB 的 f16 原版。
    #[test]
    fn turbo_spec_points_to_quantized_file() {
        let meta = get_spec_meta("turbo").unwrap();
        assert_eq!(meta.filename, "ggml-large-v3-turbo-q5_0.bin");
        assert!(meta.primary_url.ends_with("ggml-large-v3-turbo-q5_0.bin"));
        assert!(meta.fallback_url.ends_with("ggml-large-v3-turbo-q5_0.bin"));
        assert_eq!(meta.size_bytes, 574_041_195);
    }

    #[test]
    fn prune_cache_removes_oldest_files_only() {
        let dir = std::env::temp_dir().join(format!("lime_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let write = |name: &str, age_secs: u64| {
            let p = dir.join(name);
            std::fs::write(&p, vec![0u8; 600]).unwrap();
            let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(age_secs))
                .unwrap();
        };
        write("a.wav", 3600);
        write("b.json", 1800);
        write("recent.wav", 10);

        let removed = prune_cache_dir(&dir, 700).unwrap();
        assert_eq!(removed, 1200, "应删掉两份旧文件");
        assert!(!dir.join("a.wav").exists());
        assert!(!dir.join("b.json").exists());
        assert!(dir.join("recent.wav").exists(), "5 分钟内的新文件不能删");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
