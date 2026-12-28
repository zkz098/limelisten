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

/// 定位可用的 Parakeet-TDT 模型目录（校验包含 ONNX encoder/decoder 与 `vocab.txt`）。
fn is_parakeet_dir(p: &Path) -> bool {
    let has_enc =
        p.join("encoder-model.int8.onnx").is_file() || p.join("encoder-model.onnx").is_file();
    let has_dec = p.join("decoder_joint-model.int8.onnx").is_file()
        || p.join("decoder_joint-model.onnx").is_file();
    p.is_dir() && has_enc && has_dec && p.join("vocab.txt").is_file()
}

/// 计算目录内所有文件的总字节数（用于显示已安装模型体积）。
pub fn dir_total_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

fn find_model_dir(prefer: &[&str]) -> Option<PathBuf> {
    let roots = [
        product_root().join("models"),
        project_root().join("models"),
        project_root().join(".tools/models"),
    ];
    for dir in &roots {
        if !dir.is_dir() {
            continue;
        }
        for name in prefer {
            let p = dir.join(name);
            if is_parakeet_dir(&p) {
                return Some(p);
            }
        }
    }
    for dir in &roots {
        if let Ok(rd) = std::fs::read_dir(dir) {
            let mut found: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| is_parakeet_dir(p))
                .collect();
            found.sort();
            if let Some(p) = found.into_iter().next() {
                return Some(p);
            }
        }
    }
    None
}

/// 默认优先模型：优先英文专精 INT8 v2，其次 25 语种 INT8 v3。
pub fn default_model() -> Option<PathBuf> {
    find_model_dir(&[
        "parakeet-tdt-v2-int8",
        "parakeet-tdt-int8",
        "parakeet-tdt-v3-int8",
        "parakeet-tdt",
    ])
}

/// 按规格名称查找 Parakeet-TDT 模型目录 (`tdt-v2-int8`, `tdt-v3-int8`)
pub fn find_model_by_spec(spec: &str) -> Option<PathBuf> {
    let prefer: &[&str] = match spec {
        "tdt-v2-int8" => &[
            "parakeet-tdt-v2-int8",
            "parakeet-tdt-int8",
            "parakeet-tdt-0.6b-v2-onnx",
        ],
        "tdt-v3-int8" => &["parakeet-tdt-v3-int8", "parakeet-tdt-0.6b-v3-onnx"],
        _ => return None,
    };
    let roots = [
        product_root().join("models"),
        project_root().join("models"),
        project_root().join(".tools/models"),
    ];
    for dir in &roots {
        if !dir.is_dir() {
            continue;
        }
        for name in prefer {
            let p = dir.join(name);
            if is_parakeet_dir(&p) {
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

pub struct ModelFileSpec {
    pub filename: &'static str,
    pub size_bytes: u64,
}

pub struct ModelSpecMeta {
    pub spec: &'static str,
    pub name: &'static str,
    pub dir_name: &'static str,
    pub desc: &'static str,
    pub approx_size_mb: u32,
    pub primary_base_url: &'static str,
    pub fallback_base_url: &'static str,
    pub files: &'static [ModelFileSpec],
}

impl ModelSpecMeta {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size_bytes).sum()
    }
}

/// 支持一键下载与测速的 Parakeet-TDT ONNX INT8 模型规格。
pub const MODEL_SPECS: &[ModelSpecMeta] = &[
    ModelSpecMeta {
        spec: "tdt-v2-int8",
        name: "Parakeet v2",
        dir_name: "parakeet-tdt-v2-int8",
        desc: "英文专精 · INT8 推荐（极速高精度）",
        approx_size_mb: 616,
        primary_base_url: "https://hf-mirror.com/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main",
        fallback_base_url:
            "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main",
        files: &[
            ModelFileSpec {
                filename: "vocab.txt",
                size_bytes: 9_384,
            },
            ModelFileSpec {
                filename: "decoder_joint-model.int8.onnx",
                size_bytes: 9_716_793,
            },
            ModelFileSpec {
                filename: "encoder-model.int8.onnx",
                size_bytes: 636_386_400,
            },
        ],
    },
    ModelSpecMeta {
        spec: "tdt-v3-int8",
        name: "Parakeet v3",
        dir_name: "parakeet-tdt-v3-int8",
        desc: "25 语种 · INT8（多语言欧洲语系）",
        approx_size_mb: 629,
        primary_base_url: "https://hf-mirror.com/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main",
        fallback_base_url:
            "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main",
        files: &[
            ModelFileSpec {
                filename: "vocab.txt",
                size_bytes: 93_939,
            },
            ModelFileSpec {
                filename: "decoder_joint-model.int8.onnx",
                size_bytes: 23_543_873,
            },
            ModelFileSpec {
                filename: "encoder-model.int8.onnx",
                size_bytes: 636_386_400,
            },
        ],
    },
];

pub fn get_spec_meta(spec: &str) -> Option<&'static ModelSpecMeta> {
    MODEL_SPECS.iter().find(|m| m.spec == spec)
}

// ---------------------------------------------------------------------------
// 本地 TTS（Phonon 31M 纯 Rust）与 OCR（rten 纯 Rust）：绿色便携路径与一键下载配置
// ---------------------------------------------------------------------------

/// TTS 模型存放目录：`<产品根>/models/tts`
pub fn tts_models_dir() -> PathBuf {
    let d = product_root().join("models").join("tts");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub const OCR_DET_FILENAME: &str = "ch_PP-OCRv4_det_infer.onnx";
pub const OCR_REC_FILENAME: &str = "ch_PP-OCRv4_rec_infer.onnx";

/// 离线 OCR 模型档位（目录极速档、轻量默认正文档与按需高精度档）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OcrModelTier {
    V6TinyRec,
    V6Small,
    V6Medium,
    V4Mobile,
}

impl OcrModelTier {
    pub fn id(self) -> &'static str {
        match self {
            Self::V6TinyRec => "v6-tiny-rec",
            Self::V6Small => "v6-small",
            Self::V6Medium => "v6-medium",
            Self::V4Mobile => "v4-mobile",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::V6TinyRec => "PP-OCRv6 Tiny Rec",
            Self::V6Small => "PP-OCRv6 Small",
            Self::V6Medium => "PP-OCRv6 Medium",
            Self::V4Mobile => "PP-OCRv4 Mobile",
        }
    }

    pub fn det_filename(self) -> &'static str {
        match self {
            Self::V6TinyRec | Self::V6Small => "PP-OCRv6_det_small.onnx",
            Self::V6Medium => "PP-OCRv6_det_medium.onnx",
            Self::V4Mobile => OCR_DET_FILENAME,
        }
    }

    pub fn rec_filename(self) -> &'static str {
        match self {
            Self::V6TinyRec => "PP-OCRv6_rec_tiny.onnx",
            Self::V6Small => "PP-OCRv6_rec_small.onnx",
            Self::V6Medium => "PP-OCRv6_rec_medium.onnx",
            Self::V4Mobile => OCR_REC_FILENAME,
        }
    }

    pub fn det_urls_and_bytes(self) -> (&'static [&'static str], u64) {
        const V6_SMALL_DET: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx"];
        const V6_MED_DET: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx"];
        match self {
            Self::V6TinyRec | Self::V6Small => (V6_SMALL_DET, 9_929_594),
            Self::V6Medium => (V6_MED_DET, 62_119_454),
            Self::V4Mobile => (RAPIDOCR_WHL_URLS, RAPIDOCR_WHL_BYTES),
        }
    }

    pub fn rec_urls_and_bytes(self) -> (&'static [&'static str], u64) {
        const V6_TINY_REC: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx"];
        const V6_SMALL_REC: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx"];
        const V6_MED_REC: &[&str] = &["https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx"];
        match self {
            Self::V6TinyRec => (V6_TINY_REC, 4_489_813),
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

/// Phonon 31M 英文模型包目录：`<产品根>/models/tts/phonon`
pub fn phonon_models_dir() -> PathBuf {
    let d = product_root().join("models").join("tts").join("phonon");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn is_valid_phonon_bundle(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let has_meta = dir.join("config.json").is_file() && dir.join("tokenizer.json").is_file();
    let has_weights = dir.join("model.q8.gguf").is_file()
        || dir.join("model.q4k.gguf").is_file()
        || dir.join("model.safetensors").is_file();
    let has_default_voice = dir.join("default-voice.safetensors").is_file();
    let has_named_voice = std::fs::read_dir(dir.join("voices"))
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
    has_meta && has_weights && (has_default_voice || has_named_voice)
}

pub fn find_phonon_bundle_dir() -> Option<PathBuf> {
    candidates("models/tts/phonon")
        .into_iter()
        .find(|dir| is_valid_phonon_bundle(dir))
}

pub fn phonon_installed() -> bool {
    find_phonon_bundle_dir().is_some()
}

pub fn tts_installed() -> bool {
    phonon_installed()
}

pub fn active_tts_engine() -> Option<lime_tts::TtsEngineKind> {
    phonon_installed().then_some(lime_tts::TtsEngineKind::Phonon)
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

/// 只要本地 Phonon 引擎就绪或存在 `.limeword` 预推理词库，即可启用单词带读。
pub fn tts_ready() -> bool {
    tts_installed() || !find_limeword_packs().is_empty()
}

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

    /// 默认下载规格必须是 INT8 量化 Parakeet-TDT 模型，且包含完整的 3 个必需文件。
    #[test]
    fn parakeet_specs_point_to_int8_files() {
        let v2 = get_spec_meta("tdt-v2-int8").unwrap();
        assert_eq!(v2.dir_name, "parakeet-tdt-v2-int8");
        assert!(v2.primary_base_url.contains("parakeet-tdt-0.6b-v2-onnx"));
        assert!(v2.fallback_base_url.contains("parakeet-tdt-0.6b-v2-onnx"));
        assert_eq!(v2.files.len(), 3);
        assert!(v2.total_bytes() < 700 * 1_048_576);

        let v3 = get_spec_meta("tdt-v3-int8").unwrap();
        assert_eq!(v3.dir_name, "parakeet-tdt-v3-int8");
        assert!(v3.primary_base_url.contains("parakeet-tdt-0.6b-v3-onnx"));
        assert_eq!(v3.files.len(), 3);
        assert!(v3.total_bytes() < 700 * 1_048_576);
    }

    #[test]
    fn phonon_bundle_validation_checks_required_files() {
        let dir = std::env::temp_dir().join(format!("lime_phonon_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("voices")).unwrap();
        assert!(!is_valid_phonon_bundle(&dir));

        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(dir.join("model.q8.gguf"), b"gguf").unwrap();
        assert!(!is_valid_phonon_bundle(&dir));

        std::fs::write(dir.join("voices/harper.safetensors"), b"st").unwrap();
        assert!(is_valid_phonon_bundle(&dir));

        let _ = std::fs::remove_file(dir.join("voices/harper.safetensors"));
        std::fs::write(dir.join("default-voice.safetensors"), b"st").unwrap();
        assert!(is_valid_phonon_bundle(&dir));

        let _ = std::fs::remove_dir_all(&dir);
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
