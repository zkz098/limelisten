//! 后台并行扫描文件夹中的音频与多轨 `.limepack` 清单。

use std::path::{Path, PathBuf};

/// 文件夹扫描结果（后台线程产出；入库由 UI 线程单事务完成）。
pub(super) struct ScannedAudio {
    pub path: PathBuf,
    pub title: Option<String>,
    pub size: i64,
    pub mtime: i64,
    pub duration_ms: i64,
    pub sample_rate: i64,
    pub channels: i64,
}

/// 扫描文件夹里的音频并并行读取时长（后台线程执行，避免卡 UI）。
pub(super) fn scan_audio_folder(dir: &Path) -> Vec<ScannedAudio> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_supported_scan_ext(p))
        .collect();
    if paths.is_empty() {
        return Vec::new();
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let workers = cores.clamp(2, 6).min(paths.len());
    let (job_tx, job_rx) = crossbeam_channel::unbounded::<PathBuf>();
    for p in paths {
        let _ = job_tx.send(p);
    }
    drop(job_tx);

    let (res_tx, res_rx) = crossbeam_channel::unbounded::<Vec<ScannedAudio>>();
    std::thread::scope(|s| {
        for _ in 0..workers {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            s.spawn(move || {
                while let Ok(p) = rx.recv() {
                    let _ = tx.send(probe_scanned_entry(p));
                }
            });
        }
        drop(res_tx);
        let mut found = Vec::new();
        while let Ok(batch) = res_rx.recv() {
            found.extend(batch);
        }
        found.sort_by(|a, b| a.path.cmp(&b.path));
        found
    })
}

fn is_supported_scan_ext(p: &Path) -> bool {
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" | "opus" | "limepack"
    )
}

fn probe_scanned_entry(p: PathBuf) -> Vec<ScannedAudio> {
    let meta = std::fs::metadata(&p).ok();
    let size = meta.as_ref().map(|m| m.len() as i64).unwrap_or(0);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let is_pack = p
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("limepack"));
    if is_pack {
        if let Ok(manifest) = lime_core::LimePack::inspect_manifest(&p) {
            let tracks = manifest.resolved_tracks();
            if tracks.len() > 1 {
                return tracks
                    .into_iter()
                    .map(|tr| ScannedAudio {
                        path: lime_core::format_pack_track_path(&p, &tr.id),
                        title: Some(format!("{} · {}", manifest.title, tr.title)),
                        size,
                        mtime,
                        duration_ms: tr.duration_ms as i64,
                        sample_rate: tr.sample_rate as i64,
                        channels: tr.channels as i64,
                    })
                    .collect();
            }
        }
    }
    let info = lime_audio::probe(&p).ok();
    vec![ScannedAudio {
        path: p,
        title: None,
        size,
        mtime,
        duration_ms: info.map(|i| i.duration_ms as i64).unwrap_or(0),
        sample_rate: info.map(|i| i.sample_rate as i64).unwrap_or(44_100),
        channels: info.map(|i| i.channels as i64).unwrap_or(2),
    }]
}
