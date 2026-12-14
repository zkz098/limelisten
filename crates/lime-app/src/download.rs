//! 通用 curl 下载工具（Windows 自带 curl.exe / Linux curl）。

use std::path::Path;

/// 根据预期字节数计算最小有效文件大小（兼容 KB 级配置与百 MB 级模型）。
pub(crate) fn min_valid_download_bytes(expected_bytes: u64) -> u64 {
    (expected_bytes / 4).clamp(128, 1024 * 1024)
}

/// 用系统自带的 curl 下载单个 URL 到 `dest`，期间按 `expected_bytes` 回报进度。
///
/// 成功时 `dest` 已是一个满足最小体积校验的完整文件；失败不清场，由调用方决定删除或重试。
pub fn curl_download(
    url: &str,
    dest: &Path,
    expected_bytes: u64,
    mut on_progress: impl FnMut(f32, String),
) -> Result<(), String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = std::process::Command::new(curl_bin);
    cmd.arg("-L")
        .arg("-k")
        .arg("--fail")
        .arg("--retry")
        .arg("2")
        .arg("--connect-timeout")
        .arg("20")
        .arg("--speed-limit")
        .arg("1024")
        .arg("--speed-time")
        .arg("25")
        .arg("--max-time")
        .arg("600")
        .arg("-o")
        .arg(dest)
        .arg(url);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }

    cmd.stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());

    let start = std::time::Instant::now();
    let mut child = cmd.spawn().map_err(|e| format!("启动 curl 失败: {e}"))?;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(format!("curl 退出代码 {:?}", status.code()));
                }
                let len = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
                return if len >= min_valid_download_bytes(expected_bytes) {
                    Ok(())
                } else {
                    Err("下载文件异常 (体积过小)".into())
                };
            }
            Ok(None) => {
                let cur = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
                let prog = (cur as f64 / expected_bytes as f64).clamp(0.02, 0.99) as f32;
                let elapsed = start.elapsed().as_secs_f64().max(0.1);
                let speed = (cur as f64 / 1_048_576.0) / elapsed;
                on_progress(
                    prog,
                    format!(
                        "{:.0}% ({:.1}MB/{:.1}MB, {:.1}MB/s)",
                        prog * 100.0,
                        cur as f64 / 1_048_576.0,
                        expected_bytes as f64 / 1_048_576.0,
                        speed
                    ),
                );
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// 用内置 `zip` crate 解压 Whisper 运行包（提取 `whisper-cli.exe` 与 `*.dll`），
/// 避免依赖系统 `tar.exe`（兼容老版 Windows 与 Linux）。
pub fn extract_whisper_zip(zip_path: &Path, dest: &Path) -> (bool, String) {
    let file = match std::fs::File::open(zip_path) {
        Ok(f) => f,
        Err(e) => return (false, format!("打开压缩包失败: {e}")),
    };
    let mut archive = match zip::ZipArchive::new(file) {
        Ok(a) => a,
        Err(e) => return (false, format!("解析 zip 失败: {e}")),
    };
    for i in 0..archive.len() {
        let Ok(mut entry) = archive.by_index(i) else {
            continue;
        };
        if entry.is_dir() {
            continue;
        }
        let Some(rel) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue;
        };
        let lower = rel
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        let wanted = lower == "release/whisper-cli.exe" || lower.ends_with(".dll");
        if !wanted {
            continue;
        }
        let out_path = dest.join(&rel);
        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut out_file = match std::fs::File::create(&out_path) {
            Ok(f) => f,
            Err(e) => return (false, format!("创建文件失败: {e}")),
        };
        if let Err(e) = std::io::copy(&mut entry, &mut out_file) {
            return (false, format!("解压写入失败: {e}"));
        }
    }
    (true, String::new())
}

/// 原子写入文件：先写入同目录临时文件并落盘，再重命名覆盖目标路径，避免中断留下半成品。
pub fn write_bytes_atomic(dest: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("创建目录失败: {e}"))?;
        }
    }
    let tmp = dest.with_extension(format!(
        "{}.tmp.{}",
        dest.extension().and_then(|s| s.to_str()).unwrap_or("bin"),
        std::process::id()
    ));
    if let Err(e) = std::fs::write(&tmp, data) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("写入临时文件失败: {e}"));
    }
    if let Err(e) = std::fs::rename(&tmp, dest) {
        if dest.exists() {
            let _ = std::fs::remove_file(dest);
            if std::fs::rename(&tmp, dest).is_ok() {
                return Ok(());
            }
        }
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("提交目标文件失败: {e}"));
    }
    Ok(())
}

/// 检查指定 Whisper 运行目录是否已完整解压 `whisper-cli.exe` 与依赖 DLL。
pub fn whisper_runtime_complete(id: &str) -> bool {
    let release = crate::paths::whisper_dir().join(id).join("Release");
    if !release.join("whisper-cli.exe").is_file() {
        return false;
    }
    std::fs::read_dir(&release)
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x.eq_ignore_ascii_case("dll"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::min_valid_download_bytes;

    #[test]
    fn min_valid_bytes_scales_for_small_and_large_files() {
        assert_eq!(min_valid_download_bytes(24_381), 6_095);
        assert_eq!(min_valid_download_bytes(245_020), 61_255);
        assert_eq!(min_valid_download_bytes(76_341_079), 1_048_576);
        assert_eq!(min_valid_download_bytes(100), 128);
    }
}
