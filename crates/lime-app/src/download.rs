//! 通用 curl 下载工具（Windows 自带 curl.exe / Linux curl）。

use std::path::Path;

/// 用系统自带的 curl 下载单个 URL 到 `dest`，期间按 `expected_bytes` 回报进度。
///
/// 成功时 `dest` 已是一个至少 1 MB 的完整文件；失败不清场，由调用方决定删除或重试。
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
                return if len >= 1024 * 1024 {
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
