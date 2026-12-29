use std::env;
use std::fs;
use std::path::Path;
use std::process::{exit, Command};

fn print_help() {
    println!(
        r#"limelisten xtask - 统一构建与工作流管理工具

用法:
    cargo xtask [SUBCOMMAND] [OPTIONS]

常用命令:
    cargo xtask                   等价于 cargo build
    cargo xtask build [--release] 构建项目（release 模式按需注入 target-cpu）
    cargo xtask dist [--version <VER>] 构建并组装绿色便携发布包（打包至 target/dist/）
    cargo xtask run [--release]   构建并运行应用
    cargo xtask test [--release]  执行测试套件
    cargo xtask check             检查代码与类型

Release 专属优化:
    当指定 --release 或执行 dist 时：
      - Windows 平台：使用默认动态 CRT（/MD），以兼容预编译 ONNX Runtime（ort-sys）
      - 兼容通用 x86-64 CPU（默认不强制 AVX2 / x86-64-v3，确保低功耗一体机可直接运行）
      - 可选设置 LIMELISTEN_TARGET_CPU=x86-64-v3 开启特定指令集优化
"#
    );
}

fn apply_release_rustflags(cmd: &mut Command, label: &str) {
    let mut flags: Vec<String> = Vec::new();
    if let Ok(cpu) = env::var("LIMELISTEN_TARGET_CPU") {
        let cpu = cpu.trim();
        if !cpu.is_empty() {
            flags.push(format!("-C target-cpu={cpu}"));
        }
    }
    let mut rustflags = env::var("RUSTFLAGS").unwrap_or_default();
    for flag in &flags {
        if !rustflags.contains(flag.as_str()) {
            if !rustflags.is_empty() {
                rustflags.push(' ');
            }
            rustflags.push_str(flag);
        }
    }
    if !rustflags.is_empty() {
        eprintln!("== {label} (release 专属参数): RUSTFLAGS={rustflags}");
        cmd.env("RUSTFLAGS", &rustflags);
    }
}

fn copy_runtime_dlls(release_dir: &Path, pkg_dir: &Path) {
    let Ok(entries) = fs::read_dir(release_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_dll = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"));
        if is_dll {
            if let Some(file_name) = path.file_name() {
                fs::copy(&path, pkg_dir.join(file_name)).expect("复制运行时 DLL 失败");
            }
        }
    }
}

fn package_dist(raw_args: &[String]) {
    let mut version = None;
    let mut iter = raw_args.iter().skip(1);
    while let Some(arg) = iter.next() {
        if arg == "--version" || arg == "-v" {
            version = iter.next().cloned();
        }
    }

    let version = version
        .unwrap_or_else(|| env::var("LIMELISTEN_VERSION").unwrap_or_else(|_| "0.3.7".to_string()));
    let version = version.trim_start_matches('v');

    let os_str = if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let arch_str = env::consts::ARCH;

    let pkg_name = format!("limelisten-v{version}-{os_str}-{arch_str}");
    println!("== xtask dist: 开始构建便携包 [{pkg_name}] ==");

    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut cmd = Command::new(&cargo);
    cmd.args([
        "build",
        "--release",
        "-p",
        "lime-app",
        "--bin",
        "limelisten",
    ]);

    apply_release_rustflags(&mut cmd, "xtask dist");

    let status = cmd.status().expect("无法执行 cargo build");
    if !status.success() {
        eprintln!("== xtask dist: 构建失败");
        exit(status.code().unwrap_or(1));
    }

    let dist_root = Path::new("target").join("dist");
    let pkg_dir = dist_root.join(&pkg_name);
    let _ = fs::remove_dir_all(&pkg_dir);
    fs::create_dir_all(pkg_dir.join("models")).expect("创建 models 失败");
    fs::create_dir_all(pkg_dir.join("data")).expect("创建 data 失败");

    let bin_name = if cfg!(target_os = "windows") {
        "limelisten.exe"
    } else {
        "limelisten"
    };
    let release_dir = Path::new("target").join("release");
    let src_bin = release_dir.join(bin_name);
    if !src_bin.is_file() {
        eprintln!("== xtask dist: 未找到目标文件 {}", src_bin.display());
        exit(1);
    }
    fs::copy(&src_bin, pkg_dir.join(bin_name)).expect("复制可执行文件失败");

    if cfg!(target_os = "windows") {
        copy_runtime_dlls(&release_dir, &pkg_dir);
    }

    if Path::new("LICENSE").is_file() {
        let _ = fs::copy("LICENSE", pkg_dir.join("LICENSE"));
    }
    if Path::new("README.md").is_file() {
        let _ = fs::copy("README.md", pkg_dir.join("README.md"));
    }

    let readme_content = r#"LimeListen 绿色便携版
====================
1. 运行可执行程序即可直接启动 LimeListen。
   （若老显卡或低功耗一体机启动黑屏，请设置环境变量 SLINT_BACKEND=winit-software 后启动）
2. Parakeet-TDT 转写引擎已内置，语音模型（INT8）与本地 TTS 语音包可在软件「系统设置」中一键下载。
3. 使用内置语音转写（ONNX Runtime）时，需确保系统已安装
   Microsoft Visual C++ 2015-2022 运行库 (x64)：
   官方下载地址：https://aka.ms/vs/17/release/vc_redist.x64.exe
4. 所有运行数据、库索引与模型将保存在本软件同级目录下，不污染系统盘。
"#;
    let _ = fs::write(pkg_dir.join("首次使用说明.txt"), readme_content);

    println!("== xtask dist: 便携包已组装就绪 -> {}", pkg_dir.display());
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();

    if raw_args.first().map(|s| s.as_str()) == Some("--help")
        || raw_args.first().map(|s| s.as_str()) == Some("-h")
        || raw_args.first().map(|s| s.as_str()) == Some("help")
    {
        print_help();
        return;
    }

    if raw_args.first().map(|s| s.as_str()) == Some("dist") {
        package_dist(&raw_args);
        return;
    }

    let mut cargo_args = if raw_args.is_empty() {
        vec!["build".to_string()]
    } else if raw_args[0].starts_with('-') {
        let mut v = vec!["build".to_string()];
        v.extend(raw_args);
        v
    } else {
        raw_args
    };

    // 当运行 `cargo xtask run ...` 且未显式指定目标二进制或包时，默认执行主应用 limelisten
    if cargo_args.first().map(|s| s.as_str()) == Some("run")
        && !cargo_args
            .iter()
            .any(|a| a == "--bin" || a == "-p" || a == "--package")
    {
        cargo_args.insert(1, "--bin".to_string());
        cargo_args.insert(2, "limelisten".to_string());
    }

    let is_release = cargo_args.iter().any(|a| a == "--release");

    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut cmd = Command::new(&cargo);
    cmd.args(&cargo_args);

    if is_release {
        apply_release_rustflags(&mut cmd, "xtask");
    }

    match cmd.status() {
        Ok(status) => {
            if let Some(code) = status.code() {
                exit(code);
            } else {
                exit(1);
            }
        }
        Err(err) => {
            eprintln!("== xtask 错误: 无法启动 cargo ({}): {}", cargo, err);
            exit(1);
        }
    }
}
