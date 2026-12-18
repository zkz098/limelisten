# LimeListen 🍋

面向听力训练的本地智能音频播放器。

基于 **Rust + Slint** 构建，集成了精确音频结构分析（静音/能量分析、叮咚材料边界检测）、**Whisper** 逐词级转写、时间戳吸附与逐词高亮卡拉OK字幕。

---

## ✨ 核心特性

- **结构智能切分**：双层章节体系（材料篇章 → 题号），基于声学特征（数字静音、纯音调叮咚检测）与语义对齐自动切分；支持材料折叠与起止点微调。
- **专为听力优化**：支持题间自动暂停、单题无缝循环、0.75x–1.5x 高保真变速不变调播放，以及 `.limed` 离线分享包。
- **逐词卡拉OK字幕**：双栏界面，左侧音频时间轴与材料章节导航，右侧逐词高亮卡拉OK，点击任意词/句子毫秒级跳转，支持盲听遮罩切换。
- **听力试题与大屏演示**：支持粘贴文本、导入 `.docx` 或**扫描版 `.pdf`**（基于离线 PP-OCRv4 自动识别与多套试卷目录按需识别），支持答题自测核对与全屏大屏演示模式。
- **本地单词/长句带读**：内置 Phonon 31M 纯 Rust 本地推理引擎（免 ONNX / VC++ 运行库）与 8 套常见英语词表（中考/高考/四六级/考研/雅思/托福/牛津），支持从字幕提词、智能停顿跟读及 `.limeword` 离线词库导出。
- **Whisper 离线转写**：支持调用外部 Whisper 引擎，软件「系统设置」内提供 CPU / BLAS / CUDA 多版本一键下载与模型测速，并支持应用内自更新。
- **绿色便携设计**：单文件免安装，运行数据、模型与缓存均保存在程序同级目录。

### 常用快捷键

- `Space`：播放 / 暂停主音频（带修饰键如 `Ctrl+Space` 不拦截，避免冲突中文输入法切换）
- `←` / `→`：切换上一节 / 下一节（大屏演示模式下切换上一组 / 下一组试题）
- `Esc`：退出演示模式或关闭当前弹窗/菜单

---

## 🛠️ 构建与运行

### 依赖环境
- [Rust](https://rustup.rs/) (1.92+ 推荐)
- Linux 构建依赖：`libasound2-dev`, `libfontconfig1-dev`, `libxkbcommon-dev`

> 老显卡 / 低功耗一体机若遇到启动黑屏或 OpenGL 驱动报错，可设置环境变量
> `SLINT_BACKEND=winit-software` 强制使用软件渲染（包内已内置该回退）。

### 开发与构建
本项目使用内置的 `xtask` 作为统一工作流工具：

```bash
# 检查与编译
cargo xtask check
cargo xtask build

# 运行主应用
cargo xtask run

# 运行全套单元测试
cargo xtask test

# 构建 Windows / Linux 便携发布包（打包至 target/dist/）
cargo xtask dist
```

### 质量门控
本项目接入了 [cargo-warden](https://github.com/zkz098/cargo-warden) 作为本地与 CI 质量门控（配置位于 [`warden.toml`](warden.toml)，历史基线位于 [`warden-baseline.json`](warden-baseline.json)）：

```bash
# 运行静态质量检查（DAG、CI 覆盖一致性、Slint 主题、复杂度、文件长度、格式）
cargo warden check

# 运行完整本地验证门控（静态检查 + fmt + clippy + test + doc）
cargo warden gate

# 可选：安装提交前增量检查 Git hook
cargo warden hook install --staged
```

---

## 📜 开源协议

本项目采用 [GPL-3.0-or-later](LICENSE) 协议开源。
