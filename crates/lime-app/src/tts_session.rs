//! TTS 后台播放会话：处理单字即时带读与单词表顺序带读（含智能停顿）。

use crate::{paths, MainWindow};
use crossbeam_channel::Receiver;
use lime_audio::OneShotPlayer;
use lime_tts::{TtsConfig, TtsService, DEFAULT_VOICE_ID};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct WordReadConfig {
    pub voice_id: String,
    pub speed: f32,
    pub repeat_count: u8,
    pub smart_pause: bool,
    pub smart_multiplier: f32,
    pub fixed_pause_ms: u64,
    pub loop_list: bool,
    pub sentence_mode: bool,
}

pub enum TtsCmd {
    SpeakOnce {
        text: String,
        voice_id: String,
        speed: f32,
    },
    StartReadList {
        words: Vec<String>,
        start_idx: usize,
        config: WordReadConfig,
    },
    PauseRead,
    ResumeRead,
    StopRead,
    NextWord,
    PrevWord,
    JumpWord(usize),
    UpdateReadConfig(WordReadConfig),
}

/// 根据朗读音频时长计算停顿时间（毫秒）。
/// 智能停顿：`clamp(audio_ms * multiplier + 400ms, 600ms, max_ms)`。
pub fn compute_pause_ms_for_mode(
    audio_ms: u64,
    smart_pause: bool,
    smart_multiplier: f32,
    fixed_pause_ms: u64,
    sentence_mode: bool,
) -> u64 {
    let max_ms = if sentence_mode { 20_000 } else { 6_000 };
    if !smart_pause {
        return fixed_pause_ms.clamp(200, max_ms);
    }
    let mult = smart_multiplier.clamp(0.5, 4.0) as f64;
    let raw = (audio_ms as f64 * mult + 400.0).round() as u64;
    raw.clamp(600, max_ms)
}

struct ReadSession {
    words: Vec<String>,
    idx: usize,
    active: bool,
    paused: bool,
    config: WordReadConfig,
}

impl ReadSession {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            idx: 0,
            active: false,
            paused: false,
            config: WordReadConfig {
                voice_id: DEFAULT_VOICE_ID.to_string(),
                speed: 0.95,
                repeat_count: 1,
                smart_pause: true,
                smart_multiplier: 1.5,
                fixed_pause_ms: 1500,
                loop_list: false,
                sentence_mode: false,
            },
        }
    }
}

fn preview_item(raw: &str, max_chars: usize) -> String {
    let mut chars = raw.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn push_status(ui_weak: &slint::Weak<MainWindow>, msg: String) {
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_status(msg.into());
        }
    });
}

fn push_wr_state(
    ui_weak: &slint::Weak<MainWindow>,
    idx: i32,
    playing: bool,
    paused: bool,
    live_status: String,
) {
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_wr_current_index(idx);
            ui.set_wr_is_playing(playing);
            ui.set_wr_is_paused(paused);
            ui.set_wr_live_status(live_status.into());
        }
    });
}

fn push_wr_status(ui_weak: &slint::Weak<MainWindow>, live_status: String) {
    let ui_weak = ui_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(ui) = ui_weak.upgrade() {
            ui.set_wr_live_status(live_status.into());
        }
    });
}

fn ensure_service_and_player(
    service: &mut Option<TtsService>,
    player: &mut Option<Arc<OneShotPlayer>>,
    voice_id: &str,
    speed: f32,
    ui_weak: &slint::Weak<MainWindow>,
) -> bool {
    let dylib = paths::find_onnxruntime_dylib();
    let model = paths::find_tts_model();
    let voices = paths::find_tts_voices();
    let packs = paths::find_limeword_packs();
    if packs.is_empty() && (dylib.is_none() || model.is_none() || voices.is_none()) {
        return false;
    }
    let svc = service.get_or_insert_with(|| {
        TtsService::new(TtsConfig {
            dylib_path: dylib.clone(),
            model_path: model.clone(),
            voices_path: voices.clone(),
            voice_id: voice_id.to_string(),
            speed,
            threads: 2,
        })
    });
    svc.update_paths(dylib, model, voices);
    svc.ensure_limeword_packs(&packs);
    svc.update_voice(voice_id);
    svc.update_speed(speed);
    if player.is_none() {
        match OneShotPlayer::new() {
            Ok(p) => *player = Some(Arc::new(p)),
            Err(e) => {
                push_status(ui_weak, format!("音频设备打开失败: {e}"));
                return false;
            }
        }
    }
    true
}

fn wait_or_cmd(rx: &Receiver<TtsCmd>, dur: Duration) -> Option<TtsCmd> {
    match rx.recv_timeout(dur) {
        Ok(cmd) => Some(cmd),
        Err(crossbeam_channel::RecvTimeoutError::Timeout) => None,
        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => Some(TtsCmd::StopRead),
    }
}

fn stop_player(player: &Option<Arc<OneShotPlayer>>) {
    if let Some(p) = player.as_ref() {
        p.stop();
    }
}

fn handle_speak_once(
    text: &str,
    voice_id: &str,
    speed: f32,
    session: &mut ReadSession,
    service: &mut Option<TtsService>,
    player: &mut Option<Arc<OneShotPlayer>>,
    ui_weak: &slint::Weak<MainWindow>,
) {
    if session.active && !session.paused {
        session.paused = true;
        push_wr_state(
            ui_weak,
            session.idx as i32,
            false,
            true,
            "已暂停（单字带读）".into(),
        );
    }
    if !ensure_service_and_player(service, player, voice_id, speed, ui_weak) {
        return;
    }
    if let (Some(svc), Some(p)) = (service.as_mut(), player.as_ref()) {
        match svc.speak_samples(text) {
            Ok((samples, rate)) => p.play_mono(&samples, rate),
            Err(e) => push_status(ui_weak, format!("带读失败: {e}")),
        }
    }
}

fn apply_cmd(
    cmd: TtsCmd,
    session: &mut ReadSession,
    service: &mut Option<TtsService>,
    player: &mut Option<Arc<OneShotPlayer>>,
    ui_weak: &slint::Weak<MainWindow>,
) {
    match cmd {
        TtsCmd::SpeakOnce {
            text,
            voice_id,
            speed,
        } => handle_speak_once(&text, &voice_id, speed, session, service, player, ui_weak),
        TtsCmd::StartReadList {
            words,
            start_idx,
            config,
        } => {
            stop_player(player);
            session.words = words;
            session.idx = start_idx.min(session.words.len().saturating_sub(1));
            session.config = config;
            session.active = !session.words.is_empty();
            session.paused = false;
        }
        TtsCmd::PauseRead => {
            stop_player(player);
            if session.active {
                session.paused = true;
                push_wr_state(ui_weak, session.idx as i32, false, true, "已暂停".into());
            }
        }
        TtsCmd::ResumeRead => {
            if session.active && session.paused {
                session.paused = false;
            }
        }
        TtsCmd::StopRead => {
            stop_player(player);
            session.active = false;
            session.paused = false;
            session.idx = 0;
            push_wr_state(ui_weak, -1, false, false, "已停止".into());
        }
        TtsCmd::NextWord => {
            stop_player(player);
            if !session.words.is_empty() {
                session.idx = (session.idx + 1) % session.words.len();
                session.active = true;
                session.paused = false;
            }
        }
        TtsCmd::PrevWord => {
            stop_player(player);
            if !session.words.is_empty() {
                session.idx = if session.idx == 0 {
                    session.words.len() - 1
                } else {
                    session.idx - 1
                };
                session.active = true;
                session.paused = false;
            }
        }
        TtsCmd::JumpWord(target) => {
            stop_player(player);
            if target < session.words.len() {
                session.idx = target;
                session.active = true;
                session.paused = false;
            }
        }
        TtsCmd::UpdateReadConfig(config) => {
            session.config = config;
        }
    }
}

struct SynthClip<'a> {
    samples: &'a [f32],
    rate: u32,
    audio_ms: u64,
}

fn play_item_repeats(
    rx: &Receiver<TtsCmd>,
    player: &Option<Arc<OneShotPlayer>>,
    clip: SynthClip<'_>,
    repeats: u8,
    preview: &str,
    ui_weak: &slint::Weak<MainWindow>,
) -> Option<TtsCmd> {
    for rep in 0..repeats {
        if repeats > 1 {
            push_wr_status(
                ui_weak,
                format!(
                    "正在朗读 ({}/{}): {} ({:.2}s)",
                    rep + 1,
                    repeats,
                    preview,
                    clip.audio_ms as f64 / 1000.0
                ),
            );
        }
        if let Some(p) = player.as_ref() {
            p.play_mono(clip.samples, clip.rate);
        }
        if let Some(cmd) = wait_or_cmd(rx, Duration::from_millis(clip.audio_ms)) {
            stop_player(player);
            return Some(cmd);
        }
        if rep + 1 < repeats {
            let gap_ms = (clip.audio_ms / 2 + 250).clamp(300, 700);
            if let Some(cmd) = wait_or_cmd(rx, Duration::from_millis(gap_ms)) {
                return Some(cmd);
            }
        }
    }
    None
}

fn step_read_session(
    rx: &Receiver<TtsCmd>,
    session: &mut ReadSession,
    service: &mut Option<TtsService>,
    player: &mut Option<Arc<OneShotPlayer>>,
    ui_weak: &slint::Weak<MainWindow>,
) -> Option<TtsCmd> {
    if session.idx >= session.words.len() {
        if session.config.loop_list && !session.words.is_empty() {
            session.idx = 0;
        } else {
            session.active = false;
            session.paused = false;
            push_wr_state(ui_weak, -1, false, false, "带读完成".into());
            return None;
        }
    }

    let word = session.words[session.idx].clone();
    let cfg = session.config.clone();
    let preview = preview_item(&word, 36);
    if !ensure_service_and_player(service, player, &cfg.voice_id, cfg.speed, ui_weak) {
        session.active = false;
        push_wr_state(
            ui_weak,
            -1,
            false,
            false,
            "请先下载带读引擎或导入 .limeword".into(),
        );
        return None;
    }

    let svc = service.as_mut().unwrap();
    let synth_res = if cfg.sentence_mode {
        svc.speak_sentence_samples(&word)
    } else {
        svc.speak_samples(&word)
    };
    let (samples, rate) = match synth_res {
        Ok(res) => res,
        Err(e) => {
            push_wr_status(ui_weak, format!("跳过 `{preview}`: {e}"));
            session.idx += 1;
            return wait_or_cmd(rx, Duration::from_millis(250));
        }
    };

    let audio_ms = ((samples.len() as f64 / rate as f64) * 1000.0)
        .round()
        .max(100.0) as u64;
    let repeats = cfg.repeat_count.clamp(1, 5);
    push_wr_state(
        ui_weak,
        session.idx as i32,
        true,
        false,
        format!("正在朗读: {preview} ({:.2}s)", audio_ms as f64 / 1000.0),
    );

    if let Some(cmd) = play_item_repeats(
        rx,
        player,
        SynthClip {
            samples: &samples,
            rate,
            audio_ms,
        },
        repeats,
        &preview,
        ui_weak,
    ) {
        return Some(cmd);
    }

    let pause_ms = compute_pause_ms_for_mode(
        audio_ms,
        cfg.smart_pause,
        cfg.smart_multiplier,
        cfg.fixed_pause_ms,
        cfg.sentence_mode,
    );
    let pause_msg = if cfg.smart_pause {
        format!(
            "已读: {preview} ({:.2}s) · 智能停顿 {:.1}s",
            audio_ms as f64 / 1000.0,
            pause_ms as f64 / 1000.0
        )
    } else {
        format!("已读: {preview} · 停顿 {:.1}s", pause_ms as f64 / 1000.0)
    };
    push_wr_status(ui_weak, pause_msg);

    if let Some(cmd) = wait_or_cmd(rx, Duration::from_millis(pause_ms)) {
        return Some(cmd);
    }

    session.idx += 1;
    None
}

fn drain_latest_speak_once(
    rx: &Receiver<TtsCmd>,
    mut cmd: TtsCmd,
    pending: &mut Option<TtsCmd>,
) -> TtsCmd {
    if !matches!(cmd, TtsCmd::SpeakOnce { .. }) {
        return cmd;
    }
    while let Ok(newer) = rx.try_recv() {
        if matches!(newer, TtsCmd::SpeakOnce { .. }) {
            cmd = newer;
        } else {
            *pending = Some(newer);
            break;
        }
    }
    cmd
}

pub fn worker_loop(rx: Receiver<TtsCmd>, ui_weak: slint::Weak<MainWindow>) {
    let mut service: Option<TtsService> = None;
    let mut player: Option<Arc<OneShotPlayer>> = None;
    let mut session = ReadSession::new();
    let mut pending: Option<TtsCmd> = None;

    loop {
        let cmd = if let Some(c) = pending.take() {
            Some(c)
        } else if session.active && !session.paused {
            rx.try_recv().ok()
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        if let Some(c) = cmd {
            let latest = drain_latest_speak_once(&rx, c, &mut pending);
            apply_cmd(latest, &mut session, &mut service, &mut player, &ui_weak);
            continue;
        }

        if session.active && !session.paused {
            pending = step_read_session(&rx, &mut session, &mut service, &mut player, &ui_weak);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compute_pause_ms_for_mode;

    fn compute_pause_ms(
        audio_ms: u64,
        smart_pause: bool,
        smart_multiplier: f32,
        fixed_pause_ms: u64,
    ) -> u64 {
        compute_pause_ms_for_mode(
            audio_ms,
            smart_pause,
            smart_multiplier,
            fixed_pause_ms,
            false,
        )
    }

    #[test]
    fn smart_pause_scales_with_audio_duration() {
        let short = compute_pause_ms(300, true, 1.5, 1500);
        let long = compute_pause_ms(1200, true, 1.5, 1500);
        assert_eq!(short, 850); // 300 * 1.5 + 400
        assert_eq!(long, 2200); // 1200 * 1.5 + 400
        assert!(long > short);
    }

    #[test]
    fn smart_pause_clamps_to_bounds() {
        assert_eq!(compute_pause_ms(50, true, 1.0, 1500), 600);
        assert_eq!(compute_pause_ms(5000, true, 2.0, 1500), 6000);
    }

    #[test]
    fn fixed_pause_ignores_audio_duration() {
        assert_eq!(compute_pause_ms(300, false, 2.0, 1800), 1800);
        assert_eq!(compute_pause_ms(2000, false, 2.0, 1800), 1800);
    }

    #[test]
    fn sentence_mode_allows_longer_smart_pause() {
        assert_eq!(
            compute_pause_ms_for_mode(8000, true, 1.5, 1500, true),
            12_400
        );
        assert_eq!(
            compute_pause_ms_for_mode(15_000, true, 2.0, 1500, true),
            20_000
        );
    }
}
