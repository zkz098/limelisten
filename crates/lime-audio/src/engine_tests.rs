use super::*;
use std::time::Duration;

fn write_test_wav(path: &Path, sr: u32, secs: u32) {
    let samples: Vec<f32> = (0..sr as usize * secs as usize)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();
    crate::render::write_wav(path, &samples, 1, sr).expect("write test wav");
}

/// 直接驱动 `worker_loop`（不依赖真实声卡），模拟音频回调消费 + 缓冲回收：
/// 验证队列产出、回收通道、位置推进都能正常工作。
#[test]
fn worker_loop_produces_and_recycles() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("lime_engine_test_{}.wav", std::process::id()));
    write_test_wav(&path, 48_000, 2);

    let shared = Arc::new(Shared::default());
    shared.speed_milli.store(1000, Relaxed);
    shared.duration_ms.store(2000, Relaxed);

    let (tx, rx) = bounded::<(u64, Vec<f32>)>(8);
    let (recycle_tx, recycle_rx) = bounded::<Vec<f32>>(16);
    let (cmd_tx, cmd_rx) = bounded::<Cmd>(8);
    cmd_tx.send(Cmd::Play).unwrap();

    let sh = shared.clone();
    let p = path.clone();
    let worker = std::thread::spawn(move || {
        worker_loop(
            &AudioInput::File(p.clone()),
            &sh,
            tx,
            recycle_rx,
            cmd_rx,
            48_000,
            1,
            0,
        )
        .unwrap();
    });

    let mut got = 0usize;
    let mut recycled = 0usize;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(300)) {
            Ok((_g, v)) => {
                got += v.len();
                shared.out_consumed.fetch_add(v.len() as u64, Relaxed);
                let _ = recycle_tx.try_send(v);
                recycled += 1;
            }
            Err(_) if shared.finished() => break,
            Err(_) => {}
        }
    }
    while let Ok((_g, v)) = rx.try_recv() {
        got += v.len();
        shared.out_consumed.fetch_add(v.len() as u64, Relaxed);
        let _ = recycle_tx.try_send(v);
    }
    assert!(got >= 96_000, "只产出 {got} 帧（2 s @48k 应为 96000+）");
    assert!(recycled > 0, "没有块被回收");
    let pos_before = shared.pos_ms();
    assert!(pos_before > 800, "位置没有推进: {pos_before}");

    cmd_tx.send(Cmd::Seek(0)).unwrap();
    let t0 = std::time::Instant::now();
    while t0.elapsed() < Duration::from_secs(2) && shared.pos_ms() > 1000 {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        shared.pos_ms() <= 1000,
        "seek 后位置 {} 未回退",
        shared.pos_ms()
    );

    let _ = cmd_tx.send(Cmd::Quit);
    let _ = worker.join();
    let _ = std::fs::remove_file(&path);
}

/// 验证以非零起点启动 worker_loop 时，播放位置直接继承设定值，不会被重置为 0。
#[test]
fn worker_loop_starts_at_specified_position() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "lime_engine_start_pos_test_{}.wav",
        std::process::id()
    ));
    write_test_wav(&path, 48_000, 3);

    let shared = Arc::new(Shared::default());
    shared.speed_milli.store(1000, Relaxed);
    shared.duration_ms.store(3000, Relaxed);
    shared.pos_ms.store(1000, Relaxed);

    let (tx, rx) = bounded::<(u64, Vec<f32>)>(8);
    let (_recycle_tx, recycle_rx) = bounded::<Vec<f32>>(16);
    let (cmd_tx, cmd_rx) = bounded::<Cmd>(8);
    cmd_tx.send(Cmd::Play).unwrap();

    let sh = shared.clone();
    let p = path.clone();
    let worker = std::thread::spawn(move || {
        worker_loop(
            &AudioInput::File(p.clone()),
            &sh,
            tx,
            recycle_rx,
            cmd_rx,
            48_000,
            1,
            1000,
        )
        .unwrap();
    });

    let mut got = 0usize;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(300)) {
            Ok((_g, v)) => {
                got += v.len();
                shared.out_consumed.fetch_add(v.len() as u64, Relaxed);
            }
            Err(_) if shared.finished() => break,
            Err(_) => {}
        }
    }
    assert!(got > 0, "应产出帧");
    let pos = shared.pos_ms();
    assert!(pos >= 1000, "初始位置被重置: {pos}");

    let _ = cmd_tx.send(Cmd::Quit);
    let _ = worker.join();
    let _ = std::fs::remove_file(&path);
}

/// 验证输出流断开（stream_failed 置位且队列已满）时，worker_loop 立即退出而不死锁。
#[test]
fn worker_loop_exits_when_stream_fails_with_full_queue() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "lime_engine_stream_fail_test_{}.wav",
        std::process::id()
    ));
    write_test_wav(&path, 48_000, 5);

    let shared = Arc::new(Shared::default());
    shared.speed_milli.store(1000, Relaxed);
    shared.duration_ms.store(5000, Relaxed);

    // 容量 1 的队列且没人消费，很快就会满
    let (tx, _rx) = bounded::<(u64, Vec<f32>)>(1);
    let (_recycle_tx, recycle_rx) = bounded::<Vec<f32>>(4);
    let (cmd_tx, cmd_rx) = bounded::<Cmd>(8);
    cmd_tx.send(Cmd::Play).unwrap();

    let sh = shared.clone();
    let p = path.clone();
    let worker = std::thread::spawn(move || {
        worker_loop(
            &AudioInput::File(p.clone()),
            &sh,
            tx,
            recycle_rx,
            cmd_rx,
            48_000,
            1,
            0,
        )
        .unwrap();
    });

    std::thread::sleep(Duration::from_millis(80));
    shared.stream_failed.store(true, Release);

    let t0 = std::time::Instant::now();
    while !worker.is_finished() && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        worker.is_finished(),
        "stream_failed 后 worker 线程卡死未退出"
    );
    let _ = worker.join();
    assert!(!shared.playing());
    let _ = std::fs::remove_file(&path);
}
