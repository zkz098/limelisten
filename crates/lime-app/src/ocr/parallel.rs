//! 多 Worker 页面级并行调度（方案 B）与单 Worker 解码流水线。

use super::models::worker_pool_config;
use super::preprocess::decode_jpeg_rgb;
use super::{OcrEngine, OcrWorker};
use image::RgbImage;
use std::sync::Arc;

pub(super) type BatchProcessor<T> =
    dyn Fn(&mut OcrWorker, &[&RgbImage], &[String]) -> Result<Vec<T>, String> + Sync;

/// 按 mini-batch（`batch_size` 页）在单/多 Worker 间并发解码与推理，并按原页序汇合结果。
pub(super) fn run_jpegs_parallel_batched<T: Send>(
    engine: &mut OcrEngine,
    jpegs: &[&[u8]],
    batch_size: usize,
    mut on_page: impl FnMut(usize, usize),
    process_batch: &BatchProcessor<T>,
) -> Result<Vec<T>, String> {
    let total = jpegs.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let batch_size = batch_size.max(1);
    let (target_workers, worker_threads) = if engine.using_directml {
        (1, 1)
    } else {
        worker_pool_config(total, batch_size)
    };
    if target_workers > 1 {
        let _ = engine.ensure_workers(target_workers, worker_threads);
    }
    let active_workers = target_workers.min(1 + engine.extra_workers.len());
    if active_workers <= 1 {
        return run_single_worker_pipelined(
            &mut engine.primary,
            &engine.vocab,
            jpegs,
            batch_size,
            on_page,
            process_batch,
        );
    }

    let chunks: Vec<&[&[u8]]> = jpegs.chunks(batch_size).collect();
    let num_batches = chunks.len();
    let (job_tx, job_rx) = crossbeam_channel::unbounded::<(usize, &[&[u8]])>();
    for (bi, &chunk) in chunks.iter().enumerate() {
        let _ = job_tx.send((bi, chunk));
    }
    drop(job_tx);

    let (res_tx, res_rx) = crossbeam_channel::unbounded::<(usize, Result<Vec<T>, String>)>();
    let vocab = Arc::clone(&engine.vocab);

    std::thread::scope(|s| {
        let primary = &mut engine.primary;
        let extras = &mut engine.extra_workers;
        let mut workers: Vec<&mut OcrWorker> = Vec::with_capacity(active_workers);
        workers.push(primary);
        workers.extend(extras.iter_mut().take(active_workers - 1));

        for worker in workers {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            let vocab = Arc::clone(&vocab);
            s.spawn(move || {
                while let Ok((bi, chunk)) = rx.recv() {
                    let res = decode_and_process_batch(worker, chunk, &vocab, process_batch);
                    if tx.send((bi, res)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(res_tx);

        let mut slots: Vec<Option<Vec<T>>> = (0..num_batches).map(|_| None).collect();
        let mut completed_pages = 0usize;
        for _ in 0..num_batches {
            let (bi, batch_res) = res_rx
                .recv()
                .map_err(|_| "后台 OCR Worker 线程意外中断".to_string())?;
            let items = batch_res?;
            completed_pages = completed_pages.saturating_add(items.len());
            on_page(completed_pages.saturating_sub(1).min(total - 1), total);
            slots[bi] = Some(items);
        }

        let mut out = Vec::with_capacity(total);
        for items in slots.into_iter().flatten() {
            out.extend(items);
        }
        Ok(out)
    })
}

fn run_single_worker_pipelined<T>(
    worker: &mut OcrWorker,
    vocab: &[String],
    jpegs: &[&[u8]],
    batch_size: usize,
    mut on_page: impl FnMut(usize, usize),
    process_batch: &BatchProcessor<T>,
) -> Result<Vec<T>, String> {
    let total = jpegs.len();
    let chunks: Vec<&[&[u8]]> = jpegs.chunks(batch_size).collect();
    let num_chunks = chunks.len();
    let (tx, rx) = crossbeam_channel::bounded::<Result<Vec<RgbImage>, String>>(2);
    let mut out = Vec::with_capacity(total);
    let mut completed = 0usize;

    std::thread::scope(|s| {
        s.spawn(move || {
            for &chunk in &chunks {
                if tx.send(decode_jpeg_batch(chunk)).is_err() {
                    break;
                }
            }
        });
        for _ in 0..num_chunks {
            let rgbs = rx
                .recv()
                .map_err(|_| "后台图像解码线程意外中断".to_string())??;
            let refs: Vec<&RgbImage> = rgbs.iter().collect();
            let batch_out = process_batch(worker, &refs, vocab)?;
            completed = completed.saturating_add(batch_out.len());
            on_page(completed.saturating_sub(1).min(total - 1), total);
            out.extend(batch_out);
        }
        Ok(out)
    })
}

fn decode_jpeg_batch(chunk: &[&[u8]]) -> Result<Vec<RgbImage>, String> {
    let mut rgbs = Vec::with_capacity(chunk.len());
    for &bytes in chunk {
        rgbs.push(decode_jpeg_rgb(bytes)?);
    }
    Ok(rgbs)
}

fn decode_and_process_batch<T>(
    worker: &mut OcrWorker,
    chunk: &[&[u8]],
    vocab: &[String],
    process_batch: &BatchProcessor<T>,
) -> Result<Vec<T>, String> {
    let rgbs = decode_jpeg_batch(chunk)?;
    let refs: Vec<&RgbImage> = rgbs.iter().collect();
    process_batch(worker, &refs, vocab)
}
