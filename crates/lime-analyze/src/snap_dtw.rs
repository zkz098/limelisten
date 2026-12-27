//! 单调序列 DTW 地标对齐（从 `snap.rs` 抽离以降低单文件行数与圈复杂度）。

use super::{fit_affine, Structure};
use lime_core::Word;

const SKIP_S_COST: f64 = 6000.0;
const SKIP_R_COST: f64 = 3000.0;
const MAX_ABS_DIFF: f64 = 25000.0;

/// 单调序列动态规划对齐（Needleman-Wunsch / DTW 变种）：
/// 寻找 spoken 与 real 的单调子序列匹配，允许跳过叮咚/念白，并强制局部斜率在 [0.65, 1.6] 区间内。
pub(super) fn align_markers_dtw(
    spoken: &[u64],
    real: &[u64],
    words: &[Word],
    structure: &Structure,
) -> Vec<(u64, u64)> {
    let (m, n) = (spoken.len(), real.len());
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let (a_base, k_base) = match fit_affine(words, structure) {
        Some(f) if f.k > 0.5 && f.k < 2.0 => (f.a_ms, f.k),
        _ => (0.0, 1.0),
    };
    let (dp, parent) = fill_dtw_table(spoken, real, a_base, k_base);
    let Some(end) = pick_best_endpoint(&dp, m, n) else {
        return Vec::new();
    };
    let path = backtrack_path(spoken, real, &parent, end);
    if path.len() >= 2 {
        path
    } else {
        Vec::new()
    }
}

type DtwCostTable = Vec<Vec<f64>>;
type DtwParentTable = Vec<Vec<Option<(usize, usize)>>>;

fn fill_dtw_table(
    spoken: &[u64],
    real: &[u64],
    a_base: f64,
    k_base: f64,
) -> (DtwCostTable, DtwParentTable) {
    let (m, n) = (spoken.len(), real.len());
    let mut dp = vec![vec![f64::INFINITY; n]; m];
    let mut parent = vec![vec![None; n]; m];

    for i in 0..m {
        for j in 0..n {
            let diff = (a_base + k_base * spoken[i] as f64 - real[j] as f64).abs();
            if diff > MAX_ABS_DIFF {
                continue;
            }
            let init_cost = (i as f64) * SKIP_S_COST + (j as f64) * SKIP_R_COST + diff;
            let (best, prev) = best_transition(spoken, real, &dp, i, j, diff);
            if best < init_cost {
                dp[i][j] = best;
                parent[i][j] = prev;
            } else {
                dp[i][j] = init_cost;
            }
        }
    }
    (dp, parent)
}

fn best_transition(
    spoken: &[u64],
    real: &[u64],
    dp: &[Vec<f64>],
    i: usize,
    j: usize,
    match_cost: f64,
) -> (f64, Option<(usize, usize)>) {
    let mut best = f64::INFINITY;
    let mut prev = None;
    for (pi, dp_row) in dp.iter().enumerate().take(i) {
        for (pj, &prev_cost) in dp_row.iter().enumerate().take(j) {
            if !prev_cost.is_finite() {
                continue;
            }
            if !valid_slope(spoken[pi], spoken[i], real[pj], real[j]) {
                continue;
            }
            let skipped_s = (i - pi - 1) as f64 * SKIP_S_COST;
            let skipped_r = (j - pj - 1) as f64 * SKIP_R_COST;
            let cost = prev_cost + skipped_s + skipped_r + match_cost;
            if cost < best {
                best = cost;
                prev = Some((pi, pj));
            }
        }
    }
    (best, prev)
}

fn valid_slope(s0: u64, s1: u64, r0: u64, r1: u64) -> bool {
    let dx = (s1 as i64 - s0 as i64) as f64;
    let dy = (r1 as i64 - r0 as i64) as f64;
    dx >= 100.0 && dy >= 100.0 && (0.65..=1.6).contains(&(dy / dx))
}

fn pick_best_endpoint(dp: &[Vec<f64>], m: usize, n: usize) -> Option<(usize, usize)> {
    let mut best_total = f64::INFINITY;
    let mut best_end = None;
    for (i, row) in dp.iter().enumerate().take(m) {
        for (j, &c) in row.iter().enumerate().take(n) {
            if !c.is_finite() {
                continue;
            }
            let tail_cost = (m - 1 - i) as f64 * SKIP_S_COST + (n - 1 - j) as f64 * SKIP_R_COST;
            let total = c + tail_cost;
            if total < best_total {
                best_total = total;
                best_end = Some((i, j));
            }
        }
    }
    best_end
}

fn backtrack_path(
    spoken: &[u64],
    real: &[u64],
    parent: &[Vec<Option<(usize, usize)>>],
    mut cur: (usize, usize),
) -> Vec<(u64, u64)> {
    let mut path = Vec::new();
    loop {
        path.push((spoken[cur.0], real[cur.1]));
        match parent[cur.0][cur.1] {
            Some(prev) => cur = prev,
            None => break,
        }
    }
    path.reverse();
    path
}
