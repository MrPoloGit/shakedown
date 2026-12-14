//! STREAM-style CPU memory bandwidth: every core copies its own slice at once.

use std::time::Instant;

/// Copies `bytes` (split over `threads`) `iterations` times; returns the best
/// GB/s counting both read and write, as STREAM's copy does.
pub fn copy_bandwidth_gbps(bytes: usize, threads: usize, iterations: u32) -> f64 {
    let threads = threads.max(1);
    let words = (bytes / 8 / threads).max(1);
    // Non-zero fill so every page is really committed before timing.
    let mut slices: Vec<(Vec<u64>, Vec<u64>)> = (0..threads)
        .map(|_| (vec![1; words], vec![2; words]))
        .collect();
    let mut best = f64::INFINITY;
    for _ in 0..iterations.max(1) {
        let start = Instant::now();
        std::thread::scope(|scope| {
            for (src, dst) in &mut slices {
                scope.spawn(move || dst.copy_from_slice(src));
            }
        });
        best = best.min(start.elapsed().as_secs_f64());
    }
    let moved = 2 * words * threads * 8;
    std::hint::black_box(&slices);
    moved as f64 / best.max(1e-9) / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_a_finite_positive_rate() {
        let rate = copy_bandwidth_gbps(8 << 20, 2, 2);
        assert!(rate.is_finite() && rate > 0.0, "{rate}");
    }
}
