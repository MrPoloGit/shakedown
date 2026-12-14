//! Hardware probes: measured bandwidth, compute and SSD speed. Results are cached
//! per hardware + OS build, since they don't change between runs.

pub mod cpu;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod plausible;
pub mod ssd;

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::core::NodeInfo;
use crate::paths::Paths;
use crate::store::{Store, StoreError};

/// Bumped when probe methods change, so old cached numbers aren't reused.
const PROBE_VERSION: u32 = 1;
/// Store `kind` for cached probe results.
const PROBE_KIND: &str = "probes";

/// Errors from probing.
#[derive(Debug, Error)]
pub enum ProbeError {
    /// The results store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A cached result didn't decode.
    #[error("cached probe result is unreadable: {0}")]
    Decode(#[from] serde_json::Error),
}

/// How long and big the probes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeSizes {
    /// Bytes per memory-bandwidth buffer.
    pub bandwidth_bytes: usize,
    /// Matrix size for the matmul probe.
    pub matmul_n: usize,
    /// SSD test file size.
    pub ssd_bytes: u64,
    /// Time spent on random SSD reads.
    pub ssd_random: Duration,
    /// Repeats per probe; the best is kept.
    pub iterations: u32,
}

impl ProbeSizes {
    /// Default: well under two minutes in total.
    pub const QUICK: ProbeSizes = ProbeSizes {
        bandwidth_bytes: 512 << 20,
        matmul_n: 2048,
        ssd_bytes: 1 << 30,
        ssd_random: Duration::from_secs(2),
        iterations: 5,
    };
    /// `--thorough`: bigger buffers and more repeats for steadier numbers.
    pub const THOROUGH: ProbeSizes = ProbeSizes {
        bandwidth_bytes: 1 << 30,
        matmul_n: 4096,
        ssd_bytes: 4 << 30,
        ssd_random: Duration::from_secs(10),
        iterations: 10,
    };
}

/// Probe results. Fields are absent when that probe couldn't run here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbeResults {
    /// CPU memory copy bandwidth, GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_bandwidth_gbps: Option<f64>,
    /// GPU memory copy bandwidth, GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_bandwidth_gbps: Option<f64>,
    /// GPU FP16 matmul throughput, TFLOPS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_fp16_tflops: Option<f64>,
    /// SSD sequential read, GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssd_seq_read_gbps: Option<f64>,
    /// SSD random 64 KiB read at queue depth 1, GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssd_random_read_gbps: Option<f64>,
    /// True when measured with `--thorough`.
    pub is_thorough: bool,
    /// Total probe time.
    pub duration_ms: f64,
    /// Results outside plausible ranges, and probes that couldn't run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Cache key: probe version, chip, memory, GPU and OS build.
pub fn cache_key(node: &NodeInfo) -> String {
    let gpu = node.devices.first().map_or("none", |d| d.name.as_str());
    format!(
        "v{PROBE_VERSION}|{}|{}|{gpu}|{}",
        node.cpu.model, node.memory.0, node.os
    )
}

/// Cached results for this node, if any.
pub fn cached(store: &Store, node: &NodeInfo) -> Result<Option<ProbeResults>, ProbeError> {
    match store.latest_probe(&node.name, PROBE_KIND, &cache_key(node))? {
        Some(value) => Ok(Some(serde_json::from_value(value)?)),
        None => Ok(None),
    }
}

/// Saves results in the cache.
pub fn save(store: &mut Store, node: &NodeInfo, results: &ProbeResults) -> Result<(), ProbeError> {
    let value = serde_json::to_value(results)?;
    store.save_probe(&node.name, PROBE_KIND, &cache_key(node), &value)?;
    Ok(())
}

/// Runs every probe that works on this machine. Blocking; call from a blocking thread.
pub fn run_all(
    node: &NodeInfo,
    paths: &Paths,
    sizes: ProbeSizes,
    is_thorough: bool,
) -> ProbeResults {
    let start = Instant::now();
    let mut results = ProbeResults {
        is_thorough,
        ..ProbeResults::default()
    };
    let threads = (node.cpu.performance_cores + node.cpu.efficiency_cores).max(1) as usize;
    let cpu = cpu::copy_bandwidth_gbps(sizes.bandwidth_bytes, threads, sizes.iterations);
    results.cpu_bandwidth_gbps = Some(cpu);
    results.warnings.extend(plausible::check_bandwidth(
        "CPU bandwidth",
        &node.cpu.model,
        cpu,
        0.2,
    ));
    gpu_probes(node, sizes, &mut results);
    ssd_probe(node, paths, sizes, &mut results);
    results.duration_ms = start.elapsed().as_secs_f64() * 1000.0;
    results
}

#[cfg(target_os = "macos")]
fn gpu_probes(node: &NodeInfo, sizes: ProbeSizes, results: &mut ProbeResults) {
    let Some(gpu) = metal::Gpu::system_default() else {
        results
            .warnings
            .push("no Metal GPU found; GPU probes skipped".to_owned());
        return;
    };
    let chip = node
        .devices
        .first()
        .map_or(node.cpu.model.clone(), |d| d.name.clone());
    match metal::copy_bandwidth_gbps(&gpu, sizes.bandwidth_bytes, sizes.iterations) {
        Ok(gbps) => {
            results.gpu_bandwidth_gbps = Some(gbps);
            results.warnings.extend(plausible::check_bandwidth(
                "GPU bandwidth",
                &chip,
                gbps,
                0.5,
            ));
        }
        Err(e) => results
            .warnings
            .push(format!("GPU bandwidth probe failed: {e}")),
    }
    match metal::matmul_tflops(&gpu, sizes.matmul_n, sizes.iterations) {
        Ok(tflops) => {
            results.gpu_fp16_tflops = Some(tflops);
            results.warnings.extend(plausible::check_range(
                "GPU FP16 matmul",
                tflops,
                0.5,
                200.0,
                "TFLOPS",
            ));
        }
        Err(e) => results
            .warnings
            .push(format!("GPU matmul probe failed: {e}")),
    }
}

#[cfg(not(target_os = "macos"))]
fn gpu_probes(_node: &NodeInfo, _sizes: ProbeSizes, results: &mut ProbeResults) {
    results
        .warnings
        .push("GPU probes on this OS arrive in phase 3".to_owned());
}

fn ssd_probe(node: &NodeInfo, paths: &Paths, sizes: ProbeSizes, results: &mut ProbeResults) {
    // Leave room: never fill the user's disk for a probe.
    let free = node.storage.as_ref().map_or(0, |s| s.free.0);
    if free < sizes.ssd_bytes.saturating_mul(4) {
        results
            .warnings
            .push("not enough free disk for the SSD probe; skipped".to_owned());
        return;
    }
    let path = paths.scratch().join("ssd-probe.bin");
    match ssd::measure(&path, sizes.ssd_bytes, sizes.ssd_random) {
        Ok(ssd) => {
            results.ssd_seq_read_gbps = Some(ssd.seq_read_gbps);
            results.ssd_random_read_gbps = Some(ssd.random_read_gbps);
            results.warnings.extend(plausible::check_range(
                "SSD sequential read",
                ssd.seq_read_gbps,
                0.05,
                20.0,
                "GB/s",
            ));
        }
        Err(e) => results.warnings.push(format!("SSD probe failed: {e}")),
    }
}
