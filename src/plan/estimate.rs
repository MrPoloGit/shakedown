//! Size and time estimates for planning. The dummy estimator is the fallback;
//! `predict::PredictingEstimator` uses probes and calibration.

use crate::core::{Bytes, Millis, ModelFormat, Quant, RunSpec};
use crate::models::ModelEntry;
use serde::Serialize;

/// One file set to download: a model in one format and quantization.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct DownloadKey {
    /// Logical model name.
    pub model: String,
    /// Weight format.
    pub format: ModelFormat,
    /// Quantization.
    pub quant: Quant,
}

impl DownloadKey {
    /// The download a run needs.
    pub fn for_run(run: &RunSpec) -> Self {
        DownloadKey {
            model: run.axes.model.clone(),
            format: run.format,
            quant: run.axes.quant,
        }
    }
}

/// Estimates the cost of downloads and runs.
pub trait Estimator {
    /// Bytes to download for this model, format and quantization.
    fn download_size(&self, model: &ModelEntry, key: &DownloadKey) -> Bytes;
    /// Time to download that many bytes.
    fn download_time(&self, size: Bytes) -> Millis;
    /// Time for one run: load, warmup, measured repeats, sanity check, teardown.
    fn run_time(&self, model: &ModelEntry, run: &RunSpec) -> Millis;
    /// True when estimates come from measured probes rather than fixed guesses.
    fn is_measured(&self) -> bool {
        false
    }
}

/// Fixed-rate guesses. Clearly labelled as dummy in all output.
#[derive(Debug, Clone)]
pub struct DummyEstimator {
    /// Assumed download speed.
    pub download_bytes_per_s: f64,
    /// Assumed model load speed from disk.
    pub load_bytes_per_s: f64,
    /// Fixed per-run cost: warmup, three measured repeats, sanity check.
    pub per_run: Millis,
}

impl Default for DummyEstimator {
    fn default() -> Self {
        DummyEstimator {
            download_bytes_per_s: 100e6,
            load_bytes_per_s: 2e9,
            per_run: Millis::from_secs(45.0),
        }
    }
}

impl Estimator for DummyEstimator {
    fn download_size(&self, model: &ModelEntry, key: &DownloadKey) -> Bytes {
        model.weights(key.format, key.quant)
    }

    fn download_time(&self, size: Bytes) -> Millis {
        Millis::from_secs(size.0 as f64 / self.download_bytes_per_s)
    }

    fn run_time(&self, model: &ModelEntry, run: &RunSpec) -> Millis {
        let load = model.weight_size(run.axes.quant).0 as f64 / self.load_bytes_per_s;
        // Longer contexts and more users make each repeat slower; rough linear guess.
        let context = 5.0 * f64::from(run.axes.context.0) / 4096.0;
        let users = 5.0 * f64::from(run.axes.concurrency);
        self.per_run + Millis::from_secs(load + context + users)
    }
}
