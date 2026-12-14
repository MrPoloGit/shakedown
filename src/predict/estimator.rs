//! Plan estimates from predictions instead of fixed guesses.

use crate::core::{Bytes, Millis, RunSpec};
use crate::models::ModelEntry;
use crate::plan::{DownloadKey, Estimator};
use crate::predict::{Calibration, Hardware, predict};

/// Estimates from probes (or assumed hardware) and the current calibration.
#[derive(Debug, Clone)]
pub struct PredictingEstimator {
    /// Hardware figures.
    pub hardware: Hardware,
    /// Engine efficiency factors.
    pub calibration: Calibration,
    /// Assumed download speed; not probed.
    pub download_bytes_per_s: f64,
    /// True when `hardware` came from probes rather than assumptions.
    pub is_probed: bool,
}

impl Estimator for PredictingEstimator {
    fn download_size(&self, model: &ModelEntry, key: &DownloadKey) -> Bytes {
        model.weights(key.format, key.quant)
    }

    fn download_time(&self, size: Bytes) -> Millis {
        Millis::from_secs(size.0 as f64 / self.download_bytes_per_s)
    }

    fn run_time(&self, model: &ModelEntry, run: &RunSpec) -> Millis {
        let weights = model.weights(run.format, run.axes.quant);
        predict(model, &run.axes, weights, &self.hardware, &self.calibration).run_time
    }

    fn is_measured(&self) -> bool {
        self.is_probed
    }
}
