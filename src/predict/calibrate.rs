//! Engine efficiency factors and how measured runs correct them.

use serde::{Deserialize, Serialize};

/// Fraction of measured hardware speed an engine achieves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// Generation: achieved fraction of memory bandwidth.
    pub gen_efficiency: f64,
    /// Prompt processing: achieved fraction of matmul throughput.
    pub prompt_efficiency: f64,
    /// Measured runs folded in so far.
    pub samples: u32,
}

impl Default for Calibration {
    /// Starting guesses for llama.cpp on Metal, before any run is measured.
    fn default() -> Self {
        Calibration {
            gen_efficiency: 0.7,
            prompt_efficiency: 0.5,
            samples: 0,
        }
    }
}

/// Factors stay inside this range, so one odd run can't wreck later predictions.
const BOUNDS: (f64, f64) = (0.05, 1.5);

impl Calibration {
    /// Folds in one measured run. Each factor moves by the ratio of measured to
    /// predicted speed, averaged geometrically over all samples so far.
    pub fn update(
        &self,
        measured_gen: f64,
        predicted_gen: f64,
        measured_prompt: f64,
        predicted_prompt: f64,
    ) -> Calibration {
        let n = f64::from(self.samples);
        let blend = |factor: f64, measured: f64, predicted: f64| {
            if !(measured > 0.0 && predicted > 0.0) {
                return factor.ln();
            }
            let corrected = factor * measured / predicted;
            // Geometric running mean: equal weight to every measured run.
            (factor.ln() * n + corrected.ln()) / (n + 1.0)
        };
        let gen_rate = blend(self.gen_efficiency, measured_gen, predicted_gen).exp();
        let prompt = blend(self.prompt_efficiency, measured_prompt, predicted_prompt).exp();
        let fix = |v: f64, old: f64| {
            if v.is_finite() {
                v.clamp(BOUNDS.0, BOUNDS.1)
            } else {
                old
            }
        };
        Calibration {
            gen_efficiency: fix(gen_rate, self.gen_efficiency),
            prompt_efficiency: fix(prompt, self.prompt_efficiency),
            samples: self.samples + 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_sample_matches_the_measurement_exactly() {
        let c = Calibration::default().update(14.0, 20.0, 100.0, 100.0);
        assert!((c.gen_efficiency - 0.7 * 0.7).abs() < 1e-9, "{c:?}");
        assert!((c.prompt_efficiency - 0.5).abs() < 1e-9);
        assert_eq!(c.samples, 1);
    }

    #[test]
    fn predictions_get_closer_after_each_run() {
        // True efficiency 0.45; predictions scale linearly with the factor.
        let truth = 0.45;
        let mut c = Calibration::default();
        let mut last_error = f64::INFINITY;
        for _ in 0..5 {
            let predicted = 100.0 * c.gen_efficiency;
            let measured = 100.0 * truth;
            let error = (predicted - measured).abs();
            assert!(error <= last_error + 1e-9);
            last_error = error;
            c = c.update(measured, predicted, 1.0, 1.0);
        }
        assert!(last_error < 1e-6 || (c.gen_efficiency - truth).abs() < 1e-6);
    }

    #[test]
    fn junk_measurements_are_ignored() {
        let c = Calibration::default().update(0.0, 20.0, f64::NAN, 10.0);
        assert_eq!(c.gen_efficiency, 0.7);
        assert_eq!(c.prompt_efficiency, 0.5);
    }
}
