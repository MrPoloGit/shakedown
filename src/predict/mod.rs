//! Predicts whether a run fits and how fast it will be, from measured probes.
//! Pure: every number comes from the arguments, and each prediction carries
//! its inputs so `shakedown explain` can show the working.

pub mod calibrate;
pub mod estimator;

use serde::{Deserialize, Serialize};

use crate::core::{Bytes, Millis, RunAxes, TokensPerSec};
use crate::load::workload::{REPEATS, WARMUP_GEN_TOKENS, workloads_for};
use crate::models::ModelEntry;

pub use calibrate::Calibration;
pub use estimator::PredictingEstimator;

/// Fixed engine memory on top of weights and KV cache (compute buffers, context).
pub const BASE_OVERHEAD: Bytes = Bytes(512 << 20);
/// Extra overhead as a fraction of weight size.
pub const OVERHEAD_FRACTION: f64 = 0.02;
/// Runs predicted to need more than this multiple of the limit are skipped;
/// between 1.0 and this, they run and may fail for memory.
pub const SKIP_ABOVE: f64 = 1.1;
/// Per-run cost outside the workloads: engine start/stop, cleanup checks.
const FIXED_RUN_SECS: f64 = 15.0;

/// What the hardware can do, from discovery and probes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Hardware {
    /// Memory one model may use (the GPU wired limit on a Mac).
    pub memory_limit: Bytes,
    /// Measured memory bandwidth the engine reads weights at, GB/s.
    pub bandwidth_gbps: f64,
    /// Measured FP16 matmul throughput, TFLOPS.
    pub fp16_tflops: f64,
    /// Measured sequential SSD read, GB/s, for cold load time.
    pub ssd_read_gbps: f64,
}

impl Hardware {
    /// Middle-of-the-road guesses for when probes haven't run yet.
    pub fn assumed(memory_limit: Bytes) -> Hardware {
        Hardware {
            memory_limit,
            bandwidth_gbps: 100.0,
            fp16_tflops: 3.0,
            ssd_read_gbps: 2.0,
        }
    }
}

/// Whether a run fits, with the parts that make up its memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    /// Model weights.
    pub weights: Bytes,
    /// KV cache for every slot at full context.
    pub kv_cache: Bytes,
    /// Engine overhead.
    pub overhead: Bytes,
    /// Sum of the above.
    pub total: Bytes,
    /// Memory available.
    pub limit: Bytes,
    /// `total / limit`.
    pub ratio: f64,
}

impl Fit {
    /// Predicted to fit.
    pub fn fits(&self) -> bool {
        self.ratio <= 1.0
    }

    /// So far over the limit that running it would be pointless.
    pub fn is_hopeless(&self) -> bool {
        self.ratio > SKIP_ABOVE
    }

    /// One line saying what doesn't fit and why.
    pub fn explain(&self) -> String {
        format!(
            "needs {} (weights {} + KV cache {} + overhead {}) against a limit of {} ({:.0}%)",
            self.total.human(),
            self.weights.human(),
            self.kv_cache.human(),
            self.overhead.human(),
            self.limit.human(),
            self.ratio * 100.0
        )
    }
}

/// Inputs a prediction was made from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inputs {
    /// Hardware figures used.
    pub hardware: Hardware,
    /// Engine efficiency factors used.
    pub calibration: Calibration,
    /// Bytes read per generated token: active weights plus KV cache at mean depth.
    pub bytes_per_token: Bytes,
    /// FLOPs per prompt token.
    pub flops_per_token: f64,
}

/// A prediction for one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    /// Memory fit.
    pub fit: Fit,
    /// Generation speed per request.
    pub gen_tokens_per_s: TokensPerSec,
    /// Prompt processing speed.
    pub prompt_tokens_per_s: TokensPerSec,
    /// Cold model load time from SSD.
    pub load_time: Millis,
    /// Whole-run time: load, warmup, repeats and fixed costs.
    pub run_time: Millis,
    /// What this was computed from.
    pub inputs: Inputs,
}

/// Memory fit for a model at a context and concurrency.
pub fn fit(model: &ModelEntry, axes: &RunAxes, weights: Bytes, limit: Bytes) -> Fit {
    let slots = u64::from(axes.concurrency.max(1));
    let kv_cache = Bytes(model.kv_bytes_per_token() * u64::from(axes.context.0) * slots);
    let overhead = Bytes(BASE_OVERHEAD.0 + (weights.0 as f64 * OVERHEAD_FRACTION) as u64);
    let total = Bytes(weights.0 + kv_cache.0 + overhead.0);
    Fit {
        weights,
        kv_cache,
        overhead,
        total,
        limit,
        ratio: total.0 as f64 / limit.0.max(1) as f64,
    }
}

/// Predicts one run. `weights` is the exact file size when known.
pub fn predict(
    model: &ModelEntry,
    axes: &RunAxes,
    weights: Bytes,
    hardware: &Hardware,
    calibration: &Calibration,
) -> Prediction {
    let fit = fit(model, axes, weights, hardware.memory_limit);
    let active_fraction = model.active_params() / model.params_b;
    let workloads = workloads_for(axes.context.0);
    // Generation reads the active weights plus the KV cache so far; use the
    // generation-heavy workload's mean depth.
    let depth = workloads
        .iter()
        .find(|w| w.kind == crate::load::workload::WorkloadKind::GenerationHeavy)
        .map_or(0, |w| w.prompt_tokens + w.gen_tokens / 2);
    let bytes_per_token =
        weights.0 as f64 * active_fraction + (model.kv_bytes_per_token() * u64::from(depth)) as f64;
    let gen_rate =
        hardware.bandwidth_gbps * 1e9 * calibration.gen_efficiency / bytes_per_token.max(1.0);
    let flops_per_token = 2.0 * model.active_params() * 1e9;
    let prompt =
        hardware.fp16_tflops * 1e12 * calibration.prompt_efficiency / flops_per_token.max(1.0);
    let load_secs = weights.0 as f64 / (hardware.ssd_read_gbps.max(0.01) * 1e9);
    let per_stream = gen_rate / concurrency_slowdown(axes.concurrency);
    let mut secs = FIXED_RUN_SECS + load_secs;
    for w in &workloads {
        let request = f64::from(w.prompt_tokens) * f64::from(axes.concurrency) / prompt.max(1e-6)
            + f64::from(w.gen_tokens) / per_stream.max(1e-6);
        let warmup = f64::from(w.prompt_tokens) / prompt.max(1e-6)
            + f64::from(WARMUP_GEN_TOKENS) / gen_rate.max(1e-6);
        secs += warmup + request * f64::from(REPEATS);
    }
    Prediction {
        fit,
        gen_tokens_per_s: TokensPerSec(per_stream),
        prompt_tokens_per_s: TokensPerSec(prompt),
        load_time: Millis::from_secs(load_secs),
        run_time: Millis::from_secs(secs),
        inputs: Inputs {
            hardware: *hardware,
            calibration: calibration.clone(),
            bytes_per_token: Bytes(bytes_per_token as u64),
            flops_per_token,
        },
    }
}

/// How much slower each stream gets with concurrent requests. A rough heuristic
/// until the phase 2 concurrency model; calibration corrects it per engine.
pub fn concurrency_slowdown(concurrency: u32) -> f64 {
    1.0 + 0.15 * f64::from(concurrency.max(1) - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{ContextLen, EngineKind, ModelFormat, Quant, Topology};
    use crate::models::Catalog;

    fn axes(model: &str, context: u32, concurrency: u32) -> RunAxes {
        RunAxes {
            engine: EngineKind::LlamaCpp,
            model: model.into(),
            quant: Quant::Bits4,
            context: ContextLen(context),
            concurrency,
            topology: Topology::SingleDevice,
        }
    }

    fn run(model: &str, context: u32, limit_gib: u64) -> Prediction {
        let catalog = Catalog::builtin().unwrap();
        let entry = catalog.model(model).unwrap();
        let weights = entry.weights(ModelFormat::Gguf, Quant::Bits4);
        let hw = Hardware {
            memory_limit: Bytes(limit_gib << 30),
            bandwidth_gbps: 120.0,
            fp16_tflops: 4.0,
            ssd_read_gbps: 3.0,
        };
        predict(
            entry,
            &axes(model, context, 1),
            weights,
            &hw,
            &Calibration::default(),
        )
    }

    #[test]
    fn eight_b_at_4bit_on_an_m4_is_in_a_sensible_range() {
        let p = run("qwen3-8b", 4096, 21);
        assert!(p.fit.fits(), "{}", p.fit.explain());
        // ~5 GB read per token at ~120 GB/s with typical efficiency: 15-24 tok/s.
        let gen_rate = p.gen_tokens_per_s.0;
        assert!((12.0..=25.0).contains(&gen_rate), "{gen_rate}");
    }

    #[test]
    fn moe_generates_faster_than_its_size_suggests() {
        let dense = run("qwen3-14b", 4096, 64).gen_tokens_per_s.0;
        let moe = run("qwen3-30b-a3b", 4096, 64).gen_tokens_per_s.0;
        assert!(moe > dense, "MoE {moe} vs dense {dense}");
    }

    #[test]
    fn longer_context_needs_more_memory() {
        let short = run("qwen3-8b", 4096, 21).fit;
        let long = run("qwen3-8b", 32768, 21).fit;
        assert!(long.total > short.total);
        assert_eq!(long.weights, short.weights);
    }

    #[test]
    fn too_big_models_are_hopeless_and_say_why() {
        let fit = run("qwen3-30b-a3b", 16384, 10).fit;
        assert!(fit.is_hopeless());
        assert!(fit.explain().contains("KV cache"), "{}", fit.explain());
    }

    #[test]
    fn more_memory_never_makes_a_run_stop_fitting() {
        for limit in 8..64 {
            if run("qwen3-8b", 16384, limit).fit.fits() {
                assert!(run("qwen3-8b", 16384, limit + 1).fit.fits());
            }
        }
    }
}
