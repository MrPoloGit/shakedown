//! Soak/endurance test: holds engine, model, quant, context and concurrency
//! fixed, and repeats the same measurement until a budget (iterations or
//! duration) runs out, watching for a failure or for memory growing too far
//! past the first iteration's peak — a likely leak signal.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::core::units::as_number;
use crate::core::{
    ContextLen, EngineKind, FailureReason, Metrics, Millis, Quant, RunAxes, RunRole, RunSpec,
    RunStatus, SkipReason, Topology,
};
use crate::run::{RunError, Runner};
use crate::store::PlanId;

/// Past this ratio of the first iteration's peak memory, later growth is
/// judged a likely leak rather than noise.
pub const MEMORY_GROWTH_THRESHOLD: f64 = 1.5;

/// Iterations to let pass before memory growth is even checked, so normal
/// warm-up/cache effects on the first couple of iterations aren't mistaken
/// for a leak.
pub const MIN_ITERATIONS_BEFORE_GROWTH_CHECK: usize = 3;

/// Fixes everything about a soak run except how long it keeps going.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoakConfig {
    /// Engine under test.
    pub engine: EngineKind,
    /// Logical model name from the catalogue.
    pub model: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Context length.
    pub context: ContextLen,
    /// Concurrent requests per iteration.
    pub concurrency: u32,
    /// Most iterations to run.
    pub max_iterations: u32,
    /// Most wall-clock time to spend, across all iterations.
    pub max_duration: Duration,
}

impl SoakConfig {
    /// The `RunAxes` shared by every iteration.
    fn axes(&self) -> RunAxes {
        RunAxes {
            engine: self.engine,
            model: self.model.clone(),
            quant: self.quant,
            context: self.context,
            concurrency: self.concurrency,
            topology: Topology::SingleDevice,
        }
    }
}

/// One iteration's outcome.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SoakIteration {
    /// 1-based iteration number.
    pub index: u32,
    /// How long this iteration took, including setup and teardown.
    #[serde(rename = "elapsed_ms", serialize_with = "as_number::millis")]
    pub elapsed: Millis,
    /// How the run ended.
    pub status: RunStatus,
    /// Measured results, when the run finished with results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
}

/// Why the soak run stopped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "stop")]
pub enum SoakStopReason {
    /// An iteration failed outright.
    Failed(FailureReason),
    /// An iteration was skipped before it could run.
    Skipped(SkipReason),
    /// Peak memory of a later iteration grew past `MEMORY_GROWTH_THRESHOLD`
    /// times the first iteration's peak.
    MemoryGrowthDetected {
        /// The iteration where growth was seen.
        at_iteration: u32,
        /// Peak memory of the first iteration, in bytes.
        first_bytes: u64,
        /// Peak memory of the iteration where growth was seen, in bytes.
        latest_bytes: u64,
        /// `latest_bytes / first_bytes`.
        ratio: f64,
    },
    /// The iteration budget ran out without a failure or growth.
    ReachedMaxIterations,
    /// The duration budget ran out without a failure or growth.
    ReachedMaxDuration,
}

/// Full result of a soak run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SoakResult {
    /// Engine under test.
    pub engine: EngineKind,
    /// Model under test.
    pub model: String,
    /// Quantization under test.
    pub quant: Quant,
    /// Context length under test.
    pub context: ContextLen,
    /// Concurrency under test.
    pub concurrency: u32,
    /// Every iteration run, in order.
    pub iterations: Vec<SoakIteration>,
    /// Why the soak run stopped.
    pub stopped: SoakStopReason,
}

/// The one run spec every iteration reuses. Its axes are identical each
/// time, so its `RunId` is too; callers must requeue it before each run.
pub fn build_spec(config: &SoakConfig) -> RunSpec {
    RunSpec::new(config.axes(), RunRole::Baseline)
}

/// Returns `MemoryGrowthDetected` when `latest_bytes` has grown to at least
/// `MEMORY_GROWTH_THRESHOLD` times `first_bytes`, once enough iterations have
/// run for the comparison to mean anything. `at_iteration` is the 1-based
/// number of the iteration that produced `latest_bytes`.
pub fn detect_memory_growth(
    first_bytes: u64,
    latest_bytes: u64,
    at_iteration: usize,
) -> Option<SoakStopReason> {
    if first_bytes == 0 || at_iteration < MIN_ITERATIONS_BEFORE_GROWTH_CHECK {
        return None;
    }
    let ratio = latest_bytes as f64 / first_bytes as f64;
    (ratio >= MEMORY_GROWTH_THRESHOLD).then_some(SoakStopReason::MemoryGrowthDetected {
        at_iteration: at_iteration as u32,
        first_bytes,
        latest_bytes,
        ratio,
    })
}

/// Peak memory for the growth check: per-process when measured, else the
/// first system-wide sample.
fn peak_bytes(metrics: Option<&Metrics>) -> Option<u64> {
    let m = metrics?;
    m.peak_process_memory
        .map(|b| b.0)
        .or_else(|| m.peak_memory.first().map(|b| b.0))
}

/// Runs the same measurement repeatedly, stopping at the first failure or
/// skip, at detected memory growth, or when either budget runs out. `plan`
/// must already have `build_spec(config)` saved into it.
pub async fn run_soak(
    runner: &mut Runner<'_>,
    plan: PlanId,
    config: &SoakConfig,
) -> Result<SoakResult, RunError> {
    let spec = build_spec(config);
    let started = Instant::now();
    let mut iterations = Vec::new();
    let mut first_peak_bytes: Option<u64> = None;
    let mut stopped = SoakStopReason::ReachedMaxIterations;

    for i in 0..config.max_iterations {
        if started.elapsed() >= config.max_duration {
            stopped = SoakStopReason::ReachedMaxDuration;
            break;
        }
        runner.requeue_if_finished(&spec.id)?;
        let iteration_started = Instant::now();
        let (status, metrics) = runner
            .run_single(
                plan,
                &spec,
                (i + 1) as usize,
                config.max_iterations as usize,
                None,
            )
            .await?;
        let elapsed = Millis::from_secs(iteration_started.elapsed().as_secs_f64());

        let mut stop_here = match &status {
            RunStatus::Failed(reason) => Some(SoakStopReason::Failed(reason.clone())),
            RunStatus::Skipped(reason) => Some(SoakStopReason::Skipped(reason.clone())),
            _ => None,
        };

        if let Some(bytes) = peak_bytes(metrics.as_ref())
            && stop_here.is_none()
            && status == RunStatus::Done
        {
            match first_peak_bytes {
                None => first_peak_bytes = Some(bytes),
                Some(first) => stop_here = detect_memory_growth(first, bytes, (i + 1) as usize),
            }
        }

        iterations.push(SoakIteration {
            index: i + 1,
            elapsed,
            status,
            metrics,
        });

        if let Some(reason) = stop_here {
            stopped = reason;
            break;
        }
    }

    Ok(SoakResult {
        engine: config.engine,
        model: config.model.clone(),
        quant: config.quant,
        context: config.context,
        concurrency: config.concurrency,
        iterations,
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Bytes;

    fn config() -> SoakConfig {
        SoakConfig {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            concurrency: 1,
            max_iterations: 10,
            max_duration: Duration::from_secs(600),
        }
    }

    #[test]
    fn build_spec_is_identical_every_iteration() {
        let a = build_spec(&config());
        let b = build_spec(&config());
        assert_eq!(a.id, b.id);
        assert_eq!(a.axes, b.axes);
        assert_eq!(a.axes.concurrency, 1);
        assert_eq!(a.axes.topology, Topology::SingleDevice);
    }

    #[test]
    fn no_growth_flagged_before_minimum_iterations() {
        assert_eq!(detect_memory_growth(1_000, 10_000, 1), None);
        assert_eq!(detect_memory_growth(1_000, 10_000, 2), None);
    }

    #[test]
    fn no_growth_flagged_below_threshold() {
        assert_eq!(detect_memory_growth(1_000, 1_499, 5), None);
        assert_eq!(detect_memory_growth(1_000, 1_000, 5), None);
    }

    #[test]
    fn growth_flagged_at_or_past_threshold() {
        assert_eq!(
            detect_memory_growth(1_000, 1_500, 4),
            Some(SoakStopReason::MemoryGrowthDetected {
                at_iteration: 4,
                first_bytes: 1_000,
                latest_bytes: 1_500,
                ratio: 1.5,
            })
        );
    }

    #[test]
    fn zero_first_peak_never_flags_growth() {
        assert_eq!(detect_memory_growth(0, 5_000, 10), None);
    }

    #[test]
    fn peak_bytes_prefers_process_then_system_wide() {
        let process = Metrics {
            peak_process_memory: Some(Bytes(7)),
            peak_memory: vec![Bytes(9)],
            ..Default::default()
        };
        assert_eq!(peak_bytes(Some(&process)), Some(7));
        let system = Metrics {
            peak_memory: vec![Bytes(9), Bytes(11)],
            ..Default::default()
        };
        assert_eq!(peak_bytes(Some(&system)), Some(9));
        assert_eq!(peak_bytes(None), None);
    }

    #[test]
    fn soak_result_json_names_elapsed_in_millis_and_tags_stop() {
        let result = SoakResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            concurrency: 1,
            iterations: vec![SoakIteration {
                index: 1,
                elapsed: Millis(1500.0),
                status: RunStatus::Done,
                metrics: None,
            }],
            stopped: SoakStopReason::ReachedMaxIterations,
        };
        let json: serde_json::Value = serde_json::to_value(&result).unwrap();
        assert_eq!(json["iterations"][0]["elapsed_ms"], 1500.0);
        assert_eq!(json["stopped"]["stop"], "reached-max-iterations");
    }
}
