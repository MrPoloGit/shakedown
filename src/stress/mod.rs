//! Burst/concurrency stress test: holds engine, model, quant and context fixed,
//! escalates concurrency geometrically, and stops at the first hard failure or
//! once per-request throughput degrades too far below the concurrency=1
//! baseline for it to be worth going further.

use serde::{Deserialize, Serialize};

use crate::core::{
    ContextLen, EngineKind, FailureReason, Metrics, Quant, RunAxes, RunRole, RunSpec, RunStatus,
    SkipReason, Topology,
};
use crate::run::{RunError, Runner};
use crate::store::PlanId;

/// Concurrency levels tried, in order, until one fails, degrades, or the
/// ladder runs out.
pub const CONCURRENCY_LADDER: &[u32] = &[1, 2, 4, 8, 16, 32, 64, 128];

/// Below this fraction of the concurrency=1 baseline's per-request generation
/// speed, more concurrency is judged to hurt more than it helps.
pub const DEGRADE_THRESHOLD: f64 = 0.5;

/// Fixes everything but concurrency for a stress run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StressConfig {
    /// Engine under test.
    pub engine: EngineKind,
    /// Logical model name from the catalogue.
    pub model: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Context length.
    pub context: ContextLen,
}

impl StressConfig {
    /// The `RunAxes` for one rung of the ladder.
    fn axes(&self, concurrency: u32) -> RunAxes {
        RunAxes {
            engine: self.engine,
            model: self.model.clone(),
            quant: self.quant,
            context: self.context,
            concurrency,
            topology: Topology::SingleDevice,
        }
    }
}

/// One concurrency level's outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StressLevel {
    /// Concurrent requests at this level.
    pub concurrency: u32,
    /// How the run ended.
    pub status: RunStatus,
    /// Measured results, when the run finished with results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
}

/// Why the ladder stopped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum StressStopReason {
    /// A level failed outright.
    Failed(FailureReason),
    /// A level was skipped before it could run (e.g. predicted not to fit).
    Skipped(SkipReason),
    /// Per-request generation speed fell under `DEGRADE_THRESHOLD` of the
    /// concurrency=1 baseline.
    ThroughputDegraded {
        /// The concurrency level where it was first seen.
        at_concurrency: u32,
        /// Measured speed as a fraction of the baseline.
        ratio: f64,
    },
    /// Every rung of the ladder completed without failing or degrading.
    ReachedTopOfLadder,
}

/// Full result of a stress run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StressResult {
    /// Engine under test.
    pub engine: EngineKind,
    /// Model under test.
    pub model: String,
    /// Quantization under test.
    pub quant: Quant,
    /// Context length under test.
    pub context: ContextLen,
    /// Every level tried, in order.
    pub levels: Vec<StressLevel>,
    /// The highest concurrency that completed without failing or degrading;
    /// `None` if even concurrency=1 failed or was skipped.
    pub saturation_point: Option<u32>,
    /// Why the ladder stopped.
    pub stopped: StressStopReason,
}

/// Builds the full candidate ladder of run specs for `config`, in ascending
/// concurrency order. Callers save these into a plan (e.g. via
/// `Store::save_plan`) before driving them one at a time with `run_stress`,
/// so interrupted stress runs get cleaned up the same way any other
/// interrupted run does.
pub fn build_ladder_specs(config: &StressConfig) -> Vec<RunSpec> {
    CONCURRENCY_LADDER
        .iter()
        .map(|&concurrency| RunSpec::new(config.axes(concurrency), RunRole::Baseline))
        .collect()
}

/// Runs the escalating-concurrency ladder, stopping at the first failure,
/// skip, or throughput degradation. `plan` must already have every spec from
/// `build_ladder_specs(config)` saved into it.
pub async fn run_stress(
    runner: &mut Runner<'_>,
    plan: PlanId,
    config: &StressConfig,
) -> Result<StressResult, RunError> {
    let specs = build_ladder_specs(config);
    let total = specs.len();
    let mut levels = Vec::with_capacity(total);
    let mut baseline_gen_tokens_per_s: Option<f64> = None;
    let mut saturation_point: Option<u32> = None;
    let mut stopped = StressStopReason::ReachedTopOfLadder;

    for (index, spec) in specs.iter().enumerate() {
        let concurrency = spec.axes.concurrency;
        let (status, metrics) = runner
            .run_single(plan, spec, index + 1, total, None)
            .await?;

        let stop_here = match &status {
            RunStatus::Done => {
                let gen_tps = metrics
                    .as_ref()
                    .and_then(|m| m.gen_tokens_per_s)
                    .map(|t| t.0);
                match (gen_tps, baseline_gen_tokens_per_s) {
                    (Some(g), None) => {
                        baseline_gen_tokens_per_s = Some(g);
                        saturation_point = Some(concurrency);
                        None
                    }
                    (Some(g), Some(baseline)) if baseline > 0.0 => {
                        let ratio = g / baseline;
                        if ratio < DEGRADE_THRESHOLD {
                            Some(StressStopReason::ThroughputDegraded {
                                at_concurrency: concurrency,
                                ratio,
                            })
                        } else {
                            saturation_point = Some(concurrency);
                            None
                        }
                    }
                    _ => {
                        saturation_point = Some(concurrency);
                        None
                    }
                }
            }
            RunStatus::Failed(reason) => Some(StressStopReason::Failed(reason.clone())),
            RunStatus::Skipped(reason) => Some(StressStopReason::Skipped(reason.clone())),
            _ => None,
        };

        levels.push(StressLevel {
            concurrency,
            status,
            metrics,
        });

        if let Some(reason) = stop_here {
            stopped = reason;
            break;
        }
    }

    Ok(StressResult {
        engine: config.engine,
        model: config.model.clone(),
        quant: config.quant,
        context: config.context,
        levels,
        saturation_point,
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::units::TokensPerSec;

    fn config() -> StressConfig {
        StressConfig {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
        }
    }

    #[test]
    fn ladder_specs_cover_every_concurrency_in_order_with_fixed_other_axes() {
        let specs = build_ladder_specs(&config());
        assert_eq!(specs.len(), CONCURRENCY_LADDER.len());
        for (spec, &concurrency) in specs.iter().zip(CONCURRENCY_LADDER) {
            assert_eq!(spec.axes.concurrency, concurrency);
            assert_eq!(spec.axes.engine, EngineKind::LlamaCpp);
            assert_eq!(spec.axes.model, "qwen3-8b");
            assert_eq!(spec.axes.quant, Quant::Bits4);
            assert_eq!(spec.axes.context, ContextLen(8192));
            assert_eq!(spec.axes.topology, Topology::SingleDevice);
        }
    }

    #[test]
    fn ladder_specs_have_distinct_ids() {
        let specs = build_ladder_specs(&config());
        let mut ids: Vec<_> = specs.iter().map(|s| s.id.clone()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), specs.len());
    }

    #[test]
    fn stress_result_json_round_trips_through_a_degraded_stop() {
        let result = StressResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            levels: vec![
                StressLevel {
                    concurrency: 1,
                    status: RunStatus::Done,
                    metrics: Some(Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(40.0)),
                        ..Default::default()
                    }),
                },
                StressLevel {
                    concurrency: 2,
                    status: RunStatus::Done,
                    metrics: Some(Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(15.0)),
                        ..Default::default()
                    }),
                },
            ],
            saturation_point: Some(1),
            stopped: StressStopReason::ThroughputDegraded {
                at_concurrency: 2,
                ratio: 0.375,
            },
        };
        let json = serde_json::to_string(&result).unwrap();
        let back: StressResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back, result);
    }
}
