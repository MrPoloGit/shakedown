//! Quant/KV-cache-type sweep: for one engine, model, context and concurrency,
//! tries every weight quantization the catalogue has a source for, and —
//! llama.cpp only — every KV-cache quantization, comparing speed and memory.

use serde::{Deserialize, Serialize};

use crate::core::{
    ContextLen, EngineKind, Metrics, Quant, RunAxes, RunRole, RunSpec, RunStatus, Topology,
};
use crate::engines::KvCacheType;
use crate::models::{Catalog, ModelsError};
use crate::run::{RunError, Runner};
use crate::store::PlanId;

/// Fixes engine, model, context and concurrency for a sweep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweepConfig {
    /// Engine under test.
    pub engine: EngineKind,
    /// Logical model name from the catalogue.
    pub model: String,
    /// Context length.
    pub context: ContextLen,
    /// Concurrent requests per run.
    pub concurrency: u32,
}

impl SweepConfig {
    /// The `RunAxes` for one weight quantization.
    fn axes(&self, quant: Quant) -> RunAxes {
        RunAxes {
            engine: self.engine,
            model: self.model.clone(),
            quant,
            context: self.context,
            concurrency: self.concurrency,
            topology: Topology::SingleDevice,
        }
    }
}

/// One weight quantization tried in the quant sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantSweepRun {
    /// Weight quantization under test.
    pub quant: Quant,
    /// How the run ended.
    pub status: RunStatus,
    /// Measured results, when the run finished with results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
}

/// One KV-cache type tried in the KV-cache-type sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvCacheSweepRun {
    /// KV-cache type under test.
    pub kv_cache_type: KvCacheType,
    /// How the run ended.
    pub status: RunStatus,
    /// Measured results, when the run finished with results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
}

/// Full result of a sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepResult {
    /// Engine under test.
    pub engine: EngineKind,
    /// Model under test.
    pub model: String,
    /// Context length under test.
    pub context: ContextLen,
    /// Concurrency under test.
    pub concurrency: u32,
    /// The quant held fixed during the KV-cache-type sweep; `None` if that
    /// sweep didn't run (not llama.cpp, or no source for any quant).
    pub kv_cache_sweep_quant: Option<Quant>,
    /// Every quant tried, smallest first.
    pub quant_runs: Vec<QuantSweepRun>,
    /// Every KV-cache type tried, in `KvCacheType::ALL` order.
    pub kv_cache_runs: Vec<KvCacheSweepRun>,
}

/// Quants this model has a download source for on the engine's format,
/// in `Quant::ALL` order.
fn available_quants(
    catalog: &Catalog,
    engine: EngineKind,
    model: &str,
) -> Result<Vec<Quant>, ModelsError> {
    let entry = catalog.model(model)?;
    let format = engine.format();
    Ok(Quant::ALL
        .into_iter()
        .filter(|q| entry.source(format, *q).is_some())
        .collect())
}

/// One `RunSpec` per quant the catalogue has a source for.
pub fn build_quant_specs(
    catalog: &Catalog,
    config: &SweepConfig,
) -> Result<Vec<RunSpec>, ModelsError> {
    Ok(available_quants(catalog, config.engine, &config.model)?
        .into_iter()
        .map(|q| RunSpec::new(config.axes(q), RunRole::Baseline))
        .collect())
}

/// The one spec every KV-cache-type rung reuses. Its axes don't include the
/// KV-cache type, so its `RunId` is the same every time and callers must
/// requeue it before each rung. `None` unless the engine is llama.cpp and some
/// quant has a source; prefers `Quant::Bits4`, else the first available quant.
pub fn build_kv_cache_spec(
    catalog: &Catalog,
    config: &SweepConfig,
) -> Result<Option<RunSpec>, ModelsError> {
    if config.engine != EngineKind::LlamaCpp {
        return Ok(None);
    }
    let quants = available_quants(catalog, config.engine, &config.model)?;
    let quant = quants
        .iter()
        .find(|q| **q == Quant::Bits4)
        .or_else(|| quants.first())
        .copied();
    Ok(quant.map(|q| RunSpec::new(config.axes(q), RunRole::Baseline)))
}

/// Runs every quant spec, then (if given) every KV-cache type against
/// `kv_cache_spec`. Failed runs are recorded as data, not treated as errors.
/// `plan` must already have every spec from `quant_specs` and `kv_cache_spec`
/// saved into it.
pub async fn run_sweep(
    runner: &mut Runner<'_>,
    plan: PlanId,
    config: &SweepConfig,
    quant_specs: &[RunSpec],
    kv_cache_spec: Option<&RunSpec>,
) -> Result<SweepResult, RunError> {
    let total = quant_specs.len();
    let mut quant_runs = Vec::with_capacity(total);
    for (index, spec) in quant_specs.iter().enumerate() {
        let (status, metrics) = runner
            .run_single(plan, spec, index + 1, total, None)
            .await?;
        quant_runs.push(QuantSweepRun {
            quant: spec.axes.quant,
            status,
            metrics,
        });
    }

    let mut kv_cache_runs = Vec::new();
    if let Some(spec) = kv_cache_spec {
        let total = KvCacheType::ALL.len();
        for (index, kv_cache_type) in KvCacheType::ALL.into_iter().enumerate() {
            runner.requeue_if_finished(&spec.id)?;
            let (status, metrics) = runner
                .run_single(plan, spec, index + 1, total, Some(kv_cache_type))
                .await?;
            kv_cache_runs.push(KvCacheSweepRun {
                kv_cache_type,
                status,
                metrics,
            });
        }
    }

    Ok(SweepResult {
        engine: config.engine,
        model: config.model.clone(),
        context: config.context,
        concurrency: config.concurrency,
        kv_cache_sweep_quant: kv_cache_spec.map(|spec| spec.axes.quant),
        quant_runs,
        kv_cache_runs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(engine: EngineKind, model: &str) -> SweepConfig {
        SweepConfig {
            engine,
            model: model.into(),
            context: ContextLen(8192),
            concurrency: 1,
        }
    }

    #[test]
    fn quant_specs_only_cover_quants_with_a_source_for_the_engine_format() {
        let catalog = Catalog::builtin().unwrap();
        // qwen3-8b has GGUF at 4/8/16bit but MLX only at 4bit.
        let mlx = build_quant_specs(&catalog, &config(EngineKind::Mlx, "qwen3-8b")).unwrap();
        let quants: Vec<_> = mlx.iter().map(|s| s.axes.quant).collect();
        assert_eq!(quants, vec![Quant::Bits4]);

        let gguf = build_quant_specs(&catalog, &config(EngineKind::LlamaCpp, "qwen3-8b")).unwrap();
        let quants: Vec<_> = gguf.iter().map(|s| s.axes.quant).collect();
        assert_eq!(quants, Quant::ALL.to_vec());
    }

    #[test]
    fn kv_cache_spec_is_none_for_engines_without_a_kv_cache_flag() {
        let catalog = Catalog::builtin().unwrap();
        let spec = build_kv_cache_spec(&catalog, &config(EngineKind::Mlx, "qwen3-8b")).unwrap();
        assert!(spec.is_none());
    }

    #[test]
    fn kv_cache_spec_for_llama_cpp_holds_quant_at_4bit_when_available() {
        let catalog = Catalog::builtin().unwrap();
        let spec = build_kv_cache_spec(&catalog, &config(EngineKind::LlamaCpp, "qwen3-8b"))
            .unwrap()
            .expect("llama.cpp with a 4bit GGUF source should sweep KV caches");
        assert_eq!(spec.axes.quant, Quant::Bits4);
        assert_eq!(spec.axes.engine, EngineKind::LlamaCpp);
        assert_eq!(spec.axes.model, "qwen3-8b");
    }

    #[test]
    fn kv_cache_type_serializes_as_its_flag_value() {
        for kv in KvCacheType::ALL {
            let json = serde_json::to_string(&kv).unwrap();
            assert_eq!(json, format!("\"{}\"", kv.as_str()));
            let back: KvCacheType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, kv);
        }
        assert_eq!(serde_json::to_string(&KvCacheType::F16).unwrap(), "\"f16\"");
        assert_eq!(
            serde_json::to_string(&KvCacheType::Q8_0).unwrap(),
            "\"q8_0\""
        );
        assert_eq!(
            serde_json::to_string(&KvCacheType::Q4_0).unwrap(),
            "\"q4_0\""
        );
    }

    #[test]
    fn sweep_result_json_names_kv_cache_types_and_round_trips() {
        let result = SweepResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            context: ContextLen(8192),
            concurrency: 1,
            kv_cache_sweep_quant: Some(Quant::Bits4),
            quant_runs: vec![QuantSweepRun {
                quant: Quant::Bits4,
                status: RunStatus::Done,
                metrics: None,
            }],
            kv_cache_runs: vec![KvCacheSweepRun {
                kv_cache_type: KvCacheType::Q8_0,
                status: RunStatus::Done,
                metrics: None,
            }],
        };
        let json: serde_json::Value = serde_json::to_value(&result).unwrap();
        assert_eq!(json["kv_cache_runs"][0]["kv_cache_type"], "q8_0");
        let back: SweepResult = serde_json::from_value(json).unwrap();
        assert_eq!(back, result);
    }
}
