//! Planner invariants over random configs (STYLE.md §8, plan §6.1).

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;

use proptest::prelude::*;
use proptest::sample::subsequence;
use shakedown::config::resolve::{ResolvedDefaults, ResolvedLimits, ResolvedVary};
use shakedown::config::{Filter, Mode, PresetName, ResolvedConfig};
use shakedown::core::{Bytes, ContextLen, EngineKind, Millis, Quant, Topology};
use shakedown::models::Catalog;
use shakedown::plan::{DropReason, DummyEstimator, build_plan, expand, expected_count};

const ENGINES: [EngineKind; 4] = [
    EngineKind::Mlx,
    EngineKind::LlamaCpp,
    EngineKind::Ollama,
    EngineKind::Vllm,
];
const CONTEXTS: [ContextLen; 4] = [
    ContextLen(4096),
    ContextLen(8192),
    ContextLen(16384),
    ContextLen(32768),
];
const CONCURRENCY: [u32; 4] = [1, 2, 4, 8];
const TOPOLOGIES: [Topology; 3] = [
    Topology::SingleDevice,
    Topology::LayerSplit,
    Topology::TensorParallel(2),
];

fn model_names() -> Vec<String> {
    Catalog::builtin()
        .unwrap()
        .models
        .into_iter()
        .map(|m| m.name)
        .collect()
}

/// Up to `max` values from `pool`, never the default, no duplicates (as `resolve` guarantees).
fn extras<T: Clone + PartialEq + std::fmt::Debug + 'static>(
    pool: &[T],
    default: T,
) -> impl Strategy<Value = Vec<T>> + use<T> {
    let rest: Vec<T> = pool.iter().filter(|v| **v != default).cloned().collect();
    let len = rest.len();
    subsequence(rest, 0..=len)
}

fn filter() -> impl Strategy<Value = Filter> {
    (
        proptest::option::of(proptest::sample::select(ENGINES.to_vec())),
        proptest::option::of(proptest::sample::select(model_names())),
        proptest::option::of(proptest::sample::select(Quant::ALL.to_vec())),
        proptest::option::of(proptest::sample::select(CONTEXTS.to_vec())),
        proptest::option::of(proptest::sample::select(CONCURRENCY.to_vec())),
    )
        .prop_map(|(engine, model, quant, context, concurrency)| Filter {
            engine,
            model,
            quant,
            context,
            concurrency,
            topology: None,
        })
        .prop_filter("filters must name an axis", |f| !f.is_empty())
}

fn config() -> impl Strategy<Value = ResolvedConfig> {
    let defaults = (
        subsequence(ENGINES.to_vec(), 1..=4),
        subsequence(model_names(), 1..=4),
        proptest::sample::select(Quant::ALL.to_vec()),
        proptest::sample::select(CONTEXTS.to_vec()),
        proptest::sample::select(CONCURRENCY.to_vec()),
        proptest::sample::select(TOPOLOGIES.to_vec()),
    );
    defaults.prop_flat_map(|(engines, models, quant, context, concurrency, topology)| {
        let defaults = ResolvedDefaults {
            engines,
            models,
            quant,
            context,
            concurrency,
            topology,
        };
        let vary = (
            extras(&Quant::ALL, quant),
            extras(&CONTEXTS, context),
            extras(&CONCURRENCY, concurrency),
            extras(&TOPOLOGIES, topology),
        )
            .prop_map(|(quant, context, concurrency, topology)| ResolvedVary {
                quant,
                context,
                concurrency,
                topology,
            });
        (
            Just(defaults),
            vary,
            proptest::sample::select(Mode::ALL.to_vec()),
            proptest::collection::vec(filter(), 0..3),
            proptest::collection::vec(filter(), 0..2),
            1u64..48 * 60,
            1u64..1000,
        )
            .prop_map(|(defaults, vary, mode, exclude, only, minutes, gb)| {
                ResolvedConfig {
                    schema_version: 1,
                    sources: vec!["proptest".into()],
                    preset: PresetName::Quick,
                    profile: None,
                    hosts: vec![],
                    defaults,
                    vary,
                    mode,
                    exclude,
                    only,
                    limits: ResolvedLimits {
                        time: Millis::from_secs(minutes as f64 * 60.0),
                        disk: Bytes::from_gb(gb as f64),
                        per_run_timeout: Millis::from_secs(600.0),
                    },
                }
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn count_matches_formula(cfg in config()) {
        prop_assert_eq!(expand(&cfg).len(), expected_count(&cfg));
    }

    #[test]
    fn every_run_is_unique(cfg in config()) {
        let runs = expand(&cfg);
        let ids: BTreeSet<_> = runs.iter().map(|r| r.id.clone()).collect();
        prop_assert_eq!(ids.len(), runs.len());
        prop_assert_eq!(runs.iter().filter(|r| r.role.is_baseline()).count(),
            cfg.defaults.engines.len() * cfg.defaults.models.len());
    }

    #[test]
    fn filters_and_trimming_account_for_every_run(cfg in config()) {
        let plan = build_plan(&cfg, &Catalog::builtin().unwrap(), &DummyEstimator::default())
            .unwrap();
        for run in &plan.runs {
            prop_assert!(!cfg.exclude.iter().any(|f| f.matches(&run.spec.axes)));
            prop_assert!(cfg.only.is_empty() || cfg.only.iter().any(|f| f.matches(&run.spec.axes)));
        }
        prop_assert_eq!(
            plan.runs.len() + plan.dropped.len(),
            plan.expanded - plan.excluded - plan.outside_only
        );
        prop_assert!(plan.download_size() <= cfg.limits.disk);
        prop_assert!(plan.total_time() <= cfg.limits.time);
    }

    #[test]
    fn baselines_never_trimmed_before_variations(cfg in config()) {
        let plan = build_plan(&cfg, &Catalog::builtin().unwrap(), &DummyEstimator::default())
            .unwrap();
        let kept_variation = plan.runs.iter().any(|r| !r.spec.role.is_baseline());
        let time_dropped_baseline = plan.dropped.iter()
            .any(|d| d.reason == DropReason::TimeBudget && d.run.spec.role.is_baseline());
        prop_assert!(!(time_dropped_baseline && kept_variation));

        // Once a baseline's download is dropped for disk, no variation-only download may remain.
        let disk_dropped_baseline = plan.dropped.iter()
            .any(|d| d.reason == DropReason::DiskBudget && d.run.spec.role.is_baseline());
        if disk_dropped_baseline {
            let baseline_downloads: BTreeSet<_> = plan.runs.iter()
                .filter(|r| r.spec.role.is_baseline()).map(|r| &r.download).collect();
            let disk_kept_variation_only = plan.runs.iter()
                .any(|r| !baseline_downloads.contains(&r.download));
            let time_dropped_any = plan.dropped.iter().any(|d| d.reason == DropReason::TimeBudget);
            // Time trimming can later remove baselines and orphan a download; that's fine.
            prop_assert!(!disk_kept_variation_only || time_dropped_any);
        }
    }

    #[test]
    fn plans_are_deterministic(cfg in config()) {
        let catalog = Catalog::builtin().unwrap();
        let a = build_plan(&cfg, &catalog, &DummyEstimator::default()).unwrap();
        let b = build_plan(&cfg, &catalog, &DummyEstimator::default()).unwrap();
        prop_assert_eq!(a, b);
    }
}
