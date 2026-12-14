//! Expands a resolved config into an ordered, budget-trimmed run list.
//! Pure logic: no I/O, so every rule is unit- and property-tested.

pub mod estimate;
pub mod expand;
mod trim;

use std::collections::BTreeMap;

use crate::config::ResolvedConfig;
use crate::core::{Bytes, Millis, RunSpec};
use crate::models::{Catalog, ModelEntry, ModelsError};
use serde::Serialize;
use thiserror::Error;

pub use estimate::{DownloadKey, DummyEstimator, Estimator};
pub use expand::{count_formula, expand, expected_count};

/// Errors from planning.
#[derive(Debug, Error)]
pub enum PlanError {
    /// A run names a model the catalogue doesn't know.
    #[error(transparent)]
    Model(#[from] ModelsError),
}

/// A run kept in the plan, with its estimates.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlannedRun {
    /// The run.
    pub spec: RunSpec,
    /// Download it needs.
    pub download: DownloadKey,
    /// Estimated duration.
    #[serde(
        rename = "est_time_ms",
        serialize_with = "crate::core::units::as_number::millis"
    )]
    pub est_time: Millis,
    /// Model parameters in billions, used for ordering.
    #[serde(skip)]
    pub params_b: f64,
}

/// Why a run was dropped while trimming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DropReason {
    /// Its download didn't fit the disk budget.
    DiskBudget,
    /// The plan ran over the time budget.
    TimeBudget,
}

/// A run removed by budget trimming.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DroppedRun {
    /// The run.
    pub run: PlannedRun,
    /// Why it was dropped.
    pub reason: DropReason,
}

/// One download in the plan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Download {
    /// What to download.
    pub key: DownloadKey,
    /// Estimated size.
    #[serde(
        rename = "size_bytes",
        serialize_with = "crate::core::units::as_number::bytes"
    )]
    pub size: Bytes,
    /// Estimated download time.
    #[serde(
        rename = "est_time_ms",
        serialize_with = "crate::core::units::as_number::millis"
    )]
    pub est_time: Millis,
}

/// The result of planning.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Plan {
    /// Count formula written out, e.g. `3 engines × 3 models × (1 + 1) = 18`.
    pub formula: String,
    /// Runs before filters.
    pub expanded: usize,
    /// Runs removed by `exclude`.
    pub excluded: usize,
    /// Runs removed for not matching `only`.
    pub outside_only: usize,
    /// Runs to execute, in order.
    pub runs: Vec<PlannedRun>,
    /// Runs removed to fit the budgets.
    pub dropped: Vec<DroppedRun>,
    /// Downloads the kept runs need.
    pub downloads: Vec<Download>,
}

impl Plan {
    /// Total estimated download size.
    pub fn download_size(&self) -> Bytes {
        self.downloads
            .iter()
            .fold(Bytes(0), |acc, d| acc.saturating_add(d.size))
    }

    /// Total estimated download time.
    pub fn download_time(&self) -> Millis {
        self.downloads.iter().map(|d| d.est_time).sum()
    }

    /// Total estimated run time, excluding downloads.
    pub fn run_time(&self) -> Millis {
        self.runs.iter().map(|r| r.est_time).sum()
    }

    /// Downloads plus runs.
    pub fn total_time(&self) -> Millis {
        self.download_time() + self.run_time()
    }

    /// Number of baseline runs kept.
    pub fn baselines(&self) -> usize {
        self.runs
            .iter()
            .filter(|r| r.spec.role.is_baseline())
            .count()
    }
}

/// Expands, filters, orders and trims. Same config in, same plan out.
pub fn build_plan(
    cfg: &ResolvedConfig,
    catalog: &Catalog,
    estimator: &dyn Estimator,
) -> Result<Plan, PlanError> {
    let all = expand(cfg);
    let expanded = all.len();
    let not_excluded: Vec<RunSpec> = all
        .into_iter()
        .filter(|r| !cfg.exclude.iter().any(|f| f.matches(&r.axes)))
        .collect();
    let excluded = expanded - not_excluded.len();
    let kept: Vec<RunSpec> = not_excluded
        .into_iter()
        .filter(|r| cfg.only.is_empty() || cfg.only.iter().any(|f| f.matches(&r.axes)))
        .collect();
    let outside_only = expanded - excluded - kept.len();

    let mut sizes = BTreeMap::new();
    let mut runs = Vec::with_capacity(kept.len());
    for spec in kept {
        let model = catalog.model(&spec.axes.model)?;
        let download = DownloadKey::for_run(&spec);
        sizes
            .entry(download.clone())
            .or_insert_with(|| estimator.download_size(model, &download));
        runs.push(planned(spec, model, download, estimator));
    }
    order(cfg, &mut runs);

    let budget = trim::Budget {
        time: cfg.limits.time,
        disk: cfg.limits.disk,
    };
    let (runs, dropped) = trim::trim(runs, &sizes, estimator, budget);
    let downloads = trim::downloads_for(&runs, &sizes, estimator);
    Ok(Plan {
        formula: count_formula(cfg),
        expanded,
        excluded,
        outside_only,
        runs,
        dropped,
        downloads,
    })
}

fn planned(
    spec: RunSpec,
    model: &ModelEntry,
    download: DownloadKey,
    estimator: &dyn Estimator,
) -> PlannedRun {
    let est_time = estimator.run_time(model, &spec);
    PlannedRun {
        spec,
        download,
        est_time,
        params_b: model.params_b,
    }
}

/// Baselines first, then smallest model first; ties broken by config order of
/// engines, then by axis values, so the order is fully deterministic.
fn order(cfg: &ResolvedConfig, runs: &mut [PlannedRun]) {
    let engine_rank = |run: &PlannedRun| {
        cfg.defaults
            .engines
            .iter()
            .position(|e| *e == run.spec.axes.engine)
            .unwrap_or(usize::MAX)
    };
    runs.sort_by(|a, b| {
        let (x, y) = (&a.spec.axes, &b.spec.axes);
        (!a.spec.role.is_baseline())
            .cmp(&!b.spec.role.is_baseline())
            .then(a.params_b.total_cmp(&b.params_b))
            .then_with(|| x.model.cmp(&y.model))
            .then_with(|| engine_rank(a).cmp(&engine_rank(b)))
            .then_with(|| x.quant.cmp(&y.quant))
            .then_with(|| x.context.cmp(&y.context))
            .then_with(|| x.concurrency.cmp(&y.concurrency))
            .then_with(|| x.topology.cmp(&y.topology))
    });
}

#[cfg(test)]
mod tests {
    use crate::config::layers::parse_layer;
    use crate::config::{ConfigFile, Mode, PresetName, ResolveInput, resolve};
    use crate::core::{ContextLen, EngineKind};

    use super::*;

    fn resolve_with(cli: ConfigFile) -> ResolvedConfig {
        let input = ResolveInput {
            cli,
            ..Default::default()
        };
        resolve(&input, &Catalog::builtin().unwrap()).unwrap()
    }

    fn resolve_yaml(yaml: &str) -> ResolvedConfig {
        resolve_with(parse_layer("cli", yaml).unwrap().config)
    }

    fn plan(cfg: &ResolvedConfig) -> Plan {
        build_plan(
            cfg,
            &Catalog::builtin().unwrap(),
            &DummyEstimator::default(),
        )
        .unwrap()
    }

    #[test]
    fn counts_match_formula_for_every_preset_profile_and_mode() {
        for preset in PresetName::ALL {
            for profile in [
                None,
                Some("m2-16gb-macbook-air"),
                Some("apple-silicon-32gb"),
            ] {
                let profile = profile.map(str::to_owned);
                for mode in Mode::ALL {
                    let cli = ConfigFile {
                        preset: Some(preset),
                        profile: profile.clone(),
                        mode: Some(mode),
                        ..Default::default()
                    };
                    let cfg = resolve_with(cli);
                    let plan = plan(&cfg);
                    let label = format!("{preset} {profile:?} {mode}");
                    assert_eq!(plan.expanded, expected_count(&cfg), "{label}");
                    assert_eq!(plan.expanded, expand(&cfg).len(), "{label}");
                }
            }
        }
    }

    #[test]
    fn known_counts_for_presets_on_apple_silicon() {
        // 3 engines on the Mac profile; numbers worked out by hand from the presets.
        let cases = [
            (PresetName::Quick, Mode::Defaults, 9),
            (PresetName::Quick, Mode::OneAtATime, 18),
            (PresetName::Quick, Mode::Grid, 18),
            (PresetName::Standard, Mode::Defaults, 18),
            (
                PresetName::Standard,
                Mode::OneAtATime,
                3 * 6 * (1 + 1 + 2 + 2),
            ),
            (PresetName::Standard, Mode::Grid, 3 * 6 * (2 * 3 * 3)),
            (PresetName::Exhaustive, Mode::Defaults, 24),
            (
                PresetName::Exhaustive,
                Mode::OneAtATime,
                3 * 8 * (1 + 1 + 3 + 2),
            ),
            (PresetName::Exhaustive, Mode::Grid, 3 * 8 * (2 * 4 * 3)),
        ];
        for (preset, mode, count) in cases {
            let cfg = resolve_with(ConfigFile {
                preset: Some(preset),
                profile: Some("apple-silicon-32gb".into()),
                mode: Some(mode),
                ..Default::default()
            });
            assert_eq!(expected_count(&cfg), count, "{preset} {mode}");
        }
    }

    #[test]
    fn quick_on_apple_silicon_fits_its_budgets() {
        let cfg = resolve_with(ConfigFile {
            profile: Some("apple-silicon-32gb".into()),
            ..Default::default()
        });
        let plan = plan(&cfg);
        assert_eq!(plan.runs.len(), 18);
        assert!(
            plan.dropped.is_empty(),
            "quick shouldn't need trimming: {:?}",
            plan.dropped
        );
    }

    #[test]
    fn exclude_and_only_filter_runs() {
        let cfg = resolve_yaml(
            "defaults: {engines: [mlx, llama.cpp]}\nexclude: [{engine: mlx, context: 16k}]\n\
             only: [{model: qwen3-8b}, {model: qwen3-1.7b}]",
        );
        let plan = plan(&cfg);
        assert_eq!(plan.expanded, 12);
        assert_eq!(plan.excluded, 3);
        assert_eq!(plan.outside_only, 3);
        assert_eq!(plan.runs.len(), 6);
        assert!(
            plan.runs
                .iter()
                .all(|r| r.spec.axes.model != "qwen3-30b-a3b")
        );
        assert!(
            !plan
                .runs
                .iter()
                .any(|r| r.spec.axes.engine == EngineKind::Mlx && r.spec.axes.context.0 == 16384)
        );
    }

    #[test]
    fn baselines_come_first_then_smallest_model() {
        let plan = plan(&resolve_yaml("defaults: {engines: [mlx, llama.cpp]}"));
        let first_variation = plan
            .runs
            .iter()
            .position(|r| !r.spec.role.is_baseline())
            .unwrap();
        assert!(
            plan.runs[first_variation..]
                .iter()
                .all(|r| !r.spec.role.is_baseline())
        );
        let models: Vec<_> = plan.runs[..first_variation]
            .iter()
            .map(|r| r.params_b)
            .collect();
        assert!(models.windows(2).all(|w| w[0] <= w[1]), "{models:?}");
        assert_eq!(
            plan.runs[0].spec.axes.engine,
            EngineKind::Mlx,
            "config order breaks ties"
        );
    }

    #[test]
    fn run_ids_are_stable_across_replanning() {
        let cfg = resolve_yaml("vary: {context: [4k, 16k, 32k]}");
        let a: Vec<_> = plan(&cfg).runs.into_iter().map(|r| r.spec.id).collect();
        let b: Vec<_> = plan(&cfg).runs.into_iter().map(|r| r.spec.id).collect();
        assert_eq!(a, b);
        let mut unique = a.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(
            unique.len(),
            a.len(),
            "run IDs must be unique within a plan"
        );
    }

    #[test]
    fn grid_marks_every_changed_axis() {
        let cfg = resolve_yaml("mode: grid\nvary: {context: [16k], concurrency: [4]}");
        let runs = expand(&cfg);
        let both = runs
            .iter()
            .find(|r| r.axes.context == ContextLen(16384) && r.axes.concurrency == 4)
            .unwrap();
        assert_eq!(
            both.role,
            crate::core::RunRole::Variation {
                axes: vec!["context".into(), "concurrency".into()]
            }
        );
    }

    #[test]
    fn disk_budget_drops_variation_only_downloads_first() {
        // 8bit downloads only serve variations, so they go before any 4bit baseline.
        let cfg = resolve_yaml("vary: {quant: [8bit], context: []}\nlimits: {disk: 30GB}");
        let plan = plan(&cfg);
        assert!(plan.download_size() <= cfg.limits.disk);
        assert_eq!(plan.baselines(), 3, "every baseline kept");
        assert!(
            plan.dropped
                .iter()
                .all(|d| d.reason == DropReason::DiskBudget)
        );
        assert!(plan.dropped.iter().all(|d| !d.run.spec.role.is_baseline()));
    }

    #[test]
    fn time_budget_drops_variations_before_baselines() {
        let cfg = resolve_yaml("vary: {context: [16k, 32k]}\nlimits: {time: 10m}");
        let plan = plan(&cfg);
        assert!(plan.total_time() <= cfg.limits.time);
        assert!(!plan.dropped.is_empty());
        let dropped_baseline = plan.dropped.iter().any(|d| d.run.spec.role.is_baseline());
        let kept_variation = plan.runs.iter().any(|r| !r.spec.role.is_baseline());
        assert!(!(dropped_baseline && kept_variation));
    }
}
