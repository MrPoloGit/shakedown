//! Turning defaults and `vary` lists into runs, per mode.

use crate::config::{Mode, ResolvedConfig};
use crate::core::{RunAxes, RunRole, RunSpec};

/// All runs the config describes before filters, in a deterministic order.
pub fn expand(cfg: &ResolvedConfig) -> Vec<RunSpec> {
    let mut runs = Vec::new();
    for model in &cfg.defaults.models {
        for engine in &cfg.defaults.engines {
            let base = RunAxes {
                engine: *engine,
                model: model.clone(),
                quant: cfg.defaults.quant,
                context: cfg.defaults.context,
                concurrency: cfg.defaults.concurrency,
                topology: cfg.defaults.topology,
            };
            match cfg.mode {
                Mode::Defaults => runs.push(RunSpec::new(base, RunRole::Baseline)),
                Mode::OneAtATime => one_at_a_time(cfg, base, &mut runs),
                Mode::Grid => grid(cfg, base, &mut runs),
            }
        }
    }
    runs
}

/// Number of runs `expand` produces, from the formula rather than by expanding.
/// `defaults`: E×M; `one-at-a-time`: E×M×(1+Σ|vary|); `grid`: E×M×Π(1+|vary|).
pub fn expected_count(cfg: &ResolvedConfig) -> usize {
    let pairs = cfg.defaults.engines.len() * cfg.defaults.models.len();
    let lens = vary_lens(cfg);
    pairs
        * match cfg.mode {
            Mode::Defaults => 1,
            Mode::OneAtATime => 1 + lens.iter().sum::<usize>(),
            Mode::Grid => lens.iter().map(|n| n + 1).product(),
        }
}

/// The formula behind `expected_count`, written out for display.
pub fn count_formula(cfg: &ResolvedConfig) -> String {
    let e = cfg.defaults.engines.len();
    let m = cfg.defaults.models.len();
    let lens = vary_lens(cfg);
    let per_pair = match cfg.mode {
        Mode::Defaults => "1".to_owned(),
        Mode::OneAtATime => {
            let extra: Vec<_> = lens
                .iter()
                .filter(|n| **n > 0)
                .map(|n| n.to_string())
                .collect();
            if extra.is_empty() {
                "1".to_owned()
            } else {
                format!("(1 + {})", extra.join(" + "))
            }
        }
        Mode::Grid => {
            let factors: Vec<_> = lens
                .iter()
                .filter(|n| **n > 0)
                .map(|n| (n + 1).to_string())
                .collect();
            if factors.is_empty() {
                "1".to_owned()
            } else {
                factors.join(" × ")
            }
        }
    };
    let plural = |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    format!(
        "{} × {} × {per_pair} = {}",
        plural(e, "engine"),
        plural(m, "model"),
        expected_count(cfg)
    )
}

fn vary_lens(cfg: &ResolvedConfig) -> [usize; 4] {
    let v = &cfg.vary;
    [
        v.quant.len(),
        v.context.len(),
        v.concurrency.len(),
        v.topology.len(),
    ]
}

fn one_at_a_time(cfg: &ResolvedConfig, base: RunAxes, runs: &mut Vec<RunSpec>) {
    runs.push(RunSpec::new(base.clone(), RunRole::Baseline));
    let variation = |axes: RunAxes, axis: &str| {
        RunSpec::new(
            axes,
            RunRole::Variation {
                axes: vec![axis.to_owned()],
            },
        )
    };
    for quant in &cfg.vary.quant {
        runs.push(variation(
            RunAxes {
                quant: *quant,
                ..base.clone()
            },
            "quant",
        ));
    }
    for context in &cfg.vary.context {
        runs.push(variation(
            RunAxes {
                context: *context,
                ..base.clone()
            },
            "context",
        ));
    }
    for concurrency in &cfg.vary.concurrency {
        runs.push(variation(
            RunAxes {
                concurrency: *concurrency,
                ..base.clone()
            },
            "concurrency",
        ));
    }
    for topology in &cfg.vary.topology {
        runs.push(variation(
            RunAxes {
                topology: *topology,
                ..base.clone()
            },
            "topology",
        ));
    }
}

fn grid(cfg: &ResolvedConfig, base: RunAxes, runs: &mut Vec<RunSpec>) {
    let quants = with_default(&cfg.vary.quant, base.quant);
    let contexts = with_default(&cfg.vary.context, base.context);
    let concurrencies = with_default(&cfg.vary.concurrency, base.concurrency);
    let topologies = with_default(&cfg.vary.topology, base.topology);
    for &quant in &quants {
        for &context in &contexts {
            for &concurrency in &concurrencies {
                for &topology in &topologies {
                    let axes = RunAxes {
                        quant,
                        context,
                        concurrency,
                        topology,
                        ..base.clone()
                    };
                    let role = role_against(&base, &axes);
                    runs.push(RunSpec::new(axes, role));
                }
            }
        }
    }
}

fn with_default<T: Copy>(extra: &[T], default: T) -> Vec<T> {
    let mut all = vec![default];
    all.extend_from_slice(extra);
    all
}

fn role_against(base: &RunAxes, axes: &RunAxes) -> RunRole {
    let differs = [
        ("quant", base.quant != axes.quant),
        ("context", base.context != axes.context),
        ("concurrency", base.concurrency != axes.concurrency),
        ("topology", base.topology != axes.topology),
    ];
    let names: Vec<String> = differs
        .iter()
        .filter(|(_, d)| *d)
        .map(|(n, _)| (*n).to_owned())
        .collect();
    if names.is_empty() {
        RunRole::Baseline
    } else {
        RunRole::Variation { axes: names }
    }
}
