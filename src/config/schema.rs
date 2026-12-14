//! The config file format. Every field is optional so presets, profiles, files
//! and CLI flags can each be a partial layer; `resolve` fills the gaps.

use std::fmt;

use crate::core::{ContextLen, EngineKind, Millis, Quant, RunAxes, Topology};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One config layer: a user file, a preset, a profile or the CLI flags.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfigFile {
    /// Preset to start from: `quick`, `standard` or `exhaustive`. Default `quick`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<PresetName>,
    /// Hardware profile to apply after the preset, e.g. `apple-silicon-32gb`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Extra machines reached over SSH (used from phase 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosts: Option<Vec<Host>>,
    /// Baseline values for every run.
    #[serde(default, skip_serializing_if = "Defaults::is_empty")]
    pub defaults: Defaults,
    /// Values to try besides the defaults, per axis. An empty list stops varying that axis.
    #[serde(default, skip_serializing_if = "Vary::is_empty")]
    pub vary: Vary,
    /// How `vary` combines: `defaults`, `one-at-a-time` or `grid`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    /// Runs matching any of these filters are removed. Added to earlier layers' filters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<Vec<Filter>>,
    /// If set, only runs matching at least one of these filters are kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<Filter>>,
    /// Budgets for the whole plan and for each run.
    #[serde(default, skip_serializing_if = "Limits::is_empty")]
    pub limits: Limits,
}

/// A built-in preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum PresetName {
    /// About 15 minutes, 1-3 small models, no big downloads.
    #[default]
    Quick,
    /// A few hours.
    Standard,
    /// Overnight or longer.
    Exhaustive,
}

impl PresetName {
    /// Every preset.
    pub const ALL: [PresetName; 3] = [
        PresetName::Quick,
        PresetName::Standard,
        PresetName::Exhaustive,
    ];

    /// The name used in config files and flags.
    pub fn as_str(self) -> &'static str {
        match self {
            PresetName::Quick => "quick",
            PresetName::Standard => "standard",
            PresetName::Exhaustive => "exhaustive",
        }
    }
}

impl fmt::Display for PresetName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How the `vary` lists turn into runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Baselines only; `vary` is ignored.
    Defaults,
    /// Baseline plus each varied value on its own, other axes at defaults.
    #[default]
    OneAtATime,
    /// Every combination of varied values.
    Grid,
}

impl Mode {
    /// Every mode.
    pub const ALL: [Mode; 3] = [Mode::Defaults, Mode::OneAtATime, Mode::Grid];

    /// The name used in config files and flags.
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Defaults => "defaults",
            Mode::OneAtATime => "one-at-a-time",
            Mode::Grid => "grid",
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A machine reached over SSH.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Host {
    /// Short name used in results.
    pub name: String,
    /// SSH destination as you'd pass it to `ssh`, e.g. `user@spark-a`.
    pub ssh: String,
}

/// Baseline values. Engines and models are lists: each pair gets its own baseline.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Defaults {
    /// Engines to test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engines: Option<Vec<EngineKind>>,
    /// Model names and `suite/<name>` references; a single string is allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<ModelList>,
    /// Weight quantization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<Quant>,
    /// Context length, e.g. `8k`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ContextLen>,
    /// Simultaneous requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub concurrency: Option<u32>,
    /// Placement on the hardware.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<Topology>,
}

impl Defaults {
    fn is_empty(&self) -> bool {
        *self == Defaults::default()
    }
}

/// One model entry or a list of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ModelList {
    /// A single model name or `suite/<name>`.
    One(String),
    /// Several model names or suite references.
    Many(Vec<String>),
}

impl ModelList {
    /// The entries as a list.
    pub fn entries(&self) -> Vec<String> {
        match self {
            ModelList::One(one) => vec![one.clone()],
            ModelList::Many(many) => many.clone(),
        }
    }
}

/// Values to try besides the defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Vary {
    /// Quantization levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<Vec<Quant>>,
    /// Context lengths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<Vec<ContextLen>>,
    /// Concurrency levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<Vec<u32>>,
    /// Topologies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<Vec<Topology>>,
}

impl Vary {
    fn is_empty(&self) -> bool {
        *self == Vary::default()
    }
}

/// Matches runs whose axes equal every given field. Empty filters are rejected.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Filter {
    /// Engine to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineKind>,
    /// Model name to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Quantization to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<Quant>,
    /// Context length to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<ContextLen>,
    /// Concurrency to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    /// Topology to match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<Topology>,
}

impl Filter {
    /// True when no field is set; such a filter would match everything.
    pub fn is_empty(&self) -> bool {
        *self == Filter::default()
    }

    /// True when every set field equals the run's value.
    pub fn matches(&self, axes: &RunAxes) -> bool {
        self.engine.is_none_or(|e| e == axes.engine)
            && self.model.as_ref().is_none_or(|m| *m == axes.model)
            && self.quant.is_none_or(|q| q == axes.quant)
            && self.context.is_none_or(|c| c == axes.context)
            && self.concurrency.is_none_or(|c| c == axes.concurrency)
            && self.topology.is_none_or(|t| t == axes.topology)
    }
}

/// Budgets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// Total time budget, e.g. `8h`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<Millis>,
    /// Disk budget for downloaded models, e.g. `400GB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk: Option<crate::core::Bytes>,
    /// Longest one run may take before it's failed with `timeout`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_run_timeout: Option<Millis>,
}

impl Limits {
    fn is_empty(&self) -> bool {
        *self == Limits::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_plan_example() {
        let yaml = r"
preset: standard
hosts:
  - {name: spark-a, ssh: user@spark-a}
defaults:
  engines: [llama.cpp, vllm]
  models: suite/standard
  quant: 4bit
  context: 8k
  concurrency: 1
  topology: auto
vary:
  concurrency: [1, 4, 8]
  context: [8k, 32k]
  topology: [single-node, tensor-parallel-2]
mode: one-at-a-time
exclude:
  - {engine: llama.cpp, topology: tensor-parallel-2}
limits: {time: 8h, disk: 400GB, per_run_timeout: 20m}
";
        let cfg: ConfigFile = serde_yaml_ng::from_str(yaml).unwrap();
        assert_eq!(cfg.preset, Some(PresetName::Standard));
        assert_eq!(
            cfg.vary.context,
            Some(vec![ContextLen(8192), ContextLen(32768)])
        );
        assert_eq!(
            cfg.exclude.unwrap()[0].topology,
            Some(Topology::TensorParallel(2))
        );
        assert_eq!(cfg.limits.disk, Some(crate::core::Bytes(400_000_000_000)));
    }

    #[test]
    fn rejects_unknown_keys() {
        let err = serde_yaml_ng::from_str::<ConfigFile>("defaults:\n  engine: [mlx]\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field `engine`"), "{err}");
    }
}
