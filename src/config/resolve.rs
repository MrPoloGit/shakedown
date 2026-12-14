//! Merging layers in order (base → preset → profile → file → CLI) into a fully
//! filled `ResolvedConfig`.

use crate::core::{Bytes, ContextLen, EngineKind, Millis, Quant, Topology};
use crate::models::Catalog;
use serde::{Deserialize, Serialize};

use crate::config::error::ConfigError;
use crate::config::layers::{self, Layer};
use crate::config::schema::{ConfigFile, Filter, Host, Mode, PresetName};

/// Version of the resolved-config format saved with results.
pub const RESOLVED_SCHEMA_VERSION: u32 = 1;

/// Inputs to resolution besides the built-ins.
#[derive(Debug, Clone, Default)]
pub struct ResolveInput {
    /// The user's config file, if any.
    pub file: Option<Layer>,
    /// Values from command-line flags.
    pub cli: ConfigFile,
    /// Profile picked from detected hardware, used when neither file nor CLI names one.
    pub detected_profile: Option<String>,
}

/// Every value filled in. Saved with results so a suite can be rerun exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedConfig {
    /// Format version of this record.
    pub schema_version: u32,
    /// Layers applied, in order.
    pub sources: Vec<String>,
    /// Preset applied.
    pub preset: PresetName,
    /// Hardware profile applied, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Extra machines.
    pub hosts: Vec<Host>,
    /// Baseline values with suites expanded to model names.
    pub defaults: ResolvedDefaults,
    /// Extra values per axis, deduplicated, never containing the default.
    pub vary: ResolvedVary,
    /// How `vary` combines.
    pub mode: Mode,
    /// Removal filters.
    pub exclude: Vec<Filter>,
    /// Keep filters; empty means keep everything.
    pub only: Vec<Filter>,
    /// Budgets.
    pub limits: ResolvedLimits,
}

/// Baseline values, all set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDefaults {
    /// Engines, in config order.
    pub engines: Vec<EngineKind>,
    /// Model names, suites expanded, in config order.
    pub models: Vec<String>,
    /// Quantization.
    pub quant: Quant,
    /// Context length.
    pub context: ContextLen,
    /// Simultaneous requests.
    pub concurrency: u32,
    /// Placement.
    pub topology: Topology,
}

/// Extra values per axis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedVary {
    /// Extra quantization levels.
    pub quant: Vec<Quant>,
    /// Extra context lengths.
    pub context: Vec<ContextLen>,
    /// Extra concurrency levels.
    pub concurrency: Vec<u32>,
    /// Extra topologies.
    pub topology: Vec<Topology>,
}

/// Budgets, all set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedLimits {
    /// Total time budget.
    pub time: Millis,
    /// Disk budget for downloads.
    pub disk: Bytes,
    /// Per-run timeout.
    pub per_run_timeout: Millis,
}

impl ResolvedConfig {
    /// The resolved config as YAML.
    pub fn to_yaml(&self) -> Result<String, serde_yaml_ng::Error> {
        serde_yaml_ng::to_string(self)
    }
}

/// Builds the layer stack and resolves it against the model catalogue.
pub fn resolve(input: &ResolveInput, catalog: &Catalog) -> Result<ResolvedConfig, ConfigError> {
    let file = input.file.as_ref().map(|l| &l.config);
    let preset = input
        .cli
        .preset
        .or(file.and_then(|f| f.preset))
        .unwrap_or_default();
    let profile = input
        .cli
        .profile
        .clone()
        .or_else(|| file.and_then(|f| f.profile.clone()))
        .or_else(|| input.detected_profile.clone());

    let mut stack = vec![layers::base_layer()?, layers::preset_layer(preset)?];
    if let Some(name) = &profile {
        stack.push(layers::profile_layer(name)?);
    }
    stack.extend(input.file.clone());
    stack.push(Layer {
        source: "cli".to_owned(),
        config: input.cli.clone(),
    });

    for layer in &stack {
        validate_layer(layer, catalog)?;
    }
    let mut merged = ConfigFile::default();
    for layer in &stack {
        layers::merge(&mut merged, &layer.config);
    }
    let sources = stack.iter().map(|l| l.source.clone()).collect();
    finish(merged, preset, profile, sources, catalog)
}

fn finish(
    merged: ConfigFile,
    preset: PresetName,
    profile: Option<String>,
    sources: Vec<String>,
    catalog: &Catalog,
) -> Result<ResolvedConfig, ConfigError> {
    let missing = |key: &str| ConfigError::invalid("builtin:base", key, "missing from base preset");
    let d = &merged.defaults;
    let models = d
        .models
        .as_ref()
        .ok_or_else(|| missing("defaults.models"))?
        .entries();
    let defaults = ResolvedDefaults {
        engines: dedupe(
            d.engines
                .clone()
                .ok_or_else(|| missing("defaults.engines"))?,
            None,
        ),
        models: catalog
            .expand(&models)
            .map_err(|e| ConfigError::invalid("config", "defaults.models", &e.to_string()))?,
        quant: d.quant.ok_or_else(|| missing("defaults.quant"))?,
        context: d.context.ok_or_else(|| missing("defaults.context"))?,
        concurrency: d
            .concurrency
            .ok_or_else(|| missing("defaults.concurrency"))?,
        topology: d.topology.ok_or_else(|| missing("defaults.topology"))?,
    };
    let v = merged.vary;
    let vary = ResolvedVary {
        quant: dedupe(v.quant.unwrap_or_default(), Some(&defaults.quant)),
        context: dedupe(v.context.unwrap_or_default(), Some(&defaults.context)),
        concurrency: dedupe(
            v.concurrency.unwrap_or_default(),
            Some(&defaults.concurrency),
        ),
        topology: dedupe(v.topology.unwrap_or_default(), Some(&defaults.topology)),
    };
    let l = merged.limits;
    Ok(ResolvedConfig {
        schema_version: RESOLVED_SCHEMA_VERSION,
        sources,
        preset,
        profile,
        hosts: merged.hosts.unwrap_or_default(),
        defaults,
        vary,
        mode: merged.mode.ok_or_else(|| missing("mode"))?,
        exclude: merged.exclude.unwrap_or_default(),
        only: merged.only.unwrap_or_default(),
        limits: ResolvedLimits {
            time: l.time.ok_or_else(|| missing("limits.time"))?,
            disk: l.disk.ok_or_else(|| missing("limits.disk"))?,
            per_run_timeout: l
                .per_run_timeout
                .ok_or_else(|| missing("limits.per_run_timeout"))?,
        },
    })
}

fn validate_layer(layer: &Layer, catalog: &Catalog) -> Result<(), ConfigError> {
    let cfg = &layer.config;
    let source = layer.source.strip_prefix("file:").unwrap_or(&layer.source);
    let bad = |key: &str, msg: &str| Err(ConfigError::invalid(source, key, msg));
    if cfg.defaults.engines.as_ref().is_some_and(Vec::is_empty) {
        return bad("defaults.engines", "list at least one engine");
    }
    if let Some(models) = &cfg.defaults.models {
        match catalog.expand(&models.entries()) {
            Ok(list) if list.is_empty() => {
                return bad("defaults.models", "list at least one model");
            }
            Ok(_) => {}
            Err(err) => return bad("defaults.models", &err.to_string()),
        }
    }
    let zero_concurrency = cfg.defaults.concurrency == Some(0)
        || cfg
            .vary
            .concurrency
            .as_ref()
            .is_some_and(|v| v.contains(&0));
    if zero_concurrency {
        return bad("concurrency", "must be at least 1");
    }
    if cfg.limits.per_run_timeout.is_some_and(|t| t.0 <= 0.0) {
        return bad("limits.per_run_timeout", "must be above zero");
    }
    let filters = [("exclude", &cfg.exclude), ("only", &cfg.only)];
    for (key, list) in filters {
        for (i, filter) in list.iter().flatten().enumerate() {
            let key = format!("{key}[{i}]");
            if filter.is_empty() {
                return bad(
                    &key,
                    "empty filter would match every run; name at least one axis",
                );
            }
            if let Some(model) = &filter.model
                && let Err(err) = catalog.model(model)
            {
                return bad(&format!("{key}.model"), &err.to_string());
            }
        }
    }
    Ok(())
}

fn dedupe<T: PartialEq>(values: Vec<T>, skip: Option<&T>) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(values.len());
    for value in values {
        if Some(&value) != skip && !out.contains(&value) {
            out.push(value);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::layers::parse_layer;

    fn resolve_yaml(yaml: &str) -> Result<ResolvedConfig, ConfigError> {
        let input = ResolveInput {
            file: Some(parse_layer("file:test.yaml", yaml).unwrap()),
            ..Default::default()
        };
        resolve(&input, &Catalog::builtin().unwrap())
    }

    #[test]
    fn defaults_to_quick_preset() {
        let cfg = resolve(&ResolveInput::default(), &Catalog::builtin().unwrap()).unwrap();
        assert_eq!(cfg.preset, PresetName::Quick);
        assert_eq!(cfg.sources, ["builtin:base", "preset:quick", "cli"]);
        assert_eq!(
            cfg.defaults.models,
            ["qwen3-1.7b", "qwen3-8b", "qwen3-30b-a3b"]
        );
    }

    #[test]
    fn merge_order_is_preset_profile_file_cli() {
        let input = ResolveInput {
            file: Some(parse_layer("file:f.yaml", "defaults: {quant: 8bit, context: 2k}").unwrap()),
            cli: parse_layer("cli", "defaults: {context: 1k}")
                .unwrap()
                .config,
            detected_profile: Some("apple-silicon-32gb".into()),
        };
        let cfg = resolve(&input, &Catalog::builtin().unwrap()).unwrap();
        assert_eq!(cfg.sources[2], "profile:apple-silicon-32gb");
        assert_eq!(cfg.defaults.engines.len(), 3, "engines from the profile");
        assert_eq!(cfg.defaults.quant, Quant::Bits8, "file beats profile");
        assert_eq!(cfg.defaults.context, ContextLen(1024), "cli beats file");
    }

    #[test]
    fn file_can_choose_the_preset() {
        let cfg = resolve_yaml("preset: standard").unwrap();
        assert_eq!(cfg.preset, PresetName::Standard);
        assert_eq!(cfg.defaults.models.len(), 6);
    }

    #[test]
    fn vary_drops_defaults_and_duplicates() {
        let cfg =
            resolve_yaml("defaults: {context: 8k}\nvary: {context: [8k, 4k, 4k, 32k]}").unwrap();
        assert_eq!(cfg.vary.context, [ContextLen(4096), ContextLen(32768)]);
    }

    #[test]
    fn unknown_models_name_the_file_and_key() {
        let err = resolve_yaml("defaults: {models: [qwen9-1t]}")
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("test.yaml: defaults.models: unknown model `qwen9-1t`"),
            "{err}"
        );
    }

    #[test]
    fn empty_filters_are_rejected() {
        let err = resolve_yaml("exclude: [{}]").unwrap_err().to_string();
        assert!(err.contains("exclude[0]"), "{err}");
    }

    #[test]
    fn zero_concurrency_is_rejected() {
        assert!(resolve_yaml("vary: {concurrency: [0, 4]}").is_err());
    }

    #[test]
    fn resolved_config_has_every_value() {
        let cfg = resolve_yaml("").unwrap();
        let yaml = cfg.to_yaml().unwrap();
        for key in [
            "engines:",
            "models:",
            "quant:",
            "context:",
            "concurrency:",
            "topology:",
        ] {
            assert!(yaml.contains(key), "missing {key} in\n{yaml}");
        }
        for key in [
            "mode:",
            "time:",
            "disk:",
            "per_run_timeout:",
            "schema_version:",
        ] {
            assert!(yaml.contains(key), "missing {key} in\n{yaml}");
        }
        let back: ResolvedConfig = serde_yaml_ng::from_str(&yaml).unwrap();
        assert_eq!(back, cfg);
    }
}
