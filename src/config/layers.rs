//! Loading config layers (built-in presets and profiles, user files) and merging them.

use std::path::Path;

use crate::config::error::ConfigError;
use crate::config::schema::{ConfigFile, PresetName};

const BASE: &str = include_str!("../../presets/base.yaml");
const PRESETS: [(PresetName, &str); 3] = [
    (PresetName::Quick, include_str!("../../presets/quick.yaml")),
    (
        PresetName::Standard,
        include_str!("../../presets/standard.yaml"),
    ),
    (
        PresetName::Exhaustive,
        include_str!("../../presets/exhaustive.yaml"),
    ),
];
const PROFILES: [(&str, &str); 2] = [
    (
        "m2-16gb-macbook-air",
        include_str!("../../profiles/m2-16gb-macbook-air.yaml"),
    ),
    (
        "apple-silicon-32gb",
        include_str!("../../profiles/apple-silicon-32gb.yaml"),
    ),
];

/// A config layer plus a label saying where it came from, for errors and records.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Where this layer came from, e.g. `preset:quick` or `file:./bench.yaml`.
    pub source: String,
    /// The layer's values.
    pub config: ConfigFile,
}

/// Names of the built-in hardware profiles.
pub fn profile_names() -> Vec<&'static str> {
    PROFILES.iter().map(|(name, _)| *name).collect()
}

/// The layer applied before every preset.
pub fn base_layer() -> Result<Layer, ConfigError> {
    parse_layer("builtin:base", BASE)
}

/// A built-in preset as a layer.
pub fn preset_layer(name: PresetName) -> Result<Layer, ConfigError> {
    let text = PRESETS
        .iter()
        .find(|(p, _)| *p == name)
        .map(|(_, text)| *text);
    let text = text.ok_or_else(|| ConfigError::invalid("preset", "preset", "missing builtin"))?;
    parse_layer(&format!("preset:{name}"), text)
}

/// A built-in hardware profile as a layer.
pub fn profile_layer(name: &str) -> Result<Layer, ConfigError> {
    let text = PROFILES
        .iter()
        .find(|(p, _)| *p == name)
        .map(|(_, text)| *text);
    let text = text.ok_or_else(|| {
        let known = profile_names().join(", ");
        ConfigError::invalid(
            "profile",
            "profile",
            &format!("unknown profile `{name}`; known: {known}"),
        )
    })?;
    parse_layer(&format!("profile:{name}"), text)
}

/// Reads a user config file.
pub fn file_layer(path: &Path) -> Result<Layer, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.display().to_string(),
        source,
    })?;
    parse_layer(&format!("file:{}", path.display()), &text)
}

/// Parses YAML text as a layer; errors carry `source:line:column`.
pub fn parse_layer(source: &str, text: &str) -> Result<Layer, ConfigError> {
    let config = serde_yaml_ng::from_str::<Option<ConfigFile>>(text)
        .map_err(|err| ConfigError::from_yaml(source, &err))?
        .unwrap_or_default();
    Ok(Layer {
        source: source.to_owned(),
        config,
    })
}

/// Applies `over` on top of `base`: set fields win, filters accumulate.
pub fn merge(base: &mut ConfigFile, over: &ConfigFile) {
    fn set<T: Clone>(slot: &mut Option<T>, value: &Option<T>) {
        if value.is_some() {
            slot.clone_from(value);
        }
    }
    fn append<T: Clone>(slot: &mut Option<Vec<T>>, value: &Option<Vec<T>>) {
        if let Some(extra) = value {
            slot.get_or_insert_with(Vec::new)
                .extend(extra.iter().cloned());
        }
    }
    set(&mut base.preset, &over.preset);
    set(&mut base.profile, &over.profile);
    set(&mut base.hosts, &over.hosts);
    set(&mut base.defaults.engines, &over.defaults.engines);
    set(&mut base.defaults.models, &over.defaults.models);
    set(&mut base.defaults.quant, &over.defaults.quant);
    set(&mut base.defaults.context, &over.defaults.context);
    set(&mut base.defaults.concurrency, &over.defaults.concurrency);
    set(&mut base.defaults.topology, &over.defaults.topology);
    set(&mut base.vary.quant, &over.vary.quant);
    set(&mut base.vary.context, &over.vary.context);
    set(&mut base.vary.concurrency, &over.vary.concurrency);
    set(&mut base.vary.topology, &over.vary.topology);
    set(&mut base.mode, &over.mode);
    append(&mut base.exclude, &over.exclude);
    append(&mut base.only, &over.only);
    set(&mut base.limits.time, &over.limits.time);
    set(&mut base.limits.disk, &over.limits.disk);
    set(
        &mut base.limits.per_run_timeout,
        &over.limits.per_run_timeout,
    );
}

#[cfg(test)]
mod tests {
    use crate::core::{ContextLen, Quant};

    use super::*;
    use crate::config::schema::Filter;

    #[test]
    fn every_builtin_layer_parses() {
        base_layer().unwrap();
        for preset in PresetName::ALL {
            preset_layer(preset).unwrap();
        }
        for profile in profile_names() {
            profile_layer(profile).unwrap();
        }
    }

    #[test]
    fn later_layers_win_and_filters_accumulate() {
        let mut cfg = parse_layer(
            "a",
            "defaults: {quant: 4bit, context: 4k}\nexclude: [{quant: 8bit}]",
        )
        .unwrap()
        .config;
        let over = parse_layer("b", "defaults: {quant: 8bit}\nexclude: [{context: 4k}]").unwrap();
        merge(&mut cfg, &over.config);
        assert_eq!(cfg.defaults.quant, Some(Quant::Bits8));
        assert_eq!(
            cfg.defaults.context,
            Some(ContextLen(4096)),
            "unset fields are kept"
        );
        let exclude = cfg.exclude.unwrap();
        assert_eq!(exclude.len(), 2);
        assert_eq!(
            exclude[1],
            Filter {
                context: Some(ContextLen(4096)),
                ..Default::default()
            }
        );
    }

    #[test]
    fn empty_vary_list_overrides_earlier_values() {
        let mut cfg = parse_layer("a", "vary: {context: [4k, 16k]}")
            .unwrap()
            .config;
        merge(
            &mut cfg,
            &parse_layer("b", "vary: {context: []}").unwrap().config,
        );
        assert_eq!(cfg.vary.context, Some(vec![]));
    }

    #[test]
    fn empty_file_is_an_empty_layer() {
        assert_eq!(parse_layer("x", "").unwrap().config, ConfigFile::default());
        assert_eq!(
            parse_layer("x", "# just a comment\n").unwrap().config,
            ConfigFile::default()
        );
    }

    #[test]
    fn parse_errors_point_at_the_line() {
        let err = parse_layer("file:bench.yaml", "defaults:\n  quant: 5bit\n").unwrap_err();
        let text = err.to_string();
        assert!(text.starts_with("bench.yaml:2:"), "{text}");
        assert!(text.contains("5bit"), "{text}");
    }

    #[test]
    fn unknown_profile_lists_known_ones() {
        let err = profile_layer("toaster").unwrap_err().to_string();
        assert!(err.contains("apple-silicon-32gb"), "{err}");
    }
}
