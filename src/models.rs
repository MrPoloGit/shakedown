//! Model catalogue and suites. Downloader and cache arrive in phase 1.

use std::collections::HashSet;

use crate::core::{Bytes, Quant};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

const BUILTIN_CATALOG: &str = include_str!("../suites/catalog.yaml");

/// Prefix that marks a suite reference in a model list, e.g. `suite/quick`.
pub const SUITE_PREFIX: &str = "suite/";

/// Errors from loading or querying the catalogue.
#[derive(Debug, Error)]
pub enum ModelsError {
    /// The catalogue YAML didn't parse.
    #[error("catalogue is invalid: {0}")]
    Parse(#[from] serde_yaml_ng::Error),
    /// The catalogue parsed but is inconsistent.
    #[error("catalogue is invalid: {0}")]
    Invalid(String),
    /// A model name isn't in the catalogue.
    #[error("unknown model `{name}`; known models: {known}")]
    UnknownModel {
        /// The name asked for.
        name: String,
        /// Comma-separated known names.
        known: String,
    },
    /// A suite name isn't in the catalogue.
    #[error("unknown suite `{name}`; known suites: {known}")]
    UnknownSuite {
        /// The name asked for.
        name: String,
        /// Comma-separated known names.
        known: String,
    },
}

/// One logical model, independent of engine format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    /// Logical name used in configs, e.g. `qwen3-8b`.
    pub name: String,
    /// Model family, e.g. `qwen3`.
    pub family: String,
    /// Total parameters, in billions.
    pub params_b: f64,
    /// Active parameters per token for MoE models, in billions; absent for dense models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params_b: Option<f64>,
}

impl ModelEntry {
    /// Estimated weight size at a quantization level.
    pub fn weight_size(&self, quant: Quant) -> Bytes {
        Bytes::from_gb(self.params_b * quant.bits_per_weight() / 8.0)
    }

    /// True for mixture-of-experts models.
    pub fn is_moe(&self) -> bool {
        self.active_params_b.is_some()
    }
}

/// A named list of models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Suite {
    /// Suite name, referenced as `suite/<name>`.
    pub name: String,
    /// One line on what the suite is for.
    pub description: String,
    /// Model names from the catalogue.
    pub models: Vec<String>,
}

/// All known models and suites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    /// Known models.
    pub models: Vec<ModelEntry>,
    /// Known suites.
    pub suites: Vec<Suite>,
}

impl Catalog {
    /// The catalogue shipped in `suites/catalog.yaml`.
    pub fn builtin() -> Result<Self, ModelsError> {
        Catalog::from_yaml(BUILTIN_CATALOG)
    }

    /// Parses and validates a catalogue.
    pub fn from_yaml(text: &str) -> Result<Self, ModelsError> {
        let catalog: Catalog = serde_yaml_ng::from_str(text)?;
        catalog.validate()?;
        Ok(catalog)
    }

    fn validate(&self) -> Result<(), ModelsError> {
        let mut names = HashSet::new();
        for model in &self.models {
            if !names.insert(model.name.as_str()) {
                return Err(ModelsError::Invalid(format!(
                    "model `{}` listed twice",
                    model.name
                )));
            }
            if model.params_b <= 0.0 || model.active_params_b.is_some_and(|a| a > model.params_b) {
                return Err(ModelsError::Invalid(format!(
                    "model `{}` has bad sizes",
                    model.name
                )));
            }
        }
        for suite in &self.suites {
            for name in &suite.models {
                self.model(name).map_err(|_| {
                    ModelsError::Invalid(format!("suite `{}` names unknown `{name}`", suite.name))
                })?;
            }
        }
        Ok(())
    }

    /// Looks up a model by logical name.
    pub fn model(&self, name: &str) -> Result<&ModelEntry, ModelsError> {
        self.models
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| ModelsError::UnknownModel {
                name: name.to_owned(),
                known: join(self.models.iter().map(|m| m.name.as_str())),
            })
    }

    /// Looks up a suite by name (without the `suite/` prefix).
    pub fn suite(&self, name: &str) -> Result<&Suite, ModelsError> {
        self.suites
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| ModelsError::UnknownSuite {
                name: name.to_owned(),
                known: join(self.suites.iter().map(|s| s.name.as_str())),
            })
    }

    /// Expands model names and `suite/<name>` references, keeping first-seen order.
    pub fn expand(&self, entries: &[String]) -> Result<Vec<String>, ModelsError> {
        let mut out: Vec<String> = Vec::new();
        for entry in entries {
            let names = match entry.strip_prefix(SUITE_PREFIX) {
                Some(suite) => self.suite(suite)?.models.clone(),
                None => vec![self.model(entry)?.name.clone()],
            };
            for name in names {
                if !out.contains(&name) {
                    out.push(name);
                }
            }
        }
        Ok(out)
    }
}

fn join<'a>(names: impl Iterator<Item = &'a str>) -> String {
    names.collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_catalog_loads() {
        let catalog = Catalog::builtin().unwrap();
        assert!(catalog.suite("quick").is_ok());
        assert!(catalog.model("qwen3-30b-a3b").unwrap().is_moe());
    }

    #[test]
    fn quick_suite_has_small_mid_and_moe_models() {
        // Plan §5.6: small dense, ~8-14B dense, and a ~3B-active MoE.
        let catalog = Catalog::builtin().unwrap();
        let models: Vec<_> = catalog.suite("quick").unwrap().models.iter().collect();
        let entries: Vec<_> = models.iter().map(|m| catalog.model(m).unwrap()).collect();
        assert!(entries.iter().any(|m| !m.is_moe() && m.params_b < 4.0));
        assert!(
            entries
                .iter()
                .any(|m| !m.is_moe() && (8.0..=14.9).contains(&m.params_b))
        );
        assert!(
            entries
                .iter()
                .any(|m| m.active_params_b.is_some_and(|a| a < 4.0))
        );
    }

    #[test]
    fn expands_suites_and_names_without_duplicates() {
        let catalog = Catalog::builtin().unwrap();
        let entries = vec!["qwen3-8b".to_owned(), "suite/quick".to_owned()];
        let expanded = catalog.expand(&entries).unwrap();
        assert_eq!(expanded, ["qwen3-8b", "qwen3-1.7b", "qwen3-30b-a3b"]);
    }

    #[test]
    fn unknown_names_list_the_alternatives() {
        let catalog = Catalog::builtin().unwrap();
        let err = catalog
            .expand(&["suite/huge".to_owned()])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown suite `huge`") && err.contains("quick"),
            "{err}"
        );
    }

    #[test]
    fn weight_size_scales_with_bits() {
        let catalog = Catalog::builtin().unwrap();
        let model = catalog.model("qwen3-8b").unwrap();
        assert_eq!(
            model.weight_size(Quant::Bits4),
            Bytes::from_gb(8.2 * 4.5 / 8.0)
        );
        assert!(model.weight_size(Quant::Bits8) > model.weight_size(Quant::Bits4));
    }

    #[test]
    fn rejects_suites_naming_unknown_models() {
        let yaml = "models: []\nsuites:\n  - {name: x, description: y, models: [nope]}\n";
        assert!(Catalog::from_yaml(yaml).is_err());
    }
}
