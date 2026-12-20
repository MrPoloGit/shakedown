//! Model catalogue and suites, plus the downloader and the owned-file cache.

pub mod cache;
pub mod download;

use std::collections::HashSet;

use crate::core::{Bytes, ModelFormat, Quant};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Suites only; models live in the per-company files below.
const SUITES_YAML: &str = include_str!("../../suites/catalog.yaml");

/// One file per company/org, each a `models:` list in the same shape as
/// `ModelEntry`, plus `extrallms.yaml` for third-party fine-tunes that aren't
/// an official release of any company's own file. Add a new company by
/// creating a file here and adding it to this list — see `docs/USAGE.md`'s
/// "Adding a model to the catalog".
const MODEL_FILES: &[&str] = &[
    include_str!("../../suites/catalog/qwen.yaml"),
    include_str!("../../suites/catalog/meta.yaml"),
    include_str!("../../suites/catalog/google.yaml"),
    include_str!("../../suites/catalog/openai.yaml"),
    include_str!("../../suites/catalog/thinkingmachines.yaml"),
    include_str!("../../suites/catalog/recursivesi.yaml"),
    include_str!("../../suites/catalog/zai.yaml"),
    include_str!("../../suites/catalog/nvidia.yaml"),
    include_str!("../../suites/catalog/poolside.yaml"),
    include_str!("../../suites/catalog/deepseek.yaml"),
    include_str!("../../suites/catalog/liquidai.yaml"),
    include_str!("../../suites/catalog/extrallms.yaml"),
];

/// One per-company catalog file: just the `models:` list, no `suites:`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelsFile {
    #[serde(default)]
    models: Vec<ModelEntry>,
}

/// The top-level `suites/catalog.yaml`: just the `suites:` list.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuitesFile {
    #[serde(default)]
    suites: Vec<Suite>,
}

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
    /// Transformer layers; with `kv_heads` and `head_dim` sets KV cache size.
    pub layers: u32,
    /// Key/value heads per layer (fewer than query heads with grouped-query attention).
    pub kv_heads: u32,
    /// Dimension of each attention head.
    pub head_dim: u32,
    /// Where to download each format and quantization.
    #[serde(default)]
    pub sources: Vec<ModelSource>,
}

/// One more file of a multi-file source (tokenizer, config, extra weight shards).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceFile {
    /// File name in the repo.
    pub file: String,
    /// Exact size in bytes.
    pub size_bytes: u64,
    /// SHA-256 of the file, lower-case hex.
    pub sha256: String,
}

/// The files of a model for one format and quantization, pinned to a repo revision.
/// GGUF is one file; MLX is a directory, so it lists `extra_files` too.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelSource {
    /// Weight format.
    pub format: ModelFormat,
    /// Quantization this file provides.
    pub quant: Quant,
    /// Hugging Face repo, e.g. `Qwen/Qwen3-8B-GGUF`.
    pub repo: String,
    /// Full commit hash, so the file never changes under us.
    pub revision: String,
    /// File name in the repo.
    pub file: String,
    /// Exact size in bytes.
    pub size_bytes: u64,
    /// SHA-256 of the file, lower-case hex.
    pub sha256: String,
    /// The rest of the files when the model is a directory, in download order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_files: Vec<SourceFile>,
    /// A file from a different repo this source also needs — e.g. llama.cpp's
    /// `--ple` per-layer embedding table, which some quants omit from every
    /// download to avoid repeating a multi-GB file across quants. `None` for
    /// every source that's fully self-contained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion: Option<Companion>,
}

/// A file from a different repo than its source, downloaded and verified on its
/// own, independent of which quant pulled it in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Companion {
    /// Hugging Face repo, e.g. `banyohavlusu23/Qwen4-35B-A3B-PLE-Q8_0-GGUF`.
    pub repo: String,
    /// Full commit hash, so the file never changes under us.
    pub revision: String,
    /// File name in the repo.
    pub file: String,
    /// Exact size in bytes.
    pub size_bytes: u64,
    /// SHA-256 of the file, lower-case hex.
    pub sha256: String,
}

impl Companion {
    /// A single-file `ModelSource` for this companion, so it can reuse the same
    /// download/cache machinery as any other file. `format`/`quant` are never
    /// read for that purpose — they only matter for the source a companion
    /// belongs to.
    pub(crate) fn as_source(&self) -> ModelSource {
        ModelSource {
            format: ModelFormat::Gguf,
            quant: Quant::Bits4,
            repo: self.repo.clone(),
            revision: self.revision.clone(),
            file: self.file.clone(),
            size_bytes: self.size_bytes,
            sha256: self.sha256.clone(),
            extra_files: Vec::new(),
            companion: None,
        }
    }
}

impl ModelSource {
    /// Every file of the source, the main one first.
    pub fn files(&self) -> Vec<SourceFile> {
        let main = SourceFile {
            file: self.file.clone(),
            size_bytes: self.size_bytes,
            sha256: self.sha256.clone(),
        };
        std::iter::once(main)
            .chain(self.extra_files.iter().cloned())
            .collect()
    }

    /// Total bytes of all files.
    pub fn total_size(&self) -> u64 {
        self.size_bytes + self.extra_files.iter().map(|f| f.size_bytes).sum::<u64>()
    }

    /// A single-file source for one of this source's files.
    pub fn single(&self, file: &SourceFile) -> ModelSource {
        ModelSource {
            file: file.file.clone(),
            size_bytes: file.size_bytes,
            sha256: file.sha256.clone(),
            extra_files: Vec::new(),
            ..self.clone()
        }
    }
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

    /// Parameters read per generated token, in billions.
    pub fn active_params(&self) -> f64 {
        self.active_params_b.unwrap_or(self.params_b)
    }

    /// KV cache bytes per token of context, at 16-bit cache precision.
    pub fn kv_bytes_per_token(&self) -> u64 {
        2 * u64::from(self.layers) * u64::from(self.kv_heads) * u64::from(self.head_dim) * 2
    }

    /// The pinned file for a format and quantization, if the catalogue has one.
    pub fn source(&self, format: ModelFormat, quant: Quant) -> Option<&ModelSource> {
        self.sources
            .iter()
            .find(|s| s.format == format && s.quant == quant)
    }

    /// Weight size: exact when a source exists, otherwise estimated from parameters.
    pub fn weights(&self, format: ModelFormat, quant: Quant) -> Bytes {
        self.source(format, quant)
            .map_or_else(|| self.weight_size(quant), |s| Bytes(s.total_size()))
    }
}

fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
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
    /// The catalogue shipped in `suites/catalog.yaml` and `suites/catalog/*.yaml`.
    pub fn builtin() -> Result<Self, ModelsError> {
        let mut models = Vec::new();
        for text in MODEL_FILES {
            let file: ModelsFile = serde_yaml_ng::from_str(text)?;
            models.extend(file.models);
        }
        let suites_file: SuitesFile = serde_yaml_ng::from_str(SUITES_YAML)?;
        let catalog = Catalog {
            models,
            suites: suites_file.suites,
        };
        catalog.validate()?;
        Ok(catalog)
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
            if model.layers == 0 || model.kv_heads == 0 || model.head_dim == 0 {
                return Err(ModelsError::Invalid(format!(
                    "model `{}` needs layers, kv_heads and head_dim above zero",
                    model.name
                )));
            }
            validate_sources(model)?;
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

fn validate_sources(model: &ModelEntry) -> Result<(), ModelsError> {
    let mut seen = HashSet::new();
    for source in &model.sources {
        let bad = |what: &str| {
            ModelsError::Invalid(format!(
                "model `{}`, file `{}`: {what}",
                model.name, source.file
            ))
        };
        if !seen.insert((source.format, source.quant)) {
            return Err(bad("two sources for the same format and quant"));
        }
        if !is_hex(&source.revision, 40) {
            return Err(bad("revision must be a full 40-character commit hash"));
        }
        if !is_hex(&source.sha256, 64) {
            return Err(bad("sha256 must be 64 lower-case hex characters"));
        }
        let mut names = HashSet::new();
        for file in source.files() {
            if file.file.contains("..") || file.file.starts_with('/') || file.size_bytes == 0 {
                return Err(bad("file must be a plain relative name with a size"));
            }
            if !is_hex(&file.sha256, 64) {
                return Err(bad("sha256 must be 64 lower-case hex characters"));
            }
            if !names.insert(file.file) {
                return Err(bad("a file is listed twice"));
            }
        }
        if let Some(companion) = &source.companion {
            if !is_hex(&companion.revision, 40) {
                return Err(bad(
                    "companion revision must be a full 40-character commit hash",
                ));
            }
            if !is_hex(&companion.sha256, 64) {
                return Err(bad("companion sha256 must be 64 lower-case hex characters"));
            }
            if companion.file.contains("..")
                || companion.file.starts_with('/')
                || companion.size_bytes == 0
            {
                return Err(bad(
                    "companion file must be a plain relative name with a size",
                ));
            }
        }
    }
    Ok(())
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
    fn every_quick_model_has_a_pinned_4bit_gguf() {
        let catalog = Catalog::builtin().unwrap();
        for name in &catalog.suite("quick").unwrap().models {
            let model = catalog.model(name).unwrap();
            assert!(
                model.source(ModelFormat::Gguf, Quant::Bits4).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn kv_cache_size_follows_the_architecture() {
        let catalog = Catalog::builtin().unwrap();
        // 2 (K and V) x 36 layers x 8 heads x 128 dims x 2 bytes.
        assert_eq!(
            catalog.model("qwen3-8b").unwrap().kv_bytes_per_token(),
            147_456
        );
    }

    #[test]
    fn rejects_unpinned_sources() {
        let yaml = "models:\n  - {name: m, family: f, params_b: 1, layers: 1, kv_heads: 1, head_dim: 1,\n     sources: [{format: gguf, quant: 4bit, repo: r, revision: main, file: m.gguf,\n                size_bytes: 1, sha256: x}]}\nsuites: []\n";
        let err = Catalog::from_yaml(yaml).unwrap_err().to_string();
        assert!(err.contains("full 40-character commit"), "{err}");
    }

    #[test]
    fn rejects_suites_naming_unknown_models() {
        let yaml = "models: []\nsuites:\n  - {name: x, description: y, models: [nope]}\n";
        assert!(Catalog::from_yaml(yaml).is_err());
    }
}
