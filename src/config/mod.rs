//! Config schema, presets, hardware profiles and the resolver.
//! Merge order: built-in base → preset → profile → file → CLI flags.

pub mod error;
pub mod flags;
pub mod layers;
pub mod resolve;
pub mod schema;

pub use error::ConfigError;
pub use layers::{Layer, file_layer, profile_names};
pub use resolve::{ResolveInput, ResolvedConfig, resolve};
pub use schema::{ConfigFile, Filter, Mode, PresetName};

/// JSON schema for config files, presets and profiles, pretty-printed.
pub fn json_schema() -> String {
    let schema = schemars::schema_for!(ConfigFile);
    let mut text = serde_json::to_string_pretty(&schema).unwrap_or_default();
    text.push('\n');
    text
}

/// JSON schema for the model catalogue, pretty-printed.
pub fn catalog_json_schema() -> String {
    let schema = schemars::schema_for!(crate::models::Catalog);
    let mut text = serde_json::to_string_pretty(&schema).unwrap_or_default();
    text.push('\n');
    text
}
