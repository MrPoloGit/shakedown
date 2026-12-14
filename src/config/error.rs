//! Config errors. Each says where the problem is and what to do about it.

use thiserror::Error;

/// Errors from loading, merging or resolving config.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// A config file couldn't be read.
    #[error("can't read config file {path}: {source}")]
    Read {
        /// Path as given.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// YAML syntax or type error, with position when known.
    #[error("{location}: {message}")]
    Parse {
        /// `file:line:column`, or just the source label when unknown.
        location: String,
        /// What went wrong.
        message: String,
    },
    /// Values parsed but don't make sense together.
    #[error("{source_name}: {key}: {message}")]
    Invalid {
        /// Layer or file the value came from.
        source_name: String,
        /// Dotted key path, e.g. `defaults.models`.
        key: String,
        /// What's wrong and how to fix it.
        message: String,
    },
}

impl ConfigError {
    pub(crate) fn invalid(source_name: &str, key: &str, message: &str) -> Self {
        ConfigError::Invalid {
            source_name: source_name.to_owned(),
            key: key.to_owned(),
            message: message.to_owned(),
        }
    }

    pub(crate) fn from_yaml(source: &str, err: &serde_yaml_ng::Error) -> Self {
        let source = source.strip_prefix("file:").unwrap_or(source);
        let location = match err.location() {
            Some(loc) => format!("{source}:{}:{}", loc.line(), loc.column()),
            None => source.to_owned(),
        };
        // The YAML error repeats the position at the end; drop it since we lead with it.
        let message = err.to_string();
        let message = match message.rfind(" at line ") {
            Some(idx) => message[..idx].to_owned(),
            None => message,
        };
        ConfigError::Parse { location, message }
    }
}
