//! Errors for core types.

use thiserror::Error;

/// Errors from parsing or validating core values.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoreError {
    /// A string could not be parsed as the named kind of value.
    #[error("invalid {kind} `{input}`: {reason}")]
    Parse {
        /// What was being parsed, e.g. "size" or "duration".
        kind: &'static str,
        /// The text that failed to parse.
        input: String,
        /// What was wrong and how to fix it.
        reason: String,
    },
    /// A run status change that the state machine doesn't allow.
    #[error("run can't move from {from} to {to}")]
    InvalidTransition {
        /// Current status code.
        from: String,
        /// Requested status code.
        to: String,
    },
}

impl CoreError {
    pub(crate) fn parse(kind: &'static str, input: &str, reason: &str) -> Self {
        CoreError::Parse {
            kind,
            input: input.to_owned(),
            reason: reason.to_owned(),
        }
    }
}
