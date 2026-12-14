//! Measured results of one run. Fields not measured are `None` and omitted in output.

use serde::{Deserialize, Serialize};

use crate::core::units::{Bytes, Millis, TokensPerSec};

/// Metrics for one run, aggregated over its measured repeats.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// Prompt processing speed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_per_s: Option<TokensPerSec>,
    /// Generation speed for a single stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_tokens_per_s: Option<TokensPerSec>,
    /// Total generated tokens per second across all concurrent requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens_per_s: Option<TokensPerSec>,
    /// Median time to first token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_p50: Option<Millis>,
    /// 95th percentile time to first token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_p95: Option<Millis>,
    /// Median time between tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_token_p50: Option<Millis>,
    /// 95th percentile time between tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_token_p95: Option<Millis>,
    /// Time from engine start to ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_time: Option<Millis>,
    /// Peak memory per device, indexed like `NodeInfo::devices`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peak_memory: Vec<Bytes>,
    /// Relative spread (stddev / mean) of generation speed across repeats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_spread: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmeasured_fields_are_omitted_from_json() {
        let metrics = Metrics {
            gen_tokens_per_s: Some(TokensPerSec(42.0)),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_string(&metrics).unwrap(),
            r#"{"gen_tokens_per_s":42.0}"#
        );
    }
}
