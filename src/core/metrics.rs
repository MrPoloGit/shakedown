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
    /// Peak resident memory of the engine process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_process_memory: Option<Bytes>,
    /// Results per workload, in the order they ran.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workloads: Vec<WorkloadMetrics>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// Results of one workload (e.g. `prompt-heavy`), over its measured repeats.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkloadMetrics {
    /// Workload name.
    pub name: String,
    /// Prompt length in tokens, as the engine counted it.
    pub prompt_tokens: u32,
    /// Tokens generated per request.
    pub gen_tokens: u32,
    /// Measured repeats.
    pub repeats: u32,
    /// Extra rounds of repeats taken because the speed was noisy.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reruns: u32,
    /// Concurrent requests per repeat.
    pub concurrency: u32,
    /// Mean prompt speed per request.
    pub prompt_tokens_per_s: TokensPerSec,
    /// Mean generation speed per request.
    pub gen_tokens_per_s: TokensPerSec,
    /// Generated tokens per second across concurrent requests.
    pub total_tokens_per_s: TokensPerSec,
    /// Relative spread (stddev / mean) of generation speed across repeats.
    pub gen_spread: f64,
    /// Relative spread (stddev / mean) of prompt speed across repeats.
    #[serde(default)]
    pub prompt_spread: f64,
    /// Median time to first token.
    pub ttft_p50: Millis,
    /// 95th percentile time to first token.
    pub ttft_p95: Millis,
    /// Median time between tokens.
    pub inter_token_p50: Millis,
    /// 95th percentile time between tokens.
    pub inter_token_p95: Millis,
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
