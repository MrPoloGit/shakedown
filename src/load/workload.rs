//! What each run measures. Pure, so the predictor can estimate run time from it.

use serde::{Deserialize, Serialize};

/// Measured repeats per workload, after warmup.
pub const REPEATS: u32 = 3;
/// Generated tokens in each warmup request.
pub const WARMUP_GEN_TOKENS: u32 = 16;
/// Tokens kept free in the context for template and special tokens.
const CONTEXT_MARGIN: u32 = 64;

/// The three workload shapes from the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadKind {
    /// Long input, short output: measures prompt processing.
    PromptHeavy,
    /// Short input, long output: measures generation.
    GenerationHeavy,
    /// Chat-like: medium input and output.
    Mixed,
}

impl WorkloadKind {
    /// Name used in output.
    pub fn as_str(self) -> &'static str {
        match self {
            WorkloadKind::PromptHeavy => "prompt-heavy",
            WorkloadKind::GenerationHeavy => "generation-heavy",
            WorkloadKind::Mixed => "mixed",
        }
    }
}

/// One workload at a fixed size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workload {
    /// Shape.
    pub kind: WorkloadKind,
    /// Prompt length in tokens.
    pub prompt_tokens: u32,
    /// Tokens to generate.
    pub gen_tokens: u32,
}

/// Workloads for a run with this context length per request.
/// Prompt-heavy fills half the context, so longer contexts test deeper prompts.
pub fn workloads_for(context: u32) -> Vec<Workload> {
    let room = context.saturating_sub(CONTEXT_MARGIN).max(64);
    let fit = |kind, prompt: u32, gen_tokens: u32| {
        let gen_tokens = gen_tokens.min(room / 2);
        Workload {
            kind,
            prompt_tokens: prompt.clamp(16, room - gen_tokens),
            gen_tokens,
        }
    };
    vec![
        fit(WorkloadKind::PromptHeavy, context / 2, 16),
        fit(WorkloadKind::GenerationHeavy, 64, 256),
        fit(WorkloadKind::Mixed, context / 8, 128),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workloads_always_fit_the_context() {
        for context in [128, 512, 4096, 16384, 131_072] {
            for w in workloads_for(context) {
                assert!(
                    w.prompt_tokens + w.gen_tokens + CONTEXT_MARGIN <= context.max(128),
                    "{context}: {w:?}"
                );
                assert!(w.gen_tokens > 0 && w.prompt_tokens >= 16);
            }
        }
    }

    #[test]
    fn prompt_heavy_scales_with_context() {
        let small = workloads_for(4096)[0];
        let large = workloads_for(16384)[0];
        assert_eq!(small.prompt_tokens, 2048);
        assert_eq!(large.prompt_tokens, 8192);
    }
}
