//! Agentic prefix-cache reuse test: sends a sequence of completions sharing
//! a long prefix (simulating an agent's repeated system-prompt/tool-schema
//! block) against one live engine, with its own prompt cache left on, and
//! compares against a control sequence with no shared prefix — looking for
//! the speedup (lower time-to-first-token, growing `cached_tokens`) that
//! prefix-cache reuse should produce only in the shared-prefix sequence.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::core::units::as_number;
use crate::core::{ContextLen, EngineKind, Millis, Quant, RunAxes, Topology};
use crate::engines::Endpoint;
use crate::load::prompt::filler;
use crate::load::stream::{Request, stream_once_with_cache};
use crate::run::{LiveEngine, Runner};

/// Words in the long shared-prefix block (≈ a system-prompt/tool-schema block).
pub const PREFIX_WORDS: usize = 1500;
/// Words in each turn's unique suffix.
pub const SUFFIX_WORDS: usize = 40;
/// Requests sent per condition (shared-prefix and control each get this many).
pub const TURNS: u32 = 5;
/// Tokens generated per request — short, so timing is dominated by prompt
/// handling (where a prefix cache helps), not generation.
pub const GEN_TOKENS: u32 = 16;
/// How long to wait for a chunk before giving up on one request.
pub const STALL: Duration = Duration::from_secs(60);
/// Cached prompt tokens a turn must report to count as real reuse. The
/// shared block is about 2000 tokens, so anything much smaller is noise.
pub const MIN_CACHED_TOKENS: u32 = 100;
/// Shared-prefix mean TTFT must come in under this fraction of the control's
/// to count as a speedup when the engine reports no cached tokens.
pub const TTFT_SPEEDUP_RATIO: f64 = 0.7;

/// Fixes engine, model, quant and context for the test. Concurrency is
/// always 1 — this test is about one conversation's turns in sequence, not load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCacheConfig {
    /// Engine to test.
    pub engine: EngineKind,
    /// Logical model name from the catalogue.
    pub model: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Context length the engine is started with.
    pub context: ContextLen,
}

impl PrefixCacheConfig {
    /// The run axes used to launch the engine (concurrency fixed at 1).
    pub fn axes(&self) -> RunAxes {
        RunAxes {
            engine: self.engine,
            model: self.model.clone(),
            quant: self.quant,
            context: self.context,
            concurrency: 1,
            topology: Topology::SingleDevice,
        }
    }
}

/// One request's timing and cache stats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixCacheTurn {
    /// 1-based turn number.
    pub turn: u32,
    /// Time from send to the first generated chunk; `None` if nothing
    /// generated (e.g. an error — see `error`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_millis",
        deserialize_with = "deserialize_opt_millis"
    )]
    pub ttft: Option<Millis>,
    /// Time from send to the end of the stream.
    #[serde(
        serialize_with = "as_number::millis",
        deserialize_with = "deserialize_millis"
    )]
    pub total: Millis,
    /// Prompt tokens the engine reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    /// Prompt tokens the engine said it served from its cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    /// Set instead of the above when the request itself failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn serialize_opt_millis<S: serde::Serializer>(
    value: &Option<Millis>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(millis) => as_number::millis(millis, serializer),
        None => serializer.serialize_none(),
    }
}

fn deserialize_opt_millis<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Millis>, D::Error> {
    Ok(Option::<f64>::deserialize(deserializer)?.map(Millis))
}

fn deserialize_millis<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Millis, D::Error> {
    f64::deserialize(deserializer).map(Millis)
}

/// One sequence of turns (either the shared-prefix condition or the control).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixCacheCondition {
    /// `"shared-prefix"` or `"control"`.
    pub label: String,
    /// Requests in order.
    pub turns: Vec<PrefixCacheTurn>,
}

/// What the test concluded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "verdict")]
pub enum PrefixCacheVerdict {
    /// The engine reused the shared prefix: later shared-prefix turns
    /// reported cached tokens, or were clearly faster than the control.
    CacheReuseObserved {
        /// What was seen, in plain words.
        evidence: String,
    },
    /// No sign of reuse: no cached tokens reported and no speedup past the
    /// control, or every turn failed.
    NoCacheReuseObserved {
        /// Why reuse wasn't seen, or why nothing could be judged.
        detail: String,
    },
}

/// Full result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixCacheResult {
    /// Engine tested.
    pub engine: EngineKind,
    /// Logical model name.
    pub model: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Context length.
    pub context: ContextLen,
    /// Turns that reuse a shared prefix.
    pub shared_prefix: PrefixCacheCondition,
    /// Turns with no shared prefix.
    pub control: PrefixCacheCondition,
    /// The conclusion.
    pub verdict: PrefixCacheVerdict,
}

/// Error launching the engine — the one way this feature can fail outright
/// (individual request failures during the test are recorded per-turn instead).
#[derive(Debug, thiserror::Error)]
#[error("couldn't launch the engine: {0:?}")]
pub struct LaunchError(pub crate::core::FailureReason);

/// A fixed block of text simulating a long system-prompt/tool-schema block
/// an agent framework resends every turn.
fn shared_prefix_text() -> String {
    filler(0x00C0_FFEE, PREFIX_WORDS)
}

/// One shared-prefix turn's prompt: the fixed prefix plus a unique suffix.
fn shared_prefix_turn_prompt(turn: u32) -> String {
    format!(
        "{} {}",
        shared_prefix_text(),
        filler(0xA6E7_0000 + turn as u64, SUFFIX_WORDS)
    )
}

/// One control turn's prompt: same total length, no shared prefix at all.
fn control_turn_prompt(turn: u32) -> String {
    filler(0x000C_0717_0000 + turn as u64, PREFIX_WORDS + SUFFIX_WORDS)
}

/// Sends `TURNS` requests built by `prompt_for` against `endpoint`, with the
/// engine's own prompt cache left on, recording each turn's timing and cache
/// stats (or its error, if the request itself failed).
async fn run_condition(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    label: &str,
    prompt_for: impl Fn(u32) -> String,
) -> PrefixCacheCondition {
    let mut turns = Vec::with_capacity(TURNS as usize);
    for turn in 1..=TURNS {
        let request = Request {
            prompt: prompt_for(turn),
            max_tokens: GEN_TOKENS,
        };
        match stream_once_with_cache(client, endpoint, &request, STALL, true).await {
            Ok(result) => turns.push(PrefixCacheTurn {
                turn,
                ttft: result
                    .chunks
                    .first()
                    .map(|(d, _)| Millis::from_secs(d.as_secs_f64())),
                total: Millis::from_secs(result.total.as_secs_f64()),
                prompt_tokens: result.prompt_tokens,
                cached_tokens: result.cached_tokens,
                error: None,
            }),
            Err(e) => turns.push(PrefixCacheTurn {
                turn,
                ttft: None,
                total: Millis(0.0),
                prompt_tokens: None,
                cached_tokens: None,
                error: Some(e.to_string()),
            }),
        }
    }
    PrefixCacheCondition {
        label: label.to_owned(),
        turns,
    }
}

/// Mean TTFT over turns 2 onward that produced a first chunk, or `None` if
/// there are none. Turn 1 is always a cold miss, so it's excluded.
fn mean_later_ttft(condition: &PrefixCacheCondition) -> Option<f64> {
    let values: Vec<f64> = condition
        .turns
        .iter()
        .filter(|t| t.turn >= 2)
        .filter_map(|t| t.ttft.map(|m| m.0))
        .collect();
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

/// Looks at turns 2 onward (turn 1 is always a cold miss in both conditions)
/// and decides whether the shared-prefix condition shows reuse the control
/// doesn't. A shared-prefix turn after the first reporting at least
/// `MIN_CACHED_TOKENS` cached tokens is direct evidence and wins outright.
/// Otherwise the mean TTFT of shared-prefix turns 2+ must be under
/// `TTFT_SPEEDUP_RATIO` of the control's, which is a weaker signal since
/// load noise and warm-up can shift TTFT, so the ratio is set well below 1.
fn judge(
    shared_prefix: &PrefixCacheCondition,
    control: &PrefixCacheCondition,
) -> PrefixCacheVerdict {
    if let Some(turn) = shared_prefix
        .turns
        .iter()
        .find(|t| t.turn >= 2 && t.cached_tokens.unwrap_or(0) >= MIN_CACHED_TOKENS)
    {
        let cached = turn.cached_tokens.unwrap_or(0);
        return PrefixCacheVerdict::CacheReuseObserved {
            evidence: format!("turn {} reported {cached} cached prompt tokens", turn.turn),
        };
    }

    let any_timing = shared_prefix
        .turns
        .iter()
        .chain(control.turns.iter())
        .any(|t| t.ttft.is_some());
    if !any_timing {
        return PrefixCacheVerdict::NoCacheReuseObserved {
            detail: "every request failed, so there is no timing data to compare".to_owned(),
        };
    }

    match (mean_later_ttft(shared_prefix), mean_later_ttft(control)) {
        (Some(shared), Some(control)) if shared < control * TTFT_SPEEDUP_RATIO => {
            PrefixCacheVerdict::CacheReuseObserved {
                evidence: format!(
                    "no cached tokens reported, but turns 2+ averaged {shared:.0} ms to first token with a shared prefix versus {control:.0} ms for the control"
                ),
            }
        }
        (Some(shared), Some(control)) => PrefixCacheVerdict::NoCacheReuseObserved {
            detail: format!(
                "no substantial cached tokens reported on turns 2+, and shared-prefix TTFT ({shared:.0} ms) wasn't under {:.0}% of the control's ({control:.0} ms)",
                TTFT_SPEEDUP_RATIO * 100.0
            ),
        },
        _ => PrefixCacheVerdict::NoCacheReuseObserved {
            detail: "not enough successful turns after the first to compare time to first token"
                .to_owned(),
        },
    }
}

/// Launches the engine, runs both conditions, tears it down, and judges the
/// result. The only way this returns `Err` is if launching the engine itself
/// fails — individual request failures during either condition are recorded
/// per-turn in the result instead.
pub async fn run_prefix_cache_test(
    runner: &mut Runner<'_>,
    config: &PrefixCacheConfig,
) -> Result<PrefixCacheResult, LaunchError> {
    let live: LiveEngine = runner
        .launch_live(&config.axes())
        .await
        .map_err(LaunchError)?;
    let client = reqwest::Client::new();
    let shared_prefix = run_condition(
        &client,
        &live.endpoint,
        "shared-prefix",
        shared_prefix_turn_prompt,
    )
    .await;
    let control = run_condition(&client, &live.endpoint, "control", control_turn_prompt).await;
    runner.stop_live(live).await;
    let verdict = judge(&shared_prefix, &control);
    Ok(PrefixCacheResult {
        engine: config.engine,
        model: config.model.clone(),
        quant: config.quant,
        context: config.context,
        shared_prefix,
        control,
        verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_turn(turn: u32, ttft_ms: f64, cached: Option<u32>) -> PrefixCacheTurn {
        PrefixCacheTurn {
            turn,
            ttft: Some(Millis(ttft_ms)),
            total: Millis(ttft_ms + 100.0),
            prompt_tokens: Some(2000),
            cached_tokens: cached,
            error: None,
        }
    }

    fn failed_turn(turn: u32) -> PrefixCacheTurn {
        PrefixCacheTurn {
            turn,
            ttft: None,
            total: Millis(0.0),
            prompt_tokens: None,
            cached_tokens: None,
            error: Some("engine answered 500".to_owned()),
        }
    }

    fn condition(label: &str, turns: Vec<PrefixCacheTurn>) -> PrefixCacheCondition {
        PrefixCacheCondition {
            label: label.to_owned(),
            turns,
        }
    }

    #[test]
    fn shared_prefix_turns_share_the_prefix_but_differ_overall() {
        let one = shared_prefix_turn_prompt(1);
        let two = shared_prefix_turn_prompt(2);
        assert!(one.starts_with(&shared_prefix_text()));
        assert!(two.starts_with(&shared_prefix_text()));
        assert_ne!(one, two);
    }

    #[test]
    fn control_turns_are_long_but_share_no_prefix() {
        let one = control_turn_prompt(1);
        let two = control_turn_prompt(2);
        let shared = shared_prefix_turn_prompt(1);
        let words = |s: &str| s.split_whitespace().count();
        assert!(words(&one).abs_diff(PREFIX_WORDS + SUFFIX_WORDS) <= 5);
        assert!(words(&two).abs_diff(PREFIX_WORDS + SUFFIX_WORDS) <= 5);
        let head = |s: &str| s.split_whitespace().take(20).collect::<Vec<_>>().join(" ");
        assert_ne!(head(&one), head(&two));
        assert_ne!(head(&one), head(&shared));
        assert_ne!(head(&two), head(&shared));
    }

    #[test]
    fn cached_tokens_on_a_later_shared_turn_is_reuse() {
        let shared = condition(
            "shared-prefix",
            vec![
                ok_turn(1, 900.0, Some(0)),
                ok_turn(2, 880.0, Some(1900)),
                ok_turn(3, 870.0, Some(1950)),
            ],
        );
        let control = condition(
            "control",
            vec![ok_turn(1, 900.0, None), ok_turn(2, 890.0, None)],
        );
        assert!(matches!(
            judge(&shared, &control),
            PrefixCacheVerdict::CacheReuseObserved { .. }
        ));
    }

    #[test]
    fn tiny_cached_count_is_not_reuse() {
        let shared = condition(
            "shared-prefix",
            vec![ok_turn(1, 900.0, None), ok_turn(2, 890.0, Some(4))],
        );
        let control = condition(
            "control",
            vec![ok_turn(1, 900.0, None), ok_turn(2, 895.0, None)],
        );
        assert!(matches!(
            judge(&shared, &control),
            PrefixCacheVerdict::NoCacheReuseObserved { .. }
        ));
    }

    #[test]
    fn faster_shared_prefix_without_cached_tokens_is_reuse() {
        let shared = condition(
            "shared-prefix",
            vec![
                ok_turn(1, 900.0, None),
                ok_turn(2, 300.0, None),
                ok_turn(3, 320.0, None),
            ],
        );
        let control = condition(
            "control",
            vec![
                ok_turn(1, 910.0, None),
                ok_turn(2, 900.0, None),
                ok_turn(3, 905.0, None),
            ],
        );
        assert!(matches!(
            judge(&shared, &control),
            PrefixCacheVerdict::CacheReuseObserved { .. }
        ));
    }

    #[test]
    fn no_cached_tokens_and_no_speedup_is_no_reuse() {
        let shared = condition(
            "shared-prefix",
            vec![
                ok_turn(1, 900.0, None),
                ok_turn(2, 890.0, None),
                ok_turn(3, 910.0, None),
            ],
        );
        let control = condition(
            "control",
            vec![
                ok_turn(1, 900.0, None),
                ok_turn(2, 905.0, None),
                ok_turn(3, 895.0, None),
            ],
        );
        assert!(matches!(
            judge(&shared, &control),
            PrefixCacheVerdict::NoCacheReuseObserved { .. }
        ));
    }

    #[test]
    fn all_failed_turns_is_no_reuse_with_detail() {
        let shared = condition("shared-prefix", (1..=TURNS).map(failed_turn).collect());
        let control = condition("control", (1..=TURNS).map(failed_turn).collect());
        match judge(&shared, &control) {
            PrefixCacheVerdict::NoCacheReuseObserved { detail } => {
                assert!(detail.contains("every request failed"));
            }
            other => panic!("expected no reuse, got {other:?}"),
        }
    }

    #[test]
    fn turn_one_only_data_is_no_reuse_not_a_panic() {
        let shared = condition(
            "shared-prefix",
            vec![ok_turn(1, 900.0, None), failed_turn(2)],
        );
        let control = condition("control", vec![ok_turn(1, 900.0, None)]);
        assert!(matches!(
            judge(&shared, &control),
            PrefixCacheVerdict::NoCacheReuseObserved { .. }
        ));
    }

    #[test]
    fn turn_serializes_millis_as_numbers_and_round_trips() {
        let turn = ok_turn(2, 250.5, Some(1900));
        let json = serde_json::to_string(&turn).unwrap();
        assert!(json.contains("\"ttft\":250.5"), "{json}");
        let back: PrefixCacheTurn = serde_json::from_str(&json).unwrap();
        assert_eq!(back, turn);
        let failed = failed_turn(3);
        let json = serde_json::to_string(&failed).unwrap();
        assert!(!json.contains("ttft"), "{json}");
        let back: PrefixCacheTurn = serde_json::from_str(&json).unwrap();
        assert_eq!(back, failed);
    }
}
