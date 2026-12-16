//! Load generator: builds prompts of exact token length, streams requests and
//! turns chunk timings into metrics. The same code measures every engine.

pub mod prompt;
pub mod sanity;
pub mod stats;
pub mod stream;
pub mod workload;

use std::time::{Duration, Instant};

use futures_util::future::join_all;

use crate::core::{Metrics, Millis, TokensPerSec, WorkloadMetrics};
use crate::engines::Endpoint;
use stats::{RequestStats, mean, percentile, relative_spread, request_stats};
use stream::{Request, StreamError, stream_once};
use workload::{WARMUP_GEN_TOKENS, Workload, WorkloadKind};

/// How to drive the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadOptions {
    /// Concurrent requests per repeat.
    pub concurrency: u32,
    /// Measured repeats per workload.
    pub repeats: u32,
    /// Longest wait for any chunk (including the first) before calling it a hang.
    pub stall: Duration,
}

/// Measured metrics plus a sample of generated text for the sanity check.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    /// Metrics (load time and memory are filled in by the runner).
    pub metrics: Metrics,
    /// Text from the last generation-heavy request.
    pub sample_text: String,
}

fn seed(workload: usize, repeat: u32, slot: u32) -> u64 {
    (workload as u64) << 40 | u64::from(repeat) << 20 | u64::from(slot)
}

/// One short request per workload, so the first measured request doesn't pay
/// for shader compilation or cold caches. Returns the generated text.
pub async fn warm_up(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    workloads: &[Workload],
    stall: Duration,
) -> Result<String, StreamError> {
    let mut text = String::new();
    for (i, w) in workloads.iter().enumerate() {
        let prompt = prompt::build(client, endpoint, seed(i, 999, 0), w.prompt_tokens).await?;
        let request = Request {
            prompt: prompt.text,
            max_tokens: WARMUP_GEN_TOKENS.min(w.gen_tokens),
        };
        text = stream_once(client, endpoint, &request, stall).await?.text();
    }
    Ok(text)
}

/// Relative spread of the relevant speed above which a workload is measured again.
const MAX_SPREAD: f64 = 0.10;
/// Extra rounds of repeats allowed per workload when the speed is noisy.
const MAX_RERUNS: u32 = 2;

type Repeat = (Vec<RequestStats>, Duration);

/// Runs every workload `repeats` times at the given concurrency. A noisy workload
/// is measured again (up to `MAX_RERUNS` times) and its steadiest round is kept.
/// `progress` gets a short line after each repeat.
pub async fn measure(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    workloads: &[Workload],
    options: LoadOptions,
    mut progress: impl FnMut(String),
) -> Result<Measured, StreamError> {
    let mut per_workload = Vec::new();
    let mut sample_text = String::new();
    for (i, w) in workloads.iter().enumerate() {
        let mut best: Option<(f64, Vec<Repeat>)> = None;
        let mut reruns = 0;
        loop {
            let mut repeats = Vec::new();
            for repeat in 0..options.repeats.max(1) {
                let (requests, wall, text) =
                    one_repeat(client, endpoint, i, w, repeat + reruns * 100, options).await?;
                if w.kind == WorkloadKind::GenerationHeavy || sample_text.is_empty() {
                    sample_text = text;
                }
                let gen_mean = mean(
                    &requests
                        .iter()
                        .map(|r| r.gen_tokens_per_s)
                        .collect::<Vec<_>>(),
                );
                progress(format!(
                    "{} repeat {}/{}: {:.1} tok/s generation",
                    w.kind.as_str(),
                    repeat + 1,
                    options.repeats,
                    gen_mean
                ));
                repeats.push((requests, wall));
            }
            let spread = steadiness(w.kind, &repeats);
            if best.as_ref().is_none_or(|(s, _)| spread < *s) {
                best = Some((spread, repeats));
            }
            if spread <= MAX_SPREAD || reruns >= MAX_RERUNS {
                break;
            }
            reruns += 1;
            progress(format!(
                "{} varied {:.0}% across repeats; measuring again ({reruns}/{MAX_RERUNS})",
                w.kind.as_str(),
                spread * 100.0
            ));
        }
        let (_, repeats) = best.unwrap_or_default();
        per_workload.push((*w, aggregate(w, &repeats, options.concurrency, reruns)));
    }
    Ok(Measured {
        metrics: summarize(&per_workload),
        sample_text,
    })
}

/// How much the speed that matters for this workload varied across its repeats.
fn steadiness(kind: WorkloadKind, repeats: &[Repeat]) -> f64 {
    let per_repeat: Vec<f64> = repeats
        .iter()
        .map(|(r, _)| {
            let speeds: Vec<f64> = r
                .iter()
                .map(|s| match kind {
                    WorkloadKind::PromptHeavy => s.prompt_tokens_per_s,
                    _ => s.gen_tokens_per_s,
                })
                .collect();
            mean(&speeds)
        })
        .collect();
    relative_spread(&per_repeat)
}

async fn one_repeat(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    index: usize,
    w: &Workload,
    repeat: u32,
    options: LoadOptions,
) -> Result<(Vec<RequestStats>, Duration, String), StreamError> {
    let mut prompts = Vec::new();
    for slot in 0..options.concurrency.max(1) {
        prompts.push(
            prompt::build(client, endpoint, seed(index, repeat, slot), w.prompt_tokens).await?,
        );
    }
    let start = Instant::now();
    let futures = prompts.iter().map(|p| {
        let request = Request {
            prompt: p.text.clone(),
            max_tokens: w.gen_tokens,
        };
        async move { stream_once(client, endpoint, &request, options.stall).await }
    });
    let results = join_all(futures).await;
    let wall = start.elapsed();
    let mut stats = Vec::new();
    let mut text = String::new();
    for (result, prompt) in results.into_iter().zip(&prompts) {
        let result = result?;
        result.ensure_uncached()?;
        let prompt_tokens = result
            .prompt_tokens
            .or(prompt.tokens)
            .unwrap_or(w.prompt_tokens);
        text = result.text();
        if let Some(s) = request_stats(
            &result.chunks,
            result.total,
            prompt_tokens,
            result.completion_tokens,
        ) {
            stats.push(s);
        }
    }
    Ok((stats, wall, text))
}

fn aggregate(
    w: &Workload,
    repeats: &[(Vec<RequestStats>, Duration)],
    concurrency: u32,
    reruns: u32,
) -> WorkloadMetrics {
    let all: Vec<&RequestStats> = repeats.iter().flat_map(|(r, _)| r).collect();
    let field = |f: fn(&RequestStats) -> f64| all.iter().map(|r| f(r)).collect::<Vec<_>>();
    let repeat_gen: Vec<f64> = repeats
        .iter()
        .map(|(r, _)| mean(&r.iter().map(|s| s.gen_tokens_per_s).collect::<Vec<_>>()))
        .collect();
    let repeat_prompt: Vec<f64> = repeats
        .iter()
        .map(|(r, _)| mean(&r.iter().map(|s| s.prompt_tokens_per_s).collect::<Vec<_>>()))
        .collect();
    let totals: Vec<f64> = repeats
        .iter()
        .map(|(r, wall)| {
            let tokens: u32 = r.iter().map(|s| s.gen_tokens).sum();
            f64::from(tokens) / wall.as_secs_f64().max(1e-9)
        })
        .collect();
    let ttft = field(|r| r.ttft_ms);
    let inter: Vec<f64> = all
        .iter()
        .flat_map(|r| r.inter_token_ms.iter().copied())
        .collect();
    WorkloadMetrics {
        name: w.kind.as_str().to_owned(),
        prompt_tokens: all.first().map_or(w.prompt_tokens, |r| r.prompt_tokens),
        gen_tokens: all.first().map_or(w.gen_tokens, |r| r.gen_tokens),
        repeats: repeats.len() as u32,
        reruns,
        concurrency,
        prompt_tokens_per_s: TokensPerSec(mean(&field(|r| r.prompt_tokens_per_s))),
        gen_tokens_per_s: TokensPerSec(mean(&repeat_gen)),
        total_tokens_per_s: TokensPerSec(mean(&totals)),
        gen_spread: relative_spread(&repeat_gen),
        prompt_spread: relative_spread(&repeat_prompt),
        ttft_p50: Millis(percentile(&ttft, 50.0)),
        ttft_p95: Millis(percentile(&ttft, 95.0)),
        inter_token_p50: Millis(percentile(&inter, 50.0)),
        inter_token_p95: Millis(percentile(&inter, 95.0)),
    }
}

/// Headline numbers: prompt speed from prompt-heavy, generation from
/// generation-heavy, latency from the chat-like mixed workload.
fn summarize(per_workload: &[(Workload, WorkloadMetrics)]) -> Metrics {
    let find = |kind| {
        per_workload
            .iter()
            .find(|(w, _)| w.kind == kind)
            .map(|(_, m)| m)
    };
    let prompt = find(WorkloadKind::PromptHeavy);
    let gen_heavy = find(WorkloadKind::GenerationHeavy);
    let mixed = find(WorkloadKind::Mixed).or(gen_heavy);
    Metrics {
        prompt_tokens_per_s: prompt.map(|m| m.prompt_tokens_per_s),
        gen_tokens_per_s: gen_heavy.map(|m| m.gen_tokens_per_s),
        total_tokens_per_s: gen_heavy.map(|m| m.total_tokens_per_s),
        ttft_p50: mixed.map(|m| m.ttft_p50),
        ttft_p95: mixed.map(|m| m.ttft_p95),
        inter_token_p50: gen_heavy.map(|m| m.inter_token_p50),
        inter_token_p95: gen_heavy.map(|m| m.inter_token_p95),
        gen_spread: gen_heavy.map(|m| m.gen_spread),
        workloads: per_workload.iter().map(|(_, m)| m.clone()).collect(),
        ..Metrics::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repeat(prompt_speed: f64, gen_speed: f64) -> Repeat {
        let stats = RequestStats {
            prompt_tokens: 100,
            gen_tokens: 16,
            ttft_ms: 10.0,
            prompt_tokens_per_s: prompt_speed,
            gen_tokens_per_s: gen_speed,
            inter_token_ms: Vec::new(),
            total: Duration::from_secs(1),
        };
        (vec![stats], Duration::from_secs(1))
    }

    #[test]
    fn steady_speeds_are_not_remeasured_and_noisy_ones_are() {
        let steady = [
            repeat(900.0, 70.0),
            repeat(905.0, 71.0),
            repeat(898.0, 70.5),
        ];
        let noisy = [
            repeat(900.0, 50.0),
            repeat(905.0, 71.0),
            repeat(898.0, 90.0),
        ];
        assert!(steadiness(WorkloadKind::GenerationHeavy, &steady) < MAX_SPREAD);
        assert!(steadiness(WorkloadKind::GenerationHeavy, &noisy) > MAX_SPREAD);
    }

    #[test]
    fn each_workload_is_judged_by_its_own_speed() {
        // Generation speed is wild but prompt speed is steady: a prompt-heavy
        // run only generates a few tokens, so its generation speed doesn't matter.
        let repeats = [
            repeat(900.0, 50.0),
            repeat(905.0, 71.0),
            repeat(898.0, 90.0),
        ];
        assert!(steadiness(WorkloadKind::PromptHeavy, &repeats) < MAX_SPREAD);
        assert!(steadiness(WorkloadKind::Mixed, &repeats) > MAX_SPREAD);
    }
}
