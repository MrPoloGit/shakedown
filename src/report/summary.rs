//! What a reader wants from a finished plan: the same model side by side on each
//! engine, the best engine for each goal, and how well the predictions held up.
//! Pure functions over the run rows, so they test without hardware.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::report::RunRow;

/// Weights differing by more than this share count as different formats.
const FORMAT_TOLERANCE: f64 = 0.03;

/// One engine's result in a comparison.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Contender {
    /// Run ID, to find logs.
    pub run_id: String,
    /// Engine.
    pub engine: String,
    /// Weight format, e.g. `gguf`.
    pub format: String,
    /// Bits per weight of the files it loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bits_per_weight: Option<f64>,
    /// Generation speed per request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tokens_per_s: Option<f64>,
    /// Prompt speed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_per_s: Option<f64>,
    /// Generation across all concurrent requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens_per_s: Option<f64>,
    /// Median time to first token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_p50_ms: Option<f64>,
    /// Peak memory growth during the run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_mem_bytes: Option<u64>,
}

/// The same model and settings on several engines.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    /// Logical model.
    pub model: String,
    /// Quantization asked for.
    pub quant: String,
    /// Context per request.
    pub context_tokens: u32,
    /// Concurrent requests.
    pub concurrency: u32,
    /// Engines compared, fastest generation first.
    pub contenders: Vec<Contender>,
    /// Set when the engines didn't load identical weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format_note: Option<String>,
}

/// The engine that wins one goal for one model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BestFor {
    /// Model the choice is for.
    pub model: String,
    /// The goal, in words.
    pub goal: String,
    /// Winning engine.
    pub engine: String,
    /// Its value, with units.
    pub value: String,
    /// How the second place compares, e.g. `ollama is 4% behind`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<String>,
}

/// How far one engine's predictions were from what was measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Accuracy {
    /// Engine.
    pub engine: String,
    /// Runs with both a prediction and a measurement.
    pub runs: usize,
    /// Mean absolute error of generation speed, as a share of the measurement.
    pub gen_error: f64,
    /// Mean absolute error of prompt speed, as a share of the measurement.
    pub prompt_error: f64,
}

fn done(runs: &[RunRow]) -> impl Iterator<Item = &RunRow> {
    runs.iter()
        .filter(|r| r.status == "done" && r.gen_tokens_per_s.is_some())
}

/// Groups finished runs that differ only in engine; groups of one engine are left out.
pub fn comparisons(runs: &[RunRow]) -> Vec<Comparison> {
    let mut groups: BTreeMap<(String, String, u32, u32), Vec<&RunRow>> = BTreeMap::new();
    for run in done(runs) {
        let key = (
            run.model.clone(),
            run.quant.clone(),
            run.context_tokens,
            run.concurrency,
        );
        groups.entry(key).or_default().push(run);
    }
    groups
        .into_iter()
        .filter(|(_, members)| members.len() > 1)
        .map(
            |((model, quant, context_tokens, concurrency), mut members)| {
                members.sort_by(|a, b| {
                    b.gen_tokens_per_s
                        .partial_cmp(&a.gen_tokens_per_s)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let contenders: Vec<Contender> = members.iter().map(|r| contender(r)).collect();
                let format_note = format_note(&contenders);
                Comparison {
                    model,
                    quant,
                    context_tokens,
                    concurrency,
                    contenders,
                    format_note,
                }
            },
        )
        .collect()
}

fn contender(run: &RunRow) -> Contender {
    Contender {
        run_id: run.id.clone(),
        engine: run.engine.clone(),
        format: run.format.clone(),
        bits_per_weight: run.bits_per_weight,
        gen_tokens_per_s: run.gen_tokens_per_s,
        prompt_tokens_per_s: run.prompt_tokens_per_s,
        total_tokens_per_s: run.total_tokens_per_s,
        ttft_p50_ms: run.ttft_p50_ms,
        peak_mem_bytes: run.peak_mem_bytes,
    }
}

/// Says when engines ran different weight files, so the speeds aren't a pure engine comparison.
fn format_note(contenders: &[Contender]) -> Option<String> {
    let first = contenders.first()?;
    let differs = contenders.iter().any(|c| {
        c.format != first.format
            || match (c.bits_per_weight, first.bits_per_weight) {
                (Some(a), Some(b)) => (a - b).abs() / b > FORMAT_TOLERANCE,
                _ => false,
            }
    });
    if !differs {
        return None;
    }
    let parts: Vec<String> = contenders
        .iter()
        .map(|c| {
            let bits = c
                .bits_per_weight
                .map_or_else(String::new, |b| format!(" {b:.1} bits/weight"));
            format!("{} {}{bits}", c.engine, c.format)
        })
        .collect();
    Some(format!(
        "Same model family, different weights: {}. Differences include the format, not only the engine.",
        parts.join("; ")
    ))
}

/// The best engine for each goal, per model, over the models with two or more engines.
pub fn best_for(runs: &[RunRow]) -> Vec<BestFor> {
    let all = comparisons(runs);
    let mut out = Vec::new();
    let models: std::collections::BTreeSet<&str> = all.iter().map(|c| c.model.as_str()).collect();
    for model in models {
        let of_model: Vec<&Comparison> = all.iter().filter(|c| c.model == model).collect();
        let one_user = of_model
            .iter()
            .filter(|c| c.concurrency == 1)
            .min_by_key(|c| c.context_tokens);
        let longest = of_model
            .iter()
            .max_by_key(|c| (c.context_tokens, c.concurrency == 1));
        let many = of_model
            .iter()
            .filter(|c| c.concurrency > 1)
            .max_by_key(|c| c.concurrency);
        let mut add = |goal: &str, c: Option<&&Comparison>, pick: Pick| {
            if let Some(best) = c.and_then(|c| winner(model, goal, c, pick)) {
                out.push(best);
            }
        };
        add("One user: fastest generation", one_user, Pick::Gen);
        add("One user: fastest to first token", one_user, Pick::Ttft);
        add(
            "Long prompts: fastest prompt processing",
            longest,
            Pick::Prompt,
        );
        add("Many users: most total throughput", many, Pick::Total);
        add("Smallest memory", one_user, Pick::Memory);
    }
    out
}

#[derive(Clone, Copy)]
enum Pick {
    Gen,
    Ttft,
    Prompt,
    Total,
    Memory,
}

fn winner(model: &str, goal: &str, c: &Comparison, pick: Pick) -> Option<BestFor> {
    // (value, higher is better, formatter)
    let value = |x: &Contender| -> Option<f64> {
        match pick {
            Pick::Gen => x.gen_tokens_per_s,
            Pick::Ttft => x.ttft_p50_ms,
            Pick::Prompt => x.prompt_tokens_per_s,
            Pick::Total => x.total_tokens_per_s,
            Pick::Memory => x.peak_mem_bytes.map(|b| b as f64),
        }
    };
    let higher_is_better = matches!(pick, Pick::Gen | Pick::Prompt | Pick::Total);
    let mut ranked: Vec<(&Contender, f64)> = c
        .contenders
        .iter()
        .filter_map(|x| Some((x, value(x)?)))
        .filter(|(_, v)| *v > 0.0)
        .collect();
    ranked.sort_by(|a, b| {
        let ord = a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal);
        if higher_is_better { ord.reverse() } else { ord }
    });
    let (best, best_value) = ranked.first()?;
    let text = match pick {
        Pick::Gen | Pick::Total => format!("{best_value:.1} tokens/s"),
        Pick::Prompt => format!("{best_value:.0} tokens/s"),
        Pick::Ttft => format!("{best_value:.0} ms"),
        Pick::Memory => format!("{:.1} GB", best_value / 1e9),
    };
    let margin = ranked.get(1).map(|(second, v)| {
        let behind = if higher_is_better {
            1.0 - v / best_value
        } else {
            v / best_value - 1.0
        };
        format!("{} is {:.0}% behind", second.engine, behind * 100.0)
    });
    let context = format!("{} context, {} users", c.context_tokens, c.concurrency);
    Some(BestFor {
        model: model.to_owned(),
        goal: format!("{goal} ({context})"),
        engine: best.engine.clone(),
        value: text,
        margin,
    })
}

/// Mean absolute prediction error per engine, over finished runs.
pub fn prediction_accuracy(runs: &[RunRow]) -> Vec<Accuracy> {
    let mut by_engine: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    for run in done(runs) {
        let gen_error = run.gen_error();
        let prompt_error = match (run.prompt_tokens_per_s, run.predicted_prompt_tokens_per_s) {
            (Some(m), Some(p)) if p > 0.0 => Some(m / p - 1.0),
            _ => None,
        };
        if let (Some(g), Some(p)) = (gen_error, prompt_error) {
            by_engine
                .entry(run.engine.as_str())
                .or_default()
                .push((g.abs(), p.abs()));
        }
    }
    by_engine
        .into_iter()
        .map(|(engine, errors)| {
            let n = errors.len() as f64;
            Accuracy {
                engine: engine.to_owned(),
                runs: errors.len(),
                gen_error: errors.iter().map(|e| e.0).sum::<f64>() / n,
                prompt_error: errors.iter().map(|e| e.1).sum::<f64>() / n,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(engine: &str, format: &str, bits: f64, gen_speed: f64, prompt: f64, mem: u64) -> RunRow {
        RunRow {
            id: format!("{engine}-id"),
            engine: engine.to_owned(),
            engine_version: None,
            model: "qwen3-8b".to_owned(),
            quant: "4bit".to_owned(),
            format: format.to_owned(),
            context_tokens: 4096,
            concurrency: 1,
            topology: "single-device".to_owned(),
            role: "baseline".to_owned(),
            status: "done".to_owned(),
            reason: None,
            detail: None,
            prompt_tokens_per_s: Some(prompt),
            gen_tokens_per_s: Some(gen_speed),
            total_tokens_per_s: Some(gen_speed),
            ttft_p50_ms: Some(2000.0 / gen_speed),
            ttft_p95_ms: None,
            inter_token_p50_ms: None,
            inter_token_p95_ms: None,
            load_time_ms: None,
            peak_mem_bytes: Some(mem),
            peak_process_mem_bytes: None,
            gen_spread: None,
            predicted_gen_tokens_per_s: Some(20.0),
            predicted_prompt_tokens_per_s: Some(200.0),
            predicted_mem_bytes: None,
            weights_bytes: None,
            bits_per_weight: Some(bits),
            mem_limit_bytes: None,
            workloads: Vec::new(),
            logs: Vec::new(),
        }
    }

    fn three() -> Vec<RunRow> {
        vec![
            run("llama.cpp", "gguf", 4.9, 20.0, 210.0, 6_000_000_000),
            run("mlx", "mlx", 4.5, 24.0, 300.0, 5_500_000_000),
            run("ollama", "gguf", 4.9, 19.0, 200.0, 6_100_000_000),
        ]
    }

    #[test]
    fn engines_on_the_same_model_are_compared_fastest_first() {
        let all = comparisons(&three());
        assert_eq!(all.len(), 1);
        let engines: Vec<_> = all[0]
            .contenders
            .iter()
            .map(|c| c.engine.as_str())
            .collect();
        assert_eq!(engines, ["mlx", "llama.cpp", "ollama"]);
    }

    #[test]
    fn a_comparison_across_formats_says_so_and_identical_weights_do_not() {
        let note = comparisons(&three())[0].format_note.clone().unwrap();
        assert!(note.contains("mlx mlx 4.5 bits/weight") && note.contains("llama.cpp gguf 4.9"));
        let same = vec![
            run("llama.cpp", "gguf", 4.9, 20.0, 210.0, 1),
            run("ollama", "gguf", 4.9, 19.0, 200.0, 1),
        ];
        assert_eq!(comparisons(&same)[0].format_note, None);
    }

    #[test]
    fn a_single_engine_or_a_failed_run_makes_no_comparison() {
        assert!(comparisons(&three()[..1]).is_empty());
        let mut runs = three();
        runs[1].status = "failed".to_owned();
        runs[2].status = "skipped".to_owned();
        assert!(comparisons(&runs).is_empty());
    }

    #[test]
    fn the_best_engine_is_named_per_goal_with_the_margin() {
        let best = best_for(&three());
        let find = |goal: &str| best.iter().find(|b| b.goal.starts_with(goal)).unwrap();
        let gen_best = find("One user: fastest generation");
        assert_eq!(
            (gen_best.engine.as_str(), gen_best.value.as_str()),
            ("mlx", "24.0 tokens/s")
        );
        assert_eq!(gen_best.margin.as_deref(), Some("llama.cpp is 17% behind"));
        assert_eq!(find("Long prompts").engine, "mlx");
        assert_eq!(find("Smallest memory").engine, "mlx");
        assert_eq!(find("Smallest memory").value, "5.5 GB");
        assert!(
            best.iter().all(|b| !b.goal.starts_with("Many users")),
            "no goal is reported without data for it"
        );
    }

    #[test]
    fn prediction_error_is_the_mean_absolute_share_per_engine() {
        let accuracy = prediction_accuracy(&three());
        let mlx = accuracy.iter().find(|a| a.engine == "mlx").unwrap();
        // measured 24 against 20 predicted: 20% off; prompt 300 against 200: 50% off.
        assert!((mlx.gen_error - 0.2).abs() < 1e-9 && (mlx.prompt_error - 0.5).abs() < 1e-9);
        assert_eq!(mlx.runs, 1);
    }
}
