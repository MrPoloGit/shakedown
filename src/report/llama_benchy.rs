//! Export in llama-benchy's JSON report shape (github.com/eugr/llama-benchy), so
//! its field names and metric definitions line up for comparison with forum
//! results. One `BenchmarkReport` object per finished run; llama-benchy's own
//! CLI only ever benchmarks one model, so a multi-run plan exports a JSON array
//! of these, each independently valid against its schema.
//!
//! What doesn't map:
//! - **`ttfr`/`est_ppt`** (raw first byte, latency-adjusted prompt time) are
//!   left out. llama-benchy measures them by probing idle latency separately;
//!   shakedown doesn't, so `e2e_ttft` (time to first *content* token, which
//!   shakedown does measure as `ttft_p50`) is the only timing field filled in.
//! - **`peak_throughput`**: llama-benchy's sliding 1-second-window peak. shakedown
//!   doesn't keep a per-second timeseries, so this is left out rather than guessed.
//! - **`values`** (every raw per-repeat sample): shakedown keeps only the mean and
//!   relative spread per workload, not each repeat's value, so this is always `[]`.
//!   `mean` and `std` are real measurements either way.
//! - **`pp_throughput`/`pp_req_throughput`**: shakedown measures prompt speed once
//!   per request, not separately as a "total across concurrency" figure, so both
//!   fields carry the same (per-request) value.
//! - **`tg_throughput`** (decode speed, total across concurrency) is `concurrency ×
//!   tg_req_throughput`, not shakedown's own `total_tokens_per_s`: that field divides
//!   by the whole request's wall time (prefill included), which badly undercounts
//!   decode throughput whenever the prompt is long and the reply is short.

use serde::Serialize;

use crate::report::{ReportData, RunRow, WorkloadRow};

/// One mean ± spread metric, llama-benchy's `BenchmarkMetric` shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metric {
    /// Mean value.
    pub mean: f64,
    /// Standard deviation across repeats.
    pub std: f64,
    /// Raw per-repeat values; always empty (see module docs).
    pub values: Vec<f64>,
}

fn metric(mean: f64, relative_spread: f64) -> Option<Metric> {
    (mean > 0.0).then(|| Metric {
        mean,
        std: mean * relative_spread,
        values: Vec::new(),
    })
}

/// One workload at one concurrency, llama-benchy's `BenchmarkRun` shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Run {
    /// Concurrent requests.
    pub concurrency: u32,
    /// Prefix tokens already in context before this workload's prompt; always 0
    /// (shakedown doesn't run a separate prefill-then-generate phase).
    pub context_size: u32,
    /// Prompt tokens.
    pub prompt_size: u32,
    /// Generated tokens.
    pub response_size: u32,
    /// Always false; see `context_size`.
    pub is_context_prefill_phase: bool,
    /// Prompt speed (total across concurrency; see module docs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pp_throughput: Option<Metric>,
    /// Prompt speed per request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pp_req_throughput: Option<Metric>,
    /// Generation speed, total across concurrent requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tg_throughput: Option<Metric>,
    /// Generation speed per request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tg_req_throughput: Option<Metric>,
    /// End-to-end time to the first generated token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e2e_ttft: Option<Metric>,
}

/// One run's export, llama-benchy's top-level `BenchmarkReport` shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkReport {
    /// Not an llama-benchy build: this report's shape comes from shakedown.
    pub version: String,
    /// When the plan that produced this run was saved, RFC 3339 UTC.
    pub timestamp: String,
    /// Always "none": shakedown doesn't run llama-benchy's separate latency probe.
    pub latency_mode: String,
    /// Always 0: see `latency_mode`.
    pub latency_ms: f64,
    /// `<model>@<engine>`, since one export can cover several engines.
    pub model: String,
    /// Shakedown always disables prompt caching for repeatable measurements.
    pub prefix_caching_enabled: bool,
    /// Concurrency this run was made at.
    pub max_concurrency: u32,
    /// One entry per workload shape (prompt-heavy, generation-heavy, mixed).
    pub benchmarks: Vec<Run>,
}

fn run(w: &WorkloadRow, concurrency: u32) -> Run {
    let pp = metric(w.prompt_tokens_per_s, w.prompt_spread);
    let tg_req = metric(w.gen_tokens_per_s, w.gen_spread);
    let tg_total = metric(
        w.gen_tokens_per_s * f64::from(concurrency.max(1)),
        w.gen_spread,
    );
    Run {
        concurrency,
        context_size: 0,
        prompt_size: w.prompt_tokens,
        response_size: w.gen_tokens,
        is_context_prefill_phase: false,
        pp_throughput: pp.clone(),
        pp_req_throughput: pp,
        tg_throughput: tg_total,
        tg_req_throughput: tg_req,
        e2e_ttft: metric(w.ttft_p50_ms, 0.0),
    }
}

fn report(run_row: &RunRow) -> BenchmarkReport {
    BenchmarkReport {
        version: format!("shakedown/{}", env!("CARGO_PKG_VERSION")),
        timestamp: String::new(),
        latency_mode: "none".to_owned(),
        latency_ms: 0.0,
        model: format!("{}@{}", run_row.model, run_row.engine),
        prefix_caching_enabled: false,
        max_concurrency: run_row.concurrency,
        benchmarks: run_row
            .workloads
            .iter()
            .map(|w| run(w, run_row.concurrency))
            .collect(),
    }
}

/// Finished runs, each as a llama-benchy-shaped `BenchmarkReport`, pretty JSON.
pub fn to_llama_benchy(data: &ReportData) -> Result<String, serde_json::Error> {
    let reports: Vec<BenchmarkReport> = data
        .runs
        .iter()
        .filter(|r| r.status == "done")
        .map(|r| {
            let mut report = report(r);
            report.timestamp.clone_from(&data.planned_at);
            report
        })
        .collect();
    serde_json::to_string_pretty(&reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::ReportData;

    fn workload(name: &str, prompt: f64, gen_speed: f64, total: f64) -> WorkloadRow {
        WorkloadRow {
            name: name.to_owned(),
            prompt_tokens: 2048,
            gen_tokens: 16,
            prompt_tokens_per_s: prompt,
            gen_tokens_per_s: gen_speed,
            total_tokens_per_s: total,
            gen_spread: 0.02,
            prompt_spread: 0.01,
            ttft_p50_ms: 25.0,
            ttft_p95_ms: 40.0,
        }
    }

    fn done_run() -> RunRow {
        RunRow {
            id: "r1".to_owned(),
            engine: "llama.cpp".to_owned(),
            engine_version: None,
            model: "qwen3-8b".to_owned(),
            quant: "4bit".to_owned(),
            format: "gguf".to_owned(),
            context_tokens: 4096,
            concurrency: 2,
            topology: "single-device".to_owned(),
            role: "baseline".to_owned(),
            status: "done".to_owned(),
            reason: None,
            detail: None,
            prompt_tokens_per_s: Some(900.0),
            gen_tokens_per_s: Some(20.0),
            total_tokens_per_s: Some(38.0),
            ttft_p50_ms: Some(25.0),
            ttft_p95_ms: None,
            inter_token_p50_ms: None,
            inter_token_p95_ms: None,
            load_time_ms: None,
            peak_mem_bytes: None,
            peak_process_mem_bytes: None,
            gen_spread: Some(0.02),
            predicted_gen_tokens_per_s: None,
            predicted_prompt_tokens_per_s: None,
            predicted_mem_bytes: None,
            weights_bytes: None,
            bits_per_weight: None,
            mem_limit_bytes: None,
            workloads: vec![
                workload("prompt-heavy", 900.0, 0.0, 0.0),
                workload("generation-heavy", 0.0, 20.0, 38.0),
            ],
            logs: Vec::new(),
        }
    }

    fn data_with(runs: Vec<RunRow>) -> ReportData {
        ReportData {
            schema_version: 1,
            plan_id: 1,
            planned_at: "2026-12-15T00:00:00Z".to_owned(),
            node: None,
            probes: None,
            resolved_config: String::new(),
            runs,
            comparisons: Vec::new(),
            best_for: Vec::new(),
            prediction_accuracy: Vec::new(),
        }
    }

    #[test]
    fn maps_measured_fields_into_llama_benchys_shape() {
        let json = to_llama_benchy(&data_with(vec![done_run()])).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        let reports = value.as_array().unwrap();
        assert_eq!(reports.len(), 1);
        let report = &reports[0];
        assert_eq!(report["model"], "qwen3-8b@llama.cpp");
        assert_eq!(report["max_concurrency"], 2);
        assert_eq!(report["prefix_caching_enabled"], false);
        assert_eq!(report["timestamp"], "2026-12-15T00:00:00Z");
        let benchmarks = report["benchmarks"].as_array().unwrap();
        assert_eq!(benchmarks.len(), 2);
        let pp = &benchmarks[0];
        assert_eq!(pp["concurrency"], 2);
        assert_eq!(pp["context_size"], 0);
        assert_eq!(pp["is_context_prefill_phase"], false);
        assert_eq!(pp["pp_throughput"]["mean"], 900.0);
        assert!((pp["pp_throughput"]["std"].as_f64().unwrap() - 9.0).abs() < 1e-9);
        assert_eq!(pp["pp_throughput"]["values"].as_array().unwrap().len(), 0);
        assert!(
            pp["tg_throughput"].is_null(),
            "no generation speed on the prompt-heavy row"
        );
        let tg = &benchmarks[1];
        assert_eq!(tg["tg_req_throughput"]["mean"], 20.0, "per request");
        assert_eq!(
            tg["tg_throughput"]["mean"], 40.0,
            "concurrency (2) times the per-request decode speed, not shakedown's own \
             total_tokens_per_s (which includes prefill wall time and would read 38.0 here)"
        );
        assert!(tg["pp_throughput"].is_null());
    }

    #[test]
    fn skips_runs_that_did_not_finish() {
        let mut failed = done_run();
        failed.status = "failed".to_owned();
        let json = to_llama_benchy(&data_with(vec![failed])).unwrap();
        assert_eq!(json, "[]");
    }
}
