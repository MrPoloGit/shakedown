//! Reports from the results store: a static HTML page, plus JSON and CSV
//! exports with plain numbers and units in the key names.

mod html;
pub mod llama_benchy;
pub mod prefix_cache;
pub mod soak;
pub mod stress;
pub mod summary;
pub mod sweep;

use std::path::{Path, PathBuf};

use serde::Serialize;
use thiserror::Error;

use crate::core::{Metrics, RunStatus};
use crate::predict::Prediction;
use crate::probe::ProbeResults;
use crate::store::{PlanId, Store, StoreError};

/// Version of the JSON export.
pub const REPORT_SCHEMA_VERSION: u32 = 1;

/// Errors from reporting.
#[derive(Debug, Error)]
pub enum ReportError {
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// Writing a file failed.
    #[error("writing {path}: {source}")]
    Write {
        /// File.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// JSON encoding failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// Per-workload numbers in an export row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WorkloadRow {
    /// Workload name.
    pub name: String,
    /// Prompt tokens.
    pub prompt_tokens: u32,
    /// Generated tokens per request.
    pub gen_tokens: u32,
    /// Prompt speed.
    pub prompt_tokens_per_s: f64,
    /// Generation speed per request.
    pub gen_tokens_per_s: f64,
    /// Generation across concurrent requests.
    pub total_tokens_per_s: f64,
    /// Relative spread of generation speed.
    pub gen_spread: f64,
    /// Relative spread of prompt speed.
    pub prompt_spread: f64,
    /// Median time to first token.
    pub ttft_p50_ms: f64,
    /// 95th percentile time to first token.
    pub ttft_p95_ms: f64,
}

/// One run in an export. Unmeasured values are omitted, never null.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunRow {
    /// Run ID.
    pub id: String,
    /// Engine.
    pub engine: String,
    /// Engine version (filled in when known).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// Model.
    pub model: String,
    /// Quantization.
    pub quant: String,
    /// Weight format.
    pub format: String,
    /// Context per request.
    pub context_tokens: u32,
    /// Concurrent requests.
    pub concurrency: u32,
    /// Topology.
    pub topology: String,
    /// `baseline` or `variation`.
    pub role: String,
    /// Status code, e.g. `done`, `failed`.
    pub status: String,
    /// Failure or skip reason code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Detail for skips and `other` failures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Prompt speed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_per_s: Option<f64>,
    /// Generation speed per request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tokens_per_s: Option<f64>,
    /// Generation across concurrent requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens_per_s: Option<f64>,
    /// Median time to first token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_p50_ms: Option<f64>,
    /// 95th percentile time to first token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_p95_ms: Option<f64>,
    /// Median time between tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_token_p50_ms: Option<f64>,
    /// 95th percentile time between tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_token_p95_ms: Option<f64>,
    /// Engine start to ready.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_time_ms: Option<f64>,
    /// Peak system memory growth during the run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_mem_bytes: Option<u64>,
    /// Peak engine resident memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_process_mem_bytes: Option<u64>,
    /// Relative spread of generation speed across repeats.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_spread: Option<f64>,
    /// Predicted generation speed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_gen_tokens_per_s: Option<f64>,
    /// Predicted prompt speed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_prompt_tokens_per_s: Option<f64>,
    /// Predicted memory need.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_mem_bytes: Option<u64>,
    /// Size of the weights the engine loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
    /// Weight bits per parameter, from the file size and the model's parameter count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bits_per_weight: Option<f64>,
    /// Memory limit predictions used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_limit_bytes: Option<u64>,
    /// Per-workload numbers.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub workloads: Vec<WorkloadRow>,
    /// Log files, as `(stream, path)`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub logs: Vec<(String, String)>,
}

impl RunRow {
    /// Measured / predicted generation speed minus one, e.g. `-0.12` for 12% slower.
    pub fn gen_error(&self) -> Option<f64> {
        let (m, p) = (self.gen_tokens_per_s?, self.predicted_gen_tokens_per_s?);
        (p > 0.0).then(|| m / p - 1.0)
    }
}

/// Everything a report shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReportData {
    /// Export format version.
    pub schema_version: u32,
    /// Plan number in the store.
    pub plan_id: i64,
    /// When the plan was saved, RFC 3339 UTC.
    pub planned_at: String,
    /// The machine, as discovered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node: Option<serde_json::Value>,
    /// Probe results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probes: Option<ProbeResults>,
    /// Resolved config the plan came from (YAML).
    pub resolved_config: String,
    /// Runs in plan order.
    pub runs: Vec<RunRow>,
    /// The same model on several engines, side by side.
    pub comparisons: Vec<summary::Comparison>,
    /// The best engine for each goal.
    pub best_for: Vec<summary::BestFor>,
    /// How far predictions were from measurements, per engine.
    pub prediction_accuracy: Vec<summary::Accuracy>,
}

/// Reads a plan's results from the store.
pub fn collect(store: &Store, plan: PlanId, node_name: &str) -> Result<ReportData, ReportError> {
    let (resolved_config, planned_at) = store.plan_info(plan)?;
    let node = store.latest_node(node_name)?;
    let probes = node
        .as_ref()
        .and_then(|n| serde_json::from_value::<crate::core::NodeInfo>(n["node"].clone()).ok())
        .and_then(|n| crate::probe::cached(store, &n).ok().flatten());
    let mut runs = Vec::new();
    for record in store.plan_runs(plan)? {
        let metrics = store.metrics(&record.spec.id)?;
        let prediction: Option<Prediction> = store
            .prediction(&record.spec.id)?
            .and_then(|v| serde_json::from_value(v).ok());
        let logs = store.logs(&record.spec.id)?;
        runs.push(row(
            &record.spec,
            &record.status,
            metrics.as_ref(),
            prediction.as_ref(),
            logs,
        ));
    }
    add_bits_per_weight(&mut runs);
    let comparisons = summary::comparisons(&runs);
    let best_for = summary::best_for(&runs);
    let prediction_accuracy = summary::prediction_accuracy(&runs);
    Ok(ReportData {
        schema_version: REPORT_SCHEMA_VERSION,
        plan_id: plan.0,
        planned_at,
        node,
        probes,
        resolved_config,
        runs,
        comparisons,
        best_for,
        prediction_accuracy,
    })
}

/// Fills in bits per weight from each run's weight size and the catalogue's parameter count.
fn add_bits_per_weight(runs: &mut [RunRow]) {
    let Ok(catalog) = crate::models::Catalog::builtin() else {
        return;
    };
    for run in runs {
        let params = catalog.model(&run.model).map(|m| m.params_b);
        if let (Some(bytes), Ok(params)) = (run.weights_bytes, params) {
            run.bits_per_weight = Some(bytes as f64 * 8.0 / (params * 1e9));
        }
    }
}

fn row(
    spec: &crate::core::RunSpec,
    status: &RunStatus,
    metrics: Option<&Metrics>,
    prediction: Option<&Prediction>,
    logs: Vec<(String, String)>,
) -> RunRow {
    let a = &spec.axes;
    let (reason, detail) = match status {
        RunStatus::Failed(r) => (Some(r.code().to_owned()), failure_detail(r)),
        RunStatus::Skipped(r) => (Some(r.code().to_owned()), Some(skip_detail(r))),
        _ => (None, None),
    };
    let m = metrics.cloned().unwrap_or_default();
    RunRow {
        id: spec.id.0.clone(),
        engine: a.engine.to_string(),
        engine_version: None,
        model: a.model.clone(),
        quant: a.quant.to_string(),
        format: spec.format.to_string(),
        context_tokens: a.context.0,
        concurrency: a.concurrency,
        topology: a.topology.to_string(),
        role: if spec.role.is_baseline() {
            "baseline"
        } else {
            "variation"
        }
        .to_owned(),
        status: status.code().to_owned(),
        reason,
        detail,
        prompt_tokens_per_s: m.prompt_tokens_per_s.map(|t| t.0),
        gen_tokens_per_s: m.gen_tokens_per_s.map(|t| t.0),
        total_tokens_per_s: m.total_tokens_per_s.map(|t| t.0),
        ttft_p50_ms: m.ttft_p50.map(|t| t.0),
        ttft_p95_ms: m.ttft_p95.map(|t| t.0),
        inter_token_p50_ms: m.inter_token_p50.map(|t| t.0),
        inter_token_p95_ms: m.inter_token_p95.map(|t| t.0),
        load_time_ms: m.load_time.map(|t| t.0),
        peak_mem_bytes: m.peak_memory.first().map(|b| b.0),
        peak_process_mem_bytes: m.peak_process_memory.map(|b| b.0),
        gen_spread: m.gen_spread,
        predicted_gen_tokens_per_s: prediction.map(|p| p.gen_tokens_per_s.0),
        predicted_prompt_tokens_per_s: prediction.map(|p| p.prompt_tokens_per_s.0),
        predicted_mem_bytes: prediction.map(|p| p.fit.total.0),
        weights_bytes: prediction.map(|p| p.fit.weights.0),
        bits_per_weight: None,
        mem_limit_bytes: prediction.map(|p| p.fit.limit.0),
        workloads: m
            .workloads
            .iter()
            .map(|w| WorkloadRow {
                name: w.name.clone(),
                prompt_tokens: w.prompt_tokens,
                gen_tokens: w.gen_tokens,
                prompt_tokens_per_s: w.prompt_tokens_per_s.0,
                gen_tokens_per_s: w.gen_tokens_per_s.0,
                total_tokens_per_s: w.total_tokens_per_s.0,
                gen_spread: w.gen_spread,
                prompt_spread: w.prompt_spread,
                ttft_p50_ms: w.ttft_p50.0,
                ttft_p95_ms: w.ttft_p95.0,
            })
            .collect(),
        logs,
    }
}

fn failure_detail(reason: &crate::core::FailureReason) -> Option<String> {
    match reason {
        crate::core::FailureReason::Other { message } => Some(message.clone()),
        crate::core::FailureReason::Crash { exit_code: Some(c) } => Some(format!("exit code {c}")),
        _ => None,
    }
}

fn skip_detail(reason: &crate::core::SkipReason) -> String {
    match reason {
        crate::core::SkipReason::LikelyOutOfMemory { after } => {
            format!("run {after} ran out of memory with less")
        }
        crate::core::SkipReason::WontFit { detail }
        | crate::core::SkipReason::Unsupported { detail } => detail.clone(),
    }
}

/// Pretty JSON export.
pub fn to_json(data: &ReportData) -> Result<String, ReportError> {
    Ok(serde_json::to_string_pretty(data)? + "\n")
}

/// Column names of the CSV export.
pub const CSV_COLUMNS: [&str; 21] = [
    "id",
    "engine",
    "model",
    "quant",
    "format",
    "context_tokens",
    "concurrency",
    "topology",
    "role",
    "status",
    "reason",
    "prompt_tokens_per_s",
    "gen_tokens_per_s",
    "total_tokens_per_s",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "inter_token_p50_ms",
    "load_time_ms",
    "peak_mem_bytes",
    "predicted_gen_tokens_per_s",
    "predicted_mem_bytes",
];

/// CSV export: one row per run, empty cells for unmeasured values.
pub fn to_csv(data: &ReportData) -> String {
    let mut out = CSV_COLUMNS.join(",") + "\n";
    let num = |v: Option<f64>| v.map_or_else(String::new, |v| format!("{v:.3}"));
    let int = |v: Option<u64>| v.map_or_else(String::new, |v| v.to_string());
    for r in &data.runs {
        let cells = [
            csv_cell(&r.id),
            csv_cell(&r.engine),
            csv_cell(&r.model),
            csv_cell(&r.quant),
            csv_cell(&r.format),
            r.context_tokens.to_string(),
            r.concurrency.to_string(),
            csv_cell(&r.topology),
            csv_cell(&r.role),
            csv_cell(&r.status),
            csv_cell(r.reason.as_deref().unwrap_or_default()),
            num(r.prompt_tokens_per_s),
            num(r.gen_tokens_per_s),
            num(r.total_tokens_per_s),
            num(r.ttft_p50_ms),
            num(r.ttft_p95_ms),
            num(r.inter_token_p50_ms),
            num(r.load_time_ms),
            int(r.peak_mem_bytes),
            num(r.predicted_gen_tokens_per_s),
            int(r.predicted_mem_bytes),
        ];
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

fn csv_cell(text: &str) -> String {
    if text.contains([',', '"', '\n']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

/// The HTML report.
pub fn to_html(data: &ReportData) -> String {
    html::render(data)
}

/// Writes `index.html`, `results.json` and `results.csv` into `dir`.
pub fn write_all(dir: &Path, data: &ReportData) -> Result<Vec<PathBuf>, ReportError> {
    std::fs::create_dir_all(dir).map_err(|source| ReportError::Write {
        path: dir.to_owned(),
        source,
    })?;
    let llama_benchy_json = llama_benchy::to_llama_benchy(data).unwrap_or_default();
    let files = [
        ("index.html", to_html(data)),
        ("results.json", to_json(data)?),
        ("results.csv", to_csv(data)),
        ("results-llama-benchy.json", llama_benchy_json),
    ];
    let mut written = Vec::new();
    for (name, content) in files {
        let path = dir.join(name);
        std::fs::write(&path, content).map_err(|source| ReportError::Write {
            path: path.clone(),
            source,
        })?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        ContextLen, EngineKind, FailureReason, Quant, RunAxes, RunRole, RunSpec, TokensPerSec,
        Topology,
    };

    fn store_with_runs() -> (Store, PlanId) {
        let mut store = Store::open_in_memory().unwrap();
        let spec = |model: &str| {
            RunSpec::new(
                RunAxes {
                    engine: EngineKind::LlamaCpp,
                    model: model.into(),
                    quant: Quant::Bits4,
                    context: ContextLen(4096),
                    concurrency: 1,
                    topology: Topology::SingleDevice,
                },
                RunRole::Baseline,
            )
        };
        let (ok, bad) = (spec("good, \"model\""), spec("bad"));
        let plan = store
            .save_plan("preset: quick\n", &[ok.clone(), bad.clone()])
            .unwrap();
        for s in [
            RunStatus::Fetching,
            RunStatus::Starting,
            RunStatus::Warming,
            RunStatus::Measuring,
            RunStatus::Checking,
        ] {
            store.transition(&ok.id, &s).unwrap();
        }
        let metrics = Metrics {
            gen_tokens_per_s: Some(TokensPerSec(21.5)),
            ttft_p50: Some(crate::core::Millis(123.456)),
            ..Metrics::default()
        };
        store.record_metrics(&ok.id, &metrics).unwrap();
        store.transition(&ok.id, &RunStatus::Done).unwrap();
        store.transition(&bad.id, &RunStatus::Fetching).unwrap();
        store
            .transition(&bad.id, &RunStatus::Failed(FailureReason::OutOfMemory))
            .unwrap();
        (store, plan)
    }

    #[test]
    fn exports_numbers_and_omits_unmeasured_values() {
        let (store, plan) = store_with_runs();
        let data = collect(&store, plan, "local").unwrap();
        let json: serde_json::Value = serde_json::from_str(&to_json(&data).unwrap()).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["runs"][0]["gen_tokens_per_s"], 21.5);
        assert_eq!(json["runs"][0]["ttft_p50_ms"], 123.456);
        assert!(json["runs"][0].get("prompt_tokens_per_s").is_none());
        assert_eq!(json["runs"][1]["reason"], "out-of-memory");
    }

    #[test]
    fn csv_quotes_awkward_cells_and_has_a_header() {
        let (store, plan) = store_with_runs();
        let csv = to_csv(&collect(&store, plan, "local").unwrap());
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], CSV_COLUMNS.join(","));
        assert!(lines[1].contains("\"good, \"\"model\"\"\""), "{}", lines[1]);
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn html_escapes_and_lists_failures() {
        let (store, plan) = store_with_runs();
        let html = to_html(&collect(&store, plan, "local").unwrap());
        assert!(html.contains("good, &quot;model&quot;"));
        assert!(html.contains("out-of-memory"));
        assert!(html.starts_with("<!doctype html>"));
    }

    #[test]
    fn html_shows_board_os_memory_and_drives() {
        let (mut store, plan) = store_with_runs();
        let node = serde_json::json!({"node": {
            "name": "local", "os": "macOS 26.4.1 (25E253)", "arch": "aarch64",
            "board": {"manufacturer": "Apple", "product": "MacBook Air",
                      "model_id": "Mac14,2", "board_id": "J413AP"},
            "os_details": {"name": "macOS", "version": "26.4.1", "build": "25E253",
                           "kernel": "Darwin 25.4.0"},
            "cpu": {"model": "Apple M2", "performance_cores": 4, "efficiency_cores": 4},
            "memory": "16GiB",
            "memory_details": {"kind": "LPDDR5", "manufacturer": "Hynix",
                               "layout": "on-package", "is_upgradeable": false},
            "devices": [],
            "drives": [{"model": "APPLE SSD AP0512Z", "medium": "ssd",
                        "protocol": "NVMe (Apple Fabric)", "is_internal": true}],
            "storage": {"model": "APPLE SSD AP0512Z", "total": "500GB", "free": "40GB",
                        "mount_point": "/System/Volumes/Data", "file_system": "APFS"}
        }});
        store.save_node("local", &node).unwrap();
        let html = to_html(&collect(&store, plan, "local").unwrap());
        for expected in [
            "MacBook Air (Mac14,2)",
            "J413AP (Apple)",
            "macOS 26.4.1 build 25E253, Darwin 25.4.0",
            "LPDDR5 (Hynix), on package, not upgradeable",
            "APPLE SSD AP0512Z SSD, NVMe (Apple Fabric), internal",
            "APFS at /System/Volumes/Data",
        ] {
            assert!(html.contains(expected), "missing {expected:?} in {html}");
        }
    }
}
