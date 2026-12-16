//! JSON and HTML output for a soak-test result: a `results-soak.json` export
//! plus a small self-contained HTML page with one row per iteration, showing
//! how elapsed time, throughput and peak memory moved across the run.

use std::path::{Path, PathBuf};

use crate::core::RunStatus;
use crate::report::ReportError;
use crate::soak::{SoakIteration, SoakResult, SoakStopReason};

const STYLE: &str = "
:root { --bg: #fff; --fg: #1d1d1f; --muted: #6e6e73; --line: #d2d2d7; --bad: #b3261e; --ok: #1b7f3b; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161617; --fg: #f5f5f7; --muted: #a1a1a6; --line: #3a3a3c; --bad: #ff6b60; --ok: #5bd17d; }
}
body { background: var(--bg); color: var(--fg); font: 14px/1.5 -apple-system, system-ui, sans-serif;
       margin: 0 auto; padding: 24px 16px; max-width: 900px; }
h1 { font-size: 22px; } h2 { font-size: 17px; margin-top: 32px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
td.n { text-align: right; }
.muted { color: var(--muted); } .bad { color: var(--bad); } .ok { color: var(--ok); }
tr.saturation td { font-weight: 600; }
";

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn write_file(path: &Path, content: &str) -> Result<(), ReportError> {
    std::fs::write(path, content).map_err(|source| ReportError::Write {
        path: path.to_owned(),
        source,
    })
}

/// Writes `results-soak.json` and `soak.html` into `dir`, creating it if
/// needed. Returns `(json_path, html_path)`.
pub fn write(dir: &Path, result: &SoakResult) -> Result<(PathBuf, PathBuf), ReportError> {
    std::fs::create_dir_all(dir).map_err(|source| ReportError::Write {
        path: dir.to_owned(),
        source,
    })?;
    let json_path = dir.join("results-soak.json");
    write_file(&json_path, &serde_json::to_string_pretty(result)?)?;
    let html_path = dir.join("soak.html");
    write_file(&html_path, &render_html(result))?;
    Ok((json_path, html_path))
}

fn stopped_text(stopped: &SoakStopReason) -> String {
    match stopped {
        SoakStopReason::Failed(reason) => {
            format!("stopped: an iteration failed ({})", reason.code())
        }
        SoakStopReason::Skipped(reason) => {
            format!("stopped: an iteration was skipped ({})", reason.code())
        }
        SoakStopReason::MemoryGrowthDetected {
            at_iteration,
            first_bytes,
            latest_bytes,
            ratio,
        } => format!(
            "stopped: peak memory grew to {:.0}% of the first iteration's ({first_bytes} -> {latest_bytes} bytes) by iteration {at_iteration}, a likely leak",
            ratio * 100.0
        ),
        SoakStopReason::ReachedMaxIterations => {
            "reached the iteration limit without failing or growing in memory".to_owned()
        }
        SoakStopReason::ReachedMaxDuration => {
            "reached the duration limit without failing or growing in memory".to_owned()
        }
    }
}

fn iteration_row(iteration: &SoakIteration) -> String {
    let status_class = match &iteration.status {
        RunStatus::Done => "ok",
        RunStatus::Failed(_) | RunStatus::Skipped(_) => "bad",
        _ => "",
    };
    let gen_tps = iteration
        .metrics
        .as_ref()
        .and_then(|m| m.gen_tokens_per_s)
        .map_or_else(|| "–".to_owned(), |t| t.to_string());
    let peak = iteration
        .metrics
        .as_ref()
        .and_then(|m| {
            m.peak_process_memory
                .or_else(|| m.peak_memory.first().copied())
        })
        .map_or_else(|| "–".to_owned(), |b| b.to_string());
    format!(
        "<tr><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"{status_class}\">{}</td>\
         <td class=\"n\">{}</td><td class=\"n\">{}</td></tr>\n",
        iteration.index,
        escape(&iteration.elapsed.to_string()),
        escape(&iteration.status.to_string()),
        escape(&gen_tps),
        escape(&peak),
    )
}

fn render_html(result: &SoakResult) -> String {
    let mut rows = String::new();
    for iteration in &result.iterations {
        rows.push_str(&iteration_row(iteration));
    }
    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>shakedown soak test</title><style>{STYLE}</style></head><body>\n\
         <h1>shakedown soak test</h1>\n\
         <p class=\"muted\">{} {} {} ctx {} concurrency {}</p>\n\
         <p>{} iterations run. <strong>{}</strong></p>\n\
         <h2>Iterations</h2>\n\
         <table><thead><tr><th class=\"n\">#</th><th class=\"n\">Elapsed</th><th>Status</th>\
         <th class=\"n\">Gen tok/s (per request)</th><th class=\"n\">Peak memory</th></tr></thead>\
         <tbody>\n{rows}</tbody></table>\n\
         </body></html>\n",
        escape(&result.engine.to_string()),
        escape(&result.model),
        escape(&result.quant.to_string()),
        result.context,
        result.concurrency,
        result.iterations.len(),
        escape(&stopped_text(&result.stopped)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::units::{Bytes, Millis, TokensPerSec};
    use crate::core::{ContextLen, EngineKind, Metrics, Quant};

    fn sample_result() -> SoakResult {
        SoakResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            concurrency: 1,
            iterations: vec![
                SoakIteration {
                    index: 1,
                    elapsed: Millis(90_000.0),
                    status: RunStatus::Done,
                    metrics: Some(Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(40.0)),
                        peak_process_memory: Some(Bytes(1_000)),
                        ..Default::default()
                    }),
                },
                SoakIteration {
                    index: 2,
                    elapsed: Millis(91_000.0),
                    status: RunStatus::Done,
                    metrics: Some(Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(39.0)),
                        peak_memory: vec![Bytes(1_600)],
                        ..Default::default()
                    }),
                },
            ],
            stopped: SoakStopReason::MemoryGrowthDetected {
                at_iteration: 2,
                first_bytes: 1_000,
                latest_bytes: 1_600,
                ratio: 1.6,
            },
        }
    }

    #[test]
    fn write_creates_both_files_with_expected_names() {
        let dir =
            std::env::temp_dir().join(format!("shakedown-soak-report-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (json_path, html_path) = write(&dir, &sample_result()).unwrap();
        assert_eq!(json_path, dir.join("results-soak.json"));
        assert_eq!(html_path, dir.join("soak.html"));
        assert!(json_path.exists());
        assert!(html_path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn html_states_the_leak_stop_reason_and_each_iteration() {
        let html = render_html(&sample_result());
        assert!(html.contains("likely leak"));
        assert!(html.contains("160%"));
        assert!(html.contains("1m30s"));
        assert!(html.contains("qwen3-8b"));
    }

    #[test]
    fn html_escapes_model_name() {
        let mut result = sample_result();
        result.model = "<script>".into();
        let html = render_html(&result);
        assert!(!html.contains("<script>"));
        assert!(html.contains("&lt;script&gt;"));
    }
}
