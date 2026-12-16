//! JSON and HTML output for a stress-test result: a `results-stress.json`
//! export plus a small self-contained HTML page, independent of the main
//! multi-run report (`report::html`) since a stress run isn't a plan of
//! independent runs — it's one escalating ladder with its own stopping logic.

use std::path::{Path, PathBuf};

use crate::report::ReportError;
use crate::stress::{StressLevel, StressResult, StressStopReason};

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

/// Writes `results-stress.json` and `stress.html` into `dir`, creating it if
/// needed. Returns `(json_path, html_path)`.
pub fn write(dir: &Path, result: &StressResult) -> Result<(PathBuf, PathBuf), ReportError> {
    std::fs::create_dir_all(dir).map_err(|source| ReportError::Write {
        path: dir.to_owned(),
        source,
    })?;
    let json_path = dir.join("results-stress.json");
    write_file(&json_path, &serde_json::to_string_pretty(result)?)?;
    let html_path = dir.join("stress.html");
    write_file(&html_path, &render_html(result))?;
    Ok((json_path, html_path))
}

fn stopped_text(stopped: &StressStopReason) -> String {
    match stopped {
        StressStopReason::Failed(reason) => format!("stopped: a level failed ({})", reason.code()),
        StressStopReason::Skipped(reason) => {
            format!("stopped: a level was skipped ({})", reason.code())
        }
        StressStopReason::ThroughputDegraded {
            at_concurrency,
            ratio,
        } => format!(
            "stopped: throughput at concurrency {at_concurrency} fell to {:.0}% of the concurrency=1 baseline",
            ratio * 100.0
        ),
        StressStopReason::ReachedTopOfLadder => {
            "reached the top of the concurrency ladder without failing or degrading".to_owned()
        }
    }
}

fn level_row(level: &StressLevel, saturation_point: Option<u32>) -> String {
    let is_saturation = saturation_point == Some(level.concurrency);
    let row_class = if is_saturation {
        " class=\"saturation\""
    } else {
        ""
    };
    let gen_tps = level
        .metrics
        .as_ref()
        .and_then(|m| m.gen_tokens_per_s)
        .map_or_else(|| "–".to_owned(), |t| t.to_string());
    let total = level
        .metrics
        .as_ref()
        .and_then(|m| m.total_tokens_per_s)
        .map_or_else(|| "–".to_owned(), |t| t.to_string());
    let ttft_p50 = level
        .metrics
        .as_ref()
        .and_then(|m| m.ttft_p50)
        .map_or_else(|| "–".to_owned(), |t| t.to_string());
    let status_class = match &level.status {
        crate::core::RunStatus::Done => "ok",
        crate::core::RunStatus::Failed(_) | crate::core::RunStatus::Skipped(_) => "bad",
        _ => "",
    };
    format!(
        "<tr{row_class}><td class=\"n\">{}</td><td class=\"{status_class}\">{}</td>\
         <td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td></tr>\n",
        level.concurrency,
        escape(&level.status.to_string()),
        escape(&gen_tps),
        escape(&total),
        escape(&ttft_p50),
    )
}

fn render_html(result: &StressResult) -> String {
    let mut rows = String::new();
    for level in &result.levels {
        rows.push_str(&level_row(level, result.saturation_point));
    }
    let saturation_text = result.saturation_point.map_or_else(
        || "none (even concurrency=1 didn't complete)".to_owned(),
        |c| c.to_string(),
    );
    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>shakedown stress test</title><style>{STYLE}</style></head><body>\n\
         <h1>shakedown stress test</h1>\n\
         <p class=\"muted\">{} {} {} ctx {}</p>\n\
         <p>Saturation point: <strong>{saturation_text}</strong> concurrent requests.</p>\n\
         <p class=\"muted\">{}</p>\n\
         <h2>Levels</h2>\n\
         <table><thead><tr><th>Concurrency</th><th>Status</th>\
         <th class=\"n\">Gen tok/s (per request)</th><th class=\"n\">Total tok/s</th>\
         <th class=\"n\">TTFT p50</th></tr></thead><tbody>\n{rows}</tbody></table>\n\
         </body></html>\n",
        escape(&result.engine.to_string()),
        escape(&result.model),
        escape(&result.quant.to_string()),
        result.context,
        escape(&stopped_text(&result.stopped)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::units::TokensPerSec;
    use crate::core::{ContextLen, EngineKind, Quant, RunStatus};

    fn sample_result() -> StressResult {
        StressResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            levels: vec![
                StressLevel {
                    concurrency: 1,
                    status: RunStatus::Done,
                    metrics: Some(crate::core::Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(40.0)),
                        ..Default::default()
                    }),
                },
                StressLevel {
                    concurrency: 2,
                    status: RunStatus::Done,
                    metrics: Some(crate::core::Metrics {
                        gen_tokens_per_s: Some(TokensPerSec(15.0)),
                        ..Default::default()
                    }),
                },
            ],
            saturation_point: Some(1),
            stopped: StressStopReason::ThroughputDegraded {
                at_concurrency: 2,
                ratio: 0.375,
            },
        }
    }

    #[test]
    fn write_creates_both_files_with_expected_names() {
        let dir = std::env::temp_dir().join(format!(
            "shakedown-stress-report-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (json_path, html_path) = write(&dir, &sample_result()).unwrap();
        assert_eq!(json_path, dir.join("results-stress.json"));
        assert_eq!(html_path, dir.join("stress.html"));
        assert!(json_path.exists());
        assert!(html_path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn json_output_round_trips_the_result() {
        let dir = std::env::temp_dir().join(format!(
            "shakedown-stress-report-test-json-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (json_path, _) = write(&dir, &sample_result()).unwrap();
        let text = std::fs::read_to_string(&json_path).unwrap();
        let back: StressResult = serde_json::from_str(&text).unwrap();
        assert_eq!(back, sample_result());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn html_mentions_saturation_point_and_stop_reason() {
        let html = render_html(&sample_result());
        assert!(html.contains("Saturation point"));
        assert!(html.contains('1'));
        assert!(html.contains("37%") || html.contains("38%"));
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
