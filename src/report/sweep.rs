//! JSON and HTML output for a sweep result: a `results-sweep.json` export plus
//! a small self-contained HTML page, independent of the main multi-run report
//! (`report::html`) since a sweep isn't a plan of independent runs — it's two
//! one-dimensional sweeps sharing a fixed engine, model, context and concurrency.

use std::path::{Path, PathBuf};

use crate::core::{Metrics, RunStatus};
use crate::report::ReportError;
use crate::sweep::SweepResult;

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

/// Writes `results-sweep.json` and `sweep.html` into `dir`, creating it if
/// needed. Returns `(json_path, html_path)`.
pub fn write(dir: &Path, result: &SweepResult) -> Result<(PathBuf, PathBuf), ReportError> {
    std::fs::create_dir_all(dir).map_err(|source| ReportError::Write {
        path: dir.to_owned(),
        source,
    })?;
    let json_path = dir.join("results-sweep.json");
    write_file(&json_path, &serde_json::to_string_pretty(result)?)?;
    let html_path = dir.join("sweep.html");
    write_file(&html_path, &render_html(result))?;
    Ok((json_path, html_path))
}

fn status_class(status: &RunStatus) -> &'static str {
    match status {
        RunStatus::Done => "ok",
        RunStatus::Failed(_) | RunStatus::Skipped(_) => "bad",
        _ => "",
    }
}

fn gen_tps(metrics: Option<&Metrics>) -> String {
    metrics
        .and_then(|m| m.gen_tokens_per_s)
        .map_or_else(|| "–".to_owned(), |t| t.to_string())
}

fn prompt_tps(metrics: Option<&Metrics>) -> String {
    metrics
        .and_then(|m| m.prompt_tokens_per_s)
        .map_or_else(|| "–".to_owned(), |t| t.to_string())
}

fn peak_memory(metrics: Option<&Metrics>) -> String {
    metrics
        .and_then(|m| {
            m.peak_process_memory
                .or_else(|| m.peak_memory.first().copied())
        })
        .map_or_else(|| "–".to_owned(), |b| b.to_string())
}

fn render_html(result: &SweepResult) -> String {
    let mut quant_rows = String::new();
    for run in &result.quant_runs {
        quant_rows.push_str(&format!(
            "<tr><td>{}</td><td class=\"{}\">{}</td><td class=\"n\">{}</td>\
             <td class=\"n\">{}</td><td class=\"n\">{}</td></tr>\n",
            escape(&run.quant.to_string()),
            status_class(&run.status),
            escape(&run.status.to_string()),
            escape(&gen_tps(run.metrics.as_ref())),
            escape(&prompt_tps(run.metrics.as_ref())),
            escape(&peak_memory(run.metrics.as_ref())),
        ));
    }

    let kv_section = if result.kv_cache_runs.is_empty() {
        let reason = match result.kv_cache_sweep_quant {
            None if result.engine == crate::core::EngineKind::LlamaCpp => {
                "no quant has a download source for this model, so there was nothing to hold fixed"
            }
            None => "this engine doesn't support a KV-cache-type override",
            Some(_) => "no KV-cache-type runs were recorded",
        };
        format!("<p class=\"muted\">KV-cache-type sweep skipped: {reason}.</p>\n")
    } else {
        let mut rows = String::new();
        for run in &result.kv_cache_runs {
            rows.push_str(&format!(
                "<tr><td>{}</td><td class=\"{}\">{}</td><td class=\"n\">{}</td>\
                 <td class=\"n\">{}</td><td class=\"n\">{}</td></tr>\n",
                escape(run.kv_cache_type.as_str()),
                status_class(&run.status),
                escape(&run.status.to_string()),
                escape(&gen_tps(run.metrics.as_ref())),
                escape(&peak_memory(run.metrics.as_ref())),
                escape(&prompt_tps(run.metrics.as_ref())),
            ));
        }
        format!(
            "<p class=\"muted\">Weights held at {}.</p>\n\
             <table><thead><tr><th>KV-cache type</th><th>Status</th>\
             <th class=\"n\">Gen tok/s</th><th class=\"n\">Peak memory</th>\
             <th class=\"n\">Prompt tok/s</th></tr></thead><tbody>\n{rows}</tbody></table>\n",
            escape(
                &result
                    .kv_cache_sweep_quant
                    .map_or_else(|| "–".to_owned(), |q| q.to_string())
            ),
        )
    };

    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>shakedown sweep</title><style>{STYLE}</style></head><body>\n\
         <h1>shakedown sweep</h1>\n\
         <p class=\"muted\">{} {} ctx {} concurrency {}</p>\n\
         <h2>Quantization</h2>\n\
         <table><thead><tr><th>Quant</th><th>Status</th>\
         <th class=\"n\">Gen tok/s</th><th class=\"n\">Prompt tok/s</th>\
         <th class=\"n\">Peak memory</th></tr></thead><tbody>\n{quant_rows}</tbody></table>\n\
         <h2>KV-cache type</h2>\n\
         {kv_section}\
         </body></html>\n",
        escape(&result.engine.to_string()),
        escape(&result.model),
        result.context,
        result.concurrency,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::units::TokensPerSec;
    use crate::core::{ContextLen, EngineKind, Quant};
    use crate::engines::KvCacheType;
    use crate::sweep::{KvCacheSweepRun, QuantSweepRun};

    fn sample_result() -> SweepResult {
        SweepResult {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            context: ContextLen(8192),
            concurrency: 1,
            kv_cache_sweep_quant: Some(Quant::Bits4),
            quant_runs: vec![QuantSweepRun {
                quant: Quant::Bits4,
                status: RunStatus::Done,
                metrics: Some(Metrics {
                    gen_tokens_per_s: Some(TokensPerSec(40.0)),
                    ..Default::default()
                }),
            }],
            kv_cache_runs: vec![KvCacheSweepRun {
                kv_cache_type: KvCacheType::Q4_0,
                status: RunStatus::Done,
                metrics: Some(Metrics {
                    gen_tokens_per_s: Some(TokensPerSec(35.0)),
                    ..Default::default()
                }),
            }],
        }
    }

    #[test]
    fn write_creates_both_files_with_expected_names() {
        let dir = std::env::temp_dir().join(format!(
            "shakedown-sweep-report-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (json_path, html_path) = write(&dir, &sample_result()).unwrap();
        assert_eq!(json_path, dir.join("results-sweep.json"));
        assert_eq!(html_path, dir.join("sweep.html"));
        assert!(json_path.exists());
        assert!(html_path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn json_output_round_trips_the_result() {
        let dir = std::env::temp_dir().join(format!(
            "shakedown-sweep-report-test-json-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (json_path, _) = write(&dir, &sample_result()).unwrap();
        let text = std::fs::read_to_string(&json_path).unwrap();
        let back: SweepResult = serde_json::from_str(&text).unwrap();
        assert_eq!(back, sample_result());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn html_shows_kv_cache_rows_when_recorded() {
        let html = render_html(&sample_result());
        assert!(html.contains("q4_0"));
        assert!(html.contains("35.0 tok/s"));
    }

    #[test]
    fn html_explains_skipped_kv_cache_sweep() {
        let mut result = sample_result();
        result.engine = EngineKind::Mlx;
        result.kv_cache_sweep_quant = None;
        result.kv_cache_runs.clear();
        let html = render_html(&result);
        assert!(html.contains("doesn't support a KV-cache-type override"));
        assert!(!html.contains("<th>KV-cache type</th>"));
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
