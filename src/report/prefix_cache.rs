//! JSON and HTML output for a prefix-cache test: a `results-prefix-cache.json`
//! export plus a small self-contained HTML page with the verdict up top and
//! one table per condition, independent of the main multi-run report since
//! this test runs no tracked plan.

use std::path::{Path, PathBuf};

use crate::prefix_cache::{PrefixCacheCondition, PrefixCacheResult, PrefixCacheVerdict};
use crate::report::ReportError;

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
.verdict { border-left: 4px solid var(--line); padding: 8px 12px; margin: 16px 0; }
.verdict.ok { border-color: var(--ok); } .verdict.bad { border-color: var(--bad); }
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

/// Writes `results-prefix-cache.json` and `prefix-cache.html` into `dir`,
/// creating it if needed. Returns `(json_path, html_path)`.
pub fn write(dir: &Path, result: &PrefixCacheResult) -> Result<(PathBuf, PathBuf), ReportError> {
    std::fs::create_dir_all(dir).map_err(|source| ReportError::Write {
        path: dir.to_owned(),
        source,
    })?;
    let json_path = dir.join("results-prefix-cache.json");
    write_file(&json_path, &serde_json::to_string_pretty(result)?)?;
    let html_path = dir.join("prefix-cache.html");
    write_file(&html_path, &render_html(result))?;
    Ok((json_path, html_path))
}

fn verdict_text(verdict: &PrefixCacheVerdict) -> (&'static str, &'static str, String) {
    match verdict {
        PrefixCacheVerdict::CacheReuseObserved { evidence } => (
            "ok",
            "Prefix-cache reuse observed",
            format!("The engine reused the shared prefix. {evidence}."),
        ),
        PrefixCacheVerdict::NoCacheReuseObserved { detail } => (
            "bad",
            "No prefix-cache reuse observed",
            format!("The engine did not show reuse of the shared prefix. {detail}."),
        ),
    }
}

fn opt_text<T: ToString>(value: Option<T>) -> String {
    value.map_or_else(|| "–".to_owned(), |v| v.to_string())
}

fn condition_table(condition: &PrefixCacheCondition) -> String {
    let mut rows = String::new();
    for turn in &condition.turns {
        let ttft = opt_text(turn.ttft.map(|m| format!("{:.0} ms", m.0)));
        let outcome = match &turn.error {
            Some(error) => format!("<span class=\"bad\">{}</span>", escape(error)),
            None => format!("{:.0} ms", turn.total.0),
        };
        rows.push_str(&format!(
            "<tr><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
             <td class=\"n\">{}</td><td class=\"n\">{}</td></tr>\n",
            turn.turn,
            escape(&ttft),
            outcome,
            opt_text(turn.prompt_tokens),
            opt_text(turn.cached_tokens),
        ));
    }
    format!(
        "<h2>{}</h2>\n<table><thead><tr><th>Turn</th><th class=\"n\">TTFT</th>\
         <th class=\"n\">Total / error</th><th class=\"n\">Prompt tokens</th>\
         <th class=\"n\">Cached tokens</th></tr></thead><tbody>\n{rows}</tbody></table>\n",
        escape(&condition.label),
    )
}

fn render_html(result: &PrefixCacheResult) -> String {
    let (class, headline, detail) = verdict_text(&result.verdict);
    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>shakedown prefix-cache test</title><style>{STYLE}</style></head><body>\n\
         <h1>shakedown prefix-cache test</h1>\n\
         <p class=\"muted\">{} {} {} ctx {}</p>\n\
         <div class=\"verdict {class}\"><strong class=\"{class}\">{}</strong><br>{}</div>\n\
         {}{}\
         </body></html>\n",
        escape(&result.engine.to_string()),
        escape(&result.model),
        escape(&result.quant.to_string()),
        result.context,
        escape(headline),
        escape(&detail),
        condition_table(&result.shared_prefix),
        condition_table(&result.control),
    )
}
