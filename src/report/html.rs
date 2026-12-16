//! A self-contained HTML page: no scripts, no external files, opens anywhere.

use std::fmt::Write;

use crate::core::{MemoryLayout, NodeInfo};
use crate::report::{ReportData, RunRow};

const STYLE: &str = "
:root { --bg: #fff; --fg: #1d1d1f; --muted: #6e6e73; --line: #d2d2d7; --bad: #b3261e; --ok: #1b7f3b; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161617; --fg: #f5f5f7; --muted: #a1a1a6; --line: #3a3a3c; --bad: #ff6b60; --ok: #5bd17d; }
}
body { background: var(--bg); color: var(--fg); font: 14px/1.5 -apple-system, system-ui, sans-serif;
       margin: 0 auto; padding: 24px 16px; max-width: 1200px; }
h1 { font-size: 22px; } h2 { font-size: 17px; margin-top: 32px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
td.n { text-align: right; }
.scroll { overflow-x: auto; }
.muted { color: var(--muted); } .bad { color: var(--bad); } .ok { color: var(--ok); }
pre { white-space: pre-wrap; font-size: 12px; }
";

/// Escapes text for HTML content and attributes.
pub fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn num(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "–".to_owned(), |v| format!("{v:.digits$}"))
}

fn gb(v: Option<u64>) -> String {
    v.map_or_else(|| "–".to_owned(), |b| format!("{:.1}", b as f64 / 1e9))
}

/// Renders the report page.
pub fn render(data: &ReportData) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>shakedown report</title><style>{STYLE}</style></head><body>\n\
         <h1>shakedown report</h1><p class=\"muted\">Plan {} · planned {}</p>\n",
        data.plan_id,
        escape(&data.planned_at)
    );
    hardware(&mut out, data);
    best_for(&mut out, data);
    comparisons(&mut out, data);
    accuracy(&mut out, data);
    results(&mut out, &data.runs);
    failures(&mut out, &data.runs);
    let _ = write!(
        out,
        "<h2>Resolved config</h2><pre>{}</pre>\n</body></html>\n",
        escape(&data.resolved_config)
    );
    out
}

fn hardware(out: &mut String, data: &ReportData) {
    out.push_str("<h2>Hardware</h2><table>");
    let mut row = |k: &str, v: String| {
        let _ = write!(
            out,
            "<tr><th>{}</th><td>{}</td></tr>",
            escape(k),
            escape(&v)
        );
    };
    let node = data
        .node
        .as_ref()
        .and_then(|n| serde_json::from_value::<NodeInfo>(n["node"].clone()).ok());
    if let Some(n) = node {
        node_rows(&n, &mut row);
    }
    if let Some(p) = &data.probes {
        let fmt = |v: Option<f64>, unit: &str| {
            v.map_or_else(|| "not measured".to_owned(), |v| format!("{v:.1} {unit}"))
        };
        row("CPU bandwidth", fmt(p.cpu_bandwidth_gbps, "GB/s"));
        row("GPU bandwidth", fmt(p.gpu_bandwidth_gbps, "GB/s"));
        row("GPU FP16 matmul", fmt(p.gpu_fp16_tflops, "TFLOPS"));
        row("SSD sequential read", fmt(p.ssd_seq_read_gbps, "GB/s"));
        row(
            "SSD random 64 KiB read",
            fmt(p.ssd_random_read_gbps, "GB/s"),
        );
        for warning in &p.warnings {
            row("Probe warning", warning.clone());
        }
    }
    out.push_str("</table>\n");
}

fn best_for(out: &mut String, data: &ReportData) {
    if data.best_for.is_empty() {
        return;
    }
    out.push_str(
        "<h2>Best for…</h2><div class=\"scroll\"><table><tr><th>Model</th><th>Goal</th>\
         <th>Best engine</th><th>Result</th><th>Next best</th></tr>",
    );
    for b in &data.best_for {
        let _ = write!(
            out,
            "<tr><td>{}</td><td>{}</td><td><strong>{}</strong></td><td class=\"n\">{}</td>\
             <td class=\"muted\">{}</td></tr>",
            escape(&b.model),
            escape(&b.goal),
            escape(&b.engine),
            escape(&b.value),
            escape(b.margin.as_deref().unwrap_or("")),
        );
    }
    out.push_str("</table></div>\n");
}

fn comparisons(out: &mut String, data: &ReportData) {
    for c in &data.comparisons {
        let _ = write!(
            out,
            "<h2>{} {} · {} context · {} user{}</h2>",
            escape(&c.model),
            escape(&c.quant),
            c.context_tokens,
            c.concurrency,
            if c.concurrency == 1 { "" } else { "s" }
        );
        if let Some(note) = &c.format_note {
            let _ = write!(out, "<p class=\"muted\">{}</p>", escape(note));
        }
        out.push_str(
            "<div class=\"scroll\"><table><tr><th>Engine</th><th>Format</th><th>Bits/weight</th>\
             <th>Generation tok/s</th><th>Prompt tok/s</th><th>First token ms</th>\
             <th>Memory GB</th></tr>",
        );
        for x in &c.contenders {
            let _ = write!(
                out,
                "<tr><td>{}</td><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
                 <td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td></tr>",
                escape(&x.engine),
                escape(&x.format),
                num(x.bits_per_weight, 1),
                num(x.gen_tokens_per_s, 1),
                num(x.prompt_tokens_per_s, 0),
                num(x.ttft_p50_ms, 0),
                gb(x.peak_mem_bytes),
            );
        }
        out.push_str("</table></div>\n");
    }
}

fn accuracy(out: &mut String, data: &ReportData) {
    if data.prediction_accuracy.is_empty() {
        return;
    }
    out.push_str(
        "<h2>Prediction accuracy</h2><p class=\"muted\">Mean absolute error of the speed \
         predicted before each run, as a share of what was measured.</p>\
         <table><tr><th>Engine</th><th>Runs</th><th>Generation</th><th>Prompt</th></tr>",
    );
    for a in &data.prediction_accuracy {
        let _ = write!(
            out,
            "<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{:.0}%</td>\
             <td class=\"n\">{:.0}%</td></tr>",
            escape(&a.engine),
            a.runs,
            a.gen_error * 100.0,
            a.prompt_error * 100.0,
        );
    }
    out.push_str("</table>\n");
}

/// Machine, board, OS, CPU, memory, GPU and storage rows.
fn node_rows(n: &NodeInfo, row: &mut impl FnMut(&str, String)) {
    let opt = |v: &Option<String>| v.clone().unwrap_or_else(|| "?".to_owned());
    if let Some(b) = &n.board {
        row(
            "Machine",
            format!("{} ({})", opt(&b.product), opt(&b.model_id)),
        );
        row(
            "Board",
            format!("{} ({})", opt(&b.board_id), opt(&b.manufacturer)),
        );
    }
    match &n.os_details {
        Some(o) => row(
            "OS",
            format!(
                "{} {} build {}, {}, {}",
                o.name,
                o.version,
                opt(&o.build),
                opt(&o.kernel),
                n.arch
            ),
        ),
        None => row("OS", format!("{}, {}", n.os, n.arch)),
    }
    row(
        "CPU",
        format!(
            "{}: {} performance + {} efficiency cores",
            n.cpu.model, n.cpu.performance_cores, n.cpu.efficiency_cores
        ),
    );
    let mut memory = format!("{:.1} GB", n.memory.as_gb());
    if let Some(m) = &n.memory_details {
        let layout = m.layout.map_or("", |l| match l {
            MemoryLayout::OnPackage => ", on package",
            MemoryLayout::Soldered => ", soldered",
            MemoryLayout::Slots => ", in slots",
        });
        let speed = m.speed_mts.map_or_else(String::new, |s| format!("-{s}"));
        memory = format!(
            "{memory} {}{speed} ({}){layout}{}",
            opt(&m.kind),
            opt(&m.manufacturer),
            match m.is_upgradeable {
                Some(true) => ", upgradeable",
                Some(false) => ", not upgradeable",
                None => "",
            }
        );
        for module in &m.modules {
            row(
                "Memory module",
                format!(
                    "{}: {:.0} GB {} {}",
                    opt(&module.slot),
                    module.size.as_gb(),
                    opt(&module.kind),
                    module
                        .speed_mts
                        .map_or_else(String::new, |s| format!("{s} MT/s"))
                ),
            );
        }
    }
    row("Memory", memory);
    for gpu in &n.devices {
        let cores = gpu
            .cores
            .map_or_else(String::new, |c| format!(", {c} cores"));
        row("GPU", format!("{}{cores}", gpu.name));
        if let Some(limit) = gpu.wired_limit {
            row(
                "GPU memory limit",
                format!(
                    "{:.1} GB (read only; shakedown never changes it)",
                    limit.as_gb()
                ),
            );
        }
    }
    for d in &n.drives {
        let size = d
            .size
            .map_or_else(String::new, |b| format!("{:.0} GB ", b.as_gb()));
        let place = match d.is_internal {
            Some(true) => ", internal",
            Some(false) => ", external",
            None => "",
        };
        row(
            "Drive",
            format!(
                "{} {size}{}, {}{place}",
                d.model,
                d.medium.label(),
                opt(&d.protocol)
            ),
        );
    }
    if let Some(s) = &n.storage {
        row(
            "Model cache volume",
            format!(
                "{} {} at {}, {:.1} GB free of {:.1} GB",
                opt(&s.model),
                opt(&s.file_system),
                opt(&s.mount_point),
                s.free.as_gb(),
                s.total.as_gb()
            ),
        );
    }
}

fn results(out: &mut String, runs: &[RunRow]) {
    out.push_str(
        "<h2>Results</h2><div class=\"scroll\"><table><tr><th>Engine</th><th>Model</th>\
         <th>Quant</th><th>Ctx</th><th>Users</th><th>Status</th>\
         <th>Prompt tok/s</th><th>Gen tok/s</th><th>Predicted gen</th><th>Error</th>\
         <th>TTFT p50 ms</th><th>Inter-token p50 ms</th><th>Load s</th>\
         <th>Peak GB</th><th>Predicted GB</th><th>Logs</th></tr>\n",
    );
    for r in runs {
        let class = match r.status.as_str() {
            "done" => "ok",
            "failed" | "cleaned" => "bad",
            _ => "muted",
        };
        let status = match &r.reason {
            Some(reason) => format!("{} ({reason})", r.status),
            None => r.status.clone(),
        };
        let error = r
            .gen_error()
            .map_or_else(|| "–".to_owned(), |e| format!("{:+.0}%", e * 100.0));
        let _ = writeln!(
            out,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
             <td class=\"{class}\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td>\
             <td class=\"n\">{}</td><td class=\"n\">{error}</td><td class=\"n\">{}</td>\
             <td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td>{}</td></tr>",
            escape(&r.engine),
            escape(&r.model),
            escape(&r.quant),
            r.context_tokens,
            r.concurrency,
            escape(&status),
            num(r.prompt_tokens_per_s, 0),
            num(r.gen_tokens_per_s, 1),
            num(r.predicted_gen_tokens_per_s, 1),
            num(r.ttft_p50_ms, 0),
            num(r.inter_token_p50_ms, 1),
            num(r.load_time_ms.map(|ms| ms / 1000.0), 1),
            gb(r.peak_mem_bytes),
            gb(r.predicted_mem_bytes),
            log_links(r),
        );
    }
    out.push_str("</table></div>\n");
}

fn failures(out: &mut String, runs: &[RunRow]) {
    let failed: Vec<&RunRow> = runs.iter().filter(|r| r.reason.is_some()).collect();
    if failed.is_empty() {
        return;
    }
    out.push_str("<h2>Failures and skips</h2><table><tr><th>Run</th><th>Reason</th><th>Detail</th><th>Logs</th></tr>\n");
    for r in failed {
        let _ = writeln!(
            out,
            "<tr><td>{} {} ctx {}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            escape(&r.model),
            escape(&r.engine),
            r.context_tokens,
            escape(r.reason.as_deref().unwrap_or_default()),
            escape(r.detail.as_deref().unwrap_or_default()),
            log_links(r)
        );
    }
    out.push_str("</table>\n");
}

fn log_links(r: &RunRow) -> String {
    r.logs
        .iter()
        .map(|(stream, path)| format!("<a href=\"file://{}\">{}</a>", escape(path), escape(stream)))
        .collect::<Vec<_>>()
        .join(" ")
}
