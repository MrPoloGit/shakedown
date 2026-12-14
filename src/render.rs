//! Text and JSON output for `shakedown plan`.

use std::fmt::Write;

use serde::Serialize;
use shakedown::config::ResolvedConfig;
use shakedown::core::{Millis, RunRole};
use shakedown::plan::{DropReason, Plan, PlannedRun};

/// Version of the JSON plan output.
const PLAN_JSON_VERSION: u32 = 1;

/// Human-readable plan.
pub fn plan_text(
    cfg: &ResolvedConfig,
    plan: &Plan,
    summary: bool,
    is_profile_auto: bool,
) -> String {
    let mut out = String::new();
    let profile = match (&cfg.profile, is_profile_auto) {
        (Some(p), true) => format!("{p} (assumed from Apple Silicon; discovery comes in phase 1)"),
        (Some(p), false) => p.clone(),
        (None, _) => "none".to_owned(),
    };
    let _ = writeln!(
        out,
        "Preset   {}    Profile  {profile}    Mode  {}",
        cfg.preset, cfg.mode
    );
    let _ = writeln!(out, "Matrix   {}", plan.formula);
    let _ = writeln!(
        out,
        "Filters  {} excluded, {} outside `only` → {} runs",
        plan.excluded,
        plan.outside_only,
        plan.expanded - plan.excluded - plan.outside_only
    );
    let _ = writeln!(
        out,
        "Budgets  {} dropped → {} runs ({} baselines)",
        plan.dropped.len(),
        plan.runs.len(),
        plan.baselines()
    );
    if !summary && !plan.runs.is_empty() {
        out.push('\n');
        out.push_str(&run_table(&plan.runs.iter().collect::<Vec<_>>(), None));
    }
    if !plan.dropped.is_empty() {
        let _ = writeln!(out, "\nDropped to fit budgets ({}):", plan.dropped.len());
        if !summary {
            let runs: Vec<_> = plan.dropped.iter().map(|d| &d.run).collect();
            let reasons: Vec<_> = plan.dropped.iter().map(|d| d.reason).collect();
            out.push_str(&run_table(&runs, Some(&reasons)));
        }
    }
    let _ = writeln!(
        out,
        "\nDownloads  {} sets, {}",
        plan.downloads.len(),
        plan.download_size().human()
    );
    if !summary {
        let width = plan
            .downloads
            .iter()
            .map(|d| d.key.model.len())
            .max()
            .unwrap_or(0);
        for d in &plan.downloads {
            let _ = writeln!(
                out,
                "  {:<width$}  {:<5}  {:<11}  {:>9}",
                d.key.model,
                d.key.quant.as_str(),
                d.key.format.as_str(),
                d.size.human()
            );
        }
    }
    let _ = writeln!(
        out,
        "Disk       {} of {} budget",
        plan.download_size().human(),
        cfg.limits.disk
    );
    let _ = writeln!(
        out,
        "Time       ~{} downloads + ~{} runs = ~{} of {} budget",
        rounded(plan.download_time()),
        rounded(plan.run_time()),
        rounded(plan.total_time()),
        cfg.limits.time
    );
    out.push_str(
        "\nSizes and times are placeholder estimates until probes and prediction (phase 1).\n",
    );
    out
}

fn run_table(runs: &[&PlannedRun], reasons: Option<&[DropReason]>) -> String {
    let model_width = runs
        .iter()
        .map(|r| r.spec.axes.model.len())
        .max()
        .unwrap_or(5)
        .max(5);
    let mut out = String::new();
    let last = if reasons.is_some() {
        "Dropped for"
    } else {
        "Est."
    };
    let _ = writeln!(
        out,
        "  {:>4}  {:<16}  {:<9}  {:<mw$}  {:<5}  {:>5}  {:>5}  {:<17}  {:<20}  {last}",
        "#",
        "ID",
        "Engine",
        "Model",
        "Quant",
        "Ctx",
        "Users",
        "Topology",
        "Role",
        mw = model_width
    );
    for (i, run) in runs.iter().enumerate() {
        let a = &run.spec.axes;
        let tail = match reasons {
            Some(reasons) => match reasons[i] {
                DropReason::DiskBudget => "disk".to_owned(),
                DropReason::TimeBudget => "time".to_owned(),
            },
            None => rounded(run.est_time).to_string(),
        };
        let _ = writeln!(
            out,
            "  {:>4}  {:<16}  {:<9}  {:<mw$}  {:<5}  {:>5}  {:>5}  {:<17}  {:<20}  {tail}",
            i + 1,
            run.spec.id.0,
            a.engine.as_str(),
            a.model,
            a.quant.as_str(),
            a.context.to_string(),
            a.concurrency,
            a.topology.to_string(),
            role(&run.spec.role),
            mw = model_width
        );
    }
    out
}

fn role(role: &RunRole) -> String {
    match role {
        RunRole::Baseline => "baseline".to_owned(),
        RunRole::Variation { axes } => format!("vary {}", axes.join("+")),
    }
}

/// Rounds to whole seconds (or minutes above an hour) for display.
fn rounded(time: Millis) -> Millis {
    let step = if time.0 >= 3_600_000.0 {
        60_000.0
    } else {
        1_000.0
    };
    Millis((time.0 / step).round() * step)
}

#[derive(Serialize)]
struct PlanJson<'a> {
    schema_version: u32,
    config: &'a ResolvedConfig,
    plan: &'a Plan,
    totals: Totals,
}

#[derive(Serialize)]
struct Totals {
    runs: usize,
    baselines: usize,
    dropped: usize,
    download_bytes: u64,
    download_time_ms: f64,
    run_time_ms: f64,
    total_time_ms: f64,
}

/// Machine-readable plan with the resolved config.
pub fn plan_json(cfg: &ResolvedConfig, plan: &Plan) -> serde_json::Result<String> {
    let ms = |m: Millis| m.0.round();
    let totals = Totals {
        runs: plan.runs.len(),
        baselines: plan.baselines(),
        dropped: plan.dropped.len(),
        download_bytes: plan.download_size().0,
        download_time_ms: ms(plan.download_time()),
        run_time_ms: ms(plan.run_time()),
        total_time_ms: ms(plan.total_time()),
    };
    serde_json::to_string_pretty(&PlanJson {
        schema_version: PLAN_JSON_VERSION,
        config: cfg,
        plan,
        totals,
    })
}
