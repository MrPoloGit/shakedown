//! Text output: plans, discovery, probes and run progress.

use std::fmt::Write;

use serde::Serialize;
use shakedown::config::ResolvedConfig;
use shakedown::core::{Millis, RunRole, RunStatus};
use shakedown::plan::{DropReason, Plan, PlannedRun};

/// Version of the JSON plan output.
const PLAN_JSON_VERSION: u32 = 1;

/// Human-readable plan.
pub fn plan_text(
    cfg: &ResolvedConfig,
    plan: &Plan,
    summary: bool,
    is_profile_auto: bool,
    is_measured: bool,
) -> String {
    let mut out = String::new();
    let profile = match (&cfg.profile, is_profile_auto) {
        (Some(p), true) => format!("{p} (detected)"),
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
    out.push_str(if is_measured {
        "\nDownload sizes are exact; run times are predicted from this machine's probes.\n"
    } else {
        "\nDownload sizes are exact; run times are rough guesses until `shakedown probe` has run.\n"
    });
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

/// `17.2 GB LPDDR5 (Hynix), on package, unified with the GPU, not upgradeable`.
fn memory_line(n: &shakedown::core::NodeInfo) -> String {
    use shakedown::core::MemoryLayout;
    // Memory is sold in binary units: 16 GiB is "16 GB" on the box.
    let gib = n.memory.0 as f64 / f64::from(1u32 << 30);
    let mut parts = vec![if gib.fract() == 0.0 {
        format!("{gib:.0} GiB")
    } else {
        n.memory.human()
    }];
    let Some(m) = &n.memory_details else {
        return parts.join("");
    };
    let mut kind = m.kind.clone().unwrap_or_default();
    if let Some(speed) = m.speed_mts {
        kind = format!("{kind}-{speed}");
    }
    if let Some(maker) = &m.manufacturer {
        kind = format!("{kind} ({maker})");
    }
    parts[0] = format!("{} {kind}", parts[0]).trim_end().to_owned();
    match m.layout {
        Some(MemoryLayout::OnPackage) => parts.push("on package".to_owned()),
        Some(MemoryLayout::Soldered) => parts.push("soldered".to_owned()),
        Some(MemoryLayout::Slots) => parts.push(format!("{} modules", m.modules.len())),
        None => {}
    }
    if n.has_unified_memory() {
        parts.push("unified with the GPU".to_owned());
    }
    match m.is_upgradeable {
        Some(true) => parts.push("upgradeable".to_owned()),
        Some(false) => parts.push("not upgradeable".to_owned()),
        None => {}
    }
    if m.is_ecc == Some(true) {
        parts.push("ECC".to_owned());
    }
    parts.join(", ")
}

/// Human-readable discovery.
pub fn discovery_text(d: &shakedown::discover::Discovery) -> String {
    let mut out = String::new();
    let n = &d.node;
    let board = n.board.clone().unwrap_or_default();
    let machine = match (&board.product, &board.model_id) {
        (Some(p), Some(id)) => format!("{p} ({id}), {}", n.cpu.model),
        (Some(p), None) => format!("{p}, {}", n.cpu.model),
        _ => n.cpu.model.clone(),
    };
    let _ = writeln!(out, "Machine   {machine}");
    if let Some(id) = &board.board_id {
        let maker = board.manufacturer.as_deref().unwrap_or("unknown maker");
        let _ = writeln!(out, "Board     {id} ({maker})");
    }
    let os = match &n.os_details {
        Some(o) => {
            let build = o
                .build
                .as_ref()
                .map_or_else(String::new, |b| format!(" build {b}"));
            let kernel = o
                .kernel
                .as_ref()
                .map_or_else(String::new, |k| format!(", {k}"));
            format!("{} {}{build}{kernel}, {}", o.name, o.version, n.arch)
        }
        None => format!("{}, {}", n.os, n.arch),
    };
    let _ = writeln!(out, "OS        {os}");
    let _ = writeln!(
        out,
        "CPU       {} performance + {} efficiency cores",
        n.cpu.performance_cores, n.cpu.efficiency_cores
    );
    let _ = writeln!(out, "Memory    {}", memory_line(n));
    for gpu in &n.devices {
        let cores = gpu
            .cores
            .map_or_else(String::new, |c| format!(", {c} cores"));
        let _ = writeln!(out, "GPU       {}{cores}", gpu.name);
        if let Some(limit) = gpu.wired_limit {
            let _ = writeln!(
                out,
                "          memory limit {} ({}). shakedown never changes it;\n          \
                 `sudo sysctl iogpu.wired_limit_mb=<MB>` raises it until reboot.",
                limit.human(),
                d.wired_limit_source
            );
        }
    }
    for d in &n.drives {
        let size = d
            .size
            .map_or_else(String::new, |b| format!(" {}", b.human()));
        let protocol = d
            .protocol
            .as_ref()
            .map_or_else(String::new, |p| format!(", {p}"));
        let place = match d.is_internal {
            Some(true) => ", internal",
            Some(false) => ", external",
            None => "",
        };
        let _ = writeln!(
            out,
            "Drive     {}{size} {}{protocol}{place}",
            d.model,
            d.medium.label()
        );
    }
    if let Some(s) = &n.storage {
        let model = s.model.as_deref().unwrap_or("unknown drive");
        let fs = s
            .file_system
            .as_ref()
            .map_or_else(String::new, |f| format!(" {f}"));
        let mount = s
            .mount_point
            .as_ref()
            .map_or_else(String::new, |m| format!(" at {m}"));
        let _ = writeln!(
            out,
            "Cache on  {model}{fs}{mount}, {} free of {}",
            s.free.human(),
            s.total.human()
        );
    }
    let _ = writeln!(
        out,
        "Now       {} in use, {} swap, pressure {:?}",
        d.memory.used.human(),
        d.memory.swap_used.human(),
        d.memory.pressure
    );
    let _ = writeln!(
        out,
        "Profile   {}",
        d.profile.as_deref().unwrap_or("none (base defaults)")
    );
    out
}

/// Human-readable probe results.
pub fn probes_text(p: &shakedown::probe::ProbeResults, is_cached: bool) -> String {
    let mut out = String::new();
    let fmt = |v: Option<f64>, unit: &str| {
        v.map_or_else(|| "not measured".to_owned(), |v| format!("{v:.1} {unit}"))
    };
    let _ = writeln!(
        out,
        "CPU bandwidth        {}",
        fmt(p.cpu_bandwidth_gbps, "GB/s")
    );
    let _ = writeln!(
        out,
        "GPU bandwidth        {}",
        fmt(p.gpu_bandwidth_gbps, "GB/s")
    );
    let _ = writeln!(
        out,
        "GPU FP16 matmul      {}",
        fmt(p.gpu_fp16_tflops, "TFLOPS")
    );
    let _ = writeln!(
        out,
        "SSD sequential read  {}",
        fmt(p.ssd_seq_read_gbps, "GB/s")
    );
    let _ = writeln!(
        out,
        "SSD random 64K read  {}",
        fmt(p.ssd_random_read_gbps, "GB/s")
    );
    for w in &p.warnings {
        let _ = writeln!(out, "warning: {w}");
    }
    let how = if is_cached { "cached" } else { "measured" };
    let kind = if p.is_thorough { "thorough" } else { "quick" };
    let _ = writeln!(out, "({how}, {kind}, took {:.0}s)", p.duration_ms / 1000.0);
    out
}

/// One progress line per event, or `None` for events not worth a line.
pub fn event_line(event: &shakedown::run::events::Event) -> Option<String> {
    use shakedown::run::events::Event;
    Some(match event {
        Event::PlanStarted { total, remaining } => {
            format!("Plan: {total} runs, {remaining} to do")
        }
        Event::RunStarted {
            index,
            total,
            label,
            id,
        } => {
            format!("\n[{index}/{total}] {label}  ({id})")
        }
        Event::Status { status, .. } => {
            if matches!(
                status,
                RunStatus::Planned | RunStatus::Fetching | RunStatus::Done
            ) {
                return None;
            }
            format!("  {status}")
        }
        Event::Download { file, done, total } => format!(
            "  downloading {file}: {:.1} / {:.1} GB",
            *done as f64 / 1e9,
            *total as f64 / 1e9
        ),
        Event::Progress { message, .. } => format!("  {message}"),
        Event::Warning { message, .. } => format!("  warning: {message}"),
        Event::RunFinished { summary, .. } => format!("  {summary}"),
        Event::Remaining { runs, time } => {
            if *runs == 0 {
                return None;
            }
            format!("  ~{} left for {runs} runs", rounded(*time))
        }
        Event::PlanFinished {
            done,
            failed,
            skipped,
            interrupted,
        } => {
            let tail = if *interrupted {
                "; stopped early, run `shakedown run` again to resume"
            } else {
                ""
            };
            format!("\nFinished: {done} done, {failed} failed, {skipped} skipped{tail}")
        }
    })
}
