//! Command implementations: discover, probe, run, report and explain.

use std::path::PathBuf;

use anyhow::{Context, bail};
use shakedown::core::{NodeInfo, RunId, RunStatus};
use shakedown::discover::{self, Discovery};
use shakedown::models::download::Downloader;
use shakedown::paths::Paths;
use shakedown::plan::{DummyEstimator, Estimator, build_plan};
use shakedown::predict::{Hardware, PredictingEstimator};
use shakedown::probe::{self, ProbeResults, ProbeSizes};
use shakedown::run::events::Event;
use shakedown::run::{Runner, RunnerConfig, RunnerParts};
use shakedown::store::{PlanId, Store};
use tokio::sync::{mpsc, watch};

use crate::{ConfigArgs, Format, render};

fn paths() -> anyhow::Result<Paths> {
    Ok(Paths::from_env()?)
}

fn open_store(paths: &Paths) -> anyhow::Result<Store> {
    paths.ensure()?;
    Store::open(&paths.db()).with_context(|| format!("opening {}", paths.db().display()))
}

/// Discovery, unless disabled for tests or unsupported here.
pub fn discovery_unless_disabled() -> Option<Discovery> {
    if crate::auto_profile_disabled() {
        return None;
    }
    let paths = paths().ok()?;
    discover::discover_local(&paths.models()).ok()
}

/// Hardware figures: cached probes when present, else assumptions.
fn hardware(store: Option<&Store>, node: &NodeInfo) -> (Hardware, bool) {
    let assumed = Hardware::assumed(node.usable_memory());
    let Some(probes) = store.and_then(|s| probe::cached(s, node).ok().flatten()) else {
        return (assumed, false);
    };
    let hardware = Hardware {
        memory_limit: node.usable_memory(),
        bandwidth_gbps: probes
            .gpu_bandwidth_gbps
            .or(probes.cpu_bandwidth_gbps)
            .unwrap_or(assumed.bandwidth_gbps),
        fp16_tflops: probes.gpu_fp16_tflops.unwrap_or(assumed.fp16_tflops),
        ssd_read_gbps: probes.ssd_seq_read_gbps.unwrap_or(assumed.ssd_read_gbps),
    };
    (hardware, true)
}

/// The plan estimator: predictions when the machine is known, else fixed guesses.
pub fn estimator(discovery: Option<&Discovery>) -> Box<dyn Estimator> {
    let Some(d) = discovery else {
        return Box::new(DummyEstimator::default());
    };
    let store = paths()
        .ok()
        .filter(|p| p.db().exists())
        .and_then(|p| Store::open(&p.db()).ok());
    let (hardware, is_probed) = hardware(store.as_ref(), &d.node);
    let calibration = store
        .as_ref()
        .and_then(|s| {
            s.latest_probe(&d.node.name, "calibration", "llama.cpp")
                .ok()
                .flatten()
        })
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    Box::new(PredictingEstimator {
        hardware,
        calibration,
        download_bytes_per_s: 50e6,
        is_probed,
    })
}

/// `shakedown discover`.
pub fn discover(format: Format) -> anyhow::Result<()> {
    let paths = paths()?;
    let d = discover::discover_local(&paths.models())?;
    match format {
        Format::Text => print!("{}", render::discovery_text(&d)),
        Format::Json => println!("{}", serde_json::to_string_pretty(&d)?),
    }
    Ok(())
}

/// Discovers and saves the node, so reports can show it.
fn discover_and_save(paths: &Paths, store: &mut Store) -> anyhow::Result<Discovery> {
    let d = discover::discover_local(&paths.models())?;
    store.save_node(&d.node.name, &serde_json::to_value(&d)?)?;
    Ok(d)
}

/// Cached probes, or measures them now.
async fn ensure_probes(
    paths: &Paths,
    store: &mut Store,
    node: &NodeInfo,
    thorough: bool,
    force: bool,
) -> anyhow::Result<(ProbeResults, bool)> {
    if !force
        && let Some(cached) = probe::cached(store, node)?
        && (cached.is_thorough || !thorough)
    {
        return Ok((cached, true));
    }
    let sizes = if thorough {
        ProbeSizes::THOROUGH
    } else {
        ProbeSizes::QUICK
    };
    eprintln!("Probing memory bandwidth, GPU compute and SSD speed (once per machine)...");
    let (node2, paths2) = (node.clone(), paths.clone());
    let results =
        tokio::task::spawn_blocking(move || probe::run_all(&node2, &paths2, sizes, thorough))
            .await?;
    probe::save(store, node, &results)?;
    Ok((results, false))
}

/// `shakedown probe`.
pub async fn probe(thorough: bool, force: bool, format: Format) -> anyhow::Result<()> {
    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    let (results, is_cached) = ensure_probes(&paths, &mut store, &d.node, thorough, force).await?;
    match format {
        Format::Text => print!("{}", render::probes_text(&results, is_cached)),
        Format::Json => println!("{}", serde_json::to_string_pretty(&results)?),
    }
    Ok(())
}

/// `shakedown run` (and bare `shakedown`).
pub async fn run(args: &ConfigArgs, force: bool, no_report: bool) -> anyhow::Result<()> {
    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    print!("{}", render::discovery_text(&d));
    let (probes, _) = ensure_probes(&paths, &mut store, &d.node, false, false).await?;
    for w in &probes.warnings {
        eprintln!("probe warning: {w}");
    }
    let resolved = crate::resolve(args, d.profile.clone())?;
    let (hardware, _) = hardware(Some(&store), &d.node);
    let estimator = estimator(Some(&d));
    let plan = build_plan(&resolved.config, &resolved.catalog, estimator.as_ref())?;
    print!(
        "\n{}",
        render::plan_text(
            &resolved.config,
            &plan,
            true,
            resolved.is_profile_auto,
            estimator.is_measured()
        )
    );
    let yaml = resolved.config.to_yaml()?;
    let specs: Vec<_> = plan.runs.iter().map(|r| r.spec.clone()).collect();
    let plan_id = store.save_plan(&yaml, &specs)?;
    if force {
        requeue_finished(&mut store, plan_id)?;
    }
    let (events, mut rx) = mpsc::unbounded_channel::<Event>();
    let printer = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            if let Some(line) = render::event_line(&event) {
                println!("{line}");
            }
        }
    });
    let (cancel_tx, cancel) = watch::channel(false);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\nStopping after cleaning up the current run (Ctrl-C again to force)...");
            let _ = cancel_tx.send(true);
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
    let limits = &resolved.config.limits;
    let config = RunnerConfig::new(limits.per_run_timeout.to_duration(), limits.disk);
    let engines = shakedown::core::EngineKind::ALL
        .into_iter()
        .filter_map(shakedown::engines::adapter)
        .collect();
    let outcome = {
        let mut runner = Runner::new(RunnerParts {
            store: &mut store,
            paths: paths.clone(),
            catalog: resolved.catalog,
            node: d.node.clone(),
            hardware,
            engines,
            downloader: Downloader::from_env()?,
            events,
            cancel,
            config,
        });
        runner.run_plan(plan_id).await?
    };
    let _ = printer.await;
    if !no_report {
        let written = write_report(&store, plan_id, &paths)?;
        println!("\nReport: {}", written.display());
    }
    if outcome.interrupted {
        bail!("interrupted; run `shakedown run` again to resume");
    }
    Ok(())
}

fn requeue_finished(store: &mut Store, plan: PlanId) -> anyhow::Result<()> {
    for record in store.plan_runs(plan)? {
        if record.status.is_finished() {
            store.transition(&record.spec.id, &RunStatus::Planned)?;
        }
    }
    Ok(())
}

fn write_report(store: &Store, plan: PlanId, paths: &Paths) -> anyhow::Result<PathBuf> {
    let data = shakedown::report::collect(store, plan, "local")?;
    let dir = paths.reports().join(format!("plan-{}", plan.0));
    shakedown::report::write_all(&dir, &data)?;
    Ok(dir.join("index.html"))
}

/// `shakedown report`.
pub fn report(plan: Option<i64>) -> anyhow::Result<()> {
    let paths = paths()?;
    let store = open_store(&paths)?;
    let plan = match plan {
        Some(id) => PlanId(id),
        None => store
            .latest_plan()?
            .context("no plans yet; run `shakedown run` first")?,
    };
    let index = write_report(&store, plan, &paths)?;
    println!("{}", index.display());
    if let Some(dir) = index.parent() {
        println!("{}", dir.join("results.json").display());
        println!("{}", dir.join("results.csv").display());
    }
    Ok(())
}

/// `shakedown explain <run>`.
pub fn explain(run_id: &str) -> anyhow::Result<()> {
    let paths = paths()?;
    let store = open_store(&paths)?;
    let id = RunId(run_id.to_owned());
    let status = store.status(&id)?;
    println!("Run {run_id}: {status}");
    println!(
        "History: {}",
        store
            .history(&id)?
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" → ")
    );
    match store.prediction(&id)? {
        Some(p) => println!(
            "\nPrediction and its inputs:\n{}",
            serde_json::to_string_pretty(&p)?
        ),
        None => println!("\nNo prediction recorded (the run hasn't started)."),
    }
    if let Some(m) = store.metrics(&id)? {
        println!("\nMeasured:\n{}", serde_json::to_string_pretty(&m)?);
    }
    for (stream, path) in store.logs(&id)? {
        println!("Log {stream}: {path}");
    }
    Ok(())
}
