//! Command implementations: discover, probe, run, report and explain.

use std::path::PathBuf;

use anyhow::{Context, bail};
use shakedown::core::{ContextLen, EngineKind, Millis, NodeInfo, Quant, RunId, RunStatus};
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

/// `shakedown stress`: holds engine/model/quant/context fixed, escalates
/// concurrency until it fails or stops helping, and reports the saturation point.
pub async fn stress(engine: &str, model: &str, quant: &str, context: &str) -> anyhow::Result<()> {
    let engine: EngineKind = engine.parse()?;
    let quant: Quant = quant.parse()?;
    let context: ContextLen = context.parse()?;

    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    print!("{}", render::discovery_text(&d));
    let (probes, _) = ensure_probes(&paths, &mut store, &d.node, false, false).await?;
    for w in &probes.warnings {
        eprintln!("probe warning: {w}");
    }
    let resolved = crate::resolve(&ConfigArgs::default(), d.profile.clone())?;
    resolved
        .catalog
        .model(model)
        .with_context(|| format!("{model} isn't in the catalogue"))?;
    let (hardware, _) = hardware(Some(&store), &d.node);

    let config = shakedown::stress::StressConfig {
        engine,
        model: model.to_owned(),
        quant,
        context,
    };
    let specs = shakedown::stress::build_ladder_specs(&config);
    let yaml = format!(
        "# shakedown stress\nengine: {engine}\nmodel: {model}\nquant: {quant}\ncontext: {}\n",
        context.0
    );
    let plan_id = store.save_plan(&yaml, &specs)?;
    requeue_finished(&mut store, plan_id)?;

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
            eprintln!(
                "\nStopping after the current concurrency level finishes (Ctrl-C again to force)..."
            );
            let _ = cancel_tx.send(true);
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
    let limits = &resolved.config.limits;
    let runner_config = RunnerConfig::new(limits.per_run_timeout.to_duration(), limits.disk);
    let engines = shakedown::core::EngineKind::ALL
        .into_iter()
        .filter_map(shakedown::engines::adapter)
        .collect();
    let result = {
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
            config: runner_config,
        });
        shakedown::stress::run_stress(&mut runner, plan_id, &config).await?
    };
    let _ = printer.await;

    let dir = paths.reports().join(format!("plan-{}-stress", plan_id.0));
    let (json_path, html_path) = shakedown::report::stress::write(&dir, &result)?;
    println!(
        "\nSaturation point: {} concurrent requests",
        result
            .saturation_point
            .map_or_else(|| "none".to_owned(), |c| c.to_string())
    );
    println!("Stress report: {}", html_path.display());
    println!("{}", json_path.display());
    Ok(())
}

/// `shakedown prefix-cache`: sends a shared-prefix conversation and a control
/// against one live engine, and reports whether the engine reuses its prompt cache.
pub async fn prefix_cache(
    engine: &str,
    model: &str,
    quant: &str,
    context: &str,
) -> anyhow::Result<()> {
    let engine: EngineKind = engine.parse()?;
    let quant: Quant = quant.parse()?;
    let context: ContextLen = context.parse()?;

    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    print!("{}", render::discovery_text(&d));
    let (probes, _) = ensure_probes(&paths, &mut store, &d.node, false, false).await?;
    for w in &probes.warnings {
        eprintln!("probe warning: {w}");
    }
    let resolved = crate::resolve(&ConfigArgs::default(), d.profile.clone())?;
    resolved
        .catalog
        .model(model)
        .with_context(|| format!("{model} isn't in the catalogue"))?;
    let (hardware, _) = hardware(Some(&store), &d.node);

    let config = shakedown::prefix_cache::PrefixCacheConfig {
        engine,
        model: model.to_owned(),
        quant,
        context,
    };
    let (events, mut rx) = mpsc::unbounded_channel::<Event>();
    let printer = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            if let Some(line) = render::event_line(&event) {
                println!("{line}");
            }
        }
    });
    let (_cancel_tx, cancel) = watch::channel(false);
    let limits = &resolved.config.limits;
    let runner_config = RunnerConfig::new(limits.per_run_timeout.to_duration(), limits.disk);
    let engines = shakedown::core::EngineKind::ALL
        .into_iter()
        .filter_map(shakedown::engines::adapter)
        .collect();
    let result = {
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
            config: runner_config,
        });
        shakedown::prefix_cache::run_prefix_cache_test(&mut runner, &config).await?
    };
    let _ = printer.await;

    let dir = paths.reports().join("prefix-cache");
    let (json_path, html_path) = shakedown::report::prefix_cache::write(&dir, &result)?;
    match &result.verdict {
        shakedown::prefix_cache::PrefixCacheVerdict::CacheReuseObserved { evidence } => {
            println!("\nVerdict: prefix-cache reuse observed ({evidence})");
        }
        shakedown::prefix_cache::PrefixCacheVerdict::NoCacheReuseObserved { detail } => {
            println!("\nVerdict: no prefix-cache reuse observed ({detail})");
        }
    }
    println!("Prefix-cache report: {}", html_path.display());
    println!("{}", json_path.display());
    Ok(())
}

/// `shakedown sweep`: tries every quant the catalogue has for this model, and
/// (llama.cpp only) every KV-cache type, comparing speed and memory.
pub async fn sweep(
    engine: &str,
    model: &str,
    context: &str,
    concurrency: u32,
) -> anyhow::Result<()> {
    let engine: EngineKind = engine.parse()?;
    let context: ContextLen = context.parse()?;

    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    print!("{}", render::discovery_text(&d));
    let (probes, _) = ensure_probes(&paths, &mut store, &d.node, false, false).await?;
    for w in &probes.warnings {
        eprintln!("probe warning: {w}");
    }
    let resolved = crate::resolve(&ConfigArgs::default(), d.profile.clone())?;
    resolved
        .catalog
        .model(model)
        .with_context(|| format!("{model} isn't in the catalogue"))?;
    let (hardware, _) = hardware(Some(&store), &d.node);

    let config = shakedown::sweep::SweepConfig {
        engine,
        model: model.to_owned(),
        context,
        concurrency,
    };
    let quant_specs = shakedown::sweep::build_quant_specs(&resolved.catalog, &config)?;
    let kv_cache_spec = shakedown::sweep::build_kv_cache_spec(&resolved.catalog, &config)?;
    let mut all_specs = quant_specs.clone();
    if let Some(spec) = &kv_cache_spec
        && !all_specs.iter().any(|s| s.id == spec.id)
    {
        all_specs.push(spec.clone());
    }
    let yaml = format!(
        "# shakedown sweep\nengine: {engine}\nmodel: {model}\ncontext: {}\nconcurrency: {concurrency}\n",
        context.0
    );
    let plan_id = store.save_plan(&yaml, &all_specs)?;
    requeue_finished(&mut store, plan_id)?;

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
            eprintln!("\nStopping after the current run finishes (Ctrl-C again to force)...");
            let _ = cancel_tx.send(true);
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
    let limits = &resolved.config.limits;
    let runner_config = RunnerConfig::new(limits.per_run_timeout.to_duration(), limits.disk);
    let engines = shakedown::core::EngineKind::ALL
        .into_iter()
        .filter_map(shakedown::engines::adapter)
        .collect();
    let result = {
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
            config: runner_config,
        });
        shakedown::sweep::run_sweep(
            &mut runner,
            plan_id,
            &config,
            &quant_specs,
            kv_cache_spec.as_ref(),
        )
        .await?
    };
    let _ = printer.await;

    let dir = paths.reports().join(format!("plan-{}-sweep", plan_id.0));
    let (json_path, html_path) = shakedown::report::sweep::write(&dir, &result)?;
    println!();
    for run in &result.quant_runs {
        println!("quant {}: {}", run.quant, run.status);
    }
    for run in &result.kv_cache_runs {
        println!("kv-cache {}: {}", run.kv_cache_type, run.status);
    }
    println!("Sweep report: {}", html_path.display());
    println!("{}", json_path.display());
    Ok(())
}

/// `shakedown soak`: repeats one measurement until it fails, memory grows
/// too far, or a budget runs out.
pub async fn soak(
    engine: &str,
    model: &str,
    quant: &str,
    context: &str,
    concurrency: u32,
    max_iterations: u32,
    max_duration: &str,
) -> anyhow::Result<()> {
    let engine: EngineKind = engine.parse()?;
    let quant: Quant = quant.parse()?;
    let context: ContextLen = context.parse()?;
    let max_duration = max_duration.parse::<Millis>()?.to_duration();

    let paths = paths()?;
    let mut store = open_store(&paths)?;
    let d = discover_and_save(&paths, &mut store)?;
    print!("{}", render::discovery_text(&d));
    let (probes, _) = ensure_probes(&paths, &mut store, &d.node, false, false).await?;
    for w in &probes.warnings {
        eprintln!("probe warning: {w}");
    }
    let resolved = crate::resolve(&ConfigArgs::default(), d.profile.clone())?;
    resolved
        .catalog
        .model(model)
        .with_context(|| format!("{model} isn't in the catalogue"))?;
    let (hardware, _) = hardware(Some(&store), &d.node);

    let config = shakedown::soak::SoakConfig {
        engine,
        model: model.to_owned(),
        quant,
        context,
        concurrency,
        max_iterations,
        max_duration,
    };
    let spec = shakedown::soak::build_spec(&config);
    let yaml = format!(
        "# shakedown soak\nengine: {engine}\nmodel: {model}\nquant: {quant}\ncontext: {}\nconcurrency: {concurrency}\n",
        context.0
    );
    let plan_id = store.save_plan(&yaml, std::slice::from_ref(&spec))?;
    requeue_finished(&mut store, plan_id)?;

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
            eprintln!("\nStopping after the current iteration finishes (Ctrl-C again to force)...");
            let _ = cancel_tx.send(true);
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
    let limits = &resolved.config.limits;
    let runner_config = RunnerConfig::new(limits.per_run_timeout.to_duration(), limits.disk);
    let engines = shakedown::core::EngineKind::ALL
        .into_iter()
        .filter_map(shakedown::engines::adapter)
        .collect();
    let result = {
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
            config: runner_config,
        });
        shakedown::soak::run_soak(&mut runner, plan_id, &config).await?
    };
    let _ = printer.await;

    let dir = paths.reports().join(format!("plan-{}-soak", plan_id.0));
    let (json_path, html_path) = shakedown::report::soak::write(&dir, &result)?;
    println!("\nIterations run: {}", result.iterations.len());
    println!("{}", soak_stopped_text(&result.stopped));
    println!("Soak report: {}", html_path.display());
    println!("{}", json_path.display());
    Ok(())
}

fn soak_stopped_text(stopped: &shakedown::soak::SoakStopReason) -> String {
    use shakedown::soak::SoakStopReason;
    match stopped {
        SoakStopReason::Failed(reason) => {
            format!("Stopped: an iteration failed ({})", reason.code())
        }
        SoakStopReason::Skipped(reason) => {
            format!("Stopped: an iteration was skipped ({})", reason.code())
        }
        SoakStopReason::MemoryGrowthDetected {
            at_iteration,
            first_bytes,
            latest_bytes,
            ratio,
        } => format!(
            "Stopped: peak memory grew to {:.0}% of the first iteration's ({first_bytes} -> {latest_bytes} bytes) by iteration {at_iteration}, a likely leak",
            ratio * 100.0
        ),
        SoakStopReason::ReachedMaxIterations => "Stopped: reached the iteration limit".to_owned(),
        SoakStopReason::ReachedMaxDuration => "Stopped: reached the duration limit".to_owned(),
    }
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
