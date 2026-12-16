//! One attempt at a run: fetch, start, warm up, measure, check, stop.
//! Returns metrics or the failure reason; the caller records the outcome.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::core::{Bytes, FailureReason, Metrics, Millis, RunSpec, RunStatus};
use crate::discover::{self, MemoryState};
use crate::engines::{
    Endpoint, Engine, EngineProcess, LaunchSpec, NotReady, Setup, StopOutcome, apply_links,
    install, launch, process::free_port, pyenv, run_setup_requests, wait_ready,
};
use crate::load::stream::StreamError;
use crate::load::{self, LoadOptions, sanity, workload::workloads_for};
use crate::models::cache;
use crate::run::events::{Event, emit};
use crate::run::{RunError, Runner};
use crate::telemetry::{self, Sampler, TelemetrySummary};

/// Memory may sit this far above the pre-run baseline once the engine is gone.
const SETTLE_TOLERANCE: Bytes = Bytes(1 << 30);
/// Emit a download event every this many bytes.
const DOWNLOAD_EVENT_EVERY: u64 = 256 << 20;

fn other(message: impl std::fmt::Display) -> FailureReason {
    FailureReason::Other {
        message: message.to_string(),
    }
}

impl From<RunError> for FailureReason {
    fn from(err: RunError) -> Self {
        other(err)
    }
}

impl Runner<'_> {
    /// Runs one attempt. Transitions after `Fetching` are recorded here.
    pub(super) async fn attempt(
        &mut self,
        spec: &RunSpec,
        keep: &[PathBuf],
    ) -> Result<Metrics, FailureReason> {
        let engine_index = self
            .engines
            .iter()
            .position(|e| e.kind() == spec.axes.engine)
            .ok_or_else(|| other("engine adapter vanished"))?;
        let (binary, model, model_sha256) = self.fetch(spec, engine_index, keep).await?;
        self.set_status(&spec.id, RunStatus::Starting)?;
        let baseline = memory_state().await?;
        for message in telemetry::idle_check(&baseline).await {
            emit(
                &self.events,
                Event::Warning {
                    id: Some(spec.id.clone()),
                    message,
                },
            );
        }
        let launch_spec = LaunchSpec {
            model,
            context: spec.axes.context.0,
            slots: spec.axes.concurrency,
            port: free_port().map_err(other)?,
            log_dir: self.paths.run_logs(&spec.id.0),
            model_sha256,
        };
        let engine = self.engines[engine_index].as_ref();
        let setup = engine.setup(&launch_spec);
        let mut process = launch(engine, &binary, &launch_spec).map_err(other)?;
        let endpoint = engine.endpoint(&launch_spec);
        self.store
            .set_engine_process(&spec.id, process.pid(), process.program())
            .map_err(other)?;
        self.store
            .add_log(&spec.id, "engine-stderr", &process.stderr_log)
            .map_err(other)?;
        self.store
            .add_log(&spec.id, "engine-stdout", &process.stdout_log)
            .map_err(other)?;
        // Downloads are excluded: they have their own stall timeout and can take a long time.
        let timeout = self.config.per_run_timeout;
        let result = match tokio::time::timeout(
            timeout,
            self.drive(
                spec,
                engine_index,
                &mut process,
                &endpoint,
                &setup,
                baseline,
            ),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(FailureReason::Timeout),
        };
        let stopped = process.stop(self.config.stop_grace).await;
        let metrics = result?;
        self.verify_cleanup(spec, stopped, baseline).await?;
        Ok(metrics)
    }

    /// Installs the engine and downloads the model; returns their paths.
    async fn fetch(
        &mut self,
        spec: &RunSpec,
        engine_index: usize,
        keep: &[PathBuf],
    ) -> Result<(PathBuf, PathBuf, String), FailureReason> {
        let engine = self.engines[engine_index].as_ref();
        let binary = match (
            engine.binary_override(),
            engine.release(),
            engine.python_env(),
        ) {
            (Some(path), _, _) => path.to_owned(),
            (None, Some(release), _) => {
                let release = release.clone();
                let kind = engine.kind();
                install::ensure_installed(
                    self.store,
                    &self.downloader,
                    &self.paths,
                    kind.as_str(),
                    &release,
                )
                .await
                .map_err(other)?
            }
            (None, None, Some(env)) => {
                let env = env.clone();
                let kind = engine.kind();
                pyenv::ensure_env(
                    self.store,
                    &self.downloader,
                    &self.paths,
                    kind.as_str(),
                    &env,
                )
                .await
                .map_err(other)?
            }
            (None, None, None) => return Err(other("engine has no way to be installed")),
        };
        let model = self.catalog.model(&spec.axes.model).map_err(other)?;
        let source = model
            .source(spec.format, spec.axes.quant)
            .ok_or_else(|| other("no source"))?
            .clone();
        let present = cache::is_present(self.store, &self.paths, &source).map_err(other)?;
        if !present {
            let removed = cache::make_room(
                self.store,
                &source.file,
                source.total_size(),
                self.config.disk_budget,
                keep,
            )
            .map_err(other)?;
            for file in removed {
                emit(
                    &self.events,
                    Event::Warning {
                        id: Some(spec.id.clone()),
                        message: format!(
                            "removed {} to stay within the disk budget",
                            file.display()
                        ),
                    },
                );
            }
        }
        let events = self.events.clone();
        let file = source.file.clone();
        let mut last = 0u64;
        let progress = move |done: u64, total: u64| {
            if done == total || done >= last + DOWNLOAD_EVENT_EVERY || last == 0 {
                last = done.max(1);
                emit(
                    &events,
                    Event::Download {
                        file: file.clone(),
                        done,
                        total,
                    },
                );
            }
        };
        let path = cache::ensure_model(
            self.store,
            &self.downloader,
            &self.paths,
            &source,
            discover::free_space,
            progress,
        )
        .await
        .map_err(other)?;
        Ok((binary, path, source.sha256.clone()))
    }

    /// Readiness, warmup, measurement and the sanity check, while the engine runs.
    async fn drive(
        &mut self,
        spec: &RunSpec,
        engine_index: usize,
        process: &mut EngineProcess,
        endpoint: &Endpoint,
        setup: &Setup,
        baseline: MemoryState,
    ) -> Result<Metrics, FailureReason> {
        let started = Instant::now();
        let ready = wait_ready(
            self.engines[engine_index].as_ref(),
            process,
            endpoint,
            self.config.ready_timeout,
        )
        .await;
        match ready {
            Ok(()) => {}
            Err(NotReady::Exited(reason)) => return Err(reason),
            Err(NotReady::Timeout) => {
                if self.engines[engine_index].log_shows_out_of_memory(&process.logs()) {
                    return Err(FailureReason::OutOfMemory);
                }
                return Err(other(format!(
                    "engine didn't become ready in {}s",
                    self.config.ready_timeout.as_secs()
                )));
            }
        }
        // After startup, because Ollama deletes unreferenced blobs when it starts.
        apply_links(setup).map_err(|e| other(format!("linking the model for the engine: {e}")))?;
        run_setup_requests(setup, endpoint, self.config.ready_timeout)
            .await
            .map_err(|message| {
                if self.engines[engine_index].log_shows_out_of_memory(&process.logs()) {
                    FailureReason::OutOfMemory
                } else {
                    other(message)
                }
            })?;
        let load_time = Millis::from_secs(started.elapsed().as_secs_f64());
        emit(
            &self.events,
            Event::Progress {
                id: spec.id.clone(),
                message: format!("engine ready in {load_time}"),
            },
        );
        let sampler = Sampler::start(process.pid(), baseline, Duration::from_secs(1));
        let workloads = workloads_for(spec.axes.context.0);
        self.set_status(&spec.id, RunStatus::Warming)?;
        let engine = self.engines[engine_index].as_ref();
        let stall = self.config.stall;
        guarded(
            engine,
            process,
            &sampler,
            load::warm_up(&self.http, endpoint, &workloads, stall),
        )
        .await?;
        self.set_status(&spec.id, RunStatus::Measuring)?;
        let options = LoadOptions {
            concurrency: spec.axes.concurrency,
            repeats: self.config.repeats,
            stall,
        };
        let events = self.events.clone();
        let id = spec.id.clone();
        let progress = move |message| {
            emit(
                &events,
                Event::Progress {
                    id: id.clone(),
                    message,
                },
            )
        };
        let engine = self.engines[engine_index].as_ref();
        let measure = load::measure(&self.http, endpoint, &workloads, options, progress);
        let measured = guarded(engine, process, &sampler, measure).await?;
        self.set_status(&spec.id, RunStatus::Checking)?;
        let bad_output = |why: String| {
            emit(
                &self.events,
                Event::Warning {
                    id: Some(spec.id.clone()),
                    message: why,
                },
            );
            FailureReason::BadOutput
        };
        sanity::check(&measured.sample_text).map_err(bad_output)?;
        let engine = self.engines[engine_index].as_ref();
        let asking = sanity::ask(&self.http, endpoint, stall);
        let answers = guarded(engine, process, &sampler, asking).await?;
        sanity::judge(&answers).map_err(bad_output)?;
        let telemetry = sampler.finish().await;
        Ok(with_telemetry(
            measured.metrics,
            load_time,
            telemetry,
            baseline,
        ))
    }

    /// Confirms the engine is gone and memory came back.
    async fn verify_cleanup(
        &mut self,
        spec: &RunSpec,
        stopped: StopOutcome,
        baseline: MemoryState,
    ) -> Result<(), FailureReason> {
        if stopped == StopOutcome::StillAlive {
            return Err(other(
                "the engine process wouldn't exit, even after SIGKILL",
            ));
        }
        self.store.clear_engine_process(&spec.id).map_err(other)?;
        if let Err(used) =
            telemetry::wait_memory_settled(baseline.used, SETTLE_TOLERANCE, Duration::from_secs(15))
                .await
        {
            emit(
                &self.events,
                Event::Warning {
                    id: Some(spec.id.clone()),
                    message: format!(
                        "memory in use is {} after stopping the engine, vs {} before; \
                     the next run may be affected",
                        used.human(),
                        baseline.used.human()
                    ),
                },
            );
        }
        Ok(())
    }
}

async fn memory_state() -> Result<MemoryState, FailureReason> {
    tokio::task::spawn_blocking(discover::memory_state)
        .await
        .map_err(other)?
        .map_err(other)
}

enum Guarded<T> {
    Finished(Result<T, StreamError>),
    Swapping,
    Exited(Option<i32>),
}

/// Runs `work` while watching for swap growth and the engine process dying.
async fn guarded<T>(
    engine: &dyn Engine,
    process: &mut EngineProcess,
    sampler: &Sampler,
    work: impl std::future::Future<Output = Result<T, StreamError>>,
) -> Result<T, FailureReason> {
    let outcome = {
        let exit = async {
            loop {
                if let Some(code) = process.exit_status() {
                    return code;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        };
        tokio::select! {
            result = work => Guarded::Finished(result),
            _ = sampler.swapping() => Guarded::Swapping,
            code = exit => Guarded::Exited(code),
        }
    };
    match outcome {
        Guarded::Finished(Ok(value)) => Ok(value),
        Guarded::Finished(Err(err)) => Err(classify_stream_error(engine, process, &err)),
        Guarded::Swapping => Err(FailureReason::Swapping),
        Guarded::Exited(code) => Err(engine.classify_exit(&process.logs(), code)),
    }
}

fn classify_stream_error(
    engine: &dyn Engine,
    process: &mut EngineProcess,
    err: &StreamError,
) -> FailureReason {
    if err.is_out_of_memory() {
        return FailureReason::OutOfMemory;
    }
    if let Some(code) = process.exit_status() {
        return engine.classify_exit(&process.logs(), code);
    }
    // llama.cpp stays alive in an error state after Metal runs out of memory.
    if engine.log_shows_out_of_memory(&process.logs()) {
        return FailureReason::OutOfMemory;
    }
    match err {
        StreamError::Stalled(_) => FailureReason::Hang,
        other_err => other(other_err),
    }
}

fn with_telemetry(
    mut metrics: Metrics,
    load_time: Millis,
    telemetry: TelemetrySummary,
    baseline: MemoryState,
) -> Metrics {
    metrics.load_time = Some(load_time);
    metrics.peak_process_memory = telemetry.peak_process;
    if let Some(peak) = telemetry.peak_system {
        // On unified memory the device's use is the system's growth over the baseline.
        metrics.peak_memory = vec![Bytes(peak.0.saturating_sub(baseline.used.0))];
    }
    metrics
}
