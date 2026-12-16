//! Executes a saved plan run by run through the state machine (plan §5.4).
//! Every transition is committed before acting, so after a crash or `kill -9`
//! the next start finds each run's state, cleans up and carries on.

mod attempt;
pub mod events;
pub mod hopeless;

pub use attempt::LiveEngine;

use std::path::PathBuf;
use std::time::Duration;

use thiserror::Error;
use tokio::sync::watch;

use crate::core::{
    Bytes, FailureReason, Metrics, Millis, NodeInfo, RunSpec, RunStatus, SkipReason,
};
use crate::engines::{Engine, process::kill_leftover};
use crate::models::Catalog;
use crate::models::cache::source_paths;
use crate::models::download::Downloader;
use crate::paths::Paths;
use crate::predict::{Calibration, Hardware, Prediction, predict};
use crate::store::{PendingRun, PlanId, Store, StoreError};
use events::{Event, EventSender, emit};

/// Store `kind` for calibration factors, keyed by engine.
const CALIBRATION_KIND: &str = "calibration";

/// Errors that stop the whole runner (run failures are recorded, not returned).
#[derive(Debug, Error)]
pub enum RunError {
    /// The store failed; nothing can be recorded, so stop.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Runner settings, mostly from the resolved config's `limits`.
#[derive(Debug, Clone, PartialEq)]
pub struct RunnerConfig {
    /// Longest a single run may take, start to finish.
    pub per_run_timeout: Duration,
    /// Most disk the model cache may use.
    pub disk_budget: Bytes,
    /// Longest wait for the engine to load a model.
    pub ready_timeout: Duration,
    /// Longest wait for any streamed chunk.
    pub stall: Duration,
    /// Grace period between SIGTERM and SIGKILL.
    pub stop_grace: Duration,
    /// Times a run interrupted by a crash or Ctrl-C is retried.
    pub interrupted_retries: usize,
    /// Measured repeats per workload.
    pub repeats: u32,
}

impl RunnerConfig {
    /// Defaults with the config's timeout and disk budget.
    pub fn new(per_run_timeout: Duration, disk_budget: Bytes) -> Self {
        RunnerConfig {
            per_run_timeout,
            disk_budget,
            ready_timeout: per_run_timeout.min(Duration::from_secs(600)),
            stall: Duration::from_secs(120),
            stop_grace: Duration::from_secs(10),
            interrupted_retries: 2,
            repeats: crate::load::workload::REPEATS,
        }
    }
}

/// How a plan run ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanOutcome {
    /// Runs done.
    pub done: usize,
    /// Runs failed.
    pub failed: usize,
    /// Runs skipped.
    pub skipped: usize,
    /// Stopped early by Ctrl-C.
    pub interrupted: bool,
}

/// Runs plans on the local machine.
pub struct Runner<'a> {
    store: &'a mut Store,
    paths: Paths,
    catalog: Catalog,
    node: NodeInfo,
    hardware: Hardware,
    engines: Vec<Box<dyn Engine>>,
    downloader: Downloader,
    events: EventSender,
    cancel: watch::Receiver<bool>,
    config: RunnerConfig,
    http: reqwest::Client,
}

/// Everything a runner needs.
pub struct RunnerParts<'a> {
    /// Results store.
    pub store: &'a mut Store,
    /// shakedown's directories.
    pub paths: Paths,
    /// Model catalogue.
    pub catalog: Catalog,
    /// This machine.
    pub node: NodeInfo,
    /// Hardware figures for prediction.
    pub hardware: Hardware,
    /// Engine adapters available.
    pub engines: Vec<Box<dyn Engine>>,
    /// Download client.
    pub downloader: Downloader,
    /// Progress events.
    pub events: EventSender,
    /// Becomes true on Ctrl-C.
    pub cancel: watch::Receiver<bool>,
    /// Settings.
    pub config: RunnerConfig,
}

impl<'a> Runner<'a> {
    /// Builds a runner.
    pub fn new(parts: RunnerParts<'a>) -> Self {
        Runner {
            store: parts.store,
            paths: parts.paths,
            catalog: parts.catalog,
            node: parts.node,
            hardware: parts.hardware,
            engines: parts.engines,
            downloader: parts.downloader,
            events: parts.events,
            cancel: parts.cancel,
            config: parts.config,
            http: reqwest::Client::new(),
        }
    }

    /// Runs every unfinished run of `plan`, resuming where an earlier run stopped.
    pub async fn run_plan(&mut self, plan: PlanId) -> Result<PlanOutcome, RunError> {
        let all = self.store.plan_runs(plan)?;
        let remaining = all.iter().filter(|r| !r.status.is_finished()).count();
        emit(
            &self.events,
            Event::PlanStarted {
                total: all.len(),
                remaining,
            },
        );
        let mut outcome = PlanOutcome::default();
        while let Some(pending) = self.store.next_unfinished(plan)? {
            if *self.cancel.borrow() {
                outcome.interrupted = true;
                break;
            }
            if pending.status != RunStatus::Planned {
                self.recover(&pending).await?;
                continue;
            }
            let index = all
                .iter()
                .position(|r| r.spec.id == pending.spec.id)
                .unwrap_or(0)
                + 1;
            let status = self
                .run_one(plan, &pending.spec, index, all.len(), None)
                .await?;
            match status {
                RunStatus::Done => outcome.done += 1,
                RunStatus::Skipped(_) => outcome.skipped += 1,
                _ => outcome.failed += 1,
            }
            if outcome.interrupted || *self.cancel.borrow() {
                outcome.interrupted = true;
                break;
            }
            self.emit_remaining(plan)?;
        }
        emit(
            &self.events,
            Event::PlanFinished {
                done: outcome.done,
                failed: outcome.failed,
                skipped: outcome.skipped,
                interrupted: outcome.interrupted,
            },
        );
        Ok(outcome)
    }

    /// Cleans up a run left active or failed by an interrupted shakedown, then
    /// queues it again if it was only interrupted and has retries left.
    async fn recover(&mut self, pending: &PendingRun) -> Result<(), RunError> {
        let id = &pending.spec.id;
        let reason = match &pending.status {
            RunStatus::Failed(reason) => reason.clone(),
            _ => {
                self.set_status(id, RunStatus::Failed(FailureReason::Interrupted))?;
                FailureReason::Interrupted
            }
        };
        self.clean_engine(&pending.spec).await;
        self.set_status(id, RunStatus::Cleaned)?;
        let interruptions = self
            .store
            .history(id)?
            .iter()
            .filter(|s| **s == RunStatus::Failed(FailureReason::Interrupted))
            .count();
        if reason == FailureReason::Interrupted && interruptions <= self.config.interrupted_retries
        {
            emit(
                &self.events,
                Event::Warning {
                    id: Some(id.clone()),
                    message: "was interrupted last time; cleaned up and retrying".to_owned(),
                },
            );
            self.set_status(id, RunStatus::Planned)?;
        }
        Ok(())
    }

    /// Kills the engine process recorded for a run, if it's still there.
    async fn clean_engine(&mut self, spec: &RunSpec) {
        if let Ok(Some((pid, program))) = self.store.engine_process(&spec.id) {
            if kill_leftover(pid, &program).await {
                emit(
                    &self.events,
                    Event::Warning {
                        id: Some(spec.id.clone()),
                        message: format!("stopped leftover {program} (pid {pid})"),
                    },
                );
            }
            let _ = self.store.clear_engine_process(&spec.id);
        }
    }

    fn set_status(&mut self, id: &crate::core::RunId, status: RunStatus) -> Result<(), RunError> {
        self.store.transition(id, &status)?;
        emit(
            &self.events,
            Event::Status {
                id: id.clone(),
                status,
            },
        );
        Ok(())
    }

    /// Resets `id` to `Planned` if it's already finished. For features, like
    /// the soak test, that run the very same axes (and so the very same run
    /// ID) more than once: without this, the second attempt would fail with
    /// "can't move from done to fetching", since run status is shared by
    /// content hash across every plan that references it.
    pub fn requeue_if_finished(&mut self, id: &crate::core::RunId) -> Result<(), RunError> {
        if self.store.status(id)?.is_finished() {
            self.store.transition(id, &RunStatus::Planned)?;
        }
        Ok(())
    }

    fn engine(&self, spec: &RunSpec) -> Option<&dyn Engine> {
        self.engines
            .iter()
            .find(|e| e.kind() == spec.axes.engine)
            .map(|e| e.as_ref())
    }

    /// Calibration for an engine on this node.
    pub fn calibration(&self, engine: &str) -> Calibration {
        self.store
            .latest_probe(&self.node.name, CALIBRATION_KIND, engine)
            .ok()
            .flatten()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default()
    }

    fn predict(&self, spec: &RunSpec) -> Option<Prediction> {
        let model = self.catalog.model(&spec.axes.model).ok()?;
        let weights = model.weights(spec.format, spec.axes.quant);
        let calibration = self.calibration(spec.axes.engine.as_str());
        Some(predict(
            model,
            &spec.axes,
            weights,
            &self.hardware,
            &calibration,
        ))
    }

    /// Checks that rule a run out before it starts.
    fn precheck(&self, spec: &RunSpec) -> Result<Option<SkipReason>, RunError> {
        let unsupported = |detail: String| Ok(Some(SkipReason::Unsupported { detail }));
        let Some(engine) = self.engine(spec) else {
            return unsupported(format!(
                "no {} adapter in this build yet (available: llama.cpp, mlx)",
                spec.axes.engine
            ));
        };
        if let Err(detail) = engine.supported(&self.node) {
            return unsupported(detail);
        }
        let Ok(model) = self.catalog.model(&spec.axes.model) else {
            return unsupported(format!("{} isn't in the catalogue", spec.axes.model));
        };
        if model.source(spec.format, spec.axes.quant).is_none() {
            return unsupported(format!(
                "no pinned {} {} file for {}",
                spec.format, spec.axes.quant, spec.axes.model
            ));
        }
        if let Some(after) = hopeless::likely_oom(spec, &self.store.failures()?) {
            return Ok(Some(SkipReason::LikelyOutOfMemory { after }));
        }
        if let Some(p) = self.predict(spec).filter(|p| p.fit.is_hopeless()) {
            return Ok(Some(SkipReason::WontFit {
                detail: p.fit.explain(),
            }));
        }
        Ok(None)
    }

    /// Runs (or skips) one planned run and returns its final status.
    /// `kv_cache_type` overrides the engine's KV-cache quantization, for
    /// engines that expose one (see `run_single`'s doc).
    async fn run_one(
        &mut self,
        plan: PlanId,
        spec: &RunSpec,
        index: usize,
        total: usize,
        kv_cache_type: Option<crate::engines::KvCacheType>,
    ) -> Result<RunStatus, RunError> {
        emit(
            &self.events,
            Event::RunStarted {
                id: spec.id.clone(),
                index,
                total,
                label: label(spec),
            },
        );
        if let Some(reason) = self.precheck(spec)? {
            let status = RunStatus::Skipped(reason.clone());
            self.set_status(&spec.id, status.clone())?;
            emit(
                &self.events,
                Event::RunFinished {
                    id: spec.id.clone(),
                    status: status.clone(),
                    summary: skip_text(&reason),
                },
            );
            return Ok(status);
        }
        let prediction = self.predict(spec);
        if let Some(p) = &prediction {
            self.store
                .save_prediction(&spec.id, &serde_json::to_value(p).unwrap_or_default())?;
            if !p.fit.fits() {
                emit(
                    &self.events,
                    Event::Warning {
                        id: Some(spec.id.clone()),
                        message: format!("tight fit: {}", p.fit.explain()),
                    },
                );
            }
        }
        self.set_status(&spec.id, RunStatus::Fetching)?;
        let keep = self.models_still_needed(plan)?;
        let mut cancel = self.cancel.clone();
        let result = tokio::select! {
            r = self.attempt(spec, &keep, kv_cache_type) => r,
            _ = cancel.wait_for(|c| *c) => Err(FailureReason::Interrupted),
        };
        match result {
            Ok(metrics) => {
                self.store.record_metrics(&spec.id, &metrics)?;
                self.set_status(&spec.id, RunStatus::Done)?;
                let summary = self.recalibrate(spec, prediction.as_ref(), &metrics)?;
                emit(
                    &self.events,
                    Event::RunFinished {
                        id: spec.id.clone(),
                        status: RunStatus::Done,
                        summary,
                    },
                );
                Ok(RunStatus::Done)
            }
            Err(reason) => {
                let status = RunStatus::Failed(reason.clone());
                self.set_status(&spec.id, status.clone())?;
                self.clean_engine(spec).await;
                self.set_status(&spec.id, RunStatus::Cleaned)?;
                emit(
                    &self.events,
                    Event::RunFinished {
                        id: spec.id.clone(),
                        status: status.clone(),
                        summary: failure_text(&reason, &self.paths.run_logs(&spec.id.0)),
                    },
                );
                Ok(status)
            }
        }
    }

    /// Runs (or skips) one run outside `run_plan`'s own ordering — for features,
    /// like the stress and sweep tests, that decide run by run which spec to
    /// try next based on results seen so far. `spec` must already be saved into
    /// `plan` (e.g. via `Store::save_plan`) so cleanup and model-eviction
    /// bookkeeping still work. `kv_cache_type` overrides the engine's KV-cache
    /// quantization, for engines that expose one (today, just llama.cpp);
    /// every other engine ignores it. Returns the run's metrics too, when it
    /// finished with results.
    pub async fn run_single(
        &mut self,
        plan: PlanId,
        spec: &RunSpec,
        index: usize,
        total: usize,
        kv_cache_type: Option<crate::engines::KvCacheType>,
    ) -> Result<(RunStatus, Option<Metrics>), RunError> {
        let status = self
            .run_one(plan, spec, index, total, kv_cache_type)
            .await?;
        let metrics = if status == RunStatus::Done {
            self.store.metrics(&spec.id)?
        } else {
            None
        };
        Ok((status, metrics))
    }

    /// Model files that unfinished runs of the plan need; never evicted.
    fn models_still_needed(&self, plan: PlanId) -> Result<Vec<PathBuf>, RunError> {
        Ok(self
            .store
            .plan_runs(plan)?
            .iter()
            .filter(|r| !r.status.is_finished())
            .filter_map(|r| {
                let model = self.catalog.model(&r.spec.axes.model).ok()?;
                let source = model.source(r.spec.format, r.spec.axes.quant)?;
                Some(source_paths(&self.paths, source))
            })
            .flatten()
            .collect())
    }

    /// Folds measured speeds into the engine's calibration; returns a summary line.
    fn recalibrate(
        &mut self,
        spec: &RunSpec,
        prediction: Option<&Prediction>,
        metrics: &crate::core::Metrics,
    ) -> Result<String, RunError> {
        let gen_m = metrics.gen_tokens_per_s.map_or(0.0, |t| t.0);
        let prompt_m = metrics.prompt_tokens_per_s.map_or(0.0, |t| t.0);
        let Some(p) = prediction else {
            return Ok(format!(
                "generation {gen_m:.1} tok/s, prompt {prompt_m:.0} tok/s"
            ));
        };
        let engine = spec.axes.engine.as_str();
        // Both sides are per-request speeds at this run's concurrency.
        let updated = self.calibration(engine).update(
            gen_m,
            p.gen_tokens_per_s.0,
            prompt_m,
            p.prompt_tokens_per_s.0,
        );
        let value = serde_json::to_value(&updated).unwrap_or_default();
        self.store
            .save_probe(&self.node.name, CALIBRATION_KIND, engine, &value)?;
        Ok(format!(
            "generation {gen_m:.1} tok/s (predicted {:.1}), prompt {prompt_m:.0} tok/s (predicted {:.0})",
            p.gen_tokens_per_s.0, p.prompt_tokens_per_s.0
        ))
    }

    fn emit_remaining(&self, plan: PlanId) -> Result<(), RunError> {
        let left: Vec<RunSpec> = self
            .store
            .plan_runs(plan)?
            .into_iter()
            .filter(|r| !r.status.is_finished())
            .map(|r| r.spec)
            .collect();
        let time: Millis = left
            .iter()
            .filter_map(|s| self.predict(s))
            .map(|p| p.run_time)
            .sum();
        emit(
            &self.events,
            Event::Remaining {
                runs: left.len(),
                time,
            },
        );
        Ok(())
    }
}

/// Engine, model and settings in words.
pub fn label(spec: &RunSpec) -> String {
    let a = &spec.axes;
    format!(
        "{} {} {} ctx {} × {} users",
        a.engine, a.model, a.quant, a.context, a.concurrency
    )
}

fn skip_text(reason: &SkipReason) -> String {
    match reason {
        SkipReason::LikelyOutOfMemory { after } => {
            format!("skipped: run {after} already ran out of memory with less")
        }
        SkipReason::WontFit { detail } => format!("skipped, won't fit: {detail}"),
        SkipReason::Unsupported { detail } => format!("skipped: {detail}"),
    }
}

fn failure_text(reason: &FailureReason, logs: &std::path::Path) -> String {
    let what = match reason {
        FailureReason::Timeout => "took longer than the per-run timeout".to_owned(),
        FailureReason::OutOfMemory => "ran out of memory".to_owned(),
        FailureReason::Crash { exit_code } => match exit_code {
            Some(code) => format!("engine crashed (exit code {code})"),
            None => "engine crashed".to_owned(),
        },
        FailureReason::Hang => "engine stopped responding".to_owned(),
        FailureReason::BadOutput => "output failed the sanity check".to_owned(),
        FailureReason::Swapping => {
            "the system started swapping, so numbers would be meaningless".to_owned()
        }
        FailureReason::Interrupted => {
            "interrupted; it will be retried on the next start".to_owned()
        }
        FailureReason::Other { message } => message.clone(),
    };
    format!("failed: {what}; logs in {}", logs.display())
}
