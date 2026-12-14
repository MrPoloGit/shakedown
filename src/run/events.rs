//! Progress events. The runner never prints; whatever displays progress (plain
//! lines now, the TUI later, JSON for scripts) listens on this channel.

use serde::Serialize;
use tokio::sync::mpsc;

use crate::core::{Millis, RunId, RunStatus};

/// Something happened.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "event")]
pub enum Event {
    /// The runner started on a plan.
    PlanStarted {
        /// Runs in the plan.
        total: usize,
        /// Runs not yet finished.
        remaining: usize,
    },
    /// A run is starting.
    RunStarted {
        /// Its ID.
        id: RunId,
        /// 1-based position in the plan.
        index: usize,
        /// Runs in the plan.
        total: usize,
        /// Engine, model and settings in words.
        label: String,
    },
    /// A run's status changed.
    Status {
        /// Run.
        id: RunId,
        /// New status.
        status: RunStatus,
    },
    /// Download progress.
    Download {
        /// File name.
        file: String,
        /// Bytes so far.
        done: u64,
        /// Total bytes.
        total: u64,
    },
    /// A step finished, e.g. one measured repeat.
    Progress {
        /// Run.
        id: RunId,
        /// What happened.
        message: String,
    },
    /// Something the user should know but that doesn't stop the run.
    Warning {
        /// Run, if the warning is about one.
        id: Option<RunId>,
        /// The warning.
        message: String,
    },
    /// A run ended.
    RunFinished {
        /// Run.
        id: RunId,
        /// Final status.
        status: RunStatus,
        /// Headline numbers or the failure, in words.
        summary: String,
    },
    /// Estimated time for the runs still to do, after recalibration.
    Remaining {
        /// Runs left.
        runs: usize,
        /// Predicted time.
        time: Millis,
    },
    /// The runner stopped.
    PlanFinished {
        /// Runs done.
        done: usize,
        /// Runs failed.
        failed: usize,
        /// Runs skipped.
        skipped: usize,
        /// True when stopped by Ctrl-C before the end.
        interrupted: bool,
    },
}

/// Where events go.
pub type EventSender = mpsc::UnboundedSender<Event>;

/// Sends, ignoring a closed channel: progress display is optional.
pub fn emit(events: &EventSender, event: Event) {
    let _ = events.send(event);
}
