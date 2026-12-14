//! Planned runs and the run state machine (plan §5.4).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::core::axes::{ModelFormat, RunAxes, RunId};
use crate::core::error::CoreError;

/// Whether a run is a baseline (all defaults) or varies one or more axes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum RunRole {
    /// Every varied axis at its default value.
    Baseline,
    /// At least one axis differs from its default; lists which.
    Variation {
        /// Names of the axes that differ from the defaults.
        axes: Vec<String>,
    },
}

impl RunRole {
    /// True for baselines.
    pub fn is_baseline(&self) -> bool {
        matches!(self, RunRole::Baseline)
    }
}

/// One fully resolved run in a plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSpec {
    /// Stable ID derived from `axes`.
    pub id: RunId,
    /// The values that define this run.
    pub axes: RunAxes,
    /// Weight format the engine needs.
    pub format: ModelFormat,
    /// Baseline or variation.
    pub role: RunRole,
}

impl RunSpec {
    /// Builds a run, deriving its ID and format from the axes.
    pub fn new(axes: RunAxes, role: RunRole) -> Self {
        RunSpec {
            id: RunId::from_axes(&axes),
            format: axes.engine.format(),
            axes,
            role,
        }
    }
}

/// Why a run failed. Engine failures are data, not panics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum FailureReason {
    /// Exceeded the per-run timeout.
    Timeout,
    /// The engine ran out of memory.
    OutOfMemory,
    /// The engine process exited unexpectedly.
    Crash {
        /// Exit code, when the process reported one.
        exit_code: Option<i32>,
    },
    /// The engine stopped responding.
    Hang,
    /// Output failed the sanity check.
    BadOutput,
    /// The system started swapping, so the numbers would be meaningless.
    Swapping,
    /// shakedown itself stopped mid-run (crash, kill, power loss).
    Interrupted,
    /// Anything else, with a message saying what happened.
    Other {
        /// What went wrong.
        message: String,
    },
}

impl FailureReason {
    /// Short stable code for storage and tables.
    pub fn code(&self) -> &'static str {
        match self {
            FailureReason::Timeout => "timeout",
            FailureReason::OutOfMemory => "out-of-memory",
            FailureReason::Crash { .. } => "crash",
            FailureReason::Hang => "hang",
            FailureReason::BadOutput => "bad-output",
            FailureReason::Swapping => "swapping",
            FailureReason::Interrupted => "interrupted",
            FailureReason::Other { .. } => "other",
        }
    }
}

/// Why a run was skipped without starting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum SkipReason {
    /// A smaller run in the same family already ran out of memory.
    LikelyOutOfMemory {
        /// The run that failed first.
        after: RunId,
    },
    /// Predicted not to fit in memory.
    WontFit {
        /// What doesn't fit, in words.
        detail: String,
    },
    /// The engine or setup isn't supported on this hardware.
    Unsupported {
        /// What is missing.
        detail: String,
    },
}

impl SkipReason {
    /// Short stable code for storage and tables.
    pub fn code(&self) -> &'static str {
        match self {
            SkipReason::LikelyOutOfMemory { .. } => "likely-out-of-memory",
            SkipReason::WontFit { .. } => "wont-fit",
            SkipReason::Unsupported { .. } => "unsupported",
        }
    }
}

/// Where a run is in its life.
/// `Planned → Fetching → Starting → Warming → Measuring → Checking → Done`, with
/// `Failed → Cleaned` from any active state and `Skipped` from `Planned`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "status", content = "reason")]
pub enum RunStatus {
    /// Waiting to start.
    Planned,
    /// Making sure the model is downloaded.
    Fetching,
    /// Launching the engine.
    Starting,
    /// Warmup requests.
    Warming,
    /// Measured repeats.
    Measuring,
    /// Output sanity check.
    Checking,
    /// Finished with results.
    Done,
    /// Failed; needs cleanup before moving on.
    Failed(FailureReason),
    /// Failed and cleaned up.
    Cleaned,
    /// Not run, with the reason.
    Skipped(SkipReason),
}

impl RunStatus {
    /// Short stable code for storage and tables.
    pub fn code(&self) -> &'static str {
        match self {
            RunStatus::Planned => "planned",
            RunStatus::Fetching => "fetching",
            RunStatus::Starting => "starting",
            RunStatus::Warming => "warming",
            RunStatus::Measuring => "measuring",
            RunStatus::Checking => "checking",
            RunStatus::Done => "done",
            RunStatus::Failed(_) => "failed",
            RunStatus::Cleaned => "cleaned",
            RunStatus::Skipped(_) => "skipped",
        }
    }

    /// True while an engine may be running or a download in progress.
    pub fn is_active(&self) -> bool {
        matches!(
            self,
            RunStatus::Fetching
                | RunStatus::Starting
                | RunStatus::Warming
                | RunStatus::Measuring
                | RunStatus::Checking
        )
    }

    /// True when nothing more will happen to this run unless forced.
    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            RunStatus::Done | RunStatus::Cleaned | RunStatus::Skipped(_)
        )
    }

    /// Whether the state machine allows moving from `self` to `next`.
    /// `Cleaned → Planned` and `Done → Planned` allow retries and forced reruns.
    pub fn can_transition_to(&self, next: &RunStatus) -> bool {
        use RunStatus::*;
        match (self, next) {
            (Planned, Fetching | Skipped(_))
            | (Fetching, Starting)
            | (Starting, Warming)
            | (Warming, Measuring)
            | (Measuring, Checking)
            | (Checking, Done)
            | (Failed(_), Cleaned)
            | (Cleaned | Done | Skipped(_), Planned) => true,
            (from, Failed(_)) => *from == Planned || from.is_active(),
            _ => false,
        }
    }

    /// Checks a transition, returning an error naming both states if it's not allowed.
    pub fn check_transition(&self, next: &RunStatus) -> Result<(), CoreError> {
        if self.can_transition_to(next) {
            Ok(())
        } else {
            Err(CoreError::InvalidTransition {
                from: self.code().to_owned(),
                to: next.code().to_owned(),
            })
        }
    }
}

impl fmt::Display for RunStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunStatus::Failed(reason) => write!(f, "failed ({})", reason.code()),
            RunStatus::Skipped(reason) => write!(f, "skipped ({})", reason.code()),
            other => f.write_str(other.code()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HAPPY_PATH: [RunStatus; 7] = [
        RunStatus::Planned,
        RunStatus::Fetching,
        RunStatus::Starting,
        RunStatus::Warming,
        RunStatus::Measuring,
        RunStatus::Checking,
        RunStatus::Done,
    ];

    #[test]
    fn happy_path_is_allowed_in_order() {
        for pair in HAPPY_PATH.windows(2) {
            assert!(
                pair[0].can_transition_to(&pair[1]),
                "{} -> {}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn steps_cannot_be_skipped_or_reversed() {
        assert!(!RunStatus::Planned.can_transition_to(&RunStatus::Measuring));
        assert!(!RunStatus::Measuring.can_transition_to(&RunStatus::Warming));
        assert!(!RunStatus::Done.can_transition_to(&RunStatus::Cleaned));
    }

    #[test]
    fn any_active_state_can_fail_then_clean() {
        let failed = RunStatus::Failed(FailureReason::Hang);
        for state in &HAPPY_PATH[..6] {
            assert!(state.can_transition_to(&failed), "{state} -> failed");
        }
        assert!(!RunStatus::Done.can_transition_to(&failed));
        assert!(failed.can_transition_to(&RunStatus::Cleaned));
        assert!(
            !failed.can_transition_to(&RunStatus::Planned),
            "must clean before retrying"
        );
    }

    #[test]
    fn check_transition_names_both_states() {
        let err = RunStatus::Done
            .check_transition(&RunStatus::Warming)
            .unwrap_err();
        assert_eq!(err.to_string(), "run can't move from done to warming");
    }

    #[test]
    fn status_serializes_with_reason() {
        let status = RunStatus::Failed(FailureReason::Crash {
            exit_code: Some(139),
        });
        let json = serde_json::to_string(&status).unwrap();
        assert_eq!(
            json,
            r#"{"status":"failed","reason":{"kind":"crash","exit_code":139}}"#
        );
        assert_eq!(serde_json::from_str::<RunStatus>(&json).unwrap(), status);
    }
}
