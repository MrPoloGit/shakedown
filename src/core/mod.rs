//! Shared types for shakedown: runs, nodes, metrics, units and errors.

pub mod axes;
pub mod error;
pub mod metrics;
pub mod node;
pub mod run;
pub mod units;

pub use axes::{EngineKind, ModelFormat, Quant, RunAxes, RunId, Topology};
pub use error::CoreError;
pub use metrics::{Metrics, WorkloadMetrics};
pub use node::{
    BoardInfo, CpuInfo, DeviceInfo, DeviceKind, DriveInfo, DriveMedium, MemoryDetails,
    MemoryLayout, MemoryModule, NodeInfo, OsDetails, StorageInfo, VolumeInfo,
};
pub use run::{FailureReason, RunRole, RunSpec, RunStatus, SkipReason};
pub use units::{Bytes, ContextLen, Millis, TokensPerSec};
