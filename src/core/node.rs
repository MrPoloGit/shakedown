//! Description of a machine and its compute devices, as filled in by discovery.

use serde::{Deserialize, Serialize};

use crate::core::units::Bytes;

/// One machine taking part in a test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeInfo {
    /// Name from config, or `local` for the machine running shakedown.
    pub name: String,
    /// Operating system and version, e.g. `macOS 26.1`.
    pub os: String,
    /// CPU architecture, e.g. `aarch64`.
    pub arch: String,
    /// CPU details.
    pub cpu: CpuInfo,
    /// Total system memory.
    pub memory: Bytes,
    /// GPUs and other accelerators; empty for CPU-only machines.
    pub devices: Vec<DeviceInfo>,
}

impl NodeInfo {
    /// True when CPU and GPU share one memory pool (Apple Silicon, DGX Spark).
    pub fn has_unified_memory(&self) -> bool {
        self.devices.iter().any(|d| d.is_unified_memory)
    }
}

/// CPU model and core counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Marketing name, e.g. `Apple M4`.
    pub model: String,
    /// Performance cores (all cores on CPUs without a split).
    pub performance_cores: u32,
    /// Efficiency cores; zero when the CPU has no split.
    pub efficiency_cores: u32,
}

/// Kind of compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DeviceKind {
    /// Apple Silicon GPU via Metal.
    AppleGpu,
    /// NVIDIA GPU via CUDA.
    NvidiaGpu,
    /// AMD GPU via ROCm.
    AmdGpu,
}

/// One GPU or accelerator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// Index as the driver numbers it.
    pub index: u32,
    /// Device kind.
    pub kind: DeviceKind,
    /// Model name, e.g. `Apple M4 (10-core GPU)`.
    pub name: String,
    /// Memory the device can address; on unified memory this is the system total.
    pub memory: Bytes,
    /// True when the device shares system memory.
    pub is_unified_memory: bool,
    /// On macOS, the most memory the GPU may wire. Read only; never changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wired_limit: Option<Bytes>,
}

impl DeviceInfo {
    /// Memory available for model weights and KV cache on this device.
    pub fn usable_memory(&self) -> Bytes {
        self.wired_limit.unwrap_or(self.memory)
    }
}
