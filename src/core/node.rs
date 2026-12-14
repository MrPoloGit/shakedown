//! Description of a machine and its compute devices, as filled in by discovery.

use serde::{Deserialize, Serialize};

use crate::core::units::Bytes;

/// One machine taking part in a test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeInfo {
    /// Name from config, or `local` for the machine running shakedown.
    pub name: String,
    /// The machine and its main board, when the OS reports them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board: Option<BoardInfo>,
    /// Operating system and version in one line, e.g. `macOS 26.1 (25B78)`.
    pub os: String,
    /// The operating system's name, version, build and kernel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_details: Option<OsDetails>,
    /// CPU architecture, e.g. `aarch64`.
    pub arch: String,
    /// CPU details.
    pub cpu: CpuInfo,
    /// Total system memory.
    pub memory: Bytes,
    /// How memory is built: type, speed, modules or on-package.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_details: Option<MemoryDetails>,
    /// GPUs and other accelerators; empty for CPU-only machines.
    pub devices: Vec<DeviceInfo>,
    /// The volume holding shakedown's model cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageInfo>,
    /// Every physical drive the OS reports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drives: Vec<DriveInfo>,
    /// Mounted volumes and the drives they live on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volumes: Vec<VolumeInfo>,
}

impl NodeInfo {
    /// True when CPU and GPU share one memory pool (Apple Silicon, DGX Spark).
    pub fn has_unified_memory(&self) -> bool {
        self.devices.iter().any(|d| d.is_unified_memory)
    }

    /// Memory available for one model: the first device's usable memory, or
    /// system memory on CPU-only machines.
    pub fn usable_memory(&self) -> Bytes {
        self.devices
            .first()
            .map_or(self.memory, DeviceInfo::usable_memory)
    }
}

/// The volume that holds the model cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageInfo {
    /// Drive model, e.g. `APPLE SSD AP0512Z`, when the OS reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Size of the volume.
    pub total: Bytes,
    /// Free space on the volume.
    pub free: Bytes,
    /// Where the volume is mounted, e.g. `/System/Volumes/Data`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount_point: Option<String>,
    /// File system, e.g. `APFS`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_system: Option<String>,
    /// SSD or hard drive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium: Option<DriveMedium>,
}

/// The machine and its main board.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardInfo {
    /// Maker, e.g. `Apple`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manufacturer: Option<String>,
    /// Product name, e.g. `MacBook Air`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<String>,
    /// Model identifier, e.g. `Mac14,2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Main board (logic board) identifier, e.g. `J413AP`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_id: Option<String>,
}

/// Operating system details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsDetails {
    /// Name, e.g. `macOS`.
    pub name: String,
    /// Version, e.g. `26.4.1`.
    pub version: String,
    /// Build, e.g. `25E253`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
    /// Kernel and its version, e.g. `Darwin 25.4.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
}

/// How system memory is physically arranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryLayout {
    /// In the chip package, shared by CPU and GPU (Apple Silicon); not upgradeable.
    OnPackage,
    /// Soldered to the board.
    Soldered,
    /// In slots (DIMM / SO-DIMM).
    Slots,
}

/// How system memory is built.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDetails {
    /// Memory type, e.g. `LPDDR5` or `DDR4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Maker, e.g. `Hynix`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manufacturer: Option<String>,
    /// Speed in megatransfers per second, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_mts: Option<u32>,
    /// Physical arrangement, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<MemoryLayout>,
    /// Whether memory can be added or replaced, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_upgradeable: Option<bool>,
    /// Error-correcting memory, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_ecc: Option<bool>,
    /// Memory the OS can use (total minus firmware reservations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usable: Option<Bytes>,
    /// Filled module slots; empty for on-package memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modules: Vec<MemoryModule>,
}

/// One installed memory module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryModule {
    /// Slot name, e.g. `BANK 0/ChannelA-DIMM0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    /// Module size.
    pub size: Bytes,
    /// Memory type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Speed in megatransfers per second.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_mts: Option<u32>,
    /// Maker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manufacturer: Option<String>,
}

/// Solid-state or spinning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DriveMedium {
    /// Solid-state drive.
    Ssd,
    /// Hard disk drive.
    Hdd,
    /// Not reported.
    Unknown,
}

impl DriveMedium {
    /// Reads the OS's wording: `ssd`, `Solid State`, `Rotational`, `hdd`...
    pub fn from_text(text: &str) -> DriveMedium {
        let text = text.to_lowercase();
        if text.contains("ssd") || text.contains("solid") || text.contains("flash") {
            DriveMedium::Ssd
        } else if text.contains("hdd") || text.contains("rotational") || text.contains("spinning") {
            DriveMedium::Hdd
        } else {
            DriveMedium::Unknown
        }
    }

    /// Short label: `SSD`, `HDD` or `unknown`.
    pub fn label(self) -> &'static str {
        match self {
            DriveMedium::Ssd => "SSD",
            DriveMedium::Hdd => "HDD",
            DriveMedium::Unknown => "unknown",
        }
    }
}

/// One physical drive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveInfo {
    /// Model, e.g. `APPLE SSD AP0512Z`.
    pub model: String,
    /// OS device name, e.g. `disk0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// Capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<Bytes>,
    /// SSD or hard drive.
    pub medium: DriveMedium,
    /// Connection, e.g. `NVMe`, `Apple Fabric`, `SATA`, `USB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    /// Built in rather than external.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_internal: Option<bool>,
    /// Firmware revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firmware: Option<String>,
    /// TRIM enabled (SSDs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim: Option<bool>,
    /// SMART health as reported, e.g. `Verified`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smart_status: Option<String>,
}

/// One mounted volume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VolumeInfo {
    /// Volume name, e.g. `Macintosh HD`.
    pub name: String,
    /// OS device name, e.g. `disk3s5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// Mount point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount_point: Option<String>,
    /// File system, e.g. `APFS`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_system: Option<String>,
    /// Capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<Bytes>,
    /// Free space.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free: Option<Bytes>,
    /// Model of the drive it lives on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<String>,
    /// Mounted read-write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_writable: Option<bool>,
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
    /// Model name, e.g. `Apple M4`.
    pub name: String,
    /// GPU cores, when the OS reports them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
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
