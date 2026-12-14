//! macOS discovery: runs `sysctl`, `system_profiler`, `vm_stat` and `df`.
//! Read only; never changes a setting.

use std::path::Path;
use std::process::Command;

use crate::core::{
    BoardInfo, Bytes, CpuInfo, DeviceInfo, DeviceKind, NodeInfo, OsDetails, StorageInfo, VolumeInfo,
};
use crate::discover::parse::{self, sysctl_u64};
use crate::discover::{DiscoverError, Discovery, MemoryState, profile_for};

const SYSCTL_KEYS: [&str; 14] = [
    "machdep.cpu.brand_string",
    "hw.memsize",
    "hw.memsize_usable",
    "hw.target",
    "kern.ostype",
    "kern.osrelease",
    "hw.ncpu",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel1.physicalcpu",
    "iogpu.wired_limit_mb",
    "kern.osproductversion",
    "kern.osversion",
    "kern.memorystatus_vm_pressure_level",
    "vm.swapusage",
];

/// Runs a command and returns stdout. A non-zero exit still returns stdout,
/// because sysctl exits 1 when one of several keys is unknown.
fn output(program: &str, args: &[&str]) -> Result<String, DiscoverError> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|source| DiscoverError::Command {
            command: program.to_owned(),
            source,
        })?;
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Discovers this Mac.
pub fn discover(cache_dir: &Path) -> Result<Discovery, DiscoverError> {
    let map = parse::sysctl(&output("sysctl", &SYSCTL_KEYS)?);
    let memory = Bytes(
        sysctl_u64(&map, "hw.memsize").ok_or_else(|| parse_err("sysctl hw.memsize", "missing"))?,
    );
    let cpu = cpu_info(&map);
    let profiler: serde_json::Value = serde_json::from_str(&output(
        "system_profiler",
        &[
            "SPHardwareDataType",
            "SPDisplaysDataType",
            "SPMemoryDataType",
            "SPNVMeDataType",
            "SPSATADataType",
            "SPStorageDataType",
            "-json",
        ],
    )?)
    .map_err(|e| parse_err("system_profiler", &e.to_string()))?;
    let (wired_limit, wired_limit_source) = wired_limit(&map, memory);
    let devices = parse::gpus(&profiler)
        .into_iter()
        .enumerate()
        .map(|(index, gpu)| DeviceInfo {
            index: index as u32,
            kind: DeviceKind::AppleGpu,
            name: gpu.name,
            cores: gpu.cores,
            memory,
            is_unified_memory: true,
            wired_limit: Some(wired_limit),
        })
        .collect();
    let drives = parse::drives(&profiler);
    let volumes = parse::volumes(&profiler);
    let storage = storage(cache_dir, &volumes, &drives);
    let get = |key: &str| map.get(key).cloned().filter(|v| !v.is_empty());
    let os_details = OsDetails {
        name: "macOS".to_owned(),
        version: get("kern.osproductversion").unwrap_or_else(|| "?".to_owned()),
        build: get("kern.osversion"),
        kernel: match (get("kern.ostype"), get("kern.osrelease")) {
            (Some(kernel), Some(release)) => Some(format!("{kernel} {release}")),
            _ => None,
        },
    };
    let os = format!(
        "macOS {} ({})",
        os_details.version,
        os_details.build.as_deref().unwrap_or("?")
    );
    let (product, model_id) = parse::hardware(&profiler);
    let board = BoardInfo {
        manufacturer: Some("Apple".to_owned()),
        product,
        model_id,
        board_id: get("hw.target"),
    };
    let mut memory_details = parse::memory_details(&profiler);
    if let Some(m) = &mut memory_details {
        m.usable = sysctl_u64(&map, "hw.memsize_usable").map(Bytes);
    }
    let node = NodeInfo {
        name: "local".to_owned(),
        board: Some(board),
        os,
        os_details: Some(os_details),
        arch: std::env::consts::ARCH.to_owned(),
        cpu,
        memory,
        memory_details,
        devices,
        storage,
        drives,
        volumes,
    };
    Ok(Discovery {
        profile: profile_for(&node),
        memory: memory_from(&map)?,
        wired_limit_source,
        node,
    })
}

fn parse_err(command: &str, detail: &str) -> DiscoverError {
    DiscoverError::Parse {
        command: command.to_owned(),
        detail: detail.to_owned(),
    }
}

fn cpu_info(map: &std::collections::BTreeMap<String, String>) -> CpuInfo {
    let total = sysctl_u64(map, "hw.ncpu").unwrap_or(1) as u32;
    let performance = sysctl_u64(map, "hw.perflevel0.physicalcpu").map(|n| n as u32);
    let efficiency = sysctl_u64(map, "hw.perflevel1.physicalcpu").map_or(0, |n| n as u32);
    CpuInfo {
        model: map
            .get("machdep.cpu.brand_string")
            .cloned()
            .unwrap_or_else(|| "unknown CPU".to_owned()),
        performance_cores: performance.unwrap_or(total),
        efficiency_cores: efficiency,
    }
}

/// The user's `iogpu.wired_limit_mb` if set, else Metal's recommended working
/// set, else the usual default fraction of memory.
fn wired_limit(map: &std::collections::BTreeMap<String, String>, memory: Bytes) -> (Bytes, String) {
    if let Some(mb) = sysctl_u64(map, "iogpu.wired_limit_mb").filter(|mb| *mb > 0) {
        return (
            Bytes(mb << 20),
            "iogpu.wired_limit_mb (set by you)".to_owned(),
        );
    }
    if let Some(gpu) = crate::probe::metal::Gpu::system_default() {
        return (
            Bytes(gpu.recommended_working_set()),
            "Metal recommended working set (macOS default)".to_owned(),
        );
    }
    (
        parse::default_wired_limit(memory),
        "estimated macOS default".to_owned(),
    )
}

/// The volume holding the cache, matched to its drive through `df`'s device.
fn storage(
    cache_dir: &Path,
    volumes: &[VolumeInfo],
    drives: &[crate::core::DriveInfo],
) -> Option<StorageInfo> {
    let mut dir = cache_dir;
    // df needs an existing path; walk up until one exists.
    while !dir.exists() {
        dir = dir.parent()?;
    }
    let df = output("df", &["-k", &dir.to_string_lossy()]).ok()?;
    let (total, free) = parse::df(&df).ok()?;
    let device = parse::df_device(&df);
    let volume = volumes
        .iter()
        .find(|v| v.device.is_some() && v.device == device);
    // Without a match, fall back to the only internal drive (one on Apple Silicon).
    let model = volume
        .and_then(|v| v.drive.clone())
        .or_else(|| drives.first().map(|d| d.model.clone()));
    let medium = model
        .as_ref()
        .and_then(|m| drives.iter().find(|d| &d.model == m))
        .map(|d| d.medium);
    Some(StorageInfo {
        model,
        total,
        free,
        mount_point: volume.and_then(|v| v.mount_point.clone()),
        file_system: volume.and_then(|v| v.file_system.clone()),
        medium,
    })
}

fn memory_from(
    map: &std::collections::BTreeMap<String, String>,
) -> Result<MemoryState, DiscoverError> {
    let (_, swap_used) = map
        .get("vm.swapusage")
        .map(|s| parse::swap_usage(s))
        .transpose()?
        .unwrap_or_default();
    let used = parse::vm_stat(&output("vm_stat", &[])?)?.used();
    Ok(MemoryState {
        used,
        swap_used,
        pressure: parse::pressure(sysctl_u64(map, "kern.memorystatus_vm_pressure_level")),
    })
}

/// Current memory use, swap and pressure.
pub fn memory_state() -> Result<MemoryState, DiscoverError> {
    let map = parse::sysctl(&output(
        "sysctl",
        &["vm.swapusage", "kern.memorystatus_vm_pressure_level"],
    )?);
    memory_from(&map)
}
