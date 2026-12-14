//! Parsers for system command output. Pure, so they run on every OS in CI
//! against captured output in `testdata/macos/`.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::core::{
    Bytes, DriveInfo, DriveMedium, MemoryDetails, MemoryLayout, MemoryModule, VolumeInfo,
};
use crate::discover::{DiscoverError, Pressure};

fn parse_error(command: &str, detail: impl Into<String>) -> DiscoverError {
    DiscoverError::Parse {
        command: command.to_owned(),
        detail: detail.into(),
    }
}

/// `sysctl a b c` output (`key: value` per line) as a map. Unknown keys are
/// simply absent, since sysctl skips them.
pub fn sysctl(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| line.split_once(": "))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect()
}

/// Reads one integer key from parsed sysctl output.
pub fn sysctl_u64(map: &BTreeMap<String, String>, key: &str) -> Option<u64> {
    map.get(key)?.parse().ok()
}

/// Parses a size like `23552.00M` from `vm.swapusage`.
fn swap_size(text: &str) -> Option<Bytes> {
    let (number, unit) = text.split_at(text.len().checked_sub(1)?);
    let value: f64 = number.parse().ok()?;
    let scale = match unit {
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        "G" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some(Bytes((value * scale) as u64))
}

/// `vm.swapusage`: `total = 2048.00M  used = 1059.25M  free = 988.75M  (encrypted)`.
/// Returns `(total, used)`.
pub fn swap_usage(text: &str) -> Result<(Bytes, Bytes), DiscoverError> {
    let field = |name: &str| {
        let rest = text.split(&format!("{name} = ")).nth(1)?;
        swap_size(rest.split_whitespace().next()?)
    };
    match (field("total"), field("used")) {
        (Some(total), Some(used)) => Ok((total, used)),
        _ => Err(parse_error(
            "sysctl vm.swapusage",
            format!("unexpected `{text}`"),
        )),
    }
}

/// `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical.
pub fn pressure(level: Option<u64>) -> Pressure {
    match level {
        Some(1) => Pressure::Normal,
        Some(2) => Pressure::Warning,
        Some(4) => Pressure::Critical,
        _ => Pressure::Unknown,
    }
}

/// Page counts from `vm_stat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmStat {
    /// Bytes per page.
    pub page_size: u64,
    /// Pages wired down.
    pub wired: u64,
    /// Anonymous (app) pages.
    pub anonymous: u64,
    /// Purgeable pages, which the system can drop at will.
    pub purgeable: u64,
    /// Pages used by the compressor.
    pub compressor: u64,
}

impl VmStat {
    /// Memory in use the way Activity Monitor counts it: app + wired + compressed.
    pub fn used(&self) -> Bytes {
        let pages = self.anonymous.saturating_sub(self.purgeable) + self.wired + self.compressor;
        Bytes(pages * self.page_size)
    }
}

/// Parses `vm_stat` output.
pub fn vm_stat(text: &str) -> Result<VmStat, DiscoverError> {
    let page_size = text
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| parse_error("vm_stat", "no page size in the first line"))?;
    let pages = |label: &str| -> Result<u64, DiscoverError> {
        text.lines()
            .find_map(|l| l.strip_prefix(label))
            .and_then(|rest| rest.trim().trim_end_matches('.').parse().ok())
            .ok_or_else(|| parse_error("vm_stat", format!("missing `{label}`")))
    };
    Ok(VmStat {
        page_size,
        wired: pages("Pages wired down:")?,
        anonymous: pages("Anonymous pages:")?,
        purgeable: pages("Pages purgeable:")?,
        compressor: pages("Pages occupied by compressor:")?,
    })
}

/// `df -k <path>`: the volume's device, e.g. `disk3s5`.
pub fn df_device(text: &str) -> Option<String> {
    let device = text.lines().nth(1)?.split_whitespace().next()?;
    Some(device.trim_start_matches("/dev/").to_owned())
}

/// `df -k <path>`: returns `(total, free)` for the volume.
pub fn df(text: &str) -> Result<(Bytes, Bytes), DiscoverError> {
    let line = text
        .lines()
        .nth(1)
        .ok_or_else(|| parse_error("df", "no data line"))?;
    let fields: Vec<&str> = line.split_whitespace().collect();
    let kib = |i: usize| -> Option<u64> { fields.get(i)?.parse().ok() };
    match (kib(1), kib(3)) {
        (Some(total), Some(free)) => Ok((Bytes(total * 1024), Bytes(free * 1024))),
        _ => Err(parse_error("df", format!("unexpected line `{line}`"))),
    }
}

/// GPU facts from `system_profiler SPDisplaysDataType -json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuFacts {
    /// Model, e.g. `Apple M2`.
    pub name: String,
    /// GPU core count.
    pub cores: Option<u32>,
}

/// Reads GPUs from system_profiler JSON (which may hold other data types too).
pub fn gpus(json: &Value) -> Vec<GpuFacts> {
    json["SPDisplaysDataType"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|g| g["sppci_device_type"] == "spdisplays_gpu" || g.get("sppci_cores").is_some())
        .map(|g| GpuFacts {
            name: g["sppci_model"]
                .as_str()
                .or(g["_name"].as_str())
                .unwrap_or("unknown GPU")
                .to_owned(),
            cores: g["sppci_cores"].as_str().and_then(|c| c.parse().ok()),
        })
        .collect()
}

/// The machine's product name and model identifier from `SPHardwareDataType`,
/// e.g. `(Some("MacBook Air"), Some("Mac14,2"))`.
pub fn hardware(json: &Value) -> (Option<String>, Option<String>) {
    let hw = &json["SPHardwareDataType"][0];
    let text = |key: &str| {
        hw[key]
            .as_str()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
    };
    (text("machine_name"), text("machine_model"))
}

fn text(v: &Value, key: &str) -> Option<String> {
    v[key]
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty() && *t != "empty" && *t != "Empty")
        .map(str::to_owned)
}

fn yes_no(v: &Value, key: &str) -> Option<bool> {
    let t = v[key].as_str()?.to_lowercase();
    match t.as_str() {
        "yes" | "true" | "enabled" => Some(true),
        "no" | "false" | "disabled" => Some(false),
        _ if t.contains("enabled") => Some(true),
        _ if t.contains("disabled") => Some(false),
        _ => None,
    }
}

/// Sizes as system_profiler writes them, e.g. `16 GB` (binary units for memory).
pub fn binary_size(text: &str) -> Option<Bytes> {
    let mut parts = text.split_whitespace();
    let n: f64 = parts.next()?.parse().ok()?;
    let unit: u64 = match parts.next()?.to_uppercase().as_str() {
        "KB" => 1 << 10,
        "MB" => 1 << 20,
        "GB" => 1 << 30,
        "TB" => 1 << 40,
        _ => return None,
    };
    Some(Bytes((n * unit as f64) as u64))
}

/// `2667 MHz` or `5200 MT/s` as megatransfers per second.
fn speed_mts(text: &str) -> Option<u32> {
    text.split_whitespace().next()?.parse().ok()
}

/// Memory type, maker, speed, layout and modules from `SPMemoryDataType`.
/// Apple Silicon reports one on-package entry; Intel Macs list DIMM slots.
pub fn memory_details(json: &Value) -> Option<MemoryDetails> {
    let top = json["SPMemoryDataType"].get(0)?;
    let modules: Vec<MemoryModule> = top["_items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            Some(MemoryModule {
                slot: text(m, "_name"),
                size: binary_size(&text(m, "dimm_size")?)?,
                kind: text(m, "dimm_type"),
                speed_mts: text(m, "dimm_speed").as_deref().and_then(speed_mts),
                manufacturer: text(m, "dimm_manufacturer"),
            })
        })
        .collect();
    let first = |f: fn(&MemoryModule) -> Option<String>| modules.iter().find_map(f);
    let kind = text(top, "dimm_type").or_else(|| first(|m| m.kind.clone()));
    let manufacturer = text(top, "dimm_manufacturer").or_else(|| first(|m| m.manufacturer.clone()));
    let speed = modules.iter().find_map(|m| m.speed_mts);
    let on_package = modules.is_empty() && top.get("dimm_type").is_some();
    let layout = if on_package {
        Some(MemoryLayout::OnPackage)
    } else if modules.is_empty() {
        None
    } else if yes_no(top, "is_memory_upgradeable") == Some(false) {
        Some(MemoryLayout::Soldered)
    } else {
        Some(MemoryLayout::Slots)
    };
    let is_upgradeable = yes_no(top, "is_memory_upgradeable").or(on_package.then_some(false));
    Some(MemoryDetails {
        kind,
        manufacturer,
        speed_mts: speed,
        layout,
        is_upgradeable,
        is_ecc: yes_no(top, "global_ecc_state"),
        usable: None,
        modules,
    })
}

/// Every physical drive from `SPNVMeDataType`, `SPSATADataType` and the
/// drives behind `SPStorageDataType` volumes (which also catches USB and
/// Thunderbolt drives).
pub fn drives(json: &Value) -> Vec<DriveInfo> {
    let behind_volumes: Vec<&Value> = json["SPStorageDataType"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| &v["physical_drive"])
        .filter(|d| d.is_object())
        .collect();
    let volume_facts = |model: &str| {
        behind_volumes
            .iter()
            .find(|d| d["device_name"].as_str().map(str::trim) == Some(model))
    };
    let items = |key: &str| -> Vec<&Value> {
        json[key]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|c| c["_items"].as_array().into_iter().flatten())
            .collect()
    };
    let mut drives = Vec::new();
    for (key, bus) in [("SPNVMeDataType", "NVMe"), ("SPSATADataType", "SATA")] {
        for item in items(key) {
            let Some(model) = text(item, "device_model").or_else(|| text(item, "_name")) else {
                continue;
            };
            let seen = volume_facts(&model);
            let medium = match text(item, "spsata_medium_type") {
                Some(m) => DriveMedium::from_text(&m),
                None if bus == "NVMe" => DriveMedium::Ssd,
                None => seen
                    .and_then(|d| d["medium_type"].as_str())
                    .map_or(DriveMedium::Unknown, DriveMedium::from_text),
            };
            let protocol = match seen.and_then(|d| text(d, "protocol")) {
                Some(p) if p != bus => format!("{bus} ({p})"),
                _ => bus.to_owned(),
            };
            let detachable = yes_no(item, "detachable_drive").or(yes_no(item, "removable_media"));
            drives.push(DriveInfo {
                model,
                device: text(item, "bsd_name"),
                size: item["size_in_bytes"].as_u64().map(Bytes),
                medium,
                protocol: Some(protocol),
                is_internal: seen
                    .and_then(|d| yes_no(d, "is_internal_disk"))
                    .or(detachable.map(|d| !d)),
                firmware: text(item, "device_revision"),
                trim: yes_no(item, "spnvme_trim_support").or(yes_no(item, "spsata_trim_support")),
                smart_status: text(item, "smart_status"),
            });
        }
    }
    for d in behind_volumes {
        let Some(model) = text(d, "device_name") else {
            continue;
        };
        if drives.iter().any(|known| known.model == model) {
            continue;
        }
        drives.push(DriveInfo {
            model,
            device: None,
            size: None,
            medium: d["medium_type"]
                .as_str()
                .map_or(DriveMedium::Unknown, DriveMedium::from_text),
            protocol: text(d, "protocol"),
            is_internal: yes_no(d, "is_internal_disk"),
            firmware: None,
            trim: None,
            smart_status: text(d, "smart_status"),
        });
    }
    drives
}

/// Mounted volumes from `SPStorageDataType`.
pub fn volumes(json: &Value) -> Vec<VolumeInfo> {
    json["SPStorageDataType"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            Some(VolumeInfo {
                name: text(v, "_name")?,
                device: text(v, "bsd_name"),
                mount_point: text(v, "mount_point"),
                file_system: text(v, "file_system"),
                size: v["size_in_bytes"].as_u64().map(Bytes),
                free: v["free_space_in_bytes"].as_u64().map(Bytes),
                drive: text(&v["physical_drive"], "device_name"),
                is_writable: yes_no(v, "writable"),
            })
        })
        .collect()
}

/// NVMe drive models and their BSD names, e.g. `("APPLE SSD AP0512Z", "disk0")`.
pub fn nvme_drives(json: &Value) -> Vec<(String, String)> {
    json["SPNVMeDataType"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|controller| controller["_items"].as_array().into_iter().flatten())
        .filter_map(|item| {
            let model = item["device_model"].as_str().or(item["_name"].as_str())?;
            let bsd = item["bsd_name"].as_str().unwrap_or_default();
            Some((model.trim().to_owned(), bsd.to_owned()))
        })
        .collect()
}

/// GPU wired-memory limit when the user hasn't set `iogpu.wired_limit_mb`.
/// Matches what Metal reports as the recommended working set on Apple Silicon.
pub fn default_wired_limit(memory: Bytes) -> Bytes {
    let fraction = if memory.0 <= 36 << 30 {
        2.0 / 3.0
    } else {
        0.75
    };
    Bytes((memory.0 as f64 * fraction) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYSCTL: &str = include_str!("../../testdata/macos/sysctl/m2-16gb.txt");
    const PROFILER: &str = include_str!("../../testdata/macos/system_profiler/m2-16gb.json");
    const VM_STAT: &str = include_str!("../../testdata/macos/vm_stat/m2-16gb.txt");
    const DF: &str = include_str!("../../testdata/macos/df/m2-16gb.txt");

    #[test]
    fn reads_sysctl_keys() {
        let map = sysctl(SYSCTL);
        assert_eq!(map["machdep.cpu.brand_string"], "Apple M2");
        assert_eq!(sysctl_u64(&map, "hw.memsize"), Some(16 << 30));
        assert_eq!(sysctl_u64(&map, "hw.perflevel0.physicalcpu"), Some(4));
        assert_eq!(sysctl_u64(&map, "iogpu.wired_limit_mb"), Some(0));
        assert_eq!(map["kern.osproductversion"], "26.4.1");
        assert_eq!(
            pressure(sysctl_u64(&map, "kern.memorystatus_vm_pressure_level")),
            Pressure::Warning
        );
    }

    #[test]
    fn reads_swap_usage() {
        let map = sysctl(SYSCTL);
        let (total, used) = swap_usage(&map["vm.swapusage"]).unwrap();
        assert_eq!(total, Bytes(23552 << 20));
        assert!(used.0 > 20 << 30 && used < total, "{used:?}");
        assert!(swap_usage("total = 0.00M  used = 0.00M  free = 0.00M").is_ok());
        assert!(swap_usage("nonsense").is_err());
    }

    #[test]
    fn reads_vm_stat() {
        let stat = vm_stat(VM_STAT).unwrap();
        assert_eq!(stat.page_size, 16384);
        assert!(stat.wired > 0 && stat.anonymous > 0);
        let used = stat.used();
        assert!(used.0 > 1 << 30 && used.0 < 16 << 30, "{used:?}");
    }

    #[test]
    fn reads_df() {
        let (total, free) = df(DF).unwrap();
        assert_eq!(total, Bytes(482_797_652 * 1024));
        assert!(free < total);
    }

    #[test]
    fn reads_gpu_and_ssd_from_system_profiler() {
        let json: Value = serde_json::from_str(PROFILER).unwrap();
        assert_eq!(
            gpus(&json),
            [GpuFacts {
                name: "Apple M2".into(),
                cores: Some(8)
            }]
        );
        assert_eq!(
            nvme_drives(&json),
            [("APPLE SSD AP0512Z".into(), "disk0".into())]
        );
        assert_eq!(
            hardware(&json),
            (Some("MacBook Air".into()), Some("Mac14,2".into()))
        );
        let memory = memory_details(&json).unwrap();
        assert_eq!(memory.kind.as_deref(), Some("LPDDR5"));
        assert_eq!(memory.manufacturer.as_deref(), Some("Hynix"));
        assert_eq!(memory.layout, Some(MemoryLayout::OnPackage));
        assert_eq!(memory.is_upgradeable, Some(false));
        assert!(memory.modules.is_empty());
        let drives = drives(&json);
        assert_eq!(drives.len(), 1, "{drives:?}");
        let ssd = &drives[0];
        assert_eq!(ssd.model, "APPLE SSD AP0512Z");
        assert_eq!(ssd.device.as_deref(), Some("disk0"));
        assert_eq!(ssd.medium, DriveMedium::Ssd);
        assert_eq!(ssd.protocol.as_deref(), Some("NVMe (Apple Fabric)"));
        assert_eq!((ssd.is_internal, ssd.trim), (Some(true), Some(true)));
        assert_eq!(ssd.size, Some(Bytes(500_277_792_768)));
        let volumes = volumes(&json);
        let data = volumes
            .iter()
            .find(|v| v.device.as_deref() == Some("disk3s5"))
            .unwrap();
        assert_eq!(data.mount_point.as_deref(), Some("/System/Volumes/Data"));
        assert_eq!(data.file_system.as_deref(), Some("APFS"));
        assert_eq!(data.drive.as_deref(), Some("APPLE SSD AP0512Z"));
        assert_eq!(df_device(DF).as_deref(), Some("disk3s5"));
    }

    #[test]
    fn reads_dimm_slots_and_sata_hard_drives() {
        let json: Value = serde_json::from_str(
            r#"{
              "SPMemoryDataType": [{"_name": "Memory", "global_ecc_state": "ecc_disabled",
                "is_memory_upgradeable": "Yes", "_items": [
                  {"_name": "BANK 0/ChannelA-DIMM0", "dimm_size": "8 GB", "dimm_speed": "2667 MHz",
                   "dimm_type": "DDR4", "dimm_manufacturer": "0x80AD", "dimm_status": "ok"},
                  {"_name": "BANK 1/ChannelB-DIMM0", "dimm_size": "empty", "dimm_speed": "empty",
                   "dimm_type": "empty"}]}],
              "SPSATADataType": [{"_name": "AHCI", "_items": [
                  {"_name": "ST1000DM003", "device_model": "ST1000DM003-1ER162",
                   "bsd_name": "disk1", "size_in_bytes": 1000204886016,
                   "spsata_medium_type": "Rotational", "smart_status": "Verified"}]}],
              "SPStorageDataType": [{"_name": "Backup", "bsd_name": "disk4s2",
                  "file_system": "HFS+", "mount_point": "/Volumes/Backup",
                  "physical_drive": {"device_name": "Samsung T7", "is_internal_disk": "no",
                    "medium_type": "ssd", "protocol": "USB"}}]
            }"#,
        )
        .unwrap();
        let memory = memory_details(&json).unwrap();
        assert_eq!(memory.layout, Some(MemoryLayout::Slots));
        assert_eq!(
            (memory.is_upgradeable, memory.is_ecc),
            (Some(true), Some(false))
        );
        assert_eq!(memory.modules.len(), 1, "empty slots are skipped");
        assert_eq!(memory.modules[0].size, Bytes(8 << 30));
        assert_eq!(memory.speed_mts, Some(2667));
        assert_eq!(memory.kind.as_deref(), Some("DDR4"));
        let drives = drives(&json);
        assert_eq!(drives.len(), 2);
        assert_eq!(drives[0].medium, DriveMedium::Hdd);
        assert_eq!(drives[0].protocol.as_deref(), Some("SATA"));
        assert_eq!(drives[1].model, "Samsung T7");
        assert_eq!(
            (drives[1].medium, drives[1].is_internal),
            (DriveMedium::Ssd, Some(false))
        );
        assert_eq!(drives[1].protocol.as_deref(), Some("USB"));
    }

    #[test]
    fn default_limit_is_two_thirds_up_to_36gb_then_three_quarters() {
        assert_eq!(default_wired_limit(Bytes(48 << 30)), Bytes(36 << 30));
        let small = default_wired_limit(Bytes(32 << 30));
        assert!((small.as_gb() - 22.9).abs() < 0.1, "{small:?}");
    }
}
