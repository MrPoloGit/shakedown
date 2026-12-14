//! Finds out what machine shakedown is running on. Parsers are pure and
//! golden-tested; the functions that run OS commands are thin wrappers.

#[cfg(target_os = "macos")]
pub mod macos;
pub mod parse;

use std::path::Path;

use serde::Serialize;
use thiserror::Error;

use crate::core::{Bytes, NodeInfo};

/// Errors from discovery.
#[derive(Debug, Error)]
pub enum DiscoverError {
    /// A system command couldn't run.
    #[error("couldn't run `{command}`: {source}")]
    Command {
        /// The command.
        command: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A system command's output didn't parse.
    #[error("couldn't read `{command}` output: {detail}")]
    Parse {
        /// The command.
        command: String,
        /// What was wrong.
        detail: String,
    },
    /// This OS isn't supported yet.
    #[error("discovery on {0} arrives in a later phase; macOS is supported now")]
    Unsupported(&'static str),
}

/// Memory state right now. Changes from moment to moment, so it isn't part of `NodeInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MemoryState {
    /// Memory in use by apps, the kernel and the compressor.
    pub used: Bytes,
    /// Swap in use.
    pub swap_used: Bytes,
    /// The kernel's memory pressure level.
    pub pressure: Pressure,
}

/// macOS memory pressure level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Pressure {
    /// Plenty of memory.
    Normal,
    /// The system is compressing or swapping.
    Warning,
    /// The system is short of memory.
    Critical,
    /// Not reported.
    Unknown,
}

/// What discovery found: the machine and its current memory state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Discovery {
    /// The machine.
    pub node: NodeInfo,
    /// Memory state at discovery time.
    pub memory: MemoryState,
    /// Where the GPU memory limit came from, in words.
    pub wired_limit_source: String,
    /// Hardware profile that matches this machine, if any.
    pub profile: Option<String>,
}

/// Discovers the local machine. `cache_dir` is where models will be stored,
/// so its drive is the one reported.
pub fn discover_local(cache_dir: &Path) -> Result<Discovery, DiscoverError> {
    #[cfg(target_os = "macos")]
    {
        macos::discover(cache_dir)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = cache_dir;
        Err(DiscoverError::Unsupported(std::env::consts::OS))
    }
}

/// Current memory state of the local machine.
pub fn memory_state() -> Result<MemoryState, DiscoverError> {
    #[cfg(target_os = "macos")]
    {
        macos::memory_state()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(DiscoverError::Unsupported(std::env::consts::OS))
    }
}

/// Free bytes on the volume holding `path` (or its nearest existing parent), via `df`.
pub fn free_space(path: &Path) -> Option<u64> {
    let mut dir = path;
    while !dir.exists() {
        dir = dir.parent()?;
    }
    let out = std::process::Command::new("df")
        .arg("-k")
        .arg(dir)
        .output()
        .ok()?;
    parse::df(&String::from_utf8_lossy(&out.stdout))
        .ok()
        .map(|(_, free)| free.0)
}

/// A machine's profile name, e.g. `m2-16gb-macbook-air`: chip, memory and
/// product name. `None` off Apple Silicon or when the product is unknown.
pub fn machine_slug(node: &NodeInfo) -> Option<String> {
    let chip = node.cpu.model.strip_prefix("Apple ")?;
    let machine = node.board.as_ref()?.product.as_deref()?;
    let gib = (node.memory.0 as f64 / f64::from(1u32 << 30)).round();
    let slug = |text: &str| {
        text.split_whitespace()
            .map(str::to_lowercase)
            .collect::<Vec<_>>()
            .join("-")
    };
    Some(format!("{}-{gib}gb-{}", slug(chip), slug(machine)))
}

/// Picks a shipped hardware profile for a machine, or `None` to use the base
/// defaults. A profile for this exact machine (see [`machine_slug`]) wins;
/// otherwise Apple Silicon with 24-48GB gets the general 32GB profile.
pub fn profile_for(node: &NodeInfo) -> Option<String> {
    let shipped = crate::config::profile_names();
    if let Some(slug) = machine_slug(node).filter(|s| shipped.contains(&s.as_str())) {
        return Some(slug);
    }
    let is_apple_silicon = node.arch == "aarch64" && node.cpu.model.starts_with("Apple");
    let gb = node.memory.as_gb();
    (is_apple_silicon && (24.0..=52.0).contains(&gb)).then(|| "apple-silicon-32gb".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BoardInfo, CpuInfo};

    fn node(cpu: &str, arch: &str, gib: u64) -> NodeInfo {
        NodeInfo {
            name: "local".into(),
            board: Some(BoardInfo {
                product: Some("MacBook Air".into()),
                ..BoardInfo::default()
            }),
            os_details: None,
            memory_details: None,
            drives: vec![],
            volumes: vec![],
            os: "macOS 26.1".into(),
            arch: arch.into(),
            cpu: CpuInfo {
                model: cpu.into(),
                performance_cores: 4,
                efficiency_cores: 6,
            },
            memory: Bytes(gib << 30),
            devices: vec![],
            storage: None,
        }
    }

    #[test]
    fn picks_a_machine_profile_then_the_32gb_class() {
        let profile = |cpu, arch, gib| profile_for(&node(cpu, arch, gib));
        assert_eq!(
            profile("Apple M2", "aarch64", 16).as_deref(),
            Some("m2-16gb-macbook-air")
        );
        assert_eq!(
            profile("Apple M4", "aarch64", 32).as_deref(),
            Some("apple-silicon-32gb")
        );
        assert_eq!(
            profile("Apple M4 Pro", "aarch64", 48).as_deref(),
            Some("apple-silicon-32gb")
        );
        // No shipped profile for these yet.
        assert_eq!(profile("Apple M3", "aarch64", 16), None);
        assert_eq!(profile("Apple M1", "aarch64", 8), None);
        assert_eq!(profile("Apple M2 Max", "aarch64", 96), None);
        assert_eq!(profile("Intel Xeon", "x86_64", 32), None);
    }

    #[test]
    fn machine_slugs_name_chip_memory_and_product() {
        assert_eq!(
            machine_slug(&node("Apple M2", "aarch64", 16)).as_deref(),
            Some("m2-16gb-macbook-air")
        );
        let mut mini = node("Apple M4 Pro", "aarch64", 48);
        mini.board = Some(BoardInfo {
            product: Some("Mac mini".into()),
            ..BoardInfo::default()
        });
        assert_eq!(machine_slug(&mini).as_deref(), Some("m4-pro-48gb-mac-mini"));
        mini.board = None;
        assert_eq!(machine_slug(&mini), None);
        assert_eq!(machine_slug(&node("Intel Xeon", "x86_64", 32)), None);
    }
}
