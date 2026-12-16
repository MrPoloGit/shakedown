//! Engine adapters. Each adapter knows how to install, launch and read the
//! logs of one engine; everything else (readiness, stopping, load) is shared.

pub mod install;
pub mod llamacpp;
pub mod process;

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

use crate::core::{EngineKind, FailureReason, NodeInfo};

pub use process::{EngineProcess, StopOutcome};

const RELEASES: &str = include_str!("../../engines/releases.yaml");

/// Errors from engine handling.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Starting the process failed.
    #[error("couldn't start {program}: {source}")]
    Spawn {
        /// Program path.
        program: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The engine exited or never became ready.
    #[error("{0}")]
    Failed(String),
    /// Installing failed.
    #[error(transparent)]
    Install(#[from] install::InstallError),
}

/// One downloadable build of an engine for one platform.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseAsset {
    /// `<os>-<arch>`, as in Rust's `std::env::consts`.
    pub platform: String,
    /// Archive URL.
    pub url: String,
    /// Archive size.
    pub size_bytes: u64,
    /// Archive SHA-256.
    pub sha256: String,
    /// Server binary path inside the archive.
    pub binary: String,
}

/// A pinned engine version with its per-platform builds.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Release {
    /// Version string, e.g. `b13171`.
    pub version: String,
    /// Builds.
    pub assets: Vec<ReleaseAsset>,
}

impl Release {
    /// The build for this machine.
    pub fn for_this_platform(&self) -> Option<&ReleaseAsset> {
        let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
        self.assets.iter().find(|a| a.platform == platform)
    }
}

/// The pinned release of an engine from `engines/releases.yaml`.
pub fn pinned_release(kind: EngineKind) -> Option<Release> {
    let all: std::collections::BTreeMap<String, Release> =
        serde_yaml_ng::from_str(RELEASES).ok()?;
    all.get(kind.as_str()).cloned()
}

/// What a launch needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    /// Model file.
    pub model: PathBuf,
    /// Context per request slot.
    pub context: u32,
    /// Concurrent request slots.
    pub slots: u32,
    /// Port to listen on.
    pub port: u16,
    /// Where logs go.
    pub log_dir: PathBuf,
}

/// How to talk to a running engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// Base URL, e.g. `http://127.0.0.1:8080`.
    pub base_url: String,
    /// Model name to send in requests.
    pub model: String,
    /// Path of a llama.cpp-style `/tokenize` endpoint, if the engine has one.
    pub tokenize_path: Option<String>,
}

/// One engine adapter.
pub trait Engine: Send + Sync {
    /// Which engine.
    fn kind(&self) -> EngineKind;
    /// Version string shown in reports.
    fn version(&self) -> String;
    /// `Err(reason)` when this engine can't run on the node.
    fn supported(&self, node: &NodeInfo) -> Result<(), String>;
    /// The pinned build to install, or `None` when a binary is given directly.
    fn release(&self) -> Option<&Release>;
    /// A binary to use instead of installing (e.g. the user's own build).
    fn binary_override(&self) -> Option<&Path>;
    /// Command-line arguments for a launch.
    fn args(&self, spec: &LaunchSpec) -> Vec<String>;
    /// The endpoint once launched.
    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint;
    /// Turns logs and exit code into a failure reason after the engine died.
    fn classify_exit(&self, logs: &str, exit_code: Option<i32>) -> FailureReason;
    /// True when the logs show a memory failure, even though the process is still alive.
    fn log_shows_out_of_memory(&self, logs: &str) -> bool;
}

/// Adapters available in this build. Phase 1 has llama.cpp only.
pub fn adapter(kind: EngineKind) -> Option<Box<dyn Engine>> {
    match kind {
        EngineKind::LlamaCpp => Some(Box::new(llamacpp::LlamaCpp::pinned()?)),
        _ => None,
    }
}

/// Launches an engine binary.
pub fn launch(
    engine: &dyn Engine,
    binary: &Path,
    spec: &LaunchSpec,
) -> Result<EngineProcess, EngineError> {
    EngineProcess::spawn(binary, &engine.args(spec), &spec.log_dir).map_err(|source| {
        EngineError::Spawn {
            program: binary.to_owned(),
            source,
        }
    })
}

/// Why waiting for readiness ended badly.
#[derive(Debug, Clone, PartialEq)]
pub enum NotReady {
    /// The process exited; the reason comes from its logs.
    Exited(FailureReason),
    /// It was still loading when time ran out.
    Timeout,
}

/// Polls `/health` until it answers 200, the process exits, or `timeout` passes.
pub async fn wait_ready(
    engine: &dyn Engine,
    process: &mut EngineProcess,
    endpoint: &Endpoint,
    timeout: Duration,
) -> Result<(), NotReady> {
    let client = reqwest::Client::new();
    let url = format!("{}/health", endpoint.base_url);
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(code) = process.exit_status() {
            return Err(NotReady::Exited(
                engine.classify_exit(&process.logs(), code),
            ));
        }
        let probe = client
            .get(&url)
            .timeout(Duration::from_secs(2))
            .send()
            .await;
        if probe.is_ok_and(|r| r.status().is_success()) {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(NotReady::Timeout);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_cpp_is_pinned_for_this_platform() {
        let release = pinned_release(EngineKind::LlamaCpp).unwrap();
        assert!(release.version.starts_with('b'));
        for asset in &release.assets {
            assert_eq!(asset.sha256.len(), 64, "{}", asset.platform);
            assert!(asset.url.contains(&release.version));
        }
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert!(release.for_this_platform().is_some());
        }
    }

    #[test]
    fn only_llama_cpp_has_an_adapter_in_phase_1() {
        assert!(adapter(EngineKind::LlamaCpp).is_some());
        assert!(adapter(EngineKind::Mlx).is_none());
    }
}
