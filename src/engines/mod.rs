//! Engine adapters. Each adapter knows how to install, launch and read the
//! logs of one engine; everything else (readiness, stopping, load) is shared.

pub mod install;
pub mod llamacpp;
pub mod mlx;
pub mod ollama;
pub mod process;
pub mod pyenv;
pub mod uv;

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

use crate::core::{EngineKind, FailureReason, NodeInfo};

pub use process::{EngineProcess, StopOutcome};
pub use pyenv::PythonEnv;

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
    pinned_tool(kind.as_str())
}

/// The pinned release of any named tool in `engines/releases.yaml`, e.g. `uv`.
pub fn pinned_tool(name: &str) -> Option<Release> {
    let all: std::collections::BTreeMap<String, Release> =
        serde_yaml_ng::from_str(RELEASES).ok()?;
    all.get(name).cloned()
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
    /// SHA-256 of the model's main file; engines that import models name them by it.
    pub model_sha256: String,
}

/// Which HTTP API an engine's completions use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Protocol {
    /// `POST /v1/completions` with server-sent events.
    #[default]
    OpenAi,
    /// Ollama's `POST /api/generate` in raw mode, with one JSON object per line.
    /// Its OpenAI endpoint wraps prompts in the model's chat template.
    OllamaGenerate,
}

/// How to talk to a running engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// Base URL, e.g. `http://127.0.0.1:8080`.
    pub base_url: String,
    /// Model name to send in requests.
    pub model: String,
    /// The completions API to use.
    pub protocol: Protocol,
    /// Path that answers 200 once the server is up, e.g. `/health`.
    pub health_path: String,
    /// Path of a llama.cpp-style `/tokenize` endpoint, if the engine has one.
    pub tokenize_path: Option<String>,
    /// Fields added to every completion request, e.g. to stop early end-of-text.
    pub extra_body: Option<serde_json::Value>,
    /// The engine keeps prompts between requests and can't be told not to, so a
    /// measured prompt must never be sent before the measurement itself.
    pub keeps_prompt_cache: bool,
}

/// A request made once the server is up, before the warmup (importing a model, loading it).
#[derive(Debug, Clone, PartialEq)]
pub struct SetupRequest {
    /// URL path, e.g. `/api/create`.
    pub path: String,
    /// JSON body.
    pub body: serde_json::Value,
}

/// What an engine needs prepared around its launch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Setup {
    /// Files to link into the engine's private directories before it starts, as
    /// `(existing file, link)`. Hard links, so the model isn't copied.
    pub links: Vec<(PathBuf, PathBuf)>,
    /// Requests sent in order after the server answers.
    pub requests: Vec<SetupRequest>,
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
    /// A Python environment to build instead of downloading a binary.
    fn python_env(&self) -> Option<&PythonEnv> {
        None
    }
    /// Links and requests that prepare the model for this engine.
    fn setup(&self, _spec: &LaunchSpec) -> Setup {
        Setup::default()
    }
    /// Environment variables for the launched process, on top of shakedown's own.
    fn env(&self, _spec: &LaunchSpec) -> Vec<(String, String)> {
        Vec::new()
    }
    /// Command-line arguments for a launch.
    fn args(&self, spec: &LaunchSpec) -> Vec<String>;
    /// The endpoint once launched.
    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint;
    /// Turns logs and exit code into a failure reason after the engine died.
    fn classify_exit(&self, logs: &str, exit_code: Option<i32>) -> FailureReason;
    /// True when the logs show a memory failure, even though the process is still alive.
    fn log_shows_out_of_memory(&self, logs: &str) -> bool;
}

/// Adapters available in this build: llama.cpp, MLX and Ollama.
pub fn adapter(kind: EngineKind) -> Option<Box<dyn Engine>> {
    match kind {
        EngineKind::LlamaCpp => Some(Box::new(llamacpp::LlamaCpp::pinned()?)),
        EngineKind::Mlx => Some(Box::new(mlx::Mlx::pinned()?)),
        EngineKind::Ollama => Some(Box::new(ollama::Ollama::pinned()?)),
        _ => None,
    }
}

/// Launches an engine binary.
pub fn launch(
    engine: &dyn Engine,
    binary: &Path,
    spec: &LaunchSpec,
) -> Result<EngineProcess, EngineError> {
    EngineProcess::spawn(binary, &engine.args(spec), &engine.env(spec), &spec.log_dir).map_err(
        |source| EngineError::Spawn {
            program: binary.to_owned(),
            source,
        },
    )
}

/// Why waiting for readiness ended badly.
#[derive(Debug, Clone, PartialEq)]
pub enum NotReady {
    /// The process exited; the reason comes from its logs.
    Exited(FailureReason),
    /// It was still loading when time ran out.
    Timeout,
}

/// Polls the health path until it answers 200, the process exits, or `timeout` passes.
pub async fn wait_ready(
    engine: &dyn Engine,
    process: &mut EngineProcess,
    endpoint: &Endpoint,
    timeout: Duration,
) -> Result<(), NotReady> {
    let client = reqwest::Client::new();
    let url = format!("{}{}", endpoint.base_url, endpoint.health_path);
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

/// Links the files a setup asks for. Falls back to copying where a hard link isn't
/// possible (another volume).
pub fn apply_links(setup: &Setup) -> std::io::Result<()> {
    for (from, to) in &setup.links {
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let _ = std::fs::remove_file(to);
        if std::fs::hard_link(from, to).is_err() {
            std::fs::copy(from, to)?;
        }
    }
    Ok(())
}

/// Sends the setup requests in order; each must succeed.
pub async fn run_setup_requests(
    setup: &Setup,
    endpoint: &Endpoint,
    timeout: Duration,
) -> Result<(), String> {
    let client = reqwest::Client::new();
    for request in &setup.requests {
        let url = format!("{}{}", endpoint.base_url, request.path);
        let response = client
            .post(&url)
            .json(&request.body)
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| format!("{} failed: {e}", request.path))?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let text: String = text.chars().take(300).collect();
            return Err(format!("{} answered {status}: {text}", request.path));
        }
    }
    Ok(())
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
    fn the_three_phase_2_engines_have_adapters() {
        for kind in [EngineKind::LlamaCpp, EngineKind::Mlx, EngineKind::Ollama] {
            assert!(adapter(kind).is_some(), "{kind}");
        }
        assert!(adapter(EngineKind::Vllm).is_none());
    }
}
