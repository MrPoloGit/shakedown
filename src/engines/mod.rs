//! Engine adapters. Each adapter knows how to install, launch and read the
//! logs of one engine; everything else (readiness, stopping, load) is shared.

pub mod basalt;
pub mod freetoken;
pub mod install;
pub mod llamacpp;
pub mod lmdeploy;
pub mod lmstudio;
pub mod magnitude;
pub mod max;
pub mod mlx;
pub mod mtplx;
pub mod ollama;
pub mod omlx;
pub mod process;
pub mod pyenv;
pub mod strata;
pub mod tabbyapi;
pub mod uv;
pub mod vllm_mlx;
pub mod vmlx;

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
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
    /// A second, independently versioned archive this platform's build needs
    /// beside it (Strata's engine component, downloaded apart from its
    /// Python control tool). `None` for every engine with a single archive.
    #[serde(default)]
    pub extra: Option<ExtraAsset>,
}

/// A second archive installed into its own subdirectory alongside the main
/// one, for an engine whose binary needs a separate component beside it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraAsset {
    /// Archive URL.
    pub url: String,
    /// Archive size.
    pub size_bytes: u64,
    /// Archive SHA-256.
    pub sha256: String,
    /// File that must exist, relative to `dest`, after extracting; confirms
    /// the extraction succeeded (and lets a resumed install skip it again).
    pub marker: String,
    /// Subdirectory under the install directory to extract this archive into.
    pub dest: String,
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
    /// Override for the KV-cache quantization. `None` uses the engine's
    /// default; only llama.cpp's `--cache-type-k`/`-v` read it today.
    pub kv_cache_type: Option<KvCacheType>,
    /// Local path to a model's companion file (e.g. a `--ple` embedding
    /// table), when the catalog source has one. Only llama.cpp's
    /// `--ple`/`-ot` read it today.
    pub ple_path: Option<PathBuf>,
}

/// A KV-cache quantization type, where an engine exposes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCacheType {
    /// Full precision (the usual default).
    #[serde(rename = "f16")]
    F16,
    /// 8-bit quantized KV cache.
    #[serde(rename = "q8_0")]
    Q8_0,
    /// 4-bit quantized KV cache.
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl KvCacheType {
    /// Every type, in order from least to most aggressive.
    pub const ALL: [KvCacheType; 3] = [KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0];

    /// The name used in config files, output and the engine's own flag value.
    pub fn as_str(self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        }
    }
}

impl std::fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvCacheType {
    type Err = String;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        KvCacheType::ALL
            .into_iter()
            .find(|t| t.as_str() == input)
            .ok_or_else(|| format!("expected one of f16, q8_0, q4_0; got {input}"))
    }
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
    /// Magnitude's `POST /inference/v1/chat/completions`: no raw endpoint is
    /// documented, so unlike every other protocol here the prompt goes in as
    /// a chat message and the chat template wraps it.
    MagnitudeChat,
    /// The standard `POST /v1/chat/completions`, for an engine with no raw
    /// completions path at all (confirmed live for Strata: `/v1/completions`
    /// answers 404, only the chat path exists).
    OpenAiChat,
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
    /// The engine accepts llama.cpp's own `cache_prompt` request field. Not
    /// real OpenAI API; MAX's strict schema rejects it with a 400. False for
    /// every engine except llama.cpp.
    pub supports_cache_prompt: bool,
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
    /// True when shakedown must never install, launch or stop this engine —
    /// it only talks to a server the user already has running.
    fn connect_only(&self) -> bool {
        false
    }
    /// Path of a "list models" endpoint, for a connect-only engine's best-effort
    /// check that the model this run wants is actually the one loaded.
    fn models_list_path(&self) -> Option<&str> {
        None
    }
    /// True when `body` (the response from `models_list_path`) looks like it
    /// includes `model`. Only called when `models_list_path` is `Some`.
    fn model_matches(&self, body: &str, model: &str) -> bool {
        let _ = body;
        let _ = model;
        true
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
    /// Arguments to run this engine's own binary with, once more, after the
    /// normal process stop — for an engine whose launch detaches into a
    /// server shakedown never held the pid of (confirmed live for Strata:
    /// `strata launch --no-tui` exits right after starting the real server,
    /// so killing the process shakedown spawned leaves it running). `None`
    /// for every engine that stays attached as its own server process.
    fn stop_command(&self, _spec: &LaunchSpec) -> Option<Vec<String>> {
        None
    }
    /// The endpoint once launched.
    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint;
    /// Turns logs and exit code into a failure reason after the engine died.
    fn classify_exit(&self, logs: &str, exit_code: Option<i32>) -> FailureReason;
    /// True when the logs show a memory failure, even though the process is still alive.
    fn log_shows_out_of_memory(&self, logs: &str) -> bool;
}

/// Adapters available in this build.
pub fn adapter(kind: EngineKind) -> Option<Box<dyn Engine>> {
    match kind {
        EngineKind::LlamaCpp => Some(Box::new(llamacpp::LlamaCpp::resolve()?)),
        EngineKind::Mlx => Some(Box::new(mlx::Mlx::pinned()?)),
        EngineKind::Ollama => Some(Box::new(ollama::Ollama::pinned()?)),
        EngineKind::LmStudio => Some(Box::new(lmstudio::LmStudio::from_env())),
        EngineKind::Mtplx => Some(Box::new(mtplx::Mtplx::pinned()?)),
        EngineKind::Vmlx => Some(Box::new(vmlx::Vmlx::pinned()?)),
        EngineKind::VllmMlx => Some(Box::new(vllm_mlx::VllmMlx::pinned()?)),
        EngineKind::Omlx => Some(Box::new(omlx::Omlx::from_env())),
        EngineKind::Basalt => Some(Box::new(basalt::Basalt::from_env())),
        EngineKind::Max => Some(Box::new(max::Max::pinned()?)),
        EngineKind::Lmdeploy => Some(Box::new(lmdeploy::Lmdeploy::from_env())),
        EngineKind::TabbyApi => Some(Box::new(tabbyapi::TabbyApi::from_env())),
        EngineKind::FreeToken => Some(Box::new(freetoken::FreeToken::from_env())),
        EngineKind::Magnitude => Some(Box::new(magnitude::Magnitude::from_env())),
        EngineKind::Strata => Some(Box::new(strata::Strata::pinned()?)),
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

/// Polls a connect-only engine's health path until it answers 200 or `timeout` passes.
/// There is no process to watch for an early exit — the engine is already running,
/// owned by the user, not by shakedown.
pub async fn wait_ready_connect_only(
    endpoint: &Endpoint,
    timeout: Duration,
) -> Result<(), NotReady> {
    let client = reqwest::Client::new();
    let url = format!("{}{}", endpoint.base_url, endpoint.health_path);
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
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
    fn eight_engines_have_adapters() {
        for kind in [
            EngineKind::LlamaCpp,
            EngineKind::Mlx,
            EngineKind::Ollama,
            EngineKind::LmStudio,
            EngineKind::Mtplx,
            EngineKind::Vmlx,
            EngineKind::VllmMlx,
            EngineKind::Omlx,
        ] {
            assert!(adapter(kind).is_some(), "{kind}");
        }
        assert!(adapter(EngineKind::Vllm).is_none());
    }
}
