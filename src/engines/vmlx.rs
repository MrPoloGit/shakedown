//! vmlx's server (Apple Silicon): an OpenAI/Anthropic/Ollama-compatible MLX server, run from its own pinned Python environment.

use std::path::{Path, PathBuf};

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, PythonEnv, Release};

const SPEC: &str = include_str!("../../engines/vmlx.yaml");
const REQUIREMENTS: &str = include_str!("../../engines/vmlx-requirements.txt");
/// The vmlx wheels are built for macOS 14 and later.
const MIN_MACOS_MAJOR: u32 = 14;

/// The vmlx adapter.
#[derive(Debug, Clone)]
pub struct Vmlx {
    env: PythonEnv,
    binary: Option<PathBuf>,
}

impl Vmlx {
    /// The pinned environment from `engines/vmlx.yaml`.
    pub fn pinned() -> Option<Vmlx> {
        let all: std::collections::BTreeMap<String, PythonEnv> =
            serde_yaml_ng::from_str(SPEC).ok()?;
        let mut env = all.get("vmlx")?.clone();
        REQUIREMENTS.clone_into(&mut env.requirements);
        Some(Vmlx { env, binary: None })
    }

    /// A given `vmlx`-compatible program instead of the pinned environment.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Vmlx {
        let mut vmlx = Vmlx::pinned().expect("engines/vmlx.yaml is valid and ships with the build");
        vmlx.binary = Some(binary.into());
        vmlx
    }
}

impl Engine for Vmlx {
    fn kind(&self) -> EngineKind {
        EngineKind::Vmlx
    }

    fn version(&self) -> String {
        format!("vmlx {}", self.env.version)
    }

    fn supported(&self, node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        if std::env::consts::OS != "macos" || std::env::consts::ARCH != "aarch64" {
            return Err("vmlx runs on Apple Silicon Macs only".to_owned());
        }
        let major = node
            .os_details
            .as_ref()
            .and_then(|o| o.version.split('.').next()?.parse::<u32>().ok());
        match major {
            Some(m) if m < MIN_MACOS_MAJOR => Err(format!(
                "vmlx needs macOS {MIN_MACOS_MAJOR} or later; this is macOS {m}"
            )),
            _ => Ok(()),
        }
    }

    fn release(&self) -> Option<&Release> {
        None
    }

    fn binary_override(&self) -> Option<&Path> {
        self.binary.as_deref()
    }

    fn python_env(&self) -> Option<&PythonEnv> {
        Some(&self.env)
    }

    fn env(&self, _spec: &LaunchSpec) -> Vec<(String, String)> {
        Vec::new()
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        let slots = spec.slots.max(1).to_string();
        [
            "serve",
            &spec.model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &spec.port.to_string(),
            "--served-model-name",
            "shakedown",
            "--max-prompt-tokens",
            &spec.context.to_string(),
            "--continuous-batching",
            "--max-num-seqs",
            &slots,
            // Without this, repeated prompts are served from cache and skip the prefill being measured.
            "--disable-prefix-cache",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            // The name passed to `--served-model-name`.
            model: "shakedown".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: None,
            // Launched with `--disable-prefix-cache`.
            keeps_prompt_cache: false,
            supports_cache_prompt: false,
        }
    }

    fn classify_exit(&self, logs: &str, exit_code: Option<i32>) -> FailureReason {
        if self.log_shows_out_of_memory(logs) {
            FailureReason::OutOfMemory
        } else {
            FailureReason::Crash { exit_code }
        }
    }

    fn log_shows_out_of_memory(&self, logs: &str) -> bool {
        let lower = logs.to_lowercase();
        OOM_MARKERS
            .iter()
            .any(|m| lower.contains(&m.to_lowercase()))
    }
}

/// Messages MLX and Metal print when memory runs out.
const OOM_MARKERS: [&str; 5] = [
    "out of memory",
    "[metal::malloc]",
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
    "Insufficient Memory",
    "Attempting to allocate",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_environment_has_a_hashed_lockfile() {
        let v = Vmlx::pinned().unwrap();
        let env = v.python_env().unwrap();
        assert_eq!(env.package, "vmlx");
        assert!(env.requirements.contains(&format!("vmlx=={}", env.version)));
        let packages = env
            .requirements
            .lines()
            .filter(|l| l.contains("=="))
            .count();
        let hashes = env.requirements.matches("--hash=sha256:").count();
        assert!(hashes >= packages, "every package carries a hash");
    }

    #[test]
    fn launch_args_pass_the_model_positionally_and_disable_prefix_cache() {
        let v = Vmlx::with_binary("vmlx");
        let spec = LaunchSpec {
            model: "/m/qwen".into(),
            context: 8192,
            slots: 1,
            port: 9100,
            log_dir: "/logs/run1".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        };
        let args = v.args(&spec).join(" ");
        assert!(
            args.starts_with("serve /m/qwen --host 127.0.0.1 --port 9100"),
            "{args}"
        );
        assert!(args.contains("--max-prompt-tokens 8192"), "{args}");
        assert!(args.contains("--continuous-batching"), "{args}");
        assert!(args.contains("--max-num-seqs 1"), "{args}");
        assert!(args.contains("--disable-prefix-cache"), "{args}");
        let four = LaunchSpec {
            slots: 4,
            ..spec.clone()
        };
        assert!(v.args(&four).join(" ").contains("--max-num-seqs 4"));
    }

    #[test]
    fn endpoint_uses_a_fixed_model_id_and_health_path() {
        let v = Vmlx::with_binary("vmlx");
        let spec = LaunchSpec {
            model: "/m/qwen".into(),
            context: 8192,
            slots: 1,
            port: 9100,
            log_dir: "/logs/run1".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        };
        let endpoint = v.endpoint(&spec);
        assert_eq!(endpoint.model, "shakedown");
        assert_eq!(endpoint.health_path, "/health");
        assert_eq!(endpoint.tokenize_path, None);
        assert!(!endpoint.keeps_prompt_cache);
    }

    #[test]
    fn out_of_memory_is_recognised_from_metal_messages() {
        let v = Vmlx::with_binary("vmlx");
        let log = "RuntimeError: [metal::malloc] Attempting to allocate 90000000000 bytes";
        assert_eq!(v.classify_exit(log, Some(1)), FailureReason::OutOfMemory);
        assert_eq!(
            v.classify_exit("Traceback ... KeyError", Some(1)),
            FailureReason::Crash { exit_code: Some(1) }
        );
    }
}
