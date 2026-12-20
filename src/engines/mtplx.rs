//! MTPLX's server (Apple Silicon): native-MTP speculative decoding, run from its own pinned Python environment.

use std::path::{Path, PathBuf};

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, PythonEnv, Release};

const SPEC: &str = include_str!("../../engines/mtplx.yaml");
const REQUIREMENTS: &str = include_str!("../../engines/mtplx-requirements.txt");
/// The mtplx wheels need macOS 14 or later.
const MIN_MACOS_MAJOR: u32 = 14;

/// The MTPLX adapter.
#[derive(Debug, Clone)]
pub struct Mtplx {
    env: PythonEnv,
    binary: Option<PathBuf>,
}

impl Mtplx {
    /// The pinned environment from `engines/mtplx.yaml`.
    pub fn pinned() -> Option<Mtplx> {
        let all: std::collections::BTreeMap<String, PythonEnv> =
            serde_yaml_ng::from_str(SPEC).ok()?;
        let mut env = all.get("mtplx")?.clone();
        REQUIREMENTS.clone_into(&mut env.requirements);
        Some(Mtplx { env, binary: None })
    }

    /// A given `mtplx`-compatible program instead of the pinned environment.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Mtplx {
        let mut mtplx =
            Mtplx::pinned().expect("engines/mtplx.yaml is valid and ships with the build");
        mtplx.binary = Some(binary.into());
        mtplx
    }
}

impl Engine for Mtplx {
    fn kind(&self) -> EngineKind {
        EngineKind::Mtplx
    }

    fn version(&self) -> String {
        format!("mtplx {}", self.env.version)
    }

    fn supported(&self, node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        if std::env::consts::OS != "macos" || std::env::consts::ARCH != "aarch64" {
            return Err("MTPLX runs on Apple Silicon Macs only".to_owned());
        }
        let major = node
            .os_details
            .as_ref()
            .and_then(|o| o.version.split('.').next()?.parse::<u32>().ok());
        match major {
            Some(m) if m < MIN_MACOS_MAJOR => Err(format!(
                "mtplx needs macOS {MIN_MACOS_MAJOR} or later; this is macOS {m}"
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
        // Offline operation is handled by the server's own `--offline` flag.
        Vec::new()
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        let mut args: Vec<String> = [
            "serve",
            "--model",
            &spec.model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &spec.port.to_string(),
            "--model-id",
            "shakedown",
            "--context-window",
            &spec.context.to_string(),
            "--offline",
            "--no-drafter",
            "--ssd-session-cache",
            "off",
            "--no-stats-footer",
            "--yes",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        if spec.slots > 1 {
            args.push("--scheduler-mode".to_owned());
            args.push("ar_batch".to_owned());
            args.push("--max-active-requests".to_owned());
            args.push(spec.slots.to_string());
        }
        args
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            // The model id the server was started with (`--model-id`).
            model: "shakedown".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: None,
            // Launched with `--ssd-session-cache off`.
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

/// Messages MLX and Metal print when memory runs out (mtplx runs on the same allocator).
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
        let m = Mtplx::pinned().unwrap();
        let env = m.python_env().unwrap();
        assert_eq!(env.package, "mtplx");
        assert!(
            env.requirements
                .contains(&format!("mtplx=={}", env.version))
        );
        let packages = env
            .requirements
            .lines()
            .filter(|l| l.contains("=="))
            .count();
        let hashes = env.requirements.matches("--hash=sha256:").count();
        assert!(hashes >= packages, "every package carries a hash");
    }

    #[test]
    fn launch_args_include_offline_and_cache_disabling_flags() {
        let m = Mtplx::with_binary("mtplx");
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
        let args = m.args(&spec).join(" ");
        assert!(
            args.starts_with("serve --model /m/qwen --host 127.0.0.1 --port 9100"),
            "{args}"
        );
        assert!(args.contains("--context-window 8192"), "{args}");
        assert!(args.contains("--offline"), "{args}");
        assert!(args.contains("--no-drafter"), "{args}");
        assert!(args.contains("--ssd-session-cache off"), "{args}");
        assert!(args.contains("--no-stats-footer"), "{args}");
        assert!(!args.contains("--no-mtp"), "{args}");
        assert!(
            !args.contains("--scheduler-mode"),
            "solo concurrency shouldn't set a scheduler mode: {args}"
        );
        let four = LaunchSpec {
            slots: 4,
            ..spec.clone()
        };
        let args4 = m.args(&four).join(" ");
        assert!(args4.contains("--scheduler-mode ar_batch"), "{args4}");
        assert!(args4.contains("--max-active-requests 4"), "{args4}");
    }

    #[test]
    fn endpoint_uses_a_fixed_model_id_and_health_path() {
        let m = Mtplx::with_binary("mtplx");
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
        let endpoint = m.endpoint(&spec);
        assert_eq!(endpoint.model, "shakedown");
        assert_eq!(endpoint.health_path, "/health");
        assert_eq!(endpoint.tokenize_path, None);
    }

    #[test]
    fn out_of_memory_is_recognised_from_metal_messages() {
        let m = Mtplx::with_binary("mtplx");
        let log = "RuntimeError: [metal::malloc] Attempting to allocate 90000000000 bytes";
        assert_eq!(m.classify_exit(log, Some(1)), FailureReason::OutOfMemory);
        assert_eq!(
            m.classify_exit("Traceback ... KeyError", Some(1)),
            FailureReason::Crash { exit_code: Some(1) }
        );
    }
}
