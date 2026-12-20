//! mlx-lm's server (Apple Silicon), run from its own pinned Python environment.

use std::path::{Path, PathBuf};

use serde_json::json;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, PythonEnv, Release};

const SPEC: &str = include_str!("../../engines/mlx.yaml");
const REQUIREMENTS: &str = include_str!("../../engines/mlx-requirements.txt");
/// The mlx wheels are built for macOS 14 and later.
const MIN_MACOS_MAJOR: u32 = 14;

/// The MLX adapter.
#[derive(Debug, Clone)]
pub struct Mlx {
    env: PythonEnv,
    binary: Option<PathBuf>,
}

impl Mlx {
    /// The pinned environment from `engines/mlx.yaml`.
    pub fn pinned() -> Option<Mlx> {
        let all: std::collections::BTreeMap<String, PythonEnv> =
            serde_yaml_ng::from_str(SPEC).ok()?;
        let mut env = all.get("mlx")?.clone();
        REQUIREMENTS.clone_into(&mut env.requirements);
        Some(Mlx { env, binary: None })
    }

    /// A given `mlx_lm.server`-compatible program instead of the pinned environment.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Mlx {
        let mut mlx = Mlx::pinned().expect("engines/mlx.yaml is valid and ships with the build");
        mlx.binary = Some(binary.into());
        mlx
    }
}

impl Engine for Mlx {
    fn kind(&self) -> EngineKind {
        EngineKind::Mlx
    }

    fn version(&self) -> String {
        format!("mlx-lm {}", self.env.version)
    }

    fn supported(&self, node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        if std::env::consts::OS != "macos" || std::env::consts::ARCH != "aarch64" {
            return Err("MLX runs on Apple Silicon Macs only".to_owned());
        }
        let major = node
            .os_details
            .as_ref()
            .and_then(|o| o.version.split('.').next()?.parse::<u32>().ok());
        match major {
            Some(m) if m < MIN_MACOS_MAJOR => Err(format!(
                "mlx needs macOS {MIN_MACOS_MAJOR} or later; this is macOS {m}"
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

    fn env(&self, spec: &LaunchSpec) -> Vec<(String, String)> {
        // The model is already on disk; the server must never reach out or use ~/.cache.
        [
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("HF_HUB_DISABLE_TELEMETRY", "1"),
            ("DO_NOT_TRACK", "1"),
        ]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .chain(std::iter::once((
            "HF_HOME".to_owned(),
            spec.log_dir.join("hf-home").to_string_lossy().into_owned(),
        )))
        .collect()
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        // There is no context flag: MLX grows its KV cache as requests need it.
        let slots = spec.slots.max(1).to_string();
        [
            "--model",
            &spec.model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &spec.port.to_string(),
            "--log-level",
            "INFO",
            // Zero keeps no cached prompts, so repeats can't skip the prefill being measured.
            "--prompt-cache-size",
            "0",
            // Batch as many requests together as the run has concurrent users.
            "--decode-concurrency",
            &slots,
            "--prompt-concurrency",
            &slots,
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            // The server's name for the model it was started with.
            model: "default_model".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: suppress_end_of_text(&spec.model),
            // Launched with `--prompt-cache-size 0`.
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

/// MLX ignores `ignore_eos`, so a request that must run to its full length
/// bans the model's end-of-text tokens instead.
fn suppress_end_of_text(model_dir: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&text).ok()?;
    let ids = eos_ids(&config["eos_token_id"]);
    if ids.is_empty() {
        return None;
    }
    let bias: serde_json::Map<String, serde_json::Value> = ids
        .into_iter()
        .map(|id| (id.to_string(), json!(-100)))
        .collect();
    Some(json!({ "logit_bias": bias }))
}

fn eos_ids(value: &serde_json::Value) -> Vec<u64> {
    match value {
        serde_json::Value::Number(n) => n.as_u64().into_iter().collect(),
        serde_json::Value::Array(items) => items.iter().filter_map(|v| v.as_u64()).collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_environment_has_a_hashed_lockfile() {
        let mlx = Mlx::pinned().unwrap();
        let env = mlx.python_env().unwrap();
        assert_eq!(env.package, "mlx-lm");
        assert!(
            env.requirements
                .contains(&format!("mlx-lm=={}", env.version))
        );
        let packages = env
            .requirements
            .lines()
            .filter(|l| l.contains("=="))
            .count();
        let hashes = env.requirements.matches("--hash=sha256:").count();
        assert!(hashes >= packages, "every package carries a hash");
        assert!(!env.requirements.contains("torch"), "no torch in the lock");
    }

    #[test]
    fn launch_args_have_no_context_flag_and_no_network_use() {
        let mlx = Mlx::with_binary("mlx_lm.server");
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
        let args = mlx.args(&spec).join(" ");
        assert!(
            args.contains("--model /m/qwen --host 127.0.0.1 --port 9100"),
            "{args}"
        );
        assert!(!args.contains("ctx"), "{args}");
        assert!(args.contains("--prompt-cache-size 0"), "{args}");
        assert!(
            args.contains("--decode-concurrency 1 --prompt-concurrency 1"),
            "{args}"
        );
        let four = LaunchSpec {
            slots: 4,
            ..spec.clone()
        };
        assert!(
            mlx.args(&four)
                .join(" ")
                .contains("--decode-concurrency 4 --prompt-concurrency 4")
        );
        let env = mlx.env(&spec);
        assert!(env.contains(&("HF_HUB_OFFLINE".to_owned(), "1".to_owned())));
        assert!(
            env.iter()
                .any(|(k, v)| k == "HF_HOME" && v.starts_with("/logs/run1")),
            "the Hugging Face cache stays inside the run's folder"
        );
        let endpoint = mlx.endpoint(&spec);
        assert_eq!(endpoint.model, "default_model");
        assert_eq!(endpoint.tokenize_path, None);
    }

    #[test]
    fn end_of_text_is_banned_by_logit_bias_from_the_models_config() {
        let dir = std::env::temp_dir().join(format!("shakedown-mlx-eos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"eos_token_id": [151645, 151643]}"#,
        )
        .unwrap();
        let body = suppress_end_of_text(&dir).unwrap();
        assert_eq!(body["logit_bias"]["151645"], -100);
        assert_eq!(body["logit_bias"]["151643"], -100);
        std::fs::write(dir.join("config.json"), r#"{"eos_token_id": 7}"#).unwrap();
        assert_eq!(suppress_end_of_text(&dir).unwrap()["logit_bias"]["7"], -100);
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert_eq!(suppress_end_of_text(&dir), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn out_of_memory_is_recognised_from_mlx_and_metal_messages() {
        let mlx = Mlx::with_binary("mlx_lm.server");
        let log = "RuntimeError: [metal::malloc] Attempting to allocate 90000000000 bytes";
        assert_eq!(mlx.classify_exit(log, Some(1)), FailureReason::OutOfMemory);
        assert_eq!(
            mlx.classify_exit("Traceback ... KeyError", Some(1)),
            FailureReason::Crash { exit_code: Some(1) }
        );
    }
}
