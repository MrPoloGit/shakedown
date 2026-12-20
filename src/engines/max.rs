//! Modular's MAX inference server: run from its own pinned Python environment, CPU or
//! NVIDIA/AMD GPU.
//!
//! Verified end-to-end on this Mac mini, 2026-12-17: installed `max[serve]==26.8.0` into a
//! scratch venv via shakedown's own pinned uv, ran `max serve --model-path
//! HuggingFaceTB/SmolLM2-135M-Instruct --devices=cpu`, and hit `/health` (200), `/v1/models`
//! and `/v1/completions` for real — `/v1/completions`'s response included
//! `usage.prompt_tokens_details.cached_tokens`, confirmed from the installed package's own
//! source (`max/serve/router/openai_routes.py`) alongside `/health`, `/v1/models` and the
//! `--no-enable-prefix-caching` flag. MAX has no Metal backend, so on this Mac — and on any
//! Apple Silicon machine — it only ever runs on CPU; NVIDIA/AMD GPU dispatch (`--devices=gpu`)
//! would need wiring through `NodeInfo` once this project reaches Linux GPU hardware (phase 3).

use std::path::{Path, PathBuf};

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, PythonEnv, Release};

const SPEC: &str = include_str!("../../engines/max.yaml");
const REQUIREMENTS: &str = include_str!("../../engines/max-requirements.txt");

/// The MAX adapter.
#[derive(Debug, Clone)]
pub struct Max {
    env: PythonEnv,
    binary: Option<PathBuf>,
}

impl Max {
    /// The pinned environment from `engines/max.yaml`.
    pub fn pinned() -> Option<Max> {
        let all: std::collections::BTreeMap<String, PythonEnv> =
            serde_yaml_ng::from_str(SPEC).ok()?;
        let mut env = all.get("max")?.clone();
        REQUIREMENTS.clone_into(&mut env.requirements);
        Some(Max { env, binary: None })
    }

    /// A given `max`-compatible program instead of the pinned environment.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Max {
        let mut max = Max::pinned().expect("engines/max.yaml is valid and ships with the build");
        max.binary = Some(binary.into());
        max
    }
}

impl Engine for Max {
    fn kind(&self) -> EngineKind {
        EngineKind::Max
    }

    fn version(&self) -> String {
        format!("MAX {}", self.env.version)
    }

    fn supported(&self, _node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        // Wheels on PyPI: manylinux x86_64/aarch64, macOS 13+ arm64, no Windows, no Intel Mac.
        if std::env::consts::OS == "windows" {
            return Err("MAX has no Windows build".to_owned());
        }
        if std::env::consts::OS == "macos" && std::env::consts::ARCH != "aarch64" {
            return Err("MAX's macOS wheel is Apple Silicon only".to_owned());
        }
        Ok(())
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
        // Found the hard way, running this against a real model: MAX forks a "Model
        // Worker" subprocess via `multiprocessing.get_context("spawn")`
        // (max/serve/pipelines/model_worker.py). That respawned child's own interpreter
        // init fails to resolve its standard library ("Could not find platform dependent
        // libraries <exec_prefix>", then `ModuleNotFoundError: No module named
        // '_struct'") when launched by shakedown's spawn, even though the same binary
        // works fine when the shell starts it directly — uv's standalone CPython build
        // needs PYTHONHOME set explicitly for this bootstrap path. The base install's
        // prefix is recorded in the venv's own `pyvenv.cfg` (`home = <prefix>/bin`).
        python_home(self)
            .map(|home| vec![("PYTHONHOME".to_owned(), home)])
            .unwrap_or_default()
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        [
            "serve",
            "--model-path",
            &spec.model.to_string_lossy(),
            "--served-model-name",
            "shakedown",
            "--host",
            "127.0.0.1",
            "--port",
            &spec.port.to_string(),
            "--max-length",
            &spec.context.to_string(),
            "--max-batch-size",
            &spec.slots.to_string(),
            // CPU only: MAX has no Metal backend, so this is every Apple Silicon machine's
            // only working mode. See the module doc comment.
            "--devices",
            "cpu",
            // Off, like every other engine here, so a measured prompt is never served from
            // an earlier request's cache.
            "--no-enable-prefix-caching",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            // The model id the server was started with (`--served-model-name`).
            model: "shakedown".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: None,
            // Launched with `--no-enable-prefix-caching`.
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

/// `GPU ran out of memory during model execution.` is MAX's own `OOMError` message
/// (`max/serve/_exceptions.py`), confirmed from the installed package's source. `MemoryError`
/// and `Killed` are a best-effort addition for the CPU path this project actually runs on
/// (Apple Silicon has no GPU MAX can use); unlike the GPU message, neither is confirmed from
/// MAX's own source.
const OOM_MARKERS: [&str; 3] = [
    "GPU ran out of memory during model execution",
    "MemoryError",
    "Killed",
];

/// The base Python install's prefix, from the venv's own `pyvenv.cfg`. `None` if
/// shakedown's directories can't be found (same fallback as every path-dependent
/// helper elsewhere) or the venv hasn't been built yet.
fn python_home(max: &Max) -> Option<String> {
    let paths = crate::paths::Paths::from_env().ok()?;
    let dir = crate::engines::install::install_dir(&paths, "max", &max.env.version);
    let venv = max.env.venv(&dir);
    let cfg = std::fs::read_to_string(venv.join("pyvenv.cfg")).ok()?;
    python_home_from_pyvenv_cfg(&cfg)
}

/// `home = <base install>/bin` in `pyvenv.cfg`; `PYTHONHOME` wants its parent.
fn python_home_from_pyvenv_cfg(cfg: &str) -> Option<String> {
    let home = cfg.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.trim() == "home").then(|| value.trim().to_owned())
    })?;
    Path::new(&home)
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_environment_has_a_hashed_lockfile() {
        let m = Max::pinned().unwrap();
        let env = m.python_env().unwrap();
        assert_eq!(env.package, "max[serve,contrib]");
        assert!(env.requirements.contains(&format!("max=={}", env.version)));
        let packages = env
            .requirements
            .lines()
            .filter(|l| l.contains("=="))
            .count();
        let hashes = env.requirements.matches("--hash=sha256:").count();
        assert!(hashes >= packages, "every package carries a hash");
    }

    #[test]
    fn launch_args_include_cpu_device_and_cache_disabling_flags() {
        let m = Max::with_binary("max");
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
            args.starts_with("serve --model-path /m/qwen --served-model-name shakedown --host 127.0.0.1 --port 9100"),
            "{args}"
        );
        assert!(args.contains("--max-length 8192"), "{args}");
        assert!(args.contains("--max-batch-size 1"), "{args}");
        assert!(args.contains("--devices cpu"), "{args}");
        assert!(args.contains("--no-enable-prefix-caching"), "{args}");

        let four = LaunchSpec {
            slots: 4,
            ..spec.clone()
        };
        let args4 = m.args(&four).join(" ");
        assert!(args4.contains("--max-batch-size 4"), "{args4}");
    }

    #[test]
    fn endpoint_uses_a_fixed_model_id_and_health_path() {
        let m = Max::with_binary("max");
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
        assert!(!endpoint.keeps_prompt_cache);
    }

    #[test]
    fn out_of_memory_is_recognised_from_maxs_own_oom_message() {
        let m = Max::with_binary("max");
        let log =
            "max.serve._exceptions.OOMError: \nGPU ran out of memory during model execution.\n";
        assert_eq!(m.classify_exit(log, Some(1)), FailureReason::OutOfMemory);
        assert_eq!(
            m.classify_exit("Traceback ... KeyError", Some(1)),
            FailureReason::Crash { exit_code: Some(1) }
        );
    }

    #[test]
    fn python_home_is_the_base_installs_parent_not_its_bin_dir() {
        let cfg = "home = /opt/uv/python/cpython-3.12.16-macos-aarch64-none/bin\n\
                    implementation = CPython\n\
                    version_info = 3.12.16\n";
        assert_eq!(
            python_home_from_pyvenv_cfg(cfg).as_deref(),
            Some("/opt/uv/python/cpython-3.12.16-macos-aarch64-none")
        );
        assert_eq!(
            python_home_from_pyvenv_cfg("no home line here").as_deref(),
            None
        );
    }
}
