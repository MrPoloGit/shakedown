//! llama.cpp's `llama-server`, from the pinned release build.

use std::path::{Path, PathBuf};

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release, pinned_release};

/// The llama.cpp adapter.
#[derive(Debug, Clone)]
pub struct LlamaCpp {
    release: Option<Release>,
    binary: Option<PathBuf>,
}

impl LlamaCpp {
    /// The pinned release from `engines/releases.yaml`.
    pub fn pinned() -> Option<LlamaCpp> {
        Some(LlamaCpp {
            release: Some(pinned_release(EngineKind::LlamaCpp)?),
            binary: None,
        })
    }

    /// A given `llama-server`-compatible binary instead of the pinned build.
    pub fn with_binary(binary: impl Into<PathBuf>) -> LlamaCpp {
        LlamaCpp {
            release: None,
            binary: Some(binary.into()),
        }
    }

    /// `SHAKEDOWN_LLAMACPP_BINARY`, if set, over the pinned release build.
    ///
    /// Some GGUFs (e.g. ones storing weights in a rotated basis) need a
    /// `llama-server` built from source with a model-specific patch no upstream
    /// release ships; this lets a user build that once and point shakedown at it.
    pub fn resolve() -> Option<LlamaCpp> {
        match std::env::var("SHAKEDOWN_LLAMACPP_BINARY") {
            Ok(path) if !path.is_empty() => Some(LlamaCpp::with_binary(path)),
            _ => LlamaCpp::pinned(),
        }
    }
}

impl Engine for LlamaCpp {
    fn kind(&self) -> EngineKind {
        EngineKind::LlamaCpp
    }

    fn version(&self) -> String {
        self.release
            .as_ref()
            .map_or_else(|| "custom".to_owned(), |r| r.version.clone())
    }

    fn supported(&self, _node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        match &self.release {
            Some(r) if r.for_this_platform().is_some() => Ok(()),
            _ => Err(format!(
                "no pinned llama.cpp build for {}-{}",
                std::env::consts::OS,
                std::env::consts::ARCH
            )),
        }
    }

    fn release(&self) -> Option<&Release> {
        self.release.as_ref()
    }

    fn binary_override(&self) -> Option<&Path> {
        self.binary.as_deref()
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        let total_context = spec.context.saturating_mul(spec.slots.max(1));
        let mut args: Vec<String> = [
            "--model",
            &spec.model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &spec.port.to_string(),
            "--ctx-size",
            &total_context.to_string(),
            "--parallel",
            &spec.slots.max(1).to_string(),
            "--n-gpu-layers",
            "999",
            // Without this, llama.cpp may quietly shrink the context to fit memory.
            "--fit",
            "off",
            "--no-webui",
            // Build and layer-offload lines only appear at this verbosity.
            "-lv",
            "4",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        // Quantized KV cache needs flash attention; harmless (and often faster)
        // to enable it for f16 too, so it's set whenever there's an override.
        if let Some(kv) = spec.kv_cache_type {
            args.extend([
                "--flash-attn".to_owned(),
                "on".to_owned(),
                "--cache-type-k".to_owned(),
                kv.as_str().to_owned(),
                "--cache-type-v".to_owned(),
                kv.as_str().to_owned(),
            ]);
        }
        // Some quants (e.g. Qwen4-35B-A3B's per-fine-tune GGUFs) deliberately omit
        // their per-layer embedding table to avoid repeating a multi-GB file across
        // quants; it's downloaded separately and passed here. Kept in system RAM,
        // not GPU memory, since it's irrelevant to the model's own compute path.
        if let Some(ple) = &spec.ple_path {
            args.extend([
                "--ple".to_owned(),
                ple.to_string_lossy().into_owned(),
                "-ot".to_owned(),
                "per_layer_token_embd=CPU".to_owned(),
            ]);
        }
        args
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            model: "default".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: Some("/tokenize".to_owned()),
            extra_body: None,
            keeps_prompt_cache: false,
            supports_cache_prompt: true,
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
        parse_log(logs).is_out_of_memory
    }
}

/// Facts read from a `llama-server` log.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LogFacts {
    /// Build number from the `build: N (hash)` line.
    pub build: Option<u32>,
    /// The log shows a memory allocation failure.
    pub is_out_of_memory: bool,
    /// Layers offloaded to the GPU, as `(offloaded, total)`.
    pub offloaded_layers: Option<(u32, u32)>,
}

/// Messages llama.cpp and Metal print when memory runs out.
const OOM_MARKERS: [&str; 6] = [
    "out of memory",
    "failed to allocate",
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
    "Insufficient Memory",
    "unable to allocate",
    "failed to create context with model",
];

/// Reads build, memory failures and offload from a log.
pub fn parse_log(text: &str) -> LogFacts {
    let build = text.lines().find_map(|line| {
        let rest = line
            .split("build: ")
            .nth(1)
            .or_else(|| line.split("build ").nth(1))?;
        rest.split_whitespace().next()?.parse().ok()
    });
    let is_out_of_memory = OOM_MARKERS
        .iter()
        .any(|m| text.to_lowercase().contains(&m.to_lowercase()));
    let offloaded_layers = text.lines().find_map(|line| {
        let rest = line.split("offloaded ").nth(1)?;
        let (done, rest) = rest.split_once('/')?;
        let total = rest.split_whitespace().next()?;
        Some((done.trim().parse().ok()?, total.parse().ok()?))
    });
    LogFacts {
        build,
        is_out_of_memory,
        offloaded_layers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STARTUP: &str = include_str!("../../testdata/llamacpp/b13171/startup-metal.log");
    const OOM: &str = include_str!("../../testdata/llamacpp/b13171/oom-metal.log");

    #[test]
    fn reads_build_and_offload_from_startup_log() {
        let facts = parse_log(STARTUP);
        assert_eq!(facts.build, Some(13171));
        assert_eq!(facts.offloaded_layers, Some((29, 29)));
        assert!(!facts.is_out_of_memory);
    }

    #[test]
    fn recognises_metal_out_of_memory() {
        assert!(parse_log(OOM).is_out_of_memory);
        assert!(LlamaCpp::with_binary("llama-server").log_shows_out_of_memory(OOM));
        let engine = LlamaCpp::with_binary("llama-server");
        assert_eq!(
            engine.classify_exit(OOM, Some(1)),
            FailureReason::OutOfMemory
        );
        assert_eq!(
            engine.classify_exit(STARTUP, Some(139)),
            FailureReason::Crash {
                exit_code: Some(139)
            }
        );
    }

    #[test]
    fn launch_args_keep_full_context_per_slot() {
        let engine = LlamaCpp::with_binary("llama-server");
        let spec = LaunchSpec {
            model: "/m/q.gguf".into(),
            context: 8192,
            slots: 4,
            port: 9000,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        };
        let args = engine.args(&spec).join(" ");
        assert!(args.contains("--ctx-size 32768 --parallel 4"), "{args}");
        assert!(args.contains("--fit off"), "{args}");
        assert!(args.contains("--host 127.0.0.1 --port 9000"), "{args}");
        assert!(!args.contains("--cache-type-k"), "{args}");
    }

    #[test]
    fn kv_cache_type_override_adds_flash_attn_and_cache_type_flags() {
        use crate::engines::KvCacheType;
        let engine = LlamaCpp::with_binary("llama-server");
        let spec = LaunchSpec {
            model: "/m/q.gguf".into(),
            context: 8192,
            slots: 1,
            port: 9000,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: Some(KvCacheType::Q8_0),
            ple_path: None,
        };
        let args = engine.args(&spec).join(" ");
        assert!(args.contains("--flash-attn on"), "{args}");
        assert!(args.contains("--cache-type-k q8_0"), "{args}");
        assert!(args.contains("--cache-type-v q8_0"), "{args}");
    }

    #[test]
    fn ple_path_adds_ple_and_offload_flags() {
        let engine = LlamaCpp::with_binary("llama-server");
        let spec = LaunchSpec {
            model: "/m/q.gguf".into(),
            context: 8192,
            slots: 1,
            port: 9000,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: Some("/m/ple.gguf".into()),
        };
        let args = engine.args(&spec).join(" ");
        assert!(args.contains("--ple /m/ple.gguf"), "{args}");
        assert!(args.contains("-ot per_layer_token_embd=CPU"), "{args}");
    }

    #[test]
    fn no_ple_path_omits_ple_flags() {
        let engine = LlamaCpp::with_binary("llama-server");
        let spec = LaunchSpec {
            model: "/m/q.gguf".into(),
            context: 8192,
            slots: 1,
            port: 9000,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        };
        let args = engine.args(&spec).join(" ");
        assert!(!args.contains("--ple"), "{args}");
        assert!(!args.contains("-ot"), "{args}");
    }
}
