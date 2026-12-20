//! Ollama, run as a private server: its own `HOME`, model store and port, so the
//! user's own Ollama install is never touched. The pinned GGUF is hard-linked into
//! the store, so Ollama serves the same weights llama.cpp does and nothing is copied.

use std::path::{Path, PathBuf};

use serde_json::json;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{
    Endpoint, Engine, LaunchSpec, Protocol, Release, Setup, SetupRequest, pinned_release,
};

/// Keeps the model loaded for the whole run.
const KEEP_ALIVE: &str = "30m";

/// The Ollama adapter.
#[derive(Debug, Clone)]
pub struct Ollama {
    release: Option<Release>,
    binary: Option<PathBuf>,
}

impl Ollama {
    /// The pinned release from `engines/releases.yaml`.
    pub fn pinned() -> Option<Ollama> {
        Some(Ollama {
            release: Some(pinned_release(EngineKind::Ollama)?),
            binary: None,
        })
    }

    /// A given `ollama`-compatible binary instead of the pinned build.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Ollama {
        Ollama {
            release: None,
            binary: Some(binary.into()),
        }
    }
}

/// The private model store inside a run's folder.
fn store_dir(spec: &LaunchSpec) -> PathBuf {
    spec.log_dir.join("ollama-models")
}

/// The name the imported model gets in the private store.
fn model_name(spec: &LaunchSpec) -> String {
    let short: String = spec.model_sha256.chars().take(12).collect();
    format!("shakedown-{short}")
}

impl Engine for Ollama {
    fn kind(&self) -> EngineKind {
        EngineKind::Ollama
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
                "no pinned Ollama build for {}-{}",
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

    fn args(&self, _spec: &LaunchSpec) -> Vec<String> {
        vec!["serve".to_owned()]
    }

    fn env(&self, spec: &LaunchSpec) -> Vec<(String, String)> {
        let home = spec.log_dir.join("ollama-home");
        let pairs = [
            // Ollama keeps its key and history under HOME; a private one leaves the user's alone.
            ("HOME", home.to_string_lossy().into_owned()),
            ("OLLAMA_HOST", format!("127.0.0.1:{}", spec.port)),
            (
                "OLLAMA_MODELS",
                store_dir(spec).to_string_lossy().into_owned(),
            ),
            ("OLLAMA_NO_CLOUD", "1".to_owned()),
            ("OLLAMA_NOHISTORY", "1".to_owned()),
            ("OLLAMA_KEEP_ALIVE", KEEP_ALIVE.to_owned()),
            // Without these Ollama sizes the context from free memory, not from the run.
            ("OLLAMA_CONTEXT_LENGTH", spec.context.to_string()),
            ("OLLAMA_NUM_PARALLEL", spec.slots.max(1).to_string()),
        ];
        pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    }

    fn setup(&self, spec: &LaunchSpec) -> Setup {
        let name = model_name(spec);
        let blob = store_dir(spec)
            .join("blobs")
            .join(format!("sha256-{}", spec.model_sha256));
        let file_name = spec.model.file_name().map_or_else(
            || "model.gguf".to_owned(),
            |n| n.to_string_lossy().into_owned(),
        );
        Setup {
            links: vec![(spec.model.clone(), blob)],
            requests: vec![
                SetupRequest {
                    path: "/api/create".to_owned(),
                    body: json!({
                        "model": name,
                        "files": {file_name: format!("sha256:{}", spec.model_sha256)},
                        // Raw completions: the prompt goes in untouched.
                        "template": "{{ .Prompt }}",
                        "stream": false,
                    }),
                },
                // An empty generate loads the model, so loading is not in the warmup.
                SetupRequest {
                    path: "/api/generate".to_owned(),
                    body: json!({"model": name, "keep_alive": KEEP_ALIVE, "stream": false}),
                },
            ],
        }
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            model: model_name(spec),
            protocol: Protocol::OllamaGenerate,
            health_path: "/api/version".to_owned(),
            tokenize_path: None,
            extra_body: None,
            keeps_prompt_cache: true,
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

/// Messages Ollama, its llama.cpp runner and Metal print when memory runs out.
const OOM_MARKERS: [&str; 6] = [
    "out of memory",
    "requires more system memory",
    "kIOGPUCommandBufferCallbackErrorOutOfMemory",
    "Insufficient Memory",
    "failed to allocate",
    "unable to allocate",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> LaunchSpec {
        LaunchSpec {
            model: "/models/Qwen3-8B-Q4_K_M.gguf".into(),
            context: 4096,
            slots: 2,
            port: 9200,
            log_dir: "/runs/abc".into(),
            model_sha256: "ab".repeat(32),
            kv_cache_type: None,
            ple_path: None,
        }
    }

    #[test]
    fn the_server_is_private_and_sized_from_the_run() {
        let ollama = Ollama::with_binary("ollama");
        assert_eq!(ollama.args(&spec()), ["serve"]);
        let env: std::collections::HashMap<_, _> = ollama.env(&spec()).into_iter().collect();
        assert_eq!(
            env["HOME"],
            spec().log_dir.join("ollama-home").to_string_lossy()
        );
        assert_eq!(
            env["OLLAMA_MODELS"],
            spec().log_dir.join("ollama-models").to_string_lossy()
        );
        assert_eq!(env["OLLAMA_HOST"], "127.0.0.1:9200");
        assert_eq!(env["OLLAMA_CONTEXT_LENGTH"], "4096");
        assert_eq!(env["OLLAMA_NUM_PARALLEL"], "2");
        assert_eq!(env["OLLAMA_NO_CLOUD"], "1");
    }

    #[test]
    fn the_gguf_is_linked_into_the_store_then_created_then_loaded() {
        let ollama = Ollama::with_binary("ollama");
        let setup = ollama.setup(&spec());
        let sha = "ab".repeat(32);
        assert_eq!(
            setup.links,
            [(
                PathBuf::from("/models/Qwen3-8B-Q4_K_M.gguf"),
                PathBuf::from(format!("/runs/abc/ollama-models/blobs/sha256-{sha}"))
            )]
        );
        let paths: Vec<_> = setup.requests.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, ["/api/create", "/api/generate"]);
        let create = &setup.requests[0].body;
        assert_eq!(create["model"], "shakedown-abababababab");
        assert_eq!(
            create["files"]["Qwen3-8B-Q4_K_M.gguf"],
            format!("sha256:{sha}")
        );
        assert_eq!(create["template"], "{{ .Prompt }}");
        assert_eq!(ollama.endpoint(&spec()).model, "shakedown-abababababab");
        assert!(ollama.endpoint(&spec()).keeps_prompt_cache);
        // Ollama has no /health; this answers as soon as the server is up.
        assert_eq!(ollama.endpoint(&spec()).health_path, "/api/version");
    }

    #[test]
    fn memory_failures_are_recognised() {
        let ollama = Ollama::with_binary("ollama");
        let log = "Error: model requires more system memory (30.1 GiB) than is available";
        assert_eq!(
            ollama.classify_exit(log, Some(1)),
            FailureReason::OutOfMemory
        );
        assert_eq!(
            ollama.classify_exit("panic: nil pointer", Some(2)),
            FailureReason::Crash { exit_code: Some(2) }
        );
    }
}
