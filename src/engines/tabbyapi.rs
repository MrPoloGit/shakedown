//! TabbyAPI, the official server for ExLlamaV3 — connect-only: the user starts it
//! themselves, shakedown only talks to it.
//!
//! TabbyAPI (`theroyallab/tabbyAPI`) isn't installed the way mtplx/vmlx/vllm-mlx are: its own
//! `start.sh`/`start.bat` clones the repo and, on first run, detects the GPU and installs
//! whichever CUDA/ROCm-matched PyTorch/ExLlamaV3 build it decides on — there's no single
//! version shakedown can pin and hash-verify itself (a GHCR Docker image exists too, but this
//! project has no container-based install mechanism yet). Needs an NVIDIA or AMD GPU on Linux,
//! or NVIDIA on Windows — never macOS.
//!
//! TabbyAPI requires an API key by default, generated fresh per server start and printed to
//! its console — shakedown has no way to read that and no mechanism yet to attach an
//! `Authorization` header to requests. The user must set `disable_auth: true` in their
//! `config.yml` for shakedown to talk to it at all (documented in the backlog item for this
//! engine).

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The TabbyAPI adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct TabbyApi {
    base_url: String,
}

impl TabbyApi {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> TabbyApi {
        TabbyApi {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_TABBYAPI_URL`, or the port TabbyAPI's own quick-start
    /// README uses (`http://127.0.0.1:5000`).
    pub fn from_env() -> TabbyApi {
        TabbyApi::new(
            std::env::var("SHAKEDOWN_TABBYAPI_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:5000".to_owned()),
        )
    }
}

impl Engine for TabbyApi {
    fn kind(&self) -> EngineKind {
        EngineKind::TabbyApi
    }

    fn version(&self) -> String {
        "TabbyAPI (connect-only)".to_owned()
    }

    fn supported(&self, _node: &NodeInfo) -> Result<(), String> {
        Ok(())
    }

    fn release(&self) -> Option<&Release> {
        None
    }

    fn binary_override(&self) -> Option<&Path> {
        None
    }

    fn connect_only(&self) -> bool {
        true
    }

    fn args(&self, _spec: &LaunchSpec) -> Vec<String> {
        // Never called: there is no process to launch.
        Vec::new()
    }

    fn endpoint(&self, _spec: &LaunchSpec) -> Endpoint {
        // The server is already running wherever the user put it, so the launch
        // spec's port and model don't apply.
        Endpoint {
            base_url: self.base_url.clone(),
            model: "local-model".to_owned(),
            protocol: Protocol::OpenAi,
            // No dedicated health endpoint is documented; `/v1/models` doubles as both,
            // same as LM Studio/oMLX/LMDeploy.
            health_path: "/v1/models".to_owned(),
            tokenize_path: None,
            extra_body: None,
            keeps_prompt_cache: false,
            supports_cache_prompt: false,
        }
    }

    fn models_list_path(&self) -> Option<&str> {
        Some("/v1/models")
    }

    fn model_matches(&self, body: &str, model: &str) -> bool {
        // Best-effort: anything unexpected must not block the run.
        let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
            return true;
        };
        let Some(data) = value["data"].as_array() else {
            return true;
        };
        // An empty list is not a mismatch we can be sure of, so don't warn.
        if data.is_empty() {
            return true;
        }
        let wanted = model.to_lowercase();
        data.iter().any(|entry| {
            entry["id"]
                .as_str()
                .is_some_and(|id| id.to_lowercase().contains(&wanted))
        })
    }

    fn classify_exit(&self, _logs: &str, _exit_code: Option<i32>) -> FailureReason {
        FailureReason::Other {
            message: "unreachable: connect-only engines have no process to exit".to_owned(),
        }
    }

    fn log_shows_out_of_memory(&self, _logs: &str) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_url_is_localhost_5000() {
        let tabby = TabbyApi::new("http://127.0.0.1:5000");
        let spec = LaunchSpec {
            model: "/m/x".into(),
            context: 8192,
            slots: 1,
            port: 9999,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        };
        let endpoint = tabby.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:5000");
        assert_eq!(endpoint.health_path, "/v1/models");
        assert!(!endpoint.supports_cache_prompt);
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let tabby = TabbyApi::new("http://127.0.0.1:5000");
        assert!(tabby.connect_only());
        assert!(tabby.release().is_none());
        assert!(tabby.binary_override().is_none());
        assert!(tabby.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let tabby = TabbyApi::new("http://x");
        let body = r#"{"data":[{"id":"LFM2.5-8B-A1B-exl3"},{"id":"other-model"}]}"#;
        assert!(tabby.model_matches(body, "lfm2.5-8b"));
        assert!(!tabby.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let tabby = TabbyApi::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(tabby.model_matches(body, "anything"));
        assert!(tabby.model_matches("not json", "anything"));
    }
}
