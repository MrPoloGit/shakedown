//! FreeToken's `ft serve` — connect-only: the user starts it themselves, shakedown only
//! talks to it.
//!
//! FreeToken (`FlashML-org/FreeToken`) is genuinely pip-installable with pinned wheels and
//! published sha256 digests (`uv pip install "freetoken[accel]"`), but PyPI ships only
//! `manylinux_2_27_x86_64` wheels for CUDA 13 — no macOS/Metal build and no CPU-only mode
//! are documented. There's no way to install or run it on this Mac. Connect-only until this
//! project reaches NVIDIA Linux hardware (phase 3), same practical reasoning as LMDeploy.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The FreeToken adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct FreeToken {
    base_url: String,
}

impl FreeToken {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> FreeToken {
        FreeToken {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_FREETOKEN_URL`, or `ft serve`'s own default bind
    /// (`127.0.0.1:1919`).
    pub fn from_env() -> FreeToken {
        FreeToken::new(
            std::env::var("SHAKEDOWN_FREETOKEN_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:1919".to_owned()),
        )
    }
}

impl Engine for FreeToken {
    fn kind(&self) -> EngineKind {
        EngineKind::FreeToken
    }

    fn version(&self) -> String {
        "FreeToken (connect-only)".to_owned()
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
            // FreeToken documents a real dedicated health endpoint, unlike LM Studio/oMLX/
            // LMDeploy.
            health_path: "/health".to_owned(),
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
    fn default_url_is_localhost_1919() {
        let freetoken = FreeToken::new("http://127.0.0.1:1919");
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
        let endpoint = freetoken.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:1919");
        assert_eq!(endpoint.health_path, "/health");
        assert!(!endpoint.supports_cache_prompt);
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let freetoken = FreeToken::new("http://127.0.0.1:1919");
        assert!(freetoken.connect_only());
        assert!(freetoken.release().is_none());
        assert!(freetoken.binary_override().is_none());
        assert!(freetoken.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let freetoken = FreeToken::new("http://x");
        let body = r#"{"data":[{"id":"qwen3-30b-a3b"},{"id":"other-model"}]}"#;
        assert!(freetoken.model_matches(body, "qwen3-30b"));
        assert!(!freetoken.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let freetoken = FreeToken::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(freetoken.model_matches(body, "anything"));
        assert!(freetoken.model_matches("not json", "anything"));
    }
}
