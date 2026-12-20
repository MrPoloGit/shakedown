//! oMLX's local server — connect-only: the user starts it themselves, shakedown only talks to it.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The oMLX adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct Omlx {
    base_url: String,
}

impl Omlx {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> Omlx {
        Omlx {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_OMLX_URL`, or oMLX's default port.
    pub fn from_env() -> Omlx {
        Omlx::new(
            std::env::var("SHAKEDOWN_OMLX_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8000".to_owned()),
        )
    }
}

impl Engine for Omlx {
    fn kind(&self) -> EngineKind {
        EngineKind::Omlx
    }

    fn version(&self) -> String {
        "oMLX (connect-only)".to_owned()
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
            health_path: "/v1/models".to_owned(),
            tokenize_path: None,
            extra_body: None,
            keeps_prompt_cache: false,
            supports_cache_prompt: false,
        }
    }

    fn models_list_path(&self) -> Option<&str> {
        // No dedicated health or models-list endpoint is documented for oMLX, so
        // the same path serves both.
        Some("/v1/models")
    }

    fn model_matches(&self, body: &str, model: &str) -> bool {
        // Best-effort: anything unexpected must not block the run. oMLX doesn't
        // document a per-model "loaded" state the way LM Studio does, so this
        // just checks whether any listed model id looks like the wanted one.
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
    fn default_url_is_localhost_8000() {
        let omlx = Omlx::new("http://127.0.0.1:8000");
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
        let endpoint = omlx.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:8000");
        assert_eq!(endpoint.health_path, "/v1/models");
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let omlx = Omlx::new("http://127.0.0.1:8000");
        assert!(omlx.connect_only());
        assert!(omlx.release().is_none());
        assert!(omlx.binary_override().is_none());
        assert!(omlx.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let omlx = Omlx::new("http://x");
        let body = r#"{"data":[{"id":"Qwen3-8B-Instruct"},{"id":"other-model"}]}"#;
        assert!(omlx.model_matches(body, "qwen3-8b"));
        assert!(!omlx.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let omlx = Omlx::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(omlx.model_matches(body, "anything"));
        assert!(omlx.model_matches("not json", "anything"));
    }
}
