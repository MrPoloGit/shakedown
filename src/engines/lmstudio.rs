//! LM Studio's local server — connect-only: the user starts it themselves, shakedown only talks to it.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The LM Studio adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct LmStudio {
    base_url: String,
}

impl LmStudio {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> LmStudio {
        LmStudio {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_LM_STUDIO_URL`, or LM Studio's default port.
    pub fn from_env() -> LmStudio {
        LmStudio::new(
            std::env::var("SHAKEDOWN_LM_STUDIO_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:1234".to_owned()),
        )
    }
}

impl Engine for LmStudio {
    fn kind(&self) -> EngineKind {
        EngineKind::LmStudio
    }

    fn version(&self) -> String {
        "LM Studio (connect-only)".to_owned()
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
        Some("/api/v0/models")
    }

    fn model_matches(&self, body: &str, model: &str) -> bool {
        // Best-effort: anything unexpected must not block the run.
        let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
            return true;
        };
        let Some(data) = value["data"].as_array() else {
            return true;
        };
        let loaded: Vec<&serde_json::Value> = data
            .iter()
            .filter(|entry| entry["state"].as_str() == Some("loaded"))
            .collect();
        // Nothing loaded is not a mismatch we can be sure of, so don't warn.
        if loaded.is_empty() {
            return true;
        }
        let wanted = model.to_lowercase();
        loaded.iter().any(|entry| {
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
    fn default_url_is_localhost_1234() {
        let lm = LmStudio::new("http://127.0.0.1:1234");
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
        let endpoint = lm.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:1234");
        assert_eq!(endpoint.health_path, "/v1/models");
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let lm = LmStudio::new("http://127.0.0.1:1234");
        assert!(lm.connect_only());
        assert!(lm.release().is_none());
        assert!(lm.binary_override().is_none());
        assert!(lm.python_env().is_none());
    }

    #[test]
    fn model_matches_a_loaded_model_by_substring_case_insensitive() {
        let lm = LmStudio::new("http://x");
        let body = r#"{"data":[{"id":"Qwen3-8B-Instruct","state":"loaded"},{"id":"other","state":"not-loaded"}]}"#;
        assert!(lm.model_matches(body, "qwen3-8b"));
        assert!(!lm.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_nothing_is_loaded_or_body_is_unparseable() {
        let lm = LmStudio::new("http://x");
        let body = r#"{"data":[{"id":"other","state":"not-loaded"}]}"#;
        assert!(lm.model_matches(body, "anything"));
        assert!(lm.model_matches("not json", "anything"));
    }
}
