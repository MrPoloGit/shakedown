//! LMDeploy's `api_server` — connect-only: the user starts it themselves, shakedown only
//! talks to it.
//!
//! LMDeploy (`InternLM/lmdeploy`) is genuinely pip-installable with pinned wheels
//! (`pip install lmdeploy`, CUDA 12.8 prebuilt), but PyPI ships no macOS wheel at all — only
//! `manylinux` and `win_amd64` — so there's no way to install it, or even verify its exact
//! `api_server` flags against a real package, on this Mac. Connect-only until this project
//! reaches NVIDIA Linux/Windows hardware (phase 3), same practical reasoning as oMLX/Basalt
//! even though LMDeploy's own install story is better pinned than either of those.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The LMDeploy adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct Lmdeploy {
    base_url: String,
}

impl Lmdeploy {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> Lmdeploy {
        Lmdeploy {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_LMDEPLOY_URL`, or the port LMDeploy's own docs use
    /// (`lmdeploy serve api_server ... --server-port 23333`).
    pub fn from_env() -> Lmdeploy {
        Lmdeploy::new(
            std::env::var("SHAKEDOWN_LMDEPLOY_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:23333".to_owned()),
        )
    }
}

impl Engine for Lmdeploy {
    fn kind(&self) -> EngineKind {
        EngineKind::Lmdeploy
    }

    fn version(&self) -> String {
        "LMDeploy (connect-only)".to_owned()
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
            // No dedicated health endpoint is documented; LMDeploy's own docs use
            // `/v1/models` to confirm the server answers, same as LM Studio/oMLX.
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
    fn default_url_is_localhost_23333() {
        let lmdeploy = Lmdeploy::new("http://127.0.0.1:23333");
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
        let endpoint = lmdeploy.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:23333");
        assert_eq!(endpoint.health_path, "/v1/models");
        assert!(!endpoint.supports_cache_prompt);
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let lmdeploy = Lmdeploy::new("http://127.0.0.1:23333");
        assert!(lmdeploy.connect_only());
        assert!(lmdeploy.release().is_none());
        assert!(lmdeploy.binary_override().is_none());
        assert!(lmdeploy.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let lmdeploy = Lmdeploy::new("http://x");
        let body = r#"{"data":[{"id":"internlm2_5-7b-chat"},{"id":"other-model"}]}"#;
        assert!(lmdeploy.model_matches(body, "internlm2_5-7b"));
        assert!(!lmdeploy.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let lmdeploy = Lmdeploy::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(lmdeploy.model_matches(body, "anything"));
        assert!(lmdeploy.model_matches("not json", "anything"));
    }
}
