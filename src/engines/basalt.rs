//! Basalt's local server — connect-only: the user starts it themselves on their own
//! NVIDIA Blackwell machine, shakedown only talks to it over HTTP.
//!
//! Basalt (`jesdga95/basalt`) only runs on an NVIDIA Blackwell GPU (Linux/Windows x64, or
//! DGX/RTX Spark's integrated Blackwell on Arm64) — never on this Mac, and not on any CPU-only
//! or non-Blackwell NVIDIA box either. It ships prebuilt, checksummed archives per release
//! (`release.json` + a minisign signature), which would normally make it a candidate for the
//! "shakedown installs and verifies it" shape like llama.cpp or MLX — but actually running one of
//! those archives needs the Blackwell hardware shakedown is built on lacking, so there's no way
//! to pin/verify/launch it from here. Connect-only, same as LM Studio and oMLX, until shakedown
//! runs on a Linux NVIDIA box (phase 3) and that changes.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The Basalt adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct Basalt {
    base_url: String,
}

impl Basalt {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> Basalt {
        Basalt {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_BASALT_URL`, or Basalt's default port (the one its own example
    /// config uses).
    pub fn from_env() -> Basalt {
        Basalt::new(
            std::env::var("SHAKEDOWN_BASALT_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8080".to_owned()),
        )
    }
}

impl Engine for Basalt {
    fn kind(&self) -> EngineKind {
        EngineKind::Basalt
    }

    fn version(&self) -> String {
        "Basalt (connect-only)".to_owned()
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
            // Documented: "A client can check the `loaded` field at
            // `http://127.0.0.1:8080/health`."
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: None,
            // Basalt's own server log reports a cached-token count on every completion
            // (`pp=<prompt tokens>/<cached>c`) with no documented request field to turn
            // caching off, unlike llama.cpp's `cache_prompt`. Treated like Ollama: caching
            // that can't be disabled from here, so a measured prompt must never be sent
            // before the measurement. Unverified against a live server either way.
            keeps_prompt_cache: true,
            supports_cache_prompt: false,
        }
    }

    fn models_list_path(&self) -> Option<&str> {
        Some("/v1/models")
    }

    fn model_matches(&self, body: &str, model: &str) -> bool {
        // Best-effort: anything unexpected must not block the run. Basalt's `/v1/models`
        // is OpenAI-compatible; models are served under whatever `alias` the user's config
        // gave them, so this just checks whether any listed id looks like the wanted one.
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
    fn default_url_is_localhost_8080() {
        let basalt = Basalt::new("http://127.0.0.1:8080");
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
        let endpoint = basalt.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:8080");
        assert_eq!(endpoint.health_path, "/health");
        assert!(endpoint.keeps_prompt_cache);
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let basalt = Basalt::new("http://127.0.0.1:8080");
        assert!(basalt.connect_only());
        assert!(basalt.release().is_none());
        assert!(basalt.binary_override().is_none());
        assert!(basalt.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let basalt = Basalt::new("http://x");
        let body = r#"{"data":[{"id":"qwen4"},{"id":"other-model"}]}"#;
        assert!(basalt.model_matches(body, "qwen4"));
        assert!(!basalt.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let basalt = Basalt::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(basalt.model_matches(body, "anything"));
        assert!(basalt.model_matches("not json", "anything"));
    }
}
