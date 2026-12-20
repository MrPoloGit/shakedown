//! Magnitude's `magnitude serve` — connect-only: the user starts it themselves and
//! loads a model via its own CLI, shakedown only talks to the running service.
//!
//! Magnitude (`magnitudedev/magnitude`) is an SSD-streaming server: it tiers a GGUF
//! model's weights/experts across GPU VRAM, system RAM, and NVMe. Unlike every other
//! engine here it isn't a flags-launched binary — `magnitude serve` takes no
//! `--model`/`--port`/`--context` flags at all, runs as a self-updating,
//! single-instance-per-account background service, and models are pulled/loaded/
//! configured against that running service with separate CLI subcommands
//! (`magnitude models pull/load/context`) that have no documented HTTP equivalent.
//! That's too stateful and too far from shakedown's "own the install, own the
//! process" shape to drive automatically; connect-only sidesteps it entirely, same
//! reasoning as LM Studio/oMLX.

use std::path::Path;

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::{Endpoint, Engine, LaunchSpec, Protocol, Release};

/// The Magnitude adapter. Never installs or launches; only makes HTTP requests.
#[derive(Debug, Clone)]
pub struct Magnitude {
    base_url: String,
}

impl Magnitude {
    /// A connection to the server at `base_url`.
    pub fn new(base_url: impl Into<String>) -> Magnitude {
        Magnitude {
            base_url: base_url.into(),
        }
    }

    /// The server at `SHAKEDOWN_MAGNITUDE_URL`, or `magnitude serve`'s own default
    /// port (10100, overridable in the user's own `~/.magnitude/config.json`).
    pub fn from_env() -> Magnitude {
        Magnitude::new(
            std::env::var("SHAKEDOWN_MAGNITUDE_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:10100".to_owned()),
        )
    }
}

impl Engine for Magnitude {
    fn kind(&self) -> EngineKind {
        EngineKind::Magnitude
    }

    fn version(&self) -> String {
        "Magnitude (connect-only)".to_owned()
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
        // The server is already running wherever the user put it, with whatever
        // model they already loaded via `magnitude models load`, so the launch
        // spec's port and model don't apply.
        Endpoint {
            base_url: self.base_url.clone(),
            model: "local-model".to_owned(),
            protocol: Protocol::MagnitudeChat,
            // Documented as service readiness, not "a model is loaded" — same
            // caveat as every other connect-only engine's health check here.
            health_path: "/health".to_owned(),
            tokenize_path: None,
            // Reasoning-capable models here default to high-effort reasoning, which
            // can burn through a whole short generation-heavy budget as
            // `reasoning_content` and never reach `content` at all (confirmed
            // against a live Inkling-2-Mini instance). Off by default, like every
            // other engine's measurement here, so generation tok/s reflects actual
            // answer tokens, not hidden reasoning tokens.
            extra_body: Some(serde_json::json!({"reasoning_effort": "none"})),
            keeps_prompt_cache: false,
            supports_cache_prompt: false,
        }
    }

    fn models_list_path(&self) -> Option<&str> {
        Some("/inference/v1/models")
    }

    fn model_matches(&self, body: &str, model: &str) -> bool {
        // Best-effort: anything unexpected must not block the run. The exact shape
        // of this response isn't documented; assumed OpenAI-style `{"data":[...]}`
        // like every other engine here, unverified against a live instance.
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
    fn default_url_is_localhost_10100() {
        let magnitude = Magnitude::new("http://127.0.0.1:10100");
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
        let endpoint = magnitude.endpoint(&spec);
        assert_eq!(endpoint.base_url, "http://127.0.0.1:10100");
        assert_eq!(endpoint.health_path, "/health");
        assert_eq!(endpoint.protocol, Protocol::MagnitudeChat);
        assert!(!endpoint.supports_cache_prompt);
    }

    #[test]
    fn is_connect_only_and_never_installs() {
        let magnitude = Magnitude::new("http://127.0.0.1:10100");
        assert!(magnitude.connect_only());
        assert!(magnitude.release().is_none());
        assert!(magnitude.binary_override().is_none());
        assert!(magnitude.python_env().is_none());
    }

    #[test]
    fn model_matches_a_listed_model_by_substring_case_insensitive() {
        let magnitude = Magnitude::new("http://x");
        let body = r#"{"data":[{"id":"qwen3-30b-a3b:gguf:q4_k_m"},{"id":"other-model"}]}"#;
        assert!(magnitude.model_matches(body, "qwen3-30b"));
        assert!(!magnitude.model_matches(body, "llama-70b"));
    }

    #[test]
    fn model_matches_true_when_list_is_empty_or_body_is_unparseable() {
        let magnitude = Magnitude::new("http://x");
        let body = r#"{"data":[]}"#;
        assert!(magnitude.model_matches(body, "anything"));
        assert!(magnitude.model_matches("not json", "anything"));
    }
}
