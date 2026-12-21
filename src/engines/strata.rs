//! Strata's Terminal (`strata launch`), from the pinned release build.
//!
//! Strata ships two independently versioned pieces: a Python control tool
//! (the pinned [`Release`] asset here, entrypoint `bin/strata`) and a native
//! engine component it loads from `$STRATA_COMPONENTS_DIR/engine/<name>/`
//! (the asset's `extra`, pre-staged there by [`crate::engines::install`] so
//! the *generic* backend component never needs fetching). Confirmed live on
//! this Mac mini, though: a model family also has its own per-family "shape"
//! engine (`components/shapes/<family>/engine/...`, a different subtree,
//! found only once a model needing it was actually run), which the control
//! tool fetched over the network on its own the first time `inkling2` was
//! requested — pre-staging the generic component doesn't prevent every
//! network fetch. Strata's own engine only understands a short list of model
//! families it ships packs for (see `docs/PRIOR-ART.md`); pointing it at an
//! arbitrary catalog GGUF via `--model-path` is expected to fail cleanly for
//! anything outside that list, the same way an unsupported architecture
//! fails in llama.cpp.
//!
//! Confirmed live: there is no raw `/v1/completions` path (404) — only
//! `/v1/chat/completions` exists, so the prompt goes in as a chat message
//! ([`Protocol::OpenAiChat`]). The served model (at least Inkling-2-Mini)
//! defaults to reasoning on, which can burn the whole completion budget as
//! `reasoning_content` while `content` stays empty; `reasoning_effort: none`
//! in the request body turns that off and was confirmed live to restore
//! real `content` with `reasoning_tokens: 0`.

use std::path::{Path, PathBuf};

use crate::core::{EngineKind, FailureReason, NodeInfo};
use crate::engines::install::install_dir;
use crate::engines::{
    Endpoint, Engine, KvCacheType, LaunchSpec, Protocol, Release, pinned_release,
};
use crate::paths::Paths;

/// The Strata adapter.
#[derive(Debug, Clone)]
pub struct Strata {
    release: Option<Release>,
    binary: Option<PathBuf>,
}

impl Strata {
    /// The pinned release from `engines/releases.yaml`.
    pub fn pinned() -> Option<Strata> {
        Some(Strata {
            release: Some(pinned_release(EngineKind::Strata)?),
            binary: None,
        })
    }

    /// A given `strata`-compatible binary instead of the pinned build.
    pub fn with_binary(binary: impl Into<PathBuf>) -> Strata {
        Strata {
            release: None,
            binary: Some(binary.into()),
        }
    }

    /// The pre-staged components directory for the pinned release, i.e. the
    /// parent of `engine/` that `strata launch` reads its engine component
    /// from. `None` when running a `binary_override` (there's no install to
    /// find a components directory for).
    fn components_dir(&self) -> Option<PathBuf> {
        let release = self.release.as_ref()?;
        let paths = Paths::from_env().ok()?;
        Some(install_dir(&paths, EngineKind::Strata.as_str(), &release.version).join("components"))
    }
}

impl Engine for Strata {
    fn kind(&self) -> EngineKind {
        EngineKind::Strata
    }

    fn version(&self) -> String {
        self.release
            .as_ref()
            .map_or_else(|| "custom".to_owned(), |r| format!("Strata {}", r.version))
    }

    fn supported(&self, _node: &NodeInfo) -> Result<(), String> {
        if self.binary.is_some() {
            return Ok(());
        }
        match &self.release {
            Some(r) if r.for_this_platform().is_some() => Ok(()),
            _ => Err(format!(
                "no pinned Strata build for {}-{}",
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

    fn env(&self, _spec: &LaunchSpec) -> Vec<(String, String)> {
        match self.components_dir() {
            Some(dir) => vec![(
                "STRATA_COMPONENTS_DIR".to_owned(),
                dir.to_string_lossy().into_owned(),
            )],
            None => Vec::new(),
        }
    }

    fn stop_command(&self, _spec: &LaunchSpec) -> Option<Vec<String>> {
        // Confirmed live: `strata launch --no-tui` exits right after starting
        // the real server, so the process shakedown spawned and killed above
        // is already gone on its own — the server, its runtime supervisor and
        // its watcher script are a separate, detached process tree that
        // survives that kill untouched. `--stop` is Strata's own documented
        // way to tear that down.
        Some(vec![
            "launch".to_owned(),
            "--stop".to_owned(),
            "--output".to_owned(),
            "json".to_owned(),
        ])
    }

    fn args(&self, spec: &LaunchSpec) -> Vec<String> {
        // Unverified against a live instance: whether `--context` is a
        // per-slot or shared-pool budget. Scaled with slots here, matching
        // llama.cpp's `--ctx-size` convention, until a real run says otherwise.
        let total_context = spec.context.saturating_mul(spec.slots.max(1));
        let mut args: Vec<String> = [
            "launch",
            "--model-path",
            &spec.model.to_string_lossy(),
            "--context",
            &total_context.to_string(),
            "--port",
            &spec.port.to_string(),
            "--parallel",
            &spec.slots.max(1).to_string(),
            // No image path is being measured; keep the picture reader out of
            // memory and timing for every model, whether or not it has one.
            "--vision",
            "off",
            "--no-tui",
            "--yes",
            "--output",
            "json",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        if let Some(kv) = spec.kv_cache_type {
            let value = match kv {
                KvCacheType::F16 => "fp16",
                KvCacheType::Q8_0 => "int8",
                KvCacheType::Q4_0 => "q4_0",
            };
            args.extend(["--kv".to_owned(), value.to_owned()]);
        }
        args
    }

    fn endpoint(&self, spec: &LaunchSpec) -> Endpoint {
        Endpoint {
            base_url: format!("http://127.0.0.1:{}", spec.port),
            // Confirmed live: the request's `model` field is ignored — the
            // response always names whatever `--model-path` actually loaded.
            model: "default".to_owned(),
            protocol: Protocol::OpenAiChat,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            // Confirmed live (Inkling-2-Mini): without this, the model spends
            // its whole token budget on `reasoning_content` and never emits
            // `content`. `none` was confirmed to produce real content with
            // `reasoning_tokens: 0`; this may need revisiting for a model
            // family whose default sampling doesn't suit a benchmark anyway.
            extra_body: Some(serde_json::json!({"reasoning_effort": "none"})),
            // Strata documents a "conversation cache" that reuses prompt
            // prefixes across requests; whether that applies to the chat
            // completions path used here is unconfirmed, so this stays on
            // the safe (assume-it-caches) side until confirmed either way.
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
        is_out_of_memory(logs)
    }
}

/// Messages Strata's own source prints when a graphics card or the system
/// runs out of memory. Taken from the control tool's Python source
/// (`strata_control/autotune.py`'s `GRAPHICS_MEMORY_HINT`, and its `"OOM"`
/// status string) rather than a captured log — unverified against a real run.
const OOM_MARKERS: [&str; 3] = ["ran out of memory", "out of memory", "\"OOM\""];

/// Whether `logs` shows a memory allocation failure.
pub fn is_out_of_memory(logs: &str) -> bool {
    let lower = logs.to_lowercase();
    OOM_MARKERS
        .iter()
        .any(|m| lower.contains(&m.to_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(slots: u32, context: u32) -> LaunchSpec {
        LaunchSpec {
            model: "/m/q.gguf".into(),
            context,
            slots,
            port: 9000,
            log_dir: "/logs".into(),
            model_sha256: String::new(),
            kv_cache_type: None,
            ple_path: None,
        }
    }

    #[test]
    fn endpoint_uses_chat_completions_and_turns_reasoning_off() {
        let engine = Strata::with_binary("strata");
        let endpoint = engine.endpoint(&spec(1, 4096));
        assert_eq!(endpoint.protocol, Protocol::OpenAiChat);
        assert_eq!(endpoint.health_path, "/health");
        assert_eq!(
            endpoint.extra_body,
            Some(serde_json::json!({"reasoning_effort": "none"}))
        );
    }

    #[test]
    fn launch_args_point_at_the_model_path_and_scale_context_with_slots() {
        let engine = Strata::with_binary("strata");
        let args = engine.args(&spec(4, 8192)).join(" ");
        assert!(
            args.starts_with("launch --model-path /m/q.gguf --context 32768"),
            "{args}"
        );
        assert!(args.contains("--port 9000"), "{args}");
        assert!(args.contains("--parallel 4"), "{args}");
        assert!(args.contains("--vision off"), "{args}");
        assert!(args.contains("--no-tui"), "{args}");
        assert!(args.contains("--yes"), "{args}");
    }

    #[test]
    fn kv_cache_type_maps_to_strata_s_own_names() {
        let engine = Strata::with_binary("strata");
        let mut s = spec(1, 4096);
        s.kv_cache_type = Some(KvCacheType::Q8_0);
        assert!(engine.args(&s).join(" ").contains("--kv int8"));
        s.kv_cache_type = Some(KvCacheType::Q4_0);
        assert!(engine.args(&s).join(" ").contains("--kv q4_0"));
        s.kv_cache_type = Some(KvCacheType::F16);
        assert!(engine.args(&s).join(" ").contains("--kv fp16"));
    }

    #[test]
    fn recognises_out_of_memory_markers() {
        assert!(is_out_of_memory(
            "The graphics card ran out of memory. Other programs..."
        ));
        assert!(is_out_of_memory(r#"{"status": "OOM"}"#));
        assert!(!is_out_of_memory("server is ready"));
        let engine = Strata::with_binary("strata");
        assert_eq!(
            engine.classify_exit("ran out of memory", Some(1)),
            FailureReason::OutOfMemory
        );
        assert_eq!(
            engine.classify_exit("server is ready", Some(139)),
            FailureReason::Crash {
                exit_code: Some(139)
            }
        );
    }

    #[test]
    fn binary_override_has_no_components_dir_env() {
        let engine = Strata::with_binary("strata");
        assert!(engine.env(&spec(1, 4096)).is_empty());
    }

    #[test]
    fn stop_command_asks_strata_to_stop_its_own_detached_launch() {
        let engine = Strata::with_binary("strata");
        assert_eq!(
            engine.stop_command(&spec(1, 4096)),
            Some(vec![
                "launch".to_owned(),
                "--stop".to_owned(),
                "--output".to_owned(),
                "json".to_owned()
            ])
        );
    }

    #[test]
    fn pinned_release_has_a_macos_build_with_an_extra_engine_asset() {
        let strata = Strata::pinned().expect("engines/releases.yaml has a strata entry");
        let release = strata.release().expect("pinned build");
        for asset in &release.assets {
            assert_eq!(asset.sha256.len(), 64, "{}", asset.platform);
            if let Some(extra) = &asset.extra {
                assert_eq!(extra.sha256.len(), 64, "{}", asset.platform);
            }
        }
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            let asset = release.for_this_platform().expect("macos-aarch64 build");
            assert!(asset.extra.is_some());
        }
    }
}
