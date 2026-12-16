//! The per-run timeout covers starting and measuring the engine, not the
//! model download. macOS only, as memory telemetry reads `vm_stat`.
#![cfg(target_os = "macos")]
// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::time::Duration;

use sha2::{Digest, Sha256};
use shakedown::core::{
    Bytes, ContextLen, EngineKind, Quant, RunAxes, RunRole, RunSpec, RunStatus, Topology,
};
use shakedown::engines::Engine;
use shakedown::engines::llamacpp::LlamaCpp;
use shakedown::models::Catalog;
use shakedown::models::download::{Downloader, hex};
use shakedown::paths::Paths;
use shakedown::predict::Hardware;
use shakedown::run::{Runner, RunnerConfig, RunnerParts};
use shakedown::store::Store;
use shakedown_testkit::FileServer;
use tokio::sync::{mpsc, watch};

const FAKE_ENGINE: &str = env!("CARGO_BIN_EXE_fake-engine");
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const FILE: &str = "tiny-Q4_K_M.gguf";

fn catalog(weights: &[u8]) -> Catalog {
    Catalog::from_yaml(&format!(
        "models:
  - name: tiny
    family: test
    params_b: 0.01
    layers: 2
    kv_heads: 1
    head_dim: 64
    sources:
      - format: gguf
        quant: 4bit
        repo: test/tiny-GGUF
        revision: {REVISION}
        file: {FILE}
        size_bytes: {}
        sha256: {}
suites: []
",
        weights.len(),
        hex(&Sha256::digest(weights))
    ))
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_download_does_not_count_against_the_run_timeout() {
    let root = std::env::temp_dir().join(format!("shakedown-timeout-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(&root);
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();

    let weights: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
    let url_path = format!("/test/tiny-GGUF/resolve/{REVISION}/{FILE}");
    let server =
        FileServer::start_slow([(url_path, weights.clone())], None, Duration::from_secs(6))
            .await
            .unwrap();

    let run = RunSpec::new(
        RunAxes {
            engine: EngineKind::LlamaCpp,
            model: "tiny".to_owned(),
            quant: Quant::Bits4,
            context: ContextLen(512),
            concurrency: 1,
            topology: Topology::Auto,
        },
        RunRole::Baseline,
    );
    let plan = store
        .save_plan("preset: test\n", std::slice::from_ref(&run))
        .unwrap();
    let node = shakedown::discover::discover_local(&paths.models())
        .unwrap()
        .node;
    let engines: Vec<Box<dyn Engine>> =
        vec![Box::new(LlamaCpp::with_binary(PathBuf::from(FAKE_ENGINE)))];
    // The download takes longer than the whole per-run timeout.
    let mut config = RunnerConfig::new(Duration::from_secs(5), Bytes(10 << 30));
    config.repeats = 1;
    config.stall = Duration::from_secs(10);
    config.stop_grace = Duration::from_secs(5);
    let (events, mut rx) = mpsc::unbounded_channel();
    let (_cancel_tx, cancel) = watch::channel(false);
    let outcome = {
        let mut runner = Runner::new(RunnerParts {
            store: &mut store,
            paths: paths.clone(),
            catalog: catalog(&weights),
            node,
            hardware: Hardware::assumed(Bytes(64 << 30)),
            engines,
            downloader: Downloader::new(server.base_url(), None).unwrap(),
            events,
            cancel,
            config,
        });
        runner.run_plan(plan).await.unwrap()
    };

    let mut seen = Vec::new();
    while let Ok(event) = rx.try_recv() {
        seen.push(event);
    }
    assert_eq!((outcome.done, outcome.failed), (1, 0), "{seen:#?}");
    assert_eq!(store.status(&run.id).unwrap(), RunStatus::Done);
    let _ = std::fs::remove_dir_all(&root);
}
