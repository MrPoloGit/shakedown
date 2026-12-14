//! The runner end to end with the fake engine and a tiny catalogue served
//! locally: a plan left mid-way by a killed shakedown (runs in every active
//! state, some with their engine still alive, one failed before cleanup and one
//! not started) is cleaned up and finished. macOS only, as memory telemetry
//! reads `vm_stat`.
#![cfg(target_os = "macos")]
// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use shakedown::core::{
    Bytes, ContextLen, EngineKind, FailureReason, Quant, RunAxes, RunRole, RunSpec, RunStatus,
    Topology,
};
use shakedown::engines::Engine;
use shakedown::engines::llamacpp::LlamaCpp;
use shakedown::models::Catalog;
use shakedown::models::download::{Downloader, hex};
use shakedown::paths::Paths;
use shakedown::predict::Hardware;
use shakedown::run::events::Event;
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

fn spec(context: u32, concurrency: u32) -> RunSpec {
    RunSpec::new(
        RunAxes {
            engine: EngineKind::LlamaCpp,
            model: "tiny".to_owned(),
            quant: Quant::Bits4,
            context: ContextLen(context),
            concurrency,
            topology: Topology::Auto,
        },
        RunRole::Baseline,
    )
}

/// A leftover engine from the "killed" shakedown, reaped by a thread so it
/// doesn't linger as a zombie once the runner kills it.
fn leftover_engine() -> (u32, std_mpsc::Receiver<()>) {
    let mut child = std::process::Command::new(FAKE_ENGINE)
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    let (tx, rx) = std_mpsc::channel();
    std::thread::spawn(move || {
        let _ = child.wait();
        let _ = tx.send(());
    });
    (pid, rx)
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_plan_is_cleaned_up_and_finished() {
    let root = std::env::temp_dir().join(format!("shakedown-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(&root);
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();

    let weights: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    let url_path = format!("/test/tiny-GGUF/resolve/{REVISION}/{FILE}");
    let server = FileServer::start([(url_path, weights.clone())], None)
        .await
        .unwrap();

    // One run left in each state a killed shakedown can leave behind; some
    // with their engine still running.
    let active = [
        RunStatus::Fetching,
        RunStatus::Starting,
        RunStatus::Warming,
        RunStatus::Measuring,
        RunStatus::Checking,
    ];
    let interrupted = RunStatus::Failed(FailureReason::Interrupted);
    let crashed = RunStatus::Failed(FailureReason::Crash {
        exit_code: Some(134),
    });
    let mut left: Vec<(RunSpec, RunStatus, bool)> = active
        .iter()
        .enumerate()
        .map(|(i, s)| (spec(512 + 128 * i as u32, 1), s.clone(), i % 2 == 1))
        .collect();
    left.push((spec(512, 2), interrupted.clone(), true));
    left.push((spec(640, 2), crashed.clone(), false));
    left.push((spec(768, 2), RunStatus::Planned, false));
    let specs: Vec<RunSpec> = left.iter().map(|(s, _, _)| s.clone()).collect();
    let plan = store.save_plan("preset: test\n", &specs).unwrap();
    let mut reapers = Vec::new();
    for (run, state, has_engine) in &left {
        for step in active.iter().take_while(|s| s != &state) {
            if active.contains(state) {
                store.transition(&run.id, step).unwrap();
            }
        }
        if *state != RunStatus::Planned {
            store.transition(&run.id, state).unwrap();
        }
        if *has_engine {
            let (pid, reaped) = leftover_engine();
            store
                .set_engine_process(&run.id, pid, "fake-engine")
                .unwrap();
            reapers.push(reaped);
        }
    }
    assert_eq!(reapers.len(), 3);

    let node = shakedown::discover::discover_local(&paths.models())
        .unwrap()
        .node;
    let engines: Vec<Box<dyn Engine>> =
        vec![Box::new(LlamaCpp::with_binary(PathBuf::from(FAKE_ENGINE)))];
    let mut config = RunnerConfig::new(Duration::from_secs(120), Bytes(10 << 30));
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

    // Everything but the crashed run is retried and finishes; the crashed
    // run is cleaned up and stays failed.
    assert_eq!(
        (outcome.done, outcome.failed, outcome.skipped),
        (7, 0, 0),
        "{seen:#?}"
    );
    assert!(!outcome.interrupted);
    for reaped in reapers {
        reaped
            .recv_timeout(Duration::from_secs(10))
            .expect("every leftover engine was killed");
    }
    let stopped = seen
        .iter()
        .filter(|e| {
            matches!(e, Event::Warning { message, .. }
            if message.contains("stopped leftover fake-engine"))
        })
        .count();
    assert_eq!(stopped, 3);

    for (run, state, _) in &left {
        assert!(
            store.engine_process(&run.id).unwrap().is_none(),
            "engine record cleared"
        );
        let history = store.history(&run.id).unwrap();
        if *state == crashed {
            assert_eq!(
                store.status(&run.id).unwrap(),
                RunStatus::Cleaned,
                "{history:?}"
            );
            continue;
        }
        assert_eq!(
            store.status(&run.id).unwrap(),
            RunStatus::Done,
            "{state}: {history:?}"
        );
        let metrics = store.metrics(&run.id).unwrap().unwrap();
        assert!(metrics.gen_tokens_per_s.is_some_and(|t| t.0 > 0.0));
        assert!(metrics.load_time.is_some());
        assert!(store.prediction(&run.id).unwrap().is_some());
        if *state != RunStatus::Planned {
            // The interrupted state is marked failed, cleaned, then queued again.
            let from = history.iter().position(|s| s == state).unwrap();
            let expected = if *state == interrupted {
                vec![&interrupted, &RunStatus::Cleaned, &RunStatus::Planned]
            } else {
                vec![
                    state,
                    &interrupted,
                    &RunStatus::Cleaned,
                    &RunStatus::Planned,
                ]
            };
            let got: Vec<_> = history[from..].iter().take(expected.len()).collect();
            assert_eq!(got, expected, "{state}: {history:?}");
        }
    }
    // The model was downloaded once and is recorded as shakedown's.
    assert_eq!(server.requests(), 1);
    assert_eq!(
        store
            .owned_files()
            .unwrap()
            .iter()
            .filter(|f| f.kind == "model")
            .count(),
        1
    );

    // The report reads back what the runner recorded.
    let data = shakedown::report::collect(&store, plan, "local").unwrap();
    assert_eq!(data.runs.len(), 8);
    let done = data
        .runs
        .iter()
        .filter(|r| r.status == "done" && r.gen_tokens_per_s.is_some())
        .count();
    assert_eq!(done, 7);
    let _ = std::fs::remove_dir_all(&root);
}
