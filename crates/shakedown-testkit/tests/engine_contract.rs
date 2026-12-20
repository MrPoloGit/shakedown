//! Engine adapter contract, against the fake engine as a real process: the
//! llama.cpp adapter launches it with llama-server's flags, waits for
//! readiness, drives the load generator, classifies crashes, OOM and hangs,
//! and stops it with nothing left behind.
#![cfg(unix)]
// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use shakedown::core::FailureReason;
use shakedown::engines::llamacpp::LlamaCpp;
use shakedown::engines::process::free_port;
use shakedown::engines::{
    Endpoint, Engine, EngineProcess, LaunchSpec, NotReady, StopOutcome, launch, wait_ready,
};
use shakedown::load::stream::StreamError;
use shakedown::load::workload::workloads_for;
use shakedown::load::{self, LoadOptions};

const FAKE_ENGINE: &str = env!("CARGO_BIN_EXE_fake-engine");
const CONTEXT: u32 = 512;

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("shakedown-contract-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A script that runs the fake engine with extra flags before the adapter's.
fn wrapper(dir: &Path, extra: &str) -> PathBuf {
    let path = dir.join("llama-server");
    std::fs::write(
        &path,
        format!("#!/bin/sh\nexec \"{FAKE_ENGINE}\" {extra} \"$@\"\n"),
    )
    .unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

struct Launched {
    engine: LlamaCpp,
    process: EngineProcess,
    endpoint: Endpoint,
}

fn start(name: &str, extra: &str) -> Launched {
    let dir = scratch(name);
    let binary = wrapper(&dir, extra);
    let engine = LlamaCpp::with_binary(&binary);
    let spec = LaunchSpec {
        model: dir.join("model.gguf"),
        context: CONTEXT,
        slots: 2,
        port: free_port().unwrap(),
        log_dir: dir.join("logs"),
        model_sha256: String::new(),
        kv_cache_type: None,
        ple_path: None,
    };
    let process = launch(&engine, &binary, &spec).unwrap();
    let endpoint = engine.endpoint(&spec);
    Launched {
        engine,
        process,
        endpoint,
    }
}

async fn ready(l: &mut Launched) -> Result<(), NotReady> {
    wait_ready(
        &l.engine,
        &mut l.process,
        &l.endpoint,
        Duration::from_secs(20),
    )
    .await
}

async fn stop_and_confirm_gone(process: EngineProcess) {
    let pid = process.pid();
    let outcome = process.stop(Duration::from_secs(5)).await;
    assert_ne!(outcome, StopOutcome::StillAlive);
    assert!(!shakedown::sys::is_alive(pid), "pid {pid} still running");
}

#[tokio::test]
async fn launches_measures_and_stops_cleanly() {
    let mut l = start("ok", "--tokens-per-s 1000 --startup-delay-s 0.5");
    ready(&mut l).await.unwrap();
    let client = reqwest::Client::new();
    let workloads = workloads_for(CONTEXT);
    let stall = Duration::from_secs(5);
    load::warm_up(&client, &l.endpoint, &workloads, stall)
        .await
        .unwrap();
    let options = LoadOptions {
        concurrency: 2,
        repeats: 2,
        stall,
    };
    let mut lines = Vec::new();
    let measured = load::measure(&client, &l.endpoint, &workloads, options, |m| lines.push(m))
        .await
        .unwrap();
    let m = &measured.metrics;
    assert_eq!(m.workloads.len(), 3);
    // At least `repeats` progress lines per workload; a variance-triggered
    // rerun (load::mod's MAX_SPREAD) can legitimately add more on fast,
    // low-sample-count fake timings, so this isn't pinned to an exact count.
    for w in &workloads {
        let logged = lines
            .iter()
            .filter(|l| l.starts_with(&format!("{} repeat", w.kind.as_str())))
            .count();
        assert!(
            logged >= options.repeats as usize,
            "{}: {lines:?}",
            w.kind.as_str()
        );
    }
    // Prompts are built to an exact length using the engine's /tokenize.
    for (w, got) in workloads.iter().zip(&m.workloads) {
        assert_eq!(got.prompt_tokens, w.prompt_tokens, "{}", got.name);
        assert_eq!(got.concurrency, 2);
    }
    let gen_rate = m.gen_tokens_per_s.unwrap().0;
    assert!(
        (300.0..1300.0).contains(&gen_rate),
        "per-request generation {gen_rate}"
    );
    assert!(m.ttft_p50.is_some() && m.inter_token_p50.is_some());
    assert!(measured.sample_text.contains("tok"));
    assert!(
        l.process.logs().contains("listening on"),
        "{}",
        l.process.logs()
    );
    stop_and_confirm_gone(l.process).await;
}

#[tokio::test]
async fn out_of_memory_at_load_is_classified_from_the_log() {
    let mut l = start("oom", "--fault oom-exit");
    match ready(&mut l).await {
        Err(NotReady::Exited(reason)) => assert_eq!(reason, FailureReason::OutOfMemory),
        other => panic!("expected an OOM exit, got {other:?}"),
    }
    stop_and_confirm_gone(l.process).await;
}

#[tokio::test]
async fn a_crash_mid_stream_is_a_crash_with_its_exit_code() {
    let mut l = start("crash", "--fault crash --fault-after-tokens 4");
    ready(&mut l).await.unwrap();
    let client = reqwest::Client::new();
    let workloads = workloads_for(CONTEXT);
    let err = load::warm_up(&client, &l.endpoint, &workloads, Duration::from_secs(5))
        .await
        .unwrap_err();
    assert!(!err.is_out_of_memory(), "{err}");
    let mut code = None;
    for _ in 0..40 {
        code = l.process.exit_status();
        if code.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let code = code.expect("the fake engine should have exited");
    assert_eq!(
        l.engine.classify_exit(&l.process.logs(), code),
        FailureReason::Crash {
            exit_code: Some(134)
        }
    );
    stop_and_confirm_gone(l.process).await;
}

#[tokio::test]
async fn a_silent_stream_is_a_stall_and_the_engine_can_still_be_stopped() {
    let mut l = start("hang", "--fault hang --fault-after-tokens 2");
    ready(&mut l).await.unwrap();
    let client = reqwest::Client::new();
    let workloads = workloads_for(CONTEXT);
    let err = load::warm_up(&client, &l.endpoint, &workloads, Duration::from_millis(500))
        .await
        .unwrap_err();
    assert!(matches!(err, StreamError::Stalled(_)), "{err}");
    assert!(
        l.process.exit_status().is_none(),
        "a hung engine is still running"
    );
    stop_and_confirm_gone(l.process).await;
}

#[tokio::test]
async fn readiness_times_out_while_the_engine_is_still_loading() {
    let mut l = start("slow", "--startup-delay-s 30");
    let result = wait_ready(
        &l.engine,
        &mut l.process,
        &l.endpoint,
        Duration::from_millis(800),
    )
    .await;
    assert_eq!(result, Err(NotReady::Timeout));
    stop_and_confirm_gone(l.process).await;
}
