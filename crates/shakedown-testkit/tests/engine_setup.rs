//! Setup steps around an engine launch: model files are hard-linked (not copied)
//! into the engine's private store, and setup requests go out in order and must
//! all succeed.
#![cfg(unix)]
// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::os::unix::fs::MetadataExt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use serde_json::{Value, json};
use shakedown::engines::{
    Endpoint, Protocol, Setup, SetupRequest, apply_links, run_setup_requests,
};

type Seen = Arc<Mutex<Vec<(String, Value)>>>;

async fn start(fail_on: &'static str) -> (String, Seen) {
    let seen: Seen = Arc::default();
    let app = Router::new()
        .route(
            "/api/create",
            post(
                move |State(seen): State<Seen>, Json(body): Json<Value>| async move {
                    seen.lock().unwrap().push(("/api/create".to_owned(), body));
                    if fail_on == "/api/create" {
                        return (StatusCode::BAD_REQUEST, "bad file".to_owned());
                    }
                    (StatusCode::OK, "{}".to_owned())
                },
            ),
        )
        .route(
            "/api/generate",
            post(
                move |State(seen): State<Seen>, Json(body): Json<Value>| async move {
                    seen.lock()
                        .unwrap()
                        .push(("/api/generate".to_owned(), body));
                    (StatusCode::OK, "{}".to_owned())
                },
            ),
        )
        .with_state(Arc::clone(&seen));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (url, seen)
}

fn endpoint(url: &str) -> Endpoint {
    Endpoint {
        base_url: url.to_owned(),
        model: "m".to_owned(),
        protocol: Protocol::OpenAi,
        health_path: "/health".to_owned(),
        tokenize_path: None,
        extra_body: None,
        keeps_prompt_cache: true,
        supports_cache_prompt: false,
    }
}

fn setup() -> Setup {
    Setup {
        links: Vec::new(),
        requests: vec![
            SetupRequest {
                path: "/api/create".to_owned(),
                body: json!({"model": "m"}),
            },
            SetupRequest {
                path: "/api/generate".to_owned(),
                body: json!({"model": "m", "keep_alive": "30m"}),
            },
        ],
    }
}

#[test]
fn model_files_are_hard_linked_not_copied() {
    let dir = std::env::temp_dir().join(format!("shakedown-links-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.gguf");
    std::fs::write(&model, vec![1u8; 4096]).unwrap();
    let link = dir.join("run/ollama-models/blobs/sha256-abc");
    let setup = Setup {
        links: vec![(model.clone(), link.clone())],
        requests: Vec::new(),
    };
    apply_links(&setup).unwrap();
    assert_eq!(
        std::fs::metadata(&model).unwrap().ino(),
        std::fs::metadata(&link).unwrap().ino(),
        "same file, so no second copy on disk"
    );
    // A rerun replaces the link instead of failing.
    apply_links(&setup).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn setup_requests_run_in_order_with_their_bodies() {
    let (url, seen) = start("").await;
    run_setup_requests(&setup(), &endpoint(&url), Duration::from_secs(5))
        .await
        .unwrap();
    let seen = seen.lock().unwrap();
    let paths: Vec<_> = seen.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(paths, ["/api/create", "/api/generate"]);
    assert_eq!(seen[1].1["keep_alive"], "30m");
}

#[tokio::test]
async fn a_failed_setup_request_stops_the_sequence_and_says_why() {
    let (url, seen) = start("/api/create").await;
    let err = run_setup_requests(&setup(), &endpoint(&url), Duration::from_secs(5))
        .await
        .unwrap_err();
    assert!(
        err.contains("/api/create") && err.contains("400") && err.contains("bad file"),
        "{err}"
    );
    assert_eq!(
        seen.lock().unwrap().len(),
        1,
        "the model is never loaded after a failed create"
    );
}
