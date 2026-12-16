//! The fake server must behave as configured, or tests built on it prove nothing.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use shakedown_testkit::{FakeConfig, FakeServer, Fault};

async fn start(config: FakeConfig) -> FakeServer {
    FakeServer::start(config).await.unwrap()
}

fn request(stream: bool, max_tokens: usize) -> Value {
    json!({"model": "fake-model", "stream": stream, "max_tokens": max_tokens,
           "messages": [{"role": "user", "content": "three word prompt"}]})
}

/// Streams a chat completion; returns (data events, time to first event, error if cut off).
async fn stream_events(server: &FakeServer, max_tokens: usize) -> (Vec<String>, Duration, bool) {
    let client = reqwest::Client::new();
    let start = Instant::now();
    let resp = client
        .post(format!("{}/v1/chat/completions", server.base_url()))
        .json(&request(true, max_tokens))
        .send()
        .await
        .unwrap();
    let mut body = resp.bytes_stream();
    let (mut buffer, mut events, mut first, mut broken) = (String::new(), vec![], None, false);
    while let Some(chunk) = body.next().await {
        let Ok(chunk) = chunk else {
            broken = true;
            break;
        };
        first.get_or_insert_with(|| start.elapsed());
        buffer.push_str(std::str::from_utf8(&chunk).unwrap());
        while let Some(end) = buffer.find("\n\n") {
            let event: String = buffer.drain(..end + 2).collect();
            events.push(event.trim().trim_start_matches("data: ").to_owned());
        }
    }
    (events, first.unwrap_or_default(), broken)
}

fn content_tokens(events: &[String]) -> Vec<String> {
    events
        .iter()
        .filter(|e| *e != "[DONE]")
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter_map(|v| {
            v["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

#[tokio::test]
async fn slow_start_reports_loading_then_ready() {
    let server = start(FakeConfig {
        startup_delay: Duration::from_millis(300),
        ..Default::default()
    })
    .await;
    let url = format!("{}/health", server.base_url());
    assert_eq!(reqwest::get(&url).await.unwrap().status(), 503);
    tokio::time::sleep(Duration::from_millis(350)).await;
    assert_eq!(reqwest::get(&url).await.unwrap().status(), 200);
}

#[tokio::test]
async fn streams_at_the_configured_rate_and_chunk_size() {
    let config = FakeConfig {
        ttft: Duration::from_millis(100),
        tokens_per_s: 100.0,
        chunk_tokens: 3,
        ..Default::default()
    };
    let server = start(config).await;
    let start = Instant::now();
    let (events, ttft, broken) = stream_events(&server, 30).await;
    let total = start.elapsed();
    assert!(!broken);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks = content_tokens(&events);
    assert_eq!(chunks.len(), 10, "30 tokens in chunks of 3");
    // The first token is four words (it answers the sanity questions); the other 29 are one each.
    assert_eq!(chunks.concat().split_whitespace().count(), 33);
    assert!(ttft >= Duration::from_millis(100), "ttft {ttft:?}");
    // 100ms to first token, then 29 more at 10ms each; allow scheduler slack.
    assert!(
        total >= Duration::from_millis(380) && total < Duration::from_secs(3),
        "{total:?}"
    );
    let usage: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(usage["usage"]["completion_tokens"], 30);
    assert_eq!(usage["usage"]["prompt_tokens"], 3);
}

#[tokio::test]
async fn non_streaming_returns_whole_message() {
    let server = start(FakeConfig::default()).await;
    let resp: Value = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", server.base_url()))
        .json(&request(false, 5))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        resp["choices"][0]["message"]["content"],
        "Paris 12 blue H2O tok1 tok2 tok3 tok4 "
    );
    assert_eq!(resp["usage"]["completion_tokens"], 5);
}

#[tokio::test]
async fn oom_fault_returns_a_server_error() {
    let server = start(FakeConfig {
        fault: Fault::OutOfMemory,
        ..Default::default()
    })
    .await;
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", server.base_url()))
        .json(&request(true, 5))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 500);
    let body: Value = resp.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("out of memory")
    );
}

#[tokio::test]
async fn crash_fault_cuts_the_stream_and_stops_the_server() {
    let server = start(FakeConfig {
        fault: Fault::Crash { after_tokens: 4 },
        ..Default::default()
    })
    .await;
    let (events, _, broken) = stream_events(&server, 20).await;
    assert!(broken, "stream should end with an error");
    assert_eq!(content_tokens(&events).len(), 4);
    assert!(server.has_crashed());
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        reqwest::get(format!("{}/health", server.base_url()))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn hang_fault_keeps_the_connection_open_without_tokens() {
    let server = start(FakeConfig {
        fault: Fault::Hang { after_tokens: 2 },
        ..Default::default()
    })
    .await;
    let result = tokio::time::timeout(Duration::from_millis(500), stream_events(&server, 20)).await;
    assert!(result.is_err(), "a hung stream must not finish");
    server.stop().await;
}

#[tokio::test]
async fn garbage_fault_sends_nonsense() {
    let server = start(FakeConfig {
        fault: Fault::Garbage,
        ..Default::default()
    })
    .await;
    let (events, _, _) = stream_events(&server, 5).await;
    let text = content_tokens(&events).concat();
    assert!(
        text.contains('\u{fffd}') && !text.contains("tok"),
        "{text:?}"
    );
}

#[tokio::test]
async fn lists_its_model() {
    let server = start(FakeConfig::default()).await;
    let models: Value = reqwest::get(format!("{}/v1/models", server.base_url()))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"][0]["id"], shakedown_testkit::FAKE_MODEL);
}

#[tokio::test]
async fn tokenize_counts_words_like_completions_do() {
    let server = start(FakeConfig::default()).await;
    let reply: Value = reqwest::Client::new()
        .post(format!("{}/tokenize", server.base_url()))
        .json(&serde_json::json!({"content": "one two  three\nfour"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reply["tokens"].as_array().unwrap().len(), 4);
}
