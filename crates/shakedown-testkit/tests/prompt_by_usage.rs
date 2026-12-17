//! Engines without a `/tokenize` endpoint (MLX) still get prompts of an exact
//! length, counted from the `usage` the engine reports, and their extra request
//! fields reach the server.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use serde_json::json;
use shakedown::engines::{Endpoint, Protocol};
use shakedown::load::prompt;
use shakedown::load::stream::{Request, body};
use shakedown_testkit::{FakeConfig, FakeServer};

fn endpoint(server: &FakeServer, extra_body: Option<serde_json::Value>) -> Endpoint {
    Endpoint {
        base_url: server.base_url(),
        model: "default_model".to_owned(),
        protocol: Protocol::OpenAi,
        health_path: "/health".to_owned(),
        tokenize_path: None,
        extra_body,
        keeps_prompt_cache: false,
        supports_cache_prompt: false,
    }
}

#[tokio::test]
async fn prompt_length_comes_from_usage_when_there_is_no_tokenizer() {
    let server = FakeServer::start(FakeConfig::default()).await.unwrap();
    let client = reqwest::Client::new();
    for target in [64, 300, 1000, 2048] {
        let built = prompt::build(&client, &endpoint(&server, None), 7, target)
            .await
            .unwrap();
        assert_eq!(built.tokens, Some(target), "target {target}");
    }
}

#[test]
fn extra_fields_are_added_to_every_request_body() {
    let server_less = Endpoint {
        base_url: "http://127.0.0.1:1".to_owned(),
        model: "default_model".to_owned(),
        protocol: Protocol::OpenAi,
        health_path: "/health".to_owned(),
        tokenize_path: None,
        extra_body: Some(json!({"logit_bias": {"151645": -100}})),
        keeps_prompt_cache: false,
        supports_cache_prompt: false,
    };
    let request = Request {
        prompt: "hi".to_owned(),
        max_tokens: 8,
    };
    let sent = body(&server_less, &request, false);
    assert_eq!(sent["logit_bias"]["151645"], -100);
    assert_eq!(sent["model"], "default_model");
    assert_eq!(sent["max_tokens"], 8);

    let plain = Endpoint {
        extra_body: None,
        ..server_less
    };
    assert!(body(&plain, &request, false).get("logit_bias").is_none());
}

#[tokio::test]
async fn an_engine_that_keeps_a_prompt_cache_never_sees_the_measured_text_early() {
    let server = FakeServer::start(FakeConfig::default()).await.unwrap();
    let client = reqwest::Client::new();
    let mut endpoint = endpoint(&server, None);
    endpoint.keeps_prompt_cache = true;
    let before = server.requests();
    let built = prompt::build(&client, &endpoint, 11, 2048).await.unwrap();
    // The only request is the short sample from another seed.
    assert_eq!(server.requests() - before, 1);
    assert_eq!(
        built.tokens, None,
        "the exact count comes from the measured request"
    );
    let words = built.text.split_whitespace().count();
    assert!(
        words.abs_diff(2048) <= 2048 / 20,
        "{words} words for 2048 tokens"
    );
}

#[tokio::test]
async fn a_workloads_prompt_size_is_learned_once_and_reused_for_other_seeds() {
    let server = FakeServer::start(FakeConfig::default()).await.unwrap();
    let client = reqwest::Client::new();
    let endpoint = endpoint(&server, None);
    let first = prompt::build(&client, &endpoint, 1, 1500).await.unwrap();
    let after_first = server.requests();
    assert!(
        after_first > 0,
        "the first prompt is sized against the engine"
    );
    for seed in 2..8 {
        let next = prompt::build(&client, &endpoint, seed, 1500).await.unwrap();
        assert_ne!(next.text, first.text, "a different prompt for each seed");
        let words = next.text.split_whitespace().count();
        assert!(words.abs_diff(1500) <= 3, "{words} words");
    }
    assert_eq!(
        server.requests(),
        after_first,
        "later prompts cost no requests"
    );
}
