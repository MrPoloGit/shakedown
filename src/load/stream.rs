//! One streaming completion request against an OpenAI-compatible endpoint,
//! timed with a monotonic clock from send to each chunk.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use thiserror::Error;

use crate::engines::{Endpoint, Protocol};

/// Errors from one request.
#[derive(Debug, Error)]
pub enum StreamError {
    /// Couldn't connect or the connection broke.
    #[error("request failed: {0}")]
    Http(#[from] reqwest::Error),
    /// The engine answered with an error.
    #[error("engine answered {status}: {message}")]
    Server {
        /// HTTP status.
        status: u16,
        /// Error message from the body.
        message: String,
    },
    /// Nothing arrived for too long.
    #[error("no data for {0:?}")]
    Stalled(Duration),
    /// The stream ended without a finish.
    #[error("stream ended early after {0} chunks")]
    Truncated(usize),
    /// The engine reused a cached prompt, so its prompt speed would be wrong.
    #[error(
        "the engine served {cached} of {prompt} prompt tokens from its cache, so prompt speed \
         would be wrong; turn its prompt cache off"
    )]
    PromptCached {
        /// Tokens served from the cache.
        cached: u32,
        /// Prompt length.
        prompt: u32,
    },
}

impl StreamError {
    /// True when the engine said it ran out of memory.
    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, StreamError::Server { message, .. }
            if message.to_lowercase().contains("out of memory")
                || message.to_lowercase().contains("failed to allocate")
                || message.to_lowercase().contains("requires more system memory"))
    }
}

/// A completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// Prompt text.
    pub prompt: String,
    /// Tokens to generate.
    pub max_tokens: u32,
}

/// Timing and counts from one streamed request.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamResult {
    /// Each content chunk: time since send, and its text.
    pub chunks: Vec<(Duration, String)>,
    /// Time from send to end of stream.
    pub total: Duration,
    /// Prompt tokens the engine reported.
    pub prompt_tokens: Option<u32>,
    /// Generated tokens the engine reported.
    pub completion_tokens: Option<u32>,
    /// Prompt tokens the engine said it served from a cache, if it says.
    pub cached_tokens: Option<u32>,
}

impl StreamResult {
    /// Fails when most of the prompt came from the engine's cache.
    pub fn ensure_uncached(&self) -> Result<(), StreamError> {
        match (self.cached_tokens, self.prompt_tokens) {
            (Some(cached), Some(prompt)) if cached.saturating_mul(2) > prompt => {
                Err(StreamError::PromptCached { cached, prompt })
            }
            _ => Ok(()),
        }
    }

    /// All generated text.
    pub fn text(&self) -> String {
        self.chunks.iter().map(|(_, t)| t.as_str()).collect()
    }
}

/// Request body: raw completion, fixed length (`ignore_eos`). `cache_prompt`
/// is false for every normal measurement, so repeats are comparable; the
/// prefix-cache test sets it true to observe the engine's own cache.
pub fn body(endpoint: &Endpoint, request: &Request, cache_prompt: bool) -> Value {
    let mut body = match endpoint.protocol {
        Protocol::OpenAi => {
            let mut body = json!({
                "model": endpoint.model,
                "prompt": request.prompt,
                "max_tokens": request.max_tokens,
                "temperature": 0,
                "stream": true,
                "stream_options": {"include_usage": true},
                "ignore_eos": true,
            });
            if endpoint.supports_cache_prompt
                && let Some(map) = body.as_object_mut()
            {
                map.insert("cache_prompt".to_owned(), json!(cache_prompt));
            }
            body
        }
        // `raw` keeps Ollama from wrapping the prompt in the chat template.
        Protocol::OllamaGenerate => json!({
            "model": endpoint.model,
            "prompt": request.prompt,
            "raw": true,
            "stream": true,
            "options": {"num_predict": request.max_tokens, "temperature": 0},
        }),
        // No raw/completions endpoint is documented, so the prompt goes in as one
        // chat message (see `Protocol::MagnitudeChat`'s doc comment).
        Protocol::MagnitudeChat => json!({
            "model": endpoint.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": 0,
            "stream": true,
            "stream_options": {"include_usage": true},
        }),
        // Same shape as `MagnitudeChat`'s chat body; the path differs (see
        // `completions_path`). `extra_body` is how an engine that defaults to
        // reasoning (Strata) turns it off, same as Magnitude does.
        Protocol::OpenAiChat => json!({
            "model": endpoint.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": 0,
            "stream": true,
            "stream_options": {"include_usage": true},
        }),
    };
    if let (Some(Value::Object(extra)), Some(map)) = (&endpoint.extra_body, body.as_object_mut()) {
        map.extend(extra.clone());
    }
    body
}

/// The completions path for the endpoint's protocol.
fn completions_path(endpoint: &Endpoint) -> &'static str {
    match endpoint.protocol {
        Protocol::OpenAi => "/v1/completions",
        Protocol::OllamaGenerate => "/api/generate",
        Protocol::MagnitudeChat => "/inference/v1/chat/completions",
        Protocol::OpenAiChat => "/v1/chat/completions",
    }
}

/// Sends one request and collects chunk timings. `stall` bounds the wait
/// for each chunk. Always asks the engine not to cache the prompt; see
/// `stream_once_with_cache` for the prefix-cache test that needs it on.
pub async fn stream_once(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    request: &Request,
    stall: Duration,
) -> Result<StreamResult, StreamError> {
    stream_once_with_cache(client, endpoint, request, stall, false).await
}

/// Like `stream_once`, but lets the caller choose whether the engine may use
/// its prompt cache. Only meaningful for the prefix-cache test: every other
/// measurement must leave the cache off.
pub async fn stream_once_with_cache(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    request: &Request,
    stall: Duration,
    cache_prompt: bool,
) -> Result<StreamResult, StreamError> {
    let start = Instant::now();
    let send = client
        .post(format!(
            "{}{}",
            endpoint.base_url,
            completions_path(endpoint)
        ))
        .json(&body(endpoint, request, cache_prompt))
        .send();
    let response = tokio::time::timeout(stall, send)
        .await
        .map_err(|_| StreamError::Stalled(stall))??;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(StreamError::Server {
            status: status.as_u16(),
            message: error_message(&text),
        });
    }
    let mut parser = StreamParser::new(endpoint.protocol);
    let mut result = StreamResult {
        chunks: Vec::new(),
        total: Duration::ZERO,
        prompt_tokens: None,
        completion_tokens: None,
        cached_tokens: None,
    };
    let mut body = response.bytes_stream();
    let mut done = false;
    while !done {
        let next = tokio::time::timeout(stall, body.next())
            .await
            .map_err(|_| StreamError::Stalled(stall))?;
        let Some(bytes) = next else { break };
        let bytes = bytes?;
        let at = start.elapsed();
        for event in parser.push(&String::from_utf8_lossy(&bytes)) {
            done |= apply_event(endpoint.protocol, &event, at, &mut result)?;
        }
    }
    result.total = start.elapsed();
    if !done {
        return Err(StreamError::Truncated(result.chunks.len()));
    }
    Ok(result)
}

/// Applies one event's JSON payload. Returns true when the stream is complete.
fn apply_event(
    protocol: Protocol,
    data: &str,
    at: Duration,
    result: &mut StreamResult,
) -> Result<bool, StreamError> {
    match protocol {
        Protocol::OpenAi => apply_openai_event(data, at, result),
        Protocol::OllamaGenerate => apply_ollama_event(data, at, result),
        Protocol::MagnitudeChat => apply_openai_chat_event(data, at, result),
        Protocol::OpenAiChat => apply_openai_chat_event(data, at, result),
    }
}

/// One line of Ollama's `/api/generate` stream. The last has `done: true` and the counts.
fn apply_ollama_event(
    data: &str,
    at: Duration,
    result: &mut StreamResult,
) -> Result<bool, StreamError> {
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return Ok(false);
    };
    if let Some(error) = value["error"].as_str() {
        return Err(StreamError::Server {
            status: 500,
            message: error.to_owned(),
        });
    }
    if let Some(text) = value["response"].as_str().filter(|t| !t.is_empty()) {
        result.chunks.push((at, text.to_owned()));
    }
    if value["done"].as_bool() != Some(true) {
        return Ok(false);
    }
    result.prompt_tokens = value["prompt_eval_count"].as_u64().map(|n| n as u32);
    result.completion_tokens = value["eval_count"].as_u64().map(|n| n as u32);
    result.cached_tokens = value["prompt_eval_cached_count"].as_u64().map(|n| n as u32);
    Ok(true)
}

/// One data payload of an OpenAI-style stream. `[DONE]` ends it.
fn apply_openai_event(
    data: &str,
    at: Duration,
    result: &mut StreamResult,
) -> Result<bool, StreamError> {
    if data == "[DONE]" {
        return Ok(true);
    }
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return Ok(false);
    };
    if let Some(error) = value.get("error") {
        return Err(StreamError::Server {
            status: 500,
            message: error["message"].as_str().unwrap_or("unknown").to_owned(),
        });
    }
    if let Some(text) = value["choices"][0]["text"]
        .as_str()
        .filter(|t| !t.is_empty())
    {
        result.chunks.push((at, text.to_owned()));
    }
    let usage = &value["usage"];
    if let Some(n) = usage["prompt_tokens"].as_u64() {
        result.prompt_tokens = Some(n as u32);
    }
    if let Some(n) = usage["completion_tokens"].as_u64() {
        result.completion_tokens = Some(n as u32);
    }
    if let Some(n) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        result.cached_tokens = Some(n as u32);
    }
    Ok(false)
}

/// Like `apply_openai_event`, but for the chat-completions SSE shape: text is in
/// `choices[0].delta.content`, not `choices[0].text`. `usage` is the same either way.
fn apply_openai_chat_event(
    data: &str,
    at: Duration,
    result: &mut StreamResult,
) -> Result<bool, StreamError> {
    if data == "[DONE]" {
        return Ok(true);
    }
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return Ok(false);
    };
    if let Some(error) = value.get("error") {
        return Err(StreamError::Server {
            status: 500,
            message: error["message"].as_str().unwrap_or("unknown").to_owned(),
        });
    }
    if let Some(text) = value["choices"][0]["delta"]["content"]
        .as_str()
        .filter(|t| !t.is_empty())
    {
        result.chunks.push((at, text.to_owned()));
    }
    let usage = &value["usage"];
    if let Some(n) = usage["prompt_tokens"].as_u64() {
        result.prompt_tokens = Some(n as u32);
    }
    if let Some(n) = usage["completion_tokens"].as_u64() {
        result.completion_tokens = Some(n as u32);
    }
    if let Some(n) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        result.cached_tokens = Some(n as u32);
    }
    Ok(false)
}

fn error_message(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| body.chars().take(300).collect())
}

/// Splits a byte stream into SSE `data:` payloads, across chunk boundaries.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: String,
}

impl SseParser {
    /// Adds text; returns complete events' data.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        // Normalise the whole buffer: a CRLF can be split across two chunks.
        if self.buffer.contains("\r\n") {
            self.buffer = self.buffer.replace("\r\n", "\n");
        }
        let mut out = Vec::new();
        while let Some(end) = self.buffer.find("\n\n") {
            let event: String = self.buffer.drain(..end + 2).collect();
            let data: Vec<&str> = event
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(str::trim_start)
                .collect();
            if !data.is_empty() {
                out.push(data.join("\n"));
            }
        }
        out
    }
}

/// Splits a response body into events for either protocol.
#[derive(Debug)]
pub enum StreamParser {
    /// Server-sent events.
    Sse(SseParser),
    /// One JSON object per line.
    Lines(String),
}

impl StreamParser {
    /// A parser for the protocol's stream format.
    pub fn new(protocol: Protocol) -> Self {
        match protocol {
            Protocol::OpenAi | Protocol::MagnitudeChat | Protocol::OpenAiChat => {
                StreamParser::Sse(SseParser::default())
            }
            Protocol::OllamaGenerate => StreamParser::Lines(String::new()),
        }
    }

    /// Adds text; returns the payloads of complete events.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        match self {
            StreamParser::Sse(parser) => parser.push(text),
            StreamParser::Lines(buffer) => {
                buffer.push_str(text);
                let mut out = Vec::new();
                while let Some(end) = buffer.find('\n') {
                    let line: String = buffer.drain(..=end).collect();
                    let line = line.trim();
                    if !line.is_empty() {
                        out.push(line.to_owned());
                    }
                }
                out
            }
        }
    }
}

/// Counts tokens with the engine's own tokenizer. Engines without a tokenizer
/// endpoint report the prompt length in `usage`, so a one-token completion counts it.
pub async fn count_tokens(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    text: &str,
) -> Result<Option<u32>, StreamError> {
    let Some(path) = &endpoint.tokenize_path else {
        return count_from_usage(client, endpoint, text).await;
    };
    let response = client
        .post(format!("{}{path}", endpoint.base_url))
        .json(&json!({"content": text}))
        .timeout(Duration::from_secs(30))
        .send()
        .await?;
    if !response.status().is_success() {
        return Ok(None);
    }
    let value: Value = response.json().await?;
    Ok(value["tokens"].as_array().map(|t| t.len() as u32))
}

/// Costs a prefill of the whole prompt, so callers keep it to a few calls.
async fn count_from_usage(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    text: &str,
) -> Result<Option<u32>, StreamError> {
    let (body, field) = match endpoint.protocol {
        Protocol::OpenAi => (
            json!({"model": endpoint.model, "prompt": text, "max_tokens": 1, "temperature": 0}),
            "/usage/prompt_tokens",
        ),
        Protocol::OllamaGenerate => (
            json!({
                "model": endpoint.model, "prompt": text, "raw": true, "stream": false,
                "options": {"num_predict": 1, "temperature": 0},
            }),
            "/prompt_eval_count",
        ),
        Protocol::MagnitudeChat => (
            json!({
                "model": endpoint.model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 1,
                "temperature": 0,
            }),
            "/usage/prompt_tokens",
        ),
        Protocol::OpenAiChat => (
            json!({
                "model": endpoint.model,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 1,
                "temperature": 0,
            }),
            "/usage/prompt_tokens",
        ),
    };
    let response = client
        .post(format!(
            "{}{}",
            endpoint.base_url,
            completions_path(endpoint)
        ))
        .json(&body)
        .timeout(Duration::from_secs(600))
        .send()
        .await?;
    if !response.status().is_success() {
        return Ok(None);
    }
    let value: Value = response.json().await?;
    Ok(value
        .pointer(field)
        .and_then(Value::as_u64)
        .map(|n| n as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn openai_endpoint(supports_cache_prompt: bool) -> Endpoint {
        Endpoint {
            base_url: "http://127.0.0.1:1".to_owned(),
            model: "m".to_owned(),
            protocol: Protocol::OpenAi,
            health_path: "/health".to_owned(),
            tokenize_path: None,
            extra_body: None,
            keeps_prompt_cache: false,
            supports_cache_prompt,
        }
    }

    #[test]
    fn cache_prompt_is_only_sent_to_engines_that_support_it() {
        let request = Request {
            prompt: "hi".to_owned(),
            max_tokens: 8,
        };
        let sent = body(&openai_endpoint(true), &request, true);
        assert_eq!(sent["cache_prompt"], true);

        let sent = body(&openai_endpoint(false), &request, true);
        assert!(
            sent.get("cache_prompt").is_none(),
            "an engine that never documented this field shouldn't receive it: {sent}"
        );
    }

    #[test]
    fn sse_events_survive_arbitrary_splits() {
        let stream = "data: {\"a\":1}\n\ndata: {\"a\":2}\r\n\r\ndata: [DONE]\n\n";
        for split in 0..stream.len() {
            let mut parser = SseParser::default();
            let mut events = parser.push(&stream[..split]);
            events.extend(parser.push(&stream[split..]));
            assert_eq!(
                events,
                ["{\"a\":1}", "{\"a\":2}", "[DONE]"],
                "split at {split}"
            );
        }
    }

    #[test]
    fn usage_and_errors_are_read_from_events() {
        let mut result = StreamResult {
            chunks: vec![],
            total: Duration::ZERO,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
        };
        let at = Duration::from_millis(5);
        apply_event(
            Protocol::OpenAi,
            r#"{"choices":[{"text":"hi"}]}"#,
            at,
            &mut result,
        )
        .unwrap();
        apply_event(
            Protocol::OpenAi,
            r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1}}"#,
            at,
            &mut result,
        )
        .unwrap();
        assert_eq!(result.text(), "hi");
        assert_eq!(
            (result.prompt_tokens, result.completion_tokens),
            (Some(7), Some(1))
        );
        let err = apply_event(
            Protocol::OpenAi,
            r#"{"error":{"message":"out of memory"}}"#,
            at,
            &mut result,
        )
        .unwrap_err();
        assert!(err.is_out_of_memory());
    }

    #[test]
    fn a_mostly_cached_prompt_is_rejected() {
        let mut result = StreamResult {
            chunks: vec![],
            total: Duration::ZERO,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
        };
        let at = Duration::ZERO;
        assert!(result.ensure_uncached().is_ok(), "unknown counts pass");
        let usage = |cached| {
            format!(
                r#"{{"choices":[],"usage":{{"prompt_tokens":2048,"completion_tokens":1,
                "prompt_tokens_details":{{"cached_tokens":{cached}}}}}}}"#
            )
        };
        apply_event(Protocol::OpenAi, &usage(18), at, &mut result).unwrap();
        assert!(
            result.ensure_uncached().is_ok(),
            "a few cached tokens are fine"
        );
        apply_event(Protocol::OpenAi, &usage(2000), at, &mut result).unwrap();
        let err = result.ensure_uncached().unwrap_err();
        assert!(
            matches!(err, StreamError::PromptCached { cached: 2000, .. }),
            "{err}"
        );
    }

    const OLLAMA_STREAM: &str =
        include_str!("../../testdata/ollama/v0.40.22/generate-raw-stream.ndjson");

    fn empty_result() -> StreamResult {
        StreamResult {
            chunks: vec![],
            total: Duration::ZERO,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
        }
    }

    #[test]
    fn a_real_ollama_stream_gives_text_counts_and_the_cache_figure() {
        let mut parser = StreamParser::new(Protocol::OllamaGenerate);
        let mut result = empty_result();
        let mut done = false;
        for event in parser.push(OLLAMA_STREAM) {
            done |= apply_event(
                Protocol::OllamaGenerate,
                &event,
                Duration::ZERO,
                &mut result,
            )
            .unwrap();
        }
        assert!(done);
        assert_eq!(result.text(), " Paris\n\nQuestion: What is");
        assert_eq!(result.chunks.len(), 6, "the empty final line adds no chunk");
        assert_eq!(
            (
                result.prompt_tokens,
                result.completion_tokens,
                result.cached_tokens
            ),
            (Some(11), Some(6), Some(10))
        );
    }

    #[test]
    fn ollama_lines_survive_arbitrary_splits() {
        for cut in [1, 7, 40, 100, OLLAMA_STREAM.len() - 3] {
            let mut parser = StreamParser::new(Protocol::OllamaGenerate);
            let (a, b) = OLLAMA_STREAM.split_at(cut);
            let mut events = parser.push(a);
            events.extend(parser.push(b));
            assert_eq!(events.len(), 7, "cut at {cut}");
        }
    }

    #[test]
    fn ollama_errors_and_the_raw_request_body() {
        let mut result = empty_result();
        let err = apply_event(
            Protocol::OllamaGenerate,
            r#"{"error":"model requires more system memory (30.1 GiB) than is available"}"#,
            Duration::ZERO,
            &mut result,
        )
        .unwrap_err();
        assert!(err.is_out_of_memory(), "{err}");
        let endpoint = Endpoint {
            base_url: "http://127.0.0.1:1".to_owned(),
            model: "shakedown-ab".to_owned(),
            protocol: Protocol::OllamaGenerate,
            health_path: "/api/version".to_owned(),
            tokenize_path: None,
            extra_body: None,
            keeps_prompt_cache: true,
            supports_cache_prompt: false,
        };
        let sent = body(
            &endpoint,
            &Request {
                prompt: "hi".to_owned(),
                max_tokens: 9,
            },
            false,
        );
        assert_eq!(sent["raw"], true, "no chat template around the prompt");
        assert_eq!(sent["options"]["num_predict"], 9);
        assert_eq!(sent["stream"], true);
    }
}
