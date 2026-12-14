//! One streaming completion request against an OpenAI-compatible endpoint,
//! timed with a monotonic clock from send to each chunk.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use thiserror::Error;

use crate::engines::Endpoint;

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
}

impl StreamError {
    /// True when the engine said it ran out of memory.
    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, StreamError::Server { message, .. }
            if message.to_lowercase().contains("out of memory")
                || message.to_lowercase().contains("failed to allocate"))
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
}

impl StreamResult {
    /// All generated text.
    pub fn text(&self) -> String {
        self.chunks.iter().map(|(_, t)| t.as_str()).collect()
    }
}

/// Request body: raw completion (no chat template, so prompt length is exact),
/// fixed length (`ignore_eos`) and no prompt cache, so repeats are comparable.
pub fn body(endpoint: &Endpoint, request: &Request) -> Value {
    json!({
        "model": endpoint.model,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "temperature": 0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "ignore_eos": true,
        "cache_prompt": false,
    })
}

/// Sends one request and collects chunk timings. `stall` bounds the wait for
/// each chunk, including the first.
pub async fn stream_once(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    request: &Request,
    stall: Duration,
) -> Result<StreamResult, StreamError> {
    let start = Instant::now();
    let send = client
        .post(format!("{}/v1/completions", endpoint.base_url))
        .json(&body(endpoint, request))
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
    let mut parser = SseParser::default();
    let mut result = StreamResult {
        chunks: Vec::new(),
        total: Duration::ZERO,
        prompt_tokens: None,
        completion_tokens: None,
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
            done |= apply_event(&event, at, &mut result)?;
        }
    }
    result.total = start.elapsed();
    if !done {
        return Err(StreamError::Truncated(result.chunks.len()));
    }
    Ok(result)
}

/// Applies one SSE data payload. Returns true on `[DONE]`.
fn apply_event(data: &str, at: Duration, result: &mut StreamResult) -> Result<bool, StreamError> {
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

/// Counts tokens with the engine's own tokenizer, if it exposes one.
pub async fn count_tokens(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    text: &str,
) -> Result<Option<u32>, StreamError> {
    let Some(path) = &endpoint.tokenize_path else {
        return Ok(None);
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

#[cfg(test)]
mod tests {
    use super::*;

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
        };
        let at = Duration::from_millis(5);
        apply_event(r#"{"choices":[{"text":"hi"}]}"#, at, &mut result).unwrap();
        apply_event(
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
        let err =
            apply_event(r#"{"error":{"message":"out of memory"}}"#, at, &mut result).unwrap_err();
        assert!(err.is_out_of_memory());
    }
}
