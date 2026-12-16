//! Test helpers. The main one is a fake OpenAI-compatible engine server whose
//! speed, chunking and failures are set per test, so adapters and the load
//! generator can be checked without a GPU or a model. [`FileServer`] stands in
//! for download hosts.

mod files;

pub use files::FileServer;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

/// Model ID the fake server reports.
pub const FAKE_MODEL: &str = "fake-model";

/// What should go wrong, if anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fault {
    /// Behave.
    #[default]
    None,
    /// Drop the connection after this many tokens and stop serving.
    Crash {
        /// Tokens sent before the crash.
        after_tokens: usize,
    },
    /// Stop sending after this many tokens but keep the connection open.
    Hang {
        /// Tokens sent before hanging.
        after_tokens: usize,
    },
    /// Reject completions with an out-of-memory error like llama.cpp's.
    OutOfMemory,
    /// Stream normally but send nonsense text.
    Garbage,
}

/// Fake server behaviour.
#[derive(Debug, Clone)]
pub struct FakeConfig {
    /// `/health` answers 503 until this long after start.
    pub startup_delay: Duration,
    /// Delay before the first token.
    pub ttft: Duration,
    /// Generation speed per request.
    pub tokens_per_s: f64,
    /// Tokens per streamed chunk; more than 1 mimics speculative decoding.
    pub chunk_tokens: usize,
    /// Tokens generated when the request has no `max_tokens`.
    pub default_max_tokens: usize,
    /// Fault to inject.
    pub fault: Fault,
    /// On `Crash`, exit the whole process (used by the `fake-engine` binary).
    pub exit_process_on_crash: bool,
}

impl Default for FakeConfig {
    fn default() -> Self {
        FakeConfig {
            startup_delay: Duration::ZERO,
            ttft: Duration::from_millis(20),
            tokens_per_s: 200.0,
            chunk_tokens: 1,
            default_max_tokens: 16,
            fault: Fault::None,
            exit_process_on_crash: false,
        }
    }
}

struct Shared {
    config: FakeConfig,
    started: Instant,
    crash: watch::Sender<bool>,
    completions: std::sync::atomic::AtomicUsize,
}

/// A running fake server. Stops when dropped.
pub struct FakeServer {
    shared: Arc<Shared>,
    addr: SocketAddr,
    crashed: watch::Receiver<bool>,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeServer {
    /// Starts a server on a free localhost port.
    pub async fn start(config: FakeConfig) -> std::io::Result<FakeServer> {
        FakeServer::start_on(config, SocketAddr::from(([127, 0, 0, 1], 0))).await
    }

    /// Starts a server on the given address.
    pub async fn start_on(config: FakeConfig, addr: SocketAddr) -> std::io::Result<FakeServer> {
        let listener = tokio::net::TcpListener::bind(addr).await?;
        let addr = listener.local_addr()?;
        let (crash, crashed) = watch::channel(false);
        let shared = Arc::new(Shared {
            config,
            started: Instant::now(),
            crash,
            completions: std::sync::atomic::AtomicUsize::new(0),
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let mut crash_rx = crashed.clone();
        let shutdown = async move {
            tokio::select! {
                _ = stopped => {}
                _ = crash_rx.wait_for(|c| *c) => {}
            }
        };
        let served = Arc::clone(&shared);
        let task = tokio::spawn(async move {
            // Serve errors only happen on accept failures; tests notice via requests.
            let _ = axum::serve(listener, router(served))
                .with_graceful_shutdown(shutdown)
                .await;
        });
        Ok(FakeServer {
            shared,
            addr,
            crashed,
            stop: Some(stop),
            task,
        })
    }

    /// Address the server listens on.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Base URL, e.g. `http://127.0.0.1:54321`.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Completion requests received so far.
    pub fn requests(&self) -> usize {
        self.shared
            .completions
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// True once a `Crash` fault has fired.
    pub fn has_crashed(&self) -> bool {
        *self.crashed.borrow()
    }

    /// Stops the server. Open connections (e.g. a hung stream) get one second
    /// to finish before the server is aborted.
    pub async fn stop(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if tokio::time::timeout(Duration::from_secs(1), &mut self.task)
            .await
            .is_err()
        {
            self.task.abort();
        }
    }
}

impl Drop for FakeServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn router(shared: Arc<Shared>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completion))
        .route("/tokenize", post(tokenize))
        .with_state(shared)
}

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    content: String,
}

/// llama.cpp's `/tokenize`: one fake token per whitespace-separated word,
/// matching how completions count prompt tokens.
async fn tokenize(body: axum::Json<TokenizeRequest>) -> Response {
    let tokens: Vec<usize> = (0..body.content.split_whitespace().count()).collect();
    axum::Json(json!({"tokens": tokens})).into_response()
}

async fn health(State(shared): State<Arc<Shared>>) -> Response {
    if shared.started.elapsed() < shared.config.startup_delay {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"status": "loading"})),
        )
            .into_response();
    }
    axum::Json(json!({"status": "ok"})).into_response()
}

async fn models() -> Response {
    axum::Json(json!({"object": "list", "data": [{"id": FAKE_MODEL, "object": "model"}]}))
        .into_response()
}

#[derive(Debug, Default, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    stream: bool,
    max_tokens: Option<usize>,
    #[serde(default)]
    messages: Vec<Value>,
    #[serde(default)]
    prompt: Option<String>,
}

impl CompletionRequest {
    fn prompt_tokens(&self) -> usize {
        let text: String = match &self.prompt {
            Some(prompt) => prompt.clone(),
            None => self
                .messages
                .iter()
                .filter_map(|m| m["content"].as_str())
                .collect(),
        };
        text.split_whitespace().count()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Api {
    Chat,
    Completion,
}

async fn chat(state: State<Arc<Shared>>, body: axum::Json<CompletionRequest>) -> Response {
    respond(state.0, body.0, Api::Chat).await
}

async fn completion(state: State<Arc<Shared>>, body: axum::Json<CompletionRequest>) -> Response {
    respond(state.0, body.0, Api::Completion).await
}

async fn respond(shared: Arc<Shared>, req: CompletionRequest, api: Api) -> Response {
    shared
        .completions
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if shared.started.elapsed() < shared.config.startup_delay {
        let body = json!({"error": {"message": "Loading model", "type": "unavailable_error"}});
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response();
    }
    if shared.config.fault == Fault::OutOfMemory {
        let message = "failed to allocate buffer for KV cache: out of memory";
        let body = json!({"error": {"code": 500, "message": message, "type": "server_error"}});
        return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(body)).into_response();
    }
    let max_tokens = req.max_tokens.unwrap_or(shared.config.default_max_tokens);
    if req.stream {
        stream_response(shared, req.prompt_tokens(), max_tokens, api)
    } else {
        whole_response(shared, req.prompt_tokens(), max_tokens, api).await
    }
}

/// The first token answers every easy sanity question correctly, as a working model would.
fn token_text(config: &FakeConfig, index: usize) -> String {
    match config.fault {
        Fault::Garbage => ["\u{fffd}", "<unk>", "ĠĠ", "###", "\u{0}"][index % 5].to_owned(),
        _ if index == 0 => "Paris 12 blue H2O ".to_owned(),
        _ => format!("tok{index} "),
    }
}

fn choice(api: Api, text: &str, finish: Option<&str>) -> Value {
    match api {
        Api::Chat => json!({"index": 0, "delta": {"content": text}, "finish_reason": finish}),
        Api::Completion => json!({"index": 0, "text": text, "finish_reason": finish}),
    }
}

fn usage(prompt: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion,
           "total_tokens": prompt + completion})
}

async fn whole_response(shared: Arc<Shared>, prompt: usize, max: usize, api: Api) -> Response {
    let cfg = &shared.config;
    tokio::time::sleep(cfg.ttft + per_token(cfg).mul_f64(max as f64)).await;
    let text: String = (0..max).map(|i| token_text(cfg, i)).collect();
    let choice = match api {
        Api::Chat => json!({"index": 0, "message": {"role": "assistant", "content": text},
                            "finish_reason": "length"}),
        Api::Completion => json!({"index": 0, "text": text, "finish_reason": "length"}),
    };
    axum::Json(
        json!({"id": "fake-1", "object": "chat.completion", "model": FAKE_MODEL,
                      "choices": [choice], "usage": usage(prompt, max)}),
    )
    .into_response()
}

fn per_token(cfg: &FakeConfig) -> Duration {
    Duration::from_secs_f64(1.0 / cfg.tokens_per_s.max(1e-3))
}

fn stream_response(shared: Arc<Shared>, prompt: usize, max: usize, api: Api) -> Response {
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(produce(shared, prompt, max, api, tx));
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

type ChunkSender = mpsc::Sender<Result<Bytes, std::io::Error>>;

async fn produce(shared: Arc<Shared>, prompt: usize, max: usize, api: Api, tx: ChunkSender) {
    let cfg = &shared.config;
    let chunk = cfg.chunk_tokens.max(1);
    let start = tokio::time::Instant::now() + cfg.ttft;
    let mut sent = 0;
    while sent < max {
        if fault_point(cfg.fault).is_some_and(|stop| sent >= stop) {
            return on_fault(&shared, tx).await;
        }
        let n = chunk.min(max - sent);
        // Pace by absolute deadline so chunking doesn't change the average rate.
        let due = start + per_token(cfg).mul_f64((sent + n - 1) as f64);
        tokio::time::sleep_until(due).await;
        let text: String = (sent..sent + n).map(|i| token_text(cfg, i)).collect();
        sent += n;
        let finish = (sent == max).then_some("length");
        let event = json!({"id": "fake-1", "object": "chat.completion.chunk", "model": FAKE_MODEL,
                           "choices": [choice(api, &text, finish)]});
        if send_event(&tx, &event).await.is_err() {
            return;
        }
    }
    let last = json!({"id": "fake-1", "object": "chat.completion.chunk", "model": FAKE_MODEL,
                      "choices": [], "usage": usage(prompt, max)});
    let _ = send_event(&tx, &last).await;
    let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
}

fn fault_point(fault: Fault) -> Option<usize> {
    match fault {
        Fault::Crash { after_tokens } | Fault::Hang { after_tokens } => Some(after_tokens),
        _ => None,
    }
}

async fn on_fault(shared: &Shared, tx: ChunkSender) {
    match shared.config.fault {
        Fault::Crash { .. } => {
            if shared.config.exit_process_on_crash {
                std::process::exit(134);
            }
            // Let the chunks already sent reach the client so the cut point is exact.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let _ = tx
                .send(Err(std::io::Error::other("fake engine crashed")))
                .await;
            let _ = shared.crash.send(true);
        }
        Fault::Hang { .. } => {
            // Hold the sender so the connection stays open with nothing on it.
            std::future::pending::<Infallible>().await;
        }
        _ => {}
    }
}

async fn send_event(tx: &ChunkSender, event: &Value) -> Result<(), ()> {
    let line = format!("data: {event}\n\n");
    tx.send(Ok(Bytes::from(line))).await.map_err(|_| ())
}
