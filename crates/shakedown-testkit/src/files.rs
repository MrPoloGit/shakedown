//! A tiny HTTP file server with `Range` support, standing in for Hugging Face
//! and GitHub in download tests. It can cut a response short to test resume.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};

struct Files {
    files: HashMap<String, Vec<u8>>,
    /// Send only this many bytes of the first full response, then drop it.
    cut_first_after: Option<usize>,
    /// Wait this long before answering each request.
    delay: Duration,
    requests: AtomicUsize,
    range_requests: AtomicUsize,
}

/// A running file server. Stops when dropped.
pub struct FileServer {
    addr: SocketAddr,
    files: Arc<Files>,
    task: tokio::task::JoinHandle<()>,
}

impl FileServer {
    /// Serves `files` (URL path → contents) on a free localhost port. With
    /// `cut_first_after`, the first request gets only that many bytes before
    /// the connection breaks.
    pub async fn start(
        files: impl IntoIterator<Item = (String, Vec<u8>)>,
        cut_first_after: Option<usize>,
    ) -> std::io::Result<FileServer> {
        Self::start_slow(files, cut_first_after, Duration::ZERO).await
    }

    /// Like `start`, but every response waits `delay` first (a slow download).
    pub async fn start_slow(
        files: impl IntoIterator<Item = (String, Vec<u8>)>,
        cut_first_after: Option<usize>,
        delay: Duration,
    ) -> std::io::Result<FileServer> {
        let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).await?;
        let addr = listener.local_addr()?;
        let files = Arc::new(Files {
            files: files.into_iter().collect(),
            cut_first_after,
            delay,
            requests: AtomicUsize::new(0),
            range_requests: AtomicUsize::new(0),
        });
        let app = Router::new().fallback(serve).with_state(Arc::clone(&files));
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Ok(FileServer { addr, files, task })
    }

    /// Base URL, e.g. `http://127.0.0.1:54321`.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Requests served so far.
    pub fn requests(&self) -> usize {
        self.files.requests.load(Ordering::SeqCst)
    }

    /// Requests that asked for a byte range.
    pub fn range_requests(&self) -> usize {
        self.files.range_requests.load(Ordering::SeqCst)
    }
}

impl Drop for FileServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn range_start(headers: &HeaderMap) -> Option<usize> {
    let value = headers.get(header::RANGE)?.to_str().ok()?;
    value
        .strip_prefix("bytes=")?
        .strip_suffix('-')?
        .parse()
        .ok()
}

async fn serve(State(files): State<Arc<Files>>, request: Request) -> Response {
    let index = files.requests.fetch_add(1, Ordering::SeqCst);
    tokio::time::sleep(files.delay).await;
    let Some(data) = files.files.get(request.uri().path()) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let start = range_start(request.headers());
    if start.is_some() {
        files.range_requests.fetch_add(1, Ordering::SeqCst);
    }
    let from = start.unwrap_or(0);
    if from > data.len() {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    let body = data[from..].to_vec();
    let status = if start.is_some() {
        StatusCode::PARTIAL_CONTENT
    } else {
        StatusCode::OK
    };
    let length = body.len();
    let stream_body = match files.cut_first_after.filter(|_| index == 0) {
        Some(cut) => {
            let head = Bytes::from(body[..cut.min(length)].to_vec());
            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                Ok(head),
                Err(std::io::Error::other("connection cut by the test")),
            ];
            Body::from_stream(futures_util::stream::iter(chunks))
        }
        None => Body::from(body),
    };
    let mut response = Response::builder()
        .status(status)
        .header(header::CONTENT_LENGTH, length)
        .header(header::ACCEPT_RANGES, "bytes");
    if let Some(from) = start {
        response = response.header(
            header::CONTENT_RANGE,
            format!(
                "bytes {from}-{}/{}",
                data.len().saturating_sub(1),
                data.len()
            ),
        );
    }
    response
        .body(stream_body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
