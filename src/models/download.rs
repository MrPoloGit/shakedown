//! Resumable, checksum-verified HTTP downloads for models and engine builds.
//! Partial data lives in `<dest>.part`; the final name only appears once the
//! size and SHA-256 match, so a file at `dest` is always complete.

use std::path::{Path, PathBuf};
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, RANGE};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::models::ModelSource;

/// Default Hugging Face endpoint; `HF_ENDPOINT` overrides it, as in huggingface_hub.
pub const HF_ENDPOINT: &str = "https://huggingface.co";
/// No data for this long means the connection is dead.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Errors from downloading.
#[derive(Debug, Error)]
pub enum DownloadError {
    /// Network or HTTP failure.
    #[error("downloading {url}: {source}")]
    Http {
        /// URL being fetched.
        url: String,
        /// Underlying error.
        source: reqwest::Error,
    },
    /// The server refused or answered with an error status.
    #[error("downloading {url}: server answered {status}{hint}")]
    Status {
        /// URL being fetched.
        url: String,
        /// HTTP status.
        status: StatusCode,
        /// Extra advice, e.g. about tokens.
        hint: String,
    },
    /// No data arrived for too long.
    #[error("downloading {url}: no data for {}s; will resume on the next try", STALL_TIMEOUT.as_secs())]
    Stalled {
        /// URL being fetched.
        url: String,
    },
    /// The file's size or hash is wrong. The partial file was removed.
    #[error("{file}: {detail}; the download was discarded")]
    Verify {
        /// File name.
        file: String,
        /// What didn't match.
        detail: String,
    },
    /// Local file error.
    #[error("writing {path}: {source}")]
    Io {
        /// File being written.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
}

/// What to fetch and how to check it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchSpec {
    /// Full URL.
    pub url: String,
    /// Expected size in bytes.
    pub size_bytes: u64,
    /// Expected SHA-256, lower-case hex.
    pub sha256: String,
    /// Send the Hugging Face token (only to the Hugging Face endpoint).
    pub use_token: bool,
}

/// Download client.
#[derive(Debug, Clone)]
pub struct Downloader {
    client: reqwest::Client,
    hf_endpoint: String,
    token: Option<String>,
}

impl Downloader {
    /// A client for `hf_endpoint` with an optional token.
    pub fn new(
        hf_endpoint: impl Into<String>,
        token: Option<String>,
    ) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .user_agent(concat!("shakedown/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Downloader {
            client,
            hf_endpoint: hf_endpoint.into().trim_end_matches('/').to_owned(),
            token,
        })
    }

    /// The real Hugging Face endpoint (or `HF_ENDPOINT`) and the user's token if present.
    pub fn from_env() -> Result<Self, reqwest::Error> {
        let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| HF_ENDPOINT.to_owned());
        Downloader::new(endpoint, hf_token())
    }

    /// What to fetch for a catalogue source.
    pub fn model_spec(&self, source: &ModelSource) -> FetchSpec {
        FetchSpec {
            url: format!(
                "{}/{}/resolve/{}/{}",
                self.hf_endpoint, source.repo, source.revision, source.file
            ),
            size_bytes: source.size_bytes,
            sha256: source.sha256.clone(),
            use_token: true,
        }
    }

    /// Downloads to `dest`, resuming a partial file. `progress(done, total)` is
    /// called as bytes arrive. Returns at once if `dest` already exists.
    pub async fn fetch(
        &self,
        spec: &FetchSpec,
        dest: &Path,
        mut progress: impl FnMut(u64, u64) + Send,
    ) -> Result<(), DownloadError> {
        if tokio::fs::metadata(dest)
            .await
            .is_ok_and(|m| m.len() == spec.size_bytes)
        {
            return Ok(());
        }
        let part = part_path(dest);
        if let Some(dir) = dest.parent() {
            tokio::fs::create_dir_all(dir).await.map_err(io_err(dir))?;
        }
        let (mut file, mut hasher, mut done) = open_part(&part).await?;
        if done > spec.size_bytes {
            drop(file);
            tokio::fs::remove_file(&part).await.map_err(io_err(&part))?;
            (file, hasher, done) = open_part(&part).await?;
        }
        if done < spec.size_bytes {
            let response = self.request(spec, done).await?;
            if response.status() == StatusCode::OK && done > 0 {
                // Server ignored the range; start over.
                file.set_len(0).await.map_err(io_err(&part))?;
                (hasher, done) = (Sha256::new(), 0);
            }
            progress(done, spec.size_bytes);
            stream_body(
                response,
                &mut file,
                &mut hasher,
                &mut done,
                spec,
                &part,
                &mut progress,
            )
            .await?;
        }
        file.flush().await.map_err(io_err(&part))?;
        file.sync_all().await.map_err(io_err(&part))?;
        drop(file);
        verify(spec, dest, &part, done, hasher).await?;
        tokio::fs::rename(&part, dest).await.map_err(io_err(dest))
    }

    async fn request(
        &self,
        spec: &FetchSpec,
        from: u64,
    ) -> Result<reqwest::Response, DownloadError> {
        let mut request = self.client.get(&spec.url);
        if from > 0 {
            request = request.header(RANGE, format!("bytes={from}-"));
        }
        if let (true, Some(token)) = (
            spec.use_token && spec.url.starts_with(&self.hf_endpoint),
            &self.token,
        ) {
            request = request.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        let response = request.send().await.map_err(|source| DownloadError::Http {
            url: spec.url.clone(),
            source,
        })?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let hint = match status {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                "; this model may be gated. Log in with `hf auth login` or set HF_TOKEN, \
                 and accept the licence on its Hugging Face page"
            }
            StatusCode::RANGE_NOT_SATISFIABLE => "; delete the .part file and retry",
            _ => "",
        };
        Err(DownloadError::Status {
            url: spec.url.clone(),
            status,
            hint: hint.to_owned(),
        })
    }
}

async fn stream_body(
    response: reqwest::Response,
    file: &mut tokio::fs::File,
    hasher: &mut Sha256,
    done: &mut u64,
    spec: &FetchSpec,
    part: &Path,
    progress: &mut (impl FnMut(u64, u64) + Send),
) -> Result<(), DownloadError> {
    let mut body = response.bytes_stream();
    loop {
        let next = tokio::time::timeout(STALL_TIMEOUT, body.next())
            .await
            .map_err(|_| DownloadError::Stalled {
                url: spec.url.clone(),
            })?;
        let Some(chunk) = next else {
            return Ok(());
        };
        let chunk = chunk.map_err(|source| DownloadError::Http {
            url: spec.url.clone(),
            source,
        })?;
        file.write_all(&chunk).await.map_err(io_err(part))?;
        hasher.update(&chunk);
        *done += chunk.len() as u64;
        progress(*done, spec.size_bytes);
    }
}

async fn verify(
    spec: &FetchSpec,
    dest: &Path,
    part: &Path,
    done: u64,
    hasher: Sha256,
) -> Result<(), DownloadError> {
    let file = dest
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let detail = if done != spec.size_bytes {
        // Short is resumable: keep the partial file. Long means bad data.
        if done < spec.size_bytes {
            return Err(DownloadError::Stalled {
                url: spec.url.clone(),
            });
        }
        format!("got {done} bytes, expected {}", spec.size_bytes)
    } else {
        let actual = hex(&hasher.finalize());
        if actual == spec.sha256 {
            return Ok(());
        }
        format!("SHA-256 is {actual}, expected {}", spec.sha256)
    };
    let _ = tokio::fs::remove_file(part).await;
    Err(DownloadError::Verify { file, detail })
}

/// Opens (or creates) the partial file and hashes what is already there.
async fn open_part(part: &Path) -> Result<(tokio::fs::File, Sha256, u64), DownloadError> {
    let mut file = tokio::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(part)
        .await
        .map_err(io_err(part))?;
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer).await.map_err(io_err(part))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
        done += n as u64;
    }
    Ok((file, hasher, done))
}

/// Where partial data for `dest` is kept.
pub fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

fn io_err(path: &Path) -> impl FnOnce(std::io::Error) -> DownloadError + '_ {
    move |source| DownloadError::Io {
        path: path.to_owned(),
        source,
    }
}

/// Lower-case hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of a file on disk, lower-case hex.
pub async fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer).await?;
        if n == 0 {
            return Ok(hex(&hasher.finalize()));
        }
        hasher.update(&buffer[..n]);
    }
}

/// The user's Hugging Face token: `HF_TOKEN`, then the file the `hf` CLI writes.
/// Never logged or stored by shakedown.
pub fn hf_token() -> Option<String> {
    if let Some(token) = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .iter()
        .find_map(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()))
    {
        return Some(token.trim().to_owned());
    }
    let hf_home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
        std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache").join("huggingface"))
    })?;
    let token = std::fs::read_to_string(hf_home.join("token")).ok()?;
    Some(token.trim().to_owned()).filter(|t| !t.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_files_sit_next_to_the_destination() {
        assert_eq!(
            part_path(Path::new("/m/q.gguf")),
            Path::new("/m/q.gguf.part")
        );
    }

    #[test]
    fn model_urls_pin_the_revision() {
        let d = Downloader::new("https://hf.example/", None).unwrap();
        let source = ModelSource {
            format: crate::core::ModelFormat::Gguf,
            quant: crate::core::Quant::Bits4,
            repo: "Org/Repo".into(),
            revision: "a".repeat(40),
            file: "m.gguf".into(),
            size_bytes: 1,
            sha256: "b".repeat(64),
            extra_files: Vec::new(),
            companion: None,
        };
        assert_eq!(
            d.model_spec(&source).url,
            format!(
                "https://hf.example/Org/Repo/resolve/{}/m.gguf",
                "a".repeat(40)
            )
        );
    }
}
