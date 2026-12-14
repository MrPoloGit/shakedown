//! Downloads against a local file server: resume after a broken connection,
//! and refusing a file whose checksum doesn't match.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use sha2::{Digest, Sha256};
use shakedown::models::download::{DownloadError, Downloader, FetchSpec, hex, part_path};
use shakedown_testkit::FileServer;

const PATH: &str = "/org/repo/resolve/main/model.gguf";

fn data() -> Vec<u8> {
    (0..3_000_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("shakedown-dl-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn spec(server: &FileServer, data: &[u8], sha256: String) -> FetchSpec {
    FetchSpec {
        url: format!("{}{PATH}", server.base_url()),
        size_bytes: data.len() as u64,
        sha256,
        use_token: false,
    }
}

#[tokio::test]
async fn a_broken_download_resumes_from_where_it_stopped() {
    let data = data();
    let server = FileServer::start([(PATH.to_owned(), data.clone())], Some(1_000_000))
        .await
        .unwrap();
    let downloader = Downloader::new(server.base_url(), None).unwrap();
    let spec = spec(&server, &data, hex(&Sha256::digest(&data)));
    let dest = scratch("resume").join("model.gguf");

    let first = downloader.fetch(&spec, &dest, |_, _| {}).await;
    assert!(first.is_err(), "the first response is cut short");
    assert!(!dest.exists());
    let kept = std::fs::metadata(part_path(&dest)).unwrap().len();
    assert!(
        kept > 0 && kept <= 1_000_000,
        "partial file has {kept} bytes"
    );

    let mut last = (0, 0);
    downloader
        .fetch(&spec, &dest, |done, total| last = (done, total))
        .await
        .unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), data);
    assert!(!part_path(&dest).exists());
    assert_eq!(
        server.range_requests(),
        1,
        "the second request asks for the rest only"
    );
    assert_eq!(last, (data.len() as u64, data.len() as u64));

    // Already there: no new request.
    let before = server.requests();
    downloader.fetch(&spec, &dest, |_, _| {}).await.unwrap();
    assert_eq!(server.requests(), before);
}

#[tokio::test]
async fn a_wrong_checksum_is_refused_and_the_file_discarded() {
    let data = data();
    let server = FileServer::start([(PATH.to_owned(), data.clone())], None)
        .await
        .unwrap();
    let downloader = Downloader::new(server.base_url(), None).unwrap();
    let spec = spec(&server, &data, "0".repeat(64));
    let dest = scratch("checksum").join("model.gguf");
    let err = downloader.fetch(&spec, &dest, |_, _| {}).await.unwrap_err();
    assert!(matches!(err, DownloadError::Verify { .. }), "{err}");
    assert!(!dest.exists() && !part_path(&dest).exists());
}

#[tokio::test]
async fn a_missing_file_is_an_http_error() {
    let server = FileServer::start([], None).await.unwrap();
    let downloader = Downloader::new(server.base_url(), None).unwrap();
    let spec = spec(&server, b"x", "0".repeat(64));
    let err = downloader
        .fetch(&spec, &scratch("missing").join("m"), |_, _| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("404"), "{err}");
}
