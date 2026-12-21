//! Installing a pinned helper tool (uv, engines) from a local server: checksum
//! verified, unpacked under shakedown's directory, recorded as owned, and not
//! fetched again.
#![cfg(unix)]
// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::Command;

use sha2::{Digest, Sha256};
use shakedown::engines::install::{ensure_installed, install_dir};
use shakedown::engines::{ExtraAsset, Release, ReleaseAsset};
use shakedown::models::download::{Downloader, hex};
use shakedown::paths::Paths;
use shakedown::store::Store;
use shakedown_testkit::FileServer;

/// A `.tar.gz` holding `tool-1/tool`, a script that prints its version.
fn tool_archive(dir: &std::path::Path) -> Vec<u8> {
    let inner = dir.join("tool-1");
    std::fs::create_dir_all(&inner).unwrap();
    std::fs::write(inner.join("tool"), "#!/bin/sh\necho tool 1\n").unwrap();
    let archive = dir.join("tool-1.tar.gz");
    let status = Command::new("tar")
        .arg("-czf")
        .arg(&archive)
        .arg("-C")
        .arg(dir)
        .arg("tool-1")
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::read(archive).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_helper_tool_installs_once_into_shakedowns_directory() {
    let root = std::env::temp_dir().join(format!("shakedown-tool-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(root.join("home"));
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();
    let bytes = tool_archive(&root);

    let server = FileServer::start([("/tool-1.tar.gz".to_owned(), bytes.clone())], None)
        .await
        .unwrap();
    let release = Release {
        version: "1".to_owned(),
        assets: vec![ReleaseAsset {
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            url: format!("{}/tool-1.tar.gz", server.base_url()),
            size_bytes: bytes.len() as u64,
            sha256: hex(&Sha256::digest(&bytes)),
            binary: "tool-1/tool".to_owned(),
            extra: None,
        }],
    };
    let downloader = Downloader::new(server.base_url(), None).unwrap();

    let binary = ensure_installed(&mut store, &downloader, &paths, "tool", &release)
        .await
        .unwrap();
    assert!(binary.starts_with(install_dir(&paths, "tool", "1")));
    assert!(binary.starts_with(paths.engines()));
    assert!(binary.exists());
    assert_eq!(server.requests(), 1);

    let again = ensure_installed(&mut store, &downloader, &paths, "tool", &release)
        .await
        .unwrap();
    assert_eq!(again, binary);
    assert_eq!(
        server.requests(),
        1,
        "an installed tool is not fetched again"
    );
    assert!(
        store
            .owned_files()
            .unwrap()
            .iter()
            .any(|f| f.kind == "engine" && f.path.contains("tool")),
        "recorded as shakedown's"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// A `.tar.gz` holding a flat `manifest.json`, mimicking Strata's engine component.
fn component_archive(dir: &std::path::Path) -> Vec<u8> {
    let inner = dir.join("component-src");
    std::fs::create_dir_all(&inner).unwrap();
    std::fs::write(inner.join("manifest.json"), "{\"ok\":true}\n").unwrap();
    let archive = dir.join("component.tar.gz");
    let status = Command::new("tar")
        .arg("-czf")
        .arg(&archive)
        .arg("-C")
        .arg(&inner)
        .arg("manifest.json")
        .status()
        .unwrap();
    assert!(status.success());
    std::fs::read(archive).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_with_an_extra_asset_installs_both_archives_once() {
    let root = std::env::temp_dir().join(format!("shakedown-tool-extra-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(root.join("home"));
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();
    let bytes = tool_archive(&root);
    let component_bytes = component_archive(&root);

    let server = FileServer::start(
        [
            ("/tool-1.tar.gz".to_owned(), bytes.clone()),
            ("/component.tar.gz".to_owned(), component_bytes.clone()),
        ],
        None,
    )
    .await
    .unwrap();
    let release = Release {
        version: "1".to_owned(),
        assets: vec![ReleaseAsset {
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            url: format!("{}/tool-1.tar.gz", server.base_url()),
            size_bytes: bytes.len() as u64,
            sha256: hex(&Sha256::digest(&bytes)),
            binary: "tool-1/tool".to_owned(),
            extra: Some(ExtraAsset {
                url: format!("{}/component.tar.gz", server.base_url()),
                size_bytes: component_bytes.len() as u64,
                sha256: hex(&Sha256::digest(&component_bytes)),
                marker: "manifest.json".to_owned(),
                dest: "components/engine/x".to_owned(),
            }),
        }],
    };
    let downloader = Downloader::new(server.base_url(), None).unwrap();

    let binary = ensure_installed(&mut store, &downloader, &paths, "tool", &release)
        .await
        .unwrap();
    let marker = install_dir(&paths, "tool", "1").join("components/engine/x/manifest.json");
    assert!(marker.exists());
    assert_eq!(server.requests(), 2, "both archives fetched once");

    let again = ensure_installed(&mut store, &downloader, &paths, "tool", &release)
        .await
        .unwrap();
    assert_eq!(again, binary);
    assert_eq!(
        server.requests(),
        2,
        "an installed tool and its extra asset are not fetched again"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_with_a_wrong_checksum_is_refused() {
    let root = std::env::temp_dir().join(format!("shakedown-tool-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(root.join("home"));
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();
    let bytes = tool_archive(&root);
    let server = FileServer::start([("/tool-1.tar.gz".to_owned(), bytes.clone())], None)
        .await
        .unwrap();
    let release = Release {
        version: "1".to_owned(),
        assets: vec![ReleaseAsset {
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            url: format!("{}/tool-1.tar.gz", server.base_url()),
            size_bytes: bytes.len() as u64,
            sha256: "0".repeat(64),
            binary: "tool-1/tool".to_owned(),
            extra: None,
        }],
    };
    let downloader = Downloader::new(server.base_url(), None).unwrap();
    let result = ensure_installed(&mut store, &downloader, &paths, "tool", &release).await;
    assert!(result.is_err());
    assert!(
        !install_dir(&paths, "tool", "1")
            .join("tool-1/tool")
            .exists(),
        "nothing is unpacked from a file that failed its checksum"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "downloads the pinned uv from GitHub"]
async fn the_pinned_uv_installs_and_runs_from_github() {
    let root = std::env::temp_dir().join(format!("shakedown-uv-real-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(root.join("home"));
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();
    let downloader = Downloader::from_env().unwrap();

    let uv = shakedown::engines::uv::ensure(&mut store, &downloader, &paths)
        .await
        .unwrap();
    let release = shakedown::engines::uv::pinned().unwrap();
    let out = shakedown::engines::uv::command(&uv, &paths)
        .arg("--version")
        .output()
        .await
        .unwrap();
    let version = String::from_utf8_lossy(&out.stdout);
    assert!(version.contains(&release.version), "{version}");
    let _ = std::fs::remove_dir_all(&root);
}
