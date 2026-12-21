//! Installs pinned engine builds into shakedown's own directory; never into the
//! user's PATH or system folders.

use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::engines::{ExtraAsset, Release};
use crate::models::download::{DownloadError, Downloader, FetchSpec};
use crate::paths::Paths;
use crate::store::{OwnedFile, Store, StoreError};

/// Marker written once an install is complete.
const MARKER: &str = ".installed";

/// Errors from installing.
#[derive(Debug, Error)]
pub enum InstallError {
    /// No build for this OS and CPU.
    #[error("{engine} {version} has no pinned build for {platform}")]
    NoBuild {
        /// Engine name.
        engine: String,
        /// Version.
        version: String,
        /// `<os>-<arch>`.
        platform: String,
    },
    /// Download failed.
    #[error(transparent)]
    Download(#[from] DownloadError),
    /// Unpacking failed.
    #[error("unpacking {archive}: {detail}")]
    Unpack {
        /// Archive path.
        archive: PathBuf,
        /// What went wrong.
        detail: String,
    },
    /// A step of building a Python environment failed.
    #[error("{step} failed: {detail}")]
    Python {
        /// What was being done.
        step: String,
        /// The last lines of uv's error output.
        detail: String,
    },
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Install directory for a tool (an engine or a helper such as uv) at a version.
pub fn install_dir(paths: &Paths, name: &str, version: &str) -> PathBuf {
    paths.engines().join(name).join(version)
}

/// Downloads, verifies and unpacks the build if needed; returns the program's path.
pub async fn ensure_installed(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
    name: &str,
    release: &Release,
) -> Result<PathBuf, InstallError> {
    let asset = release
        .for_this_platform()
        .ok_or_else(|| InstallError::NoBuild {
            engine: name.to_owned(),
            version: release.version.clone(),
            platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        })?;
    let dir = install_dir(paths, name, &release.version);
    let binary = dir.join(&asset.binary);
    let extra_ready = |extra: &ExtraAsset| dir.join(&extra.dest).join(&extra.marker).exists();
    let primary_done = dir.join(MARKER).exists() && binary.exists();
    let extra_done = asset.extra.as_ref().is_none_or(extra_ready);
    if primary_done && extra_done {
        return Ok(binary);
    }
    if !primary_done {
        let archive = dir.join(archive_name(&asset.url));
        store.add_owned_file(&OwnedFile {
            path: dir.to_string_lossy().into_owned(),
            kind: "engine".to_owned(),
            sha256: asset.sha256.clone(),
            size_bytes: asset.size_bytes,
        })?;
        let spec = FetchSpec {
            url: asset.url.clone(),
            size_bytes: asset.size_bytes,
            sha256: asset.sha256.clone(),
            use_token: false,
        };
        downloader.fetch(&spec, &archive, |_, _| {}).await?;
        unpack(&archive, &dir).await?;
        if !binary.exists() {
            return Err(InstallError::Unpack {
                archive,
                detail: format!("no {} inside", asset.binary),
            });
        }
        let _ = tokio::fs::remove_file(&archive).await;
        tokio::fs::write(dir.join(MARKER), &release.version)
            .await
            .map_err(|e| InstallError::Unpack {
                archive: dir.clone(),
                detail: e.to_string(),
            })?;
    }
    if let Some(extra) = &asset.extra
        && !extra_ready(extra)
    {
        let dest = dir.join(&extra.dest);
        tokio::fs::create_dir_all(&dest)
            .await
            .map_err(|e| InstallError::Unpack {
                archive: dest.clone(),
                detail: e.to_string(),
            })?;
        let archive = dest.join(archive_name(&extra.url));
        store.add_owned_file(&OwnedFile {
            path: dest.to_string_lossy().into_owned(),
            kind: "engine".to_owned(),
            sha256: extra.sha256.clone(),
            size_bytes: extra.size_bytes,
        })?;
        let spec = FetchSpec {
            url: extra.url.clone(),
            size_bytes: extra.size_bytes,
            sha256: extra.sha256.clone(),
            use_token: false,
        };
        downloader.fetch(&spec, &archive, |_, _| {}).await?;
        unpack(&archive, &dest).await?;
        if !extra_ready(extra) {
            return Err(InstallError::Unpack {
                archive,
                detail: format!("no {} inside", extra.marker),
            });
        }
        let _ = tokio::fs::remove_file(&archive).await;
    }
    Ok(binary)
}

fn archive_name(url: &str) -> String {
    url.rsplit('/')
        .next()
        .filter(|n| !n.is_empty())
        .unwrap_or("engine.tar.gz")
        .to_owned()
}

/// Unpacks with the system `tar`, which reads `.tar.gz` on every OS we target.
async fn unpack(archive: &Path, dir: &Path) -> Result<(), InstallError> {
    let out = tokio::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(dir)
        .output()
        .await
        .map_err(|e| InstallError::Unpack {
            archive: archive.to_owned(),
            detail: e.to_string(),
        })?;
    if out.status.success() {
        Ok(())
    } else {
        Err(InstallError::Unpack {
            archive: archive.to_owned(),
            detail: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_name_comes_from_the_url() {
        assert_eq!(
            archive_name("https://x/y/llama-b1-bin-macos-arm64.tar.gz"),
            "llama-b1-bin-macos-arm64.tar.gz"
        );
        assert_eq!(
            install_dir(&Paths::new("/sd"), "llama.cpp", "b1"),
            Path::new("/sd/engines/llama.cpp/b1")
        );
    }
}
