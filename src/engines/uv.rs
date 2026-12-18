//! The pinned `uv` binary, used to build isolated Python environments for
//! engines that need one (MLX). It lives in shakedown's own directory.

use std::path::{Path, PathBuf};

use crate::engines::install::{self, InstallError};
use crate::engines::{Release, pinned_tool};
use crate::models::download::Downloader;
use crate::paths::Paths;
use crate::store::Store;

/// Name of the tool in `engines/releases.yaml` and in the install directory.
pub const NAME: &str = "uv";

/// The pinned uv release.
pub fn pinned() -> Option<Release> {
    pinned_tool(NAME)
}

/// Installs the pinned uv if needed and returns its path.
pub async fn ensure(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
) -> Result<PathBuf, InstallError> {
    let release = pinned().ok_or_else(|| InstallError::NoBuild {
        engine: NAME.to_owned(),
        version: "pinned".to_owned(),
        platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
    })?;
    install::ensure_installed(store, downloader, paths, NAME, &release).await
}

/// The directory uv keeps its caches and managed Pythons in, inside shakedown's.
pub fn home(paths: &Paths) -> PathBuf {
    paths.engines().join(NAME).join("home")
}

/// A uv command with every directory pointed into shakedown's tree, so it never
/// reads or writes the user's own uv cache, Pythons or config.
pub fn command(uv: &Path, paths: &Paths) -> tokio::process::Command {
    let home = home(paths);
    let mut cmd = tokio::process::Command::new(uv);
    cmd.env("UV_CACHE_DIR", home.join("cache"))
        .env("UV_PYTHON_INSTALL_DIR", home.join("python"))
        .env("UV_TOOL_DIR", home.join("tools"))
        .env("UV_NO_CONFIG", "1")
        .env("UV_PYTHON_PREFERENCE", "only-managed")
        .env("UV_NO_PROGRESS", "1")
        .kill_on_drop(true);
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_uv_covers_every_platform_with_valid_checksums() {
        let release = pinned().expect("uv is pinned");
        assert_eq!(release.assets.len(), 3);
        for asset in &release.assets {
            assert_eq!(asset.sha256.len(), 64, "{}", asset.platform);
            assert!(asset.url.contains(&release.version), "{}", asset.platform);
            assert!(asset.binary.ends_with("/uv"), "{}", asset.platform);
        }
    }

    #[test]
    fn uv_state_stays_inside_shakedowns_directory() {
        let paths = Paths::new("/sd");
        assert!(home(&paths).starts_with("/sd"));
        let cmd = command(Path::new("/sd/uv"), &paths);
        let envs: Vec<_> = cmd
            .as_std()
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_str()?, v?.to_str()?.to_owned())))
            .collect();
        for key in ["UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_TOOL_DIR"] {
            let value = envs.iter().find(|(k, _)| *k == key).map(|(_, v)| v);
            assert!(
                value.is_some_and(|v| Path::new(v).starts_with("/sd")),
                "{key}"
            );
        }
    }
}
