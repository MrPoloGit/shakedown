//! Builds an engine's Python environment with the pinned uv: a managed Python
//! and the engine's packages from a hashed lockfile, all inside shakedown's
//! directory. Nothing touches the user's Python, PATH or uv cache.

use std::path::{Path, PathBuf};
use std::process::Output;

use serde::Deserialize;

use crate::engines::install::{InstallError, install_dir};
use crate::engines::uv;
use crate::models::download::Downloader;
use crate::paths::Paths;
use crate::store::{OwnedFile, Store};

/// Marker written once the environment is complete.
const MARKER: &str = ".installed";

/// A Python engine pinned by version and lockfile.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PythonEnv {
    /// Package name on PyPI, e.g. `mlx-lm`.
    pub package: String,
    /// Package version; also names the install directory.
    pub version: String,
    /// Exact Python version uv installs for it.
    pub python: String,
    /// Console script that starts the server, inside the environment.
    pub entry: String,
    /// Lockfile text with a hash for every package.
    #[serde(skip)]
    pub requirements: String,
}

impl PythonEnv {
    /// The environment directory under an install directory.
    pub fn venv(&self, dir: &Path) -> PathBuf {
        dir.join("venv")
    }

    /// The server script inside the environment.
    pub fn entry_path(&self, dir: &Path) -> PathBuf {
        self.venv(dir).join("bin").join(&self.entry)
    }
}

/// Builds the environment if needed and returns the server script's path.
pub async fn ensure_env(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
    name: &str,
    env: &PythonEnv,
) -> Result<PathBuf, InstallError> {
    let dir = install_dir(paths, name, &env.version);
    let entry = env.entry_path(&dir);
    if dir.join(MARKER).exists() && entry.exists() {
        return Ok(entry);
    }
    let uv_path = uv::ensure(store, downloader, paths).await?;
    store.add_owned_file(&OwnedFile {
        path: dir.to_string_lossy().into_owned(),
        kind: "engine".to_owned(),
        sha256: String::new(),
        size_bytes: 0,
    })?;
    // A half-built environment from an earlier crash is never reused.
    let _ = tokio::fs::remove_dir_all(&dir).await;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| step_error("creating the install directory", &e.to_string()))?;
    let lock = dir.join("requirements.txt");
    tokio::fs::write(&lock, &env.requirements)
        .await
        .map_err(|e| step_error("writing the lockfile", &e.to_string()))?;
    let venv = env.venv(&dir);
    let created = uv::command(&uv_path, paths)
        .args(["venv", "--python", &env.python])
        .arg(&venv)
        .output()
        .await;
    check("creating the Python environment", created)?;
    let installed = uv::command(&uv_path, paths)
        .args(["pip", "install", "--python"])
        .arg(venv.join("bin").join("python"))
        .args([
            "--require-hashes",
            "--no-deps",
            "--only-binary",
            ":all:",
            "-r",
        ])
        .arg(&lock)
        .output()
        .await;
    check("installing packages", installed)?;
    if !entry.exists() {
        return Err(step_error(
            "checking the install",
            &format!("{} is missing from the environment", env.entry),
        ));
    }
    tokio::fs::write(dir.join(MARKER), &env.version)
        .await
        .map_err(|e| step_error("finishing the install", &e.to_string()))?;
    Ok(entry)
}

fn check(step: &str, result: std::io::Result<Output>) -> Result<(), InstallError> {
    let out = result.map_err(|e| step_error(step, &e.to_string()))?;
    if out.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
    let detail = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
    Err(step_error(step, &detail))
}

fn step_error(step: &str, detail: &str) -> InstallError {
    InstallError::Python {
        step: step.to_owned(),
        detail: detail.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_entry_script_lives_in_the_environments_bin() {
        let env = PythonEnv {
            package: "mlx-lm".into(),
            version: "0.32.2".into(),
            python: "3.12.16".into(),
            entry: "mlx_lm.server".into(),
            requirements: String::new(),
        };
        let dir = install_dir(&Paths::new("/sd"), "mlx", &env.version);
        assert_eq!(
            env.entry_path(&dir),
            Path::new("/sd/engines/mlx/0.32.2/venv/bin/mlx_lm.server")
        );
    }
}
