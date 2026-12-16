//! Where shakedown keeps its files. Everything it writes lives under one root,
//! so cleanup and the "only delete what we created" rule stay simple.

use std::path::{Path, PathBuf};

use thiserror::Error;

/// Environment variable that overrides the root directory.
pub const HOME_ENV: &str = "SHAKEDOWN_HOME";

/// Errors finding the root directory.
#[derive(Debug, Error)]
pub enum PathsError {
    /// Neither `SHAKEDOWN_HOME` nor `HOME` is set.
    #[error("can't find a home directory; set {HOME_ENV} to where shakedown may keep its files")]
    NoHome,
    /// The directories couldn't be created.
    #[error("can't create {path}: {source}")]
    Create {
        /// Directory that failed.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
}

/// shakedown's directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paths {
    root: PathBuf,
}

impl Paths {
    /// Uses `root` directly.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Paths { root: root.into() }
    }

    /// `$SHAKEDOWN_HOME`, or `~/.shakedown`. Falls back to `USERPROFILE` when
    /// `HOME` is unset, since that's what Windows sets instead.
    pub fn from_env() -> Result<Self, PathsError> {
        if let Some(root) = std::env::var_os(HOME_ENV).filter(|v| !v.is_empty()) {
            return Ok(Paths::new(root));
        }
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
            .ok_or(PathsError::NoHome)?;
        Ok(Paths::new(Path::new(&home).join(".shakedown")))
    }

    /// Creates every directory if missing.
    pub fn ensure(&self) -> Result<(), PathsError> {
        for dir in [
            self.root.clone(),
            self.models(),
            self.engines(),
            self.runs(),
            self.reports(),
            self.scratch(),
        ] {
            std::fs::create_dir_all(&dir).map_err(|source| PathsError::Create {
                path: dir.clone(),
                source,
            })?;
        }
        Ok(())
    }

    /// The root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Downloaded model files.
    pub fn models(&self) -> PathBuf {
        self.root.join("models")
    }

    /// Installed engine builds.
    pub fn engines(&self) -> PathBuf {
        self.root.join("engines")
    }

    /// Per-run logs.
    pub fn runs(&self) -> PathBuf {
        self.root.join("runs")
    }

    /// Log directory for one run.
    pub fn run_logs(&self, run_id: &str) -> PathBuf {
        self.runs().join(run_id)
    }

    /// Generated reports.
    pub fn reports(&self) -> PathBuf {
        self.root.join("reports")
    }

    /// Temporary files such as the SSD probe's test file.
    pub fn scratch(&self) -> PathBuf {
        self.root.join("scratch")
    }

    /// The results database.
    pub fn db(&self) -> PathBuf {
        self.root.join("results.db")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_under_the_root() {
        let paths = Paths::new("/x/sd");
        assert_eq!(paths.models(), Path::new("/x/sd/models"));
        assert_eq!(paths.run_logs("abc"), Path::new("/x/sd/runs/abc"));
        assert_eq!(paths.db(), Path::new("/x/sd/results.db"));
    }
}
