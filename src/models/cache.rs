//! The model cache. Every file shakedown downloads is recorded in the store;
//! only recorded files are ever deleted, even inside shakedown's own folder.

use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::core::{Bytes, ModelFormat};
use crate::models::ModelSource;
use crate::models::download::{self, Downloader};
use crate::paths::Paths;
use crate::store::{OwnedFile, Store, StoreError};

/// `kind` recorded for model files.
pub const MODEL_KIND: &str = "model";

/// Errors from the cache.
#[derive(Debug, Error)]
pub enum CacheError {
    /// The store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The download failed.
    #[error(transparent)]
    Download(#[from] download::DownloadError),
    /// Deleting was refused because shakedown didn't create the file.
    #[error("refusing to delete {0}: shakedown didn't download it")]
    NotOwned(PathBuf),
    /// Deleting failed.
    #[error("deleting {path}: {source}")]
    Delete {
        /// File being deleted.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// Even after removing unneeded models the download won't fit.
    #[error(
        "{file} needs {needed} but the disk budget allows {budget} and {used} is in use by models \
         the plan still needs; raise `limits.disk` or plan fewer models"
    )]
    OverBudget {
        /// File to download.
        file: String,
        /// Its size.
        needed: Bytes,
        /// The disk budget.
        budget: Bytes,
        /// Cache use that can't be freed.
        used: Bytes,
    },
    /// The drive is too full.
    #[error(
        "{file} needs {needed} but only {free} is free on the cache drive (keeping {reserve} spare)"
    )]
    DiskFull {
        /// File to download.
        file: String,
        /// Its size.
        needed: Bytes,
        /// Free space.
        free: Bytes,
        /// Space always left free.
        reserve: Bytes,
    },
}

/// Free space always left on the drive, on top of the disk budget.
pub const DISK_RESERVE: Bytes = Bytes(5 << 30);

/// Where a source is stored: `models/<org>--<repo>/<revision>/<file>`.
pub fn model_path(paths: &Paths, source: &ModelSource) -> PathBuf {
    paths
        .models()
        .join(source.repo.replace('/', "--"))
        .join(&source.revision)
        .join(&source.file)
}

/// The directory holding all of a source's files.
pub fn model_dir(paths: &Paths, source: &ModelSource) -> PathBuf {
    paths
        .models()
        .join(source.repo.replace('/', "--"))
        .join(&source.revision)
}

/// Where the engine finds the model: the directory for multi-file formats (MLX, HF
/// safetensors checkpoints — both ship `config.json`/tokenizer files alongside the
/// weights), the file itself for GGUF (one self-contained file).
pub fn launch_path(paths: &Paths, source: &ModelSource) -> PathBuf {
    match source.format {
        ModelFormat::Mlx | ModelFormat::Safetensors => model_dir(paths, source),
        ModelFormat::Gguf => model_path(paths, source),
    }
}

/// Every file path of a source.
pub fn source_paths(paths: &Paths, source: &ModelSource) -> Vec<PathBuf> {
    let dir = model_dir(paths, source);
    source.files().iter().map(|f| dir.join(&f.file)).collect()
}

/// Total size of model files shakedown owns and that still exist.
pub fn owned_model_bytes(store: &Store) -> Result<u64, CacheError> {
    Ok(store
        .owned_files()?
        .iter()
        .filter(|f| f.kind == MODEL_KIND && Path::new(&f.path).exists())
        .map(|f| f.size_bytes)
        .sum())
}

/// Deletes a file only if the store says shakedown created it.
pub fn remove_owned(store: &mut Store, path: &Path) -> Result<(), CacheError> {
    if store.owned_file(path)?.is_none() {
        return Err(CacheError::NotOwned(path.to_owned()));
    }
    for file in [path.to_owned(), download::part_path(path)] {
        match std::fs::remove_file(&file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(CacheError::Delete { path: file, source }),
        }
    }
    store.remove_owned_file(path)?;
    Ok(())
}

/// Deletes owned models not in `keep`, largest first, until `needed` more bytes
/// fit in `budget`. Returns what was deleted.
pub fn make_room(
    store: &mut Store,
    file: &str,
    needed: u64,
    budget: Bytes,
    keep: &[PathBuf],
) -> Result<Vec<PathBuf>, CacheError> {
    let mut used = owned_model_bytes(store)?;
    let mut candidates: Vec<OwnedFile> = store
        .owned_files()?
        .into_iter()
        .filter(|f| f.kind == MODEL_KIND && !keep.iter().any(|k| k == Path::new(&f.path)))
        .filter(|f| Path::new(&f.path).exists())
        .collect();
    candidates.sort_by_key(|f| std::cmp::Reverse(f.size_bytes));
    let freeable: u64 = candidates.iter().map(|f| f.size_bytes).sum();
    // Check first, so nothing is deleted when the download can't fit anyway.
    if used - freeable + needed > budget.0 {
        return Err(CacheError::OverBudget {
            file: file.to_owned(),
            needed: Bytes(needed),
            budget,
            used: Bytes(used - freeable),
        });
    }
    let mut removed = Vec::new();
    while used + needed > budget.0 {
        let Some(victim) = candidates.first().cloned() else {
            return Err(CacheError::OverBudget {
                file: file.to_owned(),
                needed: Bytes(needed),
                budget,
                used: Bytes(used),
            });
        };
        candidates.remove(0);
        remove_owned(store, Path::new(&victim.path))?;
        used -= victim.size_bytes;
        removed.push(PathBuf::from(victim.path));
    }
    Ok(removed)
}

/// True when every file of the source is recorded as ours and on disk.
pub fn is_present(store: &Store, paths: &Paths, source: &ModelSource) -> Result<bool, CacheError> {
    for file in source.files() {
        let path = model_dir(paths, source).join(&file.file);
        let owned = store.owned_file(&path)?;
        if !path.exists() || owned.is_none_or(|o| o.sha256 != file.sha256) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Makes sure every file of a source is present and verified, downloading what is
/// missing. `progress(done, total)` counts bytes across all files. Returns the
/// path the engine launches with.
pub async fn ensure_model(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
    source: &ModelSource,
    free_space: impl Fn(&Path) -> Option<u64>,
    mut progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf, CacheError> {
    let total = source.total_size();
    let mut before = 0u64;
    for file in source.files() {
        let single = source.single(&file);
        ensure_file(store, downloader, paths, &single, &free_space, |done, _| {
            progress(before + done, total);
        })
        .await?;
        before += file.size_bytes;
    }
    Ok(launch_path(paths, source))
}

/// Makes sure a source's companion file (from its own, separate repo) is present
/// and verified, downloading it if missing. Returns its path.
pub async fn ensure_companion(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
    companion: &crate::models::Companion,
    free_space: &impl Fn(&Path) -> Option<u64>,
    progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf, CacheError> {
    let source = companion.as_source();
    ensure_file(store, downloader, paths, &source, free_space, progress).await
}

async fn ensure_file(
    store: &mut Store,
    downloader: &Downloader,
    paths: &Paths,
    source: &ModelSource,
    free_space: &impl Fn(&Path) -> Option<u64>,
    progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf, CacheError> {
    let path = model_path(paths, source);
    if let Some(owned) = store.owned_file(&path)?
        && owned.sha256 == source.sha256
        && path.exists()
    {
        return Ok(path);
    }
    let partial = std::fs::metadata(download::part_path(&path)).map_or(0, |m| m.len());
    let needed = source.size_bytes.saturating_sub(partial);
    if let Some(free) = free_space(&paths.models())
        && free < needed + DISK_RESERVE.0
    {
        return Err(CacheError::DiskFull {
            file: source.file.clone(),
            needed: Bytes(needed),
            free: Bytes(free),
            reserve: DISK_RESERVE,
        });
    }
    // Record ownership first: a crash mid-download still leaves a file we may delete.
    store.add_owned_file(&OwnedFile {
        path: path.to_string_lossy().into_owned(),
        kind: MODEL_KIND.to_owned(),
        sha256: source.sha256.clone(),
        size_bytes: source.size_bytes,
    })?;
    let spec = downloader.model_spec(source);
    let had_file = path.exists();
    downloader.fetch(&spec, &path, progress).await?;
    if had_file {
        // Fetch skips files of the right size; check the hash before trusting it.
        let actual = download::sha256_file(&path)
            .await
            .map_err(|source| CacheError::Delete {
                path: path.clone(),
                source,
            })?;
        if actual != source.sha256 {
            remove_owned(store, &path)?;
            return Err(CacheError::Download(download::DownloadError::Verify {
                file: source.file.clone(),
                detail: format!("existing file has SHA-256 {actual}"),
            }));
        }
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("shakedown-cache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn own(store: &mut Store, path: &Path, size: u64) {
        std::fs::write(path, vec![0u8; size as usize]).unwrap();
        store
            .add_owned_file(&OwnedFile {
                path: path.to_string_lossy().into_owned(),
                kind: MODEL_KIND.into(),
                sha256: "x".into(),
                size_bytes: size,
            })
            .unwrap();
    }

    #[test]
    fn never_deletes_files_it_did_not_download() {
        let dir = temp_dir("owned");
        let mut store = Store::open_in_memory().unwrap();
        let theirs = dir.join("users-model.gguf");
        std::fs::write(&theirs, b"precious").unwrap();
        let err = remove_owned(&mut store, &theirs).unwrap_err();
        assert!(matches!(err, CacheError::NotOwned(_)));
        assert!(theirs.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn make_room_removes_largest_unneeded_models_first() {
        let dir = temp_dir("room");
        let mut store = Store::open_in_memory().unwrap();
        let (small, big, kept) = (dir.join("s"), dir.join("b"), dir.join("k"));
        own(&mut store, &small, 10);
        own(&mut store, &big, 30);
        own(&mut store, &kept, 50);
        let removed = make_room(
            &mut store,
            "new",
            20,
            Bytes(100),
            std::slice::from_ref(&kept),
        )
        .unwrap();
        assert_eq!(removed, std::slice::from_ref(&big));
        assert!(!big.exists() && small.exists() && kept.exists());
        let err = make_room(
            &mut store,
            "new",
            60,
            Bytes(100),
            std::slice::from_ref(&kept),
        )
        .unwrap_err();
        assert!(matches!(err, CacheError::OverBudget { .. }), "{err}");
        assert!(kept.exists(), "models the plan needs are never evicted");
        assert!(
            small.exists(),
            "nothing is deleted when the download can't fit anyway"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn source(format: ModelFormat) -> crate::models::ModelSource {
        crate::models::ModelSource {
            format,
            quant: crate::core::Quant::Bits4,
            repo: "Org/Repo".into(),
            revision: "a".repeat(40),
            file: "model.bin".into(),
            size_bytes: 1,
            sha256: "b".repeat(64),
            extra_files: Vec::new(),
            companion: None,
        }
    }

    #[test]
    fn launch_path_is_a_directory_for_every_multi_file_format() {
        let paths = Paths::new("/root");
        assert_eq!(
            launch_path(&paths, &source(ModelFormat::Mlx)),
            model_dir(&paths, &source(ModelFormat::Mlx))
        );
        assert_eq!(
            launch_path(&paths, &source(ModelFormat::Safetensors)),
            model_dir(&paths, &source(ModelFormat::Safetensors)),
            "a Hugging Face safetensors checkpoint ships config.json/tokenizer files \
             alongside the weights, same as MLX, so the engine needs the directory"
        );
        assert_eq!(
            launch_path(&paths, &source(ModelFormat::Gguf)),
            model_path(&paths, &source(ModelFormat::Gguf)),
            "GGUF is one self-contained file"
        );
    }
}
