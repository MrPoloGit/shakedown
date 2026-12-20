//! A model that is a directory of files (MLX): every file is downloaded and
//! verified, the engine launches with the directory, and a second call fetches
//! nothing. A missing file is fetched again without touching the others.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use sha2::{Digest, Sha256};
use shakedown::core::{ModelFormat, Quant};
use shakedown::models::cache::{self, ensure_model, is_present, launch_path, source_paths};
use shakedown::models::download::{Downloader, hex};
use shakedown::models::{ModelSource, SourceFile};
use shakedown::paths::Paths;
use shakedown::store::Store;
use shakedown_testkit::FileServer;

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

fn file(name: &str, bytes: &[u8]) -> SourceFile {
    SourceFile {
        file: name.to_owned(),
        size_bytes: bytes.len() as u64,
        sha256: hex(&Sha256::digest(bytes)),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_file_of_a_model_directory_is_fetched_once() {
    let root = std::env::temp_dir().join(format!("shakedown-modeldir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = Paths::new(&root);
    paths.ensure().unwrap();
    let mut store = Store::open(&paths.db()).unwrap();

    let weights = vec![7u8; 50_000];
    let config = br#"{"eos_token_id": 1}"#.to_vec();
    let tokenizer = vec![9u8; 4_000];
    let served = |name: &str| format!("/test/tiny-MLX/resolve/{REVISION}/{name}");
    let server = FileServer::start(
        [
            (served("model.safetensors"), weights.clone()),
            (served("config.json"), config.clone()),
            (served("tokenizer.json"), tokenizer.clone()),
        ],
        None,
    )
    .await
    .unwrap();

    let main = file("model.safetensors", &weights);
    let source = ModelSource {
        format: ModelFormat::Mlx,
        quant: Quant::Bits4,
        repo: "test/tiny-MLX".to_owned(),
        revision: REVISION.to_owned(),
        file: main.file.clone(),
        size_bytes: main.size_bytes,
        sha256: main.sha256.clone(),
        extra_files: vec![
            file("config.json", &config),
            file("tokenizer.json", &tokenizer),
        ],
        companion: None,
    };
    assert_eq!(
        source.total_size(),
        (weights.len() + config.len() + tokenizer.len()) as u64
    );
    assert!(!is_present(&store, &paths, &source).unwrap());

    let downloader = Downloader::new(server.base_url(), None).unwrap();
    let mut last = (0, 0);
    let launch = ensure_model(
        &mut store,
        &downloader,
        &paths,
        &source,
        |_| None,
        |done, total| last = (done, total),
    )
    .await
    .unwrap();

    assert_eq!(
        launch,
        cache::model_dir(&paths, &source),
        "MLX launches a directory"
    );
    assert!(launch.join("config.json").exists() && launch.join("tokenizer.json").exists());
    assert_eq!(last, (source.total_size(), source.total_size()));
    assert!(is_present(&store, &paths, &source).unwrap());
    assert_eq!(server.requests(), 3);
    assert_eq!(source_paths(&paths, &source).len(), 3);
    for path in source_paths(&paths, &source) {
        assert!(
            store.owned_file(&path).unwrap().is_some(),
            "{path:?} recorded"
        );
    }

    ensure_model(
        &mut store,
        &downloader,
        &paths,
        &source,
        |_| None,
        |_, _| {},
    )
    .await
    .unwrap();
    assert_eq!(server.requests(), 3, "nothing is fetched twice");

    // One file lost: only that file comes back.
    std::fs::remove_file(launch.join("tokenizer.json")).unwrap();
    assert!(!is_present(&store, &paths, &source).unwrap());
    ensure_model(
        &mut store,
        &downloader,
        &paths,
        &source,
        |_| None,
        |_, _| {},
    )
    .await
    .unwrap();
    assert_eq!(server.requests(), 4);
    assert!(launch.join("tokenizer.json").exists());

    // A GGUF source launches its single file.
    let gguf = ModelSource {
        format: ModelFormat::Gguf,
        extra_files: Vec::new(),
        ..source
    };
    assert_eq!(launch_path(&paths, &gguf), launch.join("model.safetensors"));
    let _ = std::fs::remove_dir_all(&root);
}
