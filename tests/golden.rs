//! Committed schemas and resolved configs must match what the code produces.
//! Run with `SHAKEDOWN_UPDATE_GOLDEN=1` to rewrite them after an intended change.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use shakedown::config::{ConfigFile, PresetName, ResolveInput, resolve};
use shakedown::models::Catalog;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn check_golden(relative: &str, actual: &str) {
    let path = repo_root().join(relative);
    if std::env::var_os("SHAKEDOWN_UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("{relative} missing; run `just update-golden`"));
    assert_eq!(
        expected, actual,
        "{relative} is stale; run `just update-golden` and review"
    );
}

#[test]
fn config_schema_matches_committed_file() {
    check_golden("schemas/config.json", &shakedown::config::json_schema());
}

#[test]
fn catalog_schema_matches_committed_file() {
    check_golden(
        "schemas/catalog.json",
        &shakedown::config::catalog_json_schema(),
    );
}

#[test]
fn resolved_presets_match_golden_files() {
    let catalog = Catalog::builtin().unwrap();
    let profiles = [
        None,
        Some("m2-16gb-macbook-air"),
        Some("apple-silicon-32gb"),
    ];
    for preset in PresetName::ALL {
        for profile in profiles {
            let input = ResolveInput {
                cli: ConfigFile {
                    preset: Some(preset),
                    profile: profile.map(str::to_owned),
                    ..Default::default()
                },
                ..Default::default()
            };
            let yaml = resolve(&input, &catalog).unwrap().to_yaml().unwrap();
            let name = format!("{preset}-{}", profile.unwrap_or("no-profile"));
            check_golden(&format!("testdata/config/resolved/{name}.yaml"), &yaml);
        }
    }
}
