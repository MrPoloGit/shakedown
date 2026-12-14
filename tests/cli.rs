//! CLI checks: `shakedown plan` counts for every preset × mode, config errors,
//! and commands that don't need a model.

// Test helpers panic on purpose: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use assert_cmd::Command;
use serde_json::Value;

fn shakedown() -> Command {
    let mut cmd = Command::cargo_bin("shakedown").unwrap();
    // Keep results independent of the machine running the tests.
    cmd.env("SHAKEDOWN_NO_AUTO_PROFILE", "1");
    // Never touch the real ~/.shakedown.
    cmd.env(
        "SHAKEDOWN_HOME",
        std::env::temp_dir().join(format!("shakedown-cli-home-{}", std::process::id())),
    );
    cmd
}

fn plan_json(args: &[&str]) -> Value {
    let out = shakedown()
        .arg("plan")
        .args(args)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn plan_counts_for_every_preset_and_mode() {
    // (preset, mode, runs without a profile [1 engine], runs on the 3-engine Mac profile)
    let cases = [
        ("quick", "defaults", 3, 9),
        ("quick", "one-at-a-time", 6, 18),
        ("quick", "grid", 6, 18),
        ("standard", "defaults", 6, 18),
        ("standard", "one-at-a-time", 36, 108),
        ("standard", "grid", 108, 324),
        ("exhaustive", "defaults", 8, 24),
        ("exhaustive", "one-at-a-time", 56, 168),
        ("exhaustive", "grid", 192, 576),
    ];
    for (preset, mode, single, mac) in cases {
        let plain = plan_json(&["--preset", preset, "--mode", mode]);
        assert_eq!(plain["plan"]["expanded"], single, "{preset} {mode}");
        let on_mac = plan_json(&[
            "--preset",
            preset,
            "--mode",
            mode,
            "--profile",
            "apple-silicon-32gb",
        ]);
        assert_eq!(on_mac["plan"]["expanded"], mac, "{preset} {mode} on mac");
        let kept = on_mac["totals"]["runs"].as_u64().unwrap();
        let dropped = on_mac["totals"]["dropped"].as_u64().unwrap();
        assert_eq!(kept + dropped, mac, "trimming accounts for every run");
    }
}

#[test]
fn flags_override_the_preset() {
    let json = plan_json(&[
        "--vary",
        "concurrency=2,4",
        "--exclude",
        "model=qwen3-30b-a3b",
        "--only",
        "context=4k",
    ]);
    // quick: 3 models × (1 + 1 context + 2 concurrency) = 12; minus 4 for the MoE model;
    // `only` 4k drops the 2 remaining 16k runs.
    assert_eq!(json["plan"]["expanded"], 12);
    assert_eq!(json["plan"]["excluded"], 4);
    assert_eq!(json["plan"]["outside_only"], 2);
    assert_eq!(json["totals"]["runs"], 6);
}

#[test]
fn text_plan_shows_counts_downloads_and_time() {
    let out = shakedown()
        .args(["plan", "--profile", "apple-silicon-32gb"])
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("3 engines × 3 models × (1 + 1) = 18"),
        "{text}"
    );
    assert!(text.contains("Downloads  6 sets"), "{text}");
    assert!(text.contains("Time       ~"), "{text}");
    assert!(
        text.contains("rough guesses until `shakedown probe`"),
        "{text}"
    );
}

#[test]
fn config_file_errors_point_at_the_line() {
    let dir = std::env::temp_dir().join(format!("shakedown-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bad.yaml");
    std::fs::write(&path, "preset: quick\ndefaults:\n  quant: 3bit\n").unwrap();
    let out = shakedown()
        .args(["plan", "--config"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("bad.yaml:3:"), "{err}");
    assert!(err.contains("3bit"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_flags_say_what_to_use() {
    let out = shakedown()
        .args(["plan", "--vary", "colour=red"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(
        err.contains("quant, context, concurrency, topology"),
        "{err}"
    );
}

#[test]
fn config_schema_matches_committed_schema() {
    let out = shakedown().args(["config", "schema"]).output().unwrap();
    let committed =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/schemas/config.json"))
            .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap(), committed);
}

#[test]
fn resolve_prints_every_value() {
    let out = shakedown()
        .args(["config", "resolve", "--preset", "standard"])
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(
        text.contains("preset: standard") && text.contains("per_run_timeout: 20m"),
        "{text}"
    );
}

#[test]
fn unimplemented_commands_exit_with_2() {
    shakedown().arg("share").assert().code(2);
}

#[test]
fn report_without_plans_says_how_to_start() {
    let out = shakedown().arg("report").output().unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("shakedown run"), "{err}");
}

#[test]
fn sixteen_gb_profile_leaves_out_models_that_cannot_fit() {
    let json = plan_json(&["--preset", "standard", "--profile", "m2-16gb-macbook-air"]);
    let models: std::collections::BTreeSet<&str> = json["plan"]["runs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["spec"]["axes"]["model"].as_str().unwrap())
        .collect();
    assert_eq!(
        models.into_iter().collect::<Vec<_>>(),
        ["qwen3-1.7b", "qwen3-14b", "qwen3-4b", "qwen3-8b"]
    );
}
