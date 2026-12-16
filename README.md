# shakedown

A tool to automatically detect hardware and run a suite of LLM tests.
Point it at your hardware (one machine, several GPUs, or linked machines such as two DGX Sparks), pick a suite, and come back to a full report.
It handles hardware probing, prediction, downloads, engine setup, runs, cleanup and comparison by itself.

## Status

Phase 1 is done: on a 32GB M4 Mac mini, `shakedown` discovers the machine, probes it, downloads models and llama.cpp, runs the `quick` suite on llama.cpp (Metal), resumes after a kill, and writes an HTML report.
MLX and Ollama runs are skipped until phase 2.
See [`docs/PHASE1-REPORT.md`](docs/PHASE1-REPORT.md).

## Try it

```sh
cargo run -- plan
cargo run -- plan --preset standard --vary concurrency=1,4 --exclude engine=ollama
cargo run -- config resolve --preset exhaustive
cargo run -- config schema
```

Config merges in this order: built-in base, preset (`quick`, `standard`, `exhaustive`), hardware profile, your `--config` file, then command-line flags.
Presets live in [`presets/`](presets), profiles in [`profiles/`](profiles), models and suites in [`suites/catalog.yaml`](suites/catalog.yaml).

## Development

```sh
just lint   # rustfmt, clippy -D warnings, taplo, yamllint
just test   # cargo test --workspace
just update-golden   # rewrite committed schemas and resolved-config fixtures
```

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
