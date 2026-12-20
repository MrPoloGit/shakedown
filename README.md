# shakedown

A tool to automatically detect hardware and run a suite of LLM tests.
Point it at your hardware (one machine, several GPUs, or linked machines such as two DGX Sparks), pick a suite, and come back to a full report.
It handles hardware probing, prediction, downloads, engine setup, runs, cleanup and comparison by itself.

## Status

Phase 2 is done: on a 32GB M4 Mac mini, `shakedown` compares llama.cpp, MLX and Ollama on the same models, with a "best for…" summary, prediction accuracy and a concurrency sweep in the report.
See [`docs/PHASE1-REPORT.md`](docs/PHASE1-REPORT.md) and [`docs/PHASE2-REPORT.md`](docs/PHASE2-REPORT.md).

## Try it

```sh
cargo run -- plan
cargo run -- plan --preset standard --vary concurrency=1,4 --exclude engine=ollama
cargo run -- config resolve --preset exhaustive
cargo run -- config schema
```

Config merges in this order: built-in base, preset (`quick`, `standard`, `exhaustive`), hardware profile, your `--config` file, then command-line flags.
Presets live in [`presets/`](presets), profiles in [`profiles/`](profiles), suites in [`suites/catalog.yaml`](suites/catalog.yaml), and models in [`suites/catalog/`](suites/catalog) (one file per company, plus `extrallms.yaml` for third-party fine-tunes).

See [`docs/USAGE.md`](docs/USAGE.md) for the full how-to: every command, writing config files, connect-only engines, and adding a model to the catalog.

## Development

```sh
just lint   # rustfmt, clippy -D warnings, taplo, yamllint
just test   # cargo test --workspace
just update-golden   # rewrite committed schemas and resolved-config fixtures
```

## Licence

Licensed under the [MIT licence](LICENSE).
