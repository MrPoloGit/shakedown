# shakedown style guide

Short rules. When in doubt, match the code around you and keep it boring.

---

## 1. Comments

**Every comment is at most 3 lines, in every file type.** This applies to Rust `//`, `///` and `//!`, and to `#`, `<!-- -->`, `/* */`, `--` and any other comment syntax (see §11).

- Say *why*, not *what*. The code says what.
- If you need more than 3 lines, the code is too clever or the explanation belongs in `docs/`. Split the function, rename things, or link the doc.
- Doc comments (`///`) on every public item: one line saying what it is or does, optionally up to two more for a key constraint or error case.
- No commented-out code. Delete it; git remembers.
- `TODO` and `FIXME` must name an issue: `// TODO(#42): handle MoE expert counts`.
- No banner or divider comments.

```rust
// Good
/// Streams one request and returns timing for each received chunk.
/// Fails if the first chunk doesn't arrive within `ttft_timeout`.
pub async fn stream_once(...) -> Result<StreamTiming> { ... }

// Engines often report ready before the model is loaded,
// so we also wait for one successful completion.
ready_with_probe(&ep).await?;

// Bad: says what, not why
// increment the counter
count += 1;
```

---

## 2. Formatting and lints

- `cargo fmt` with the repo `rustfmt.toml`. CI rejects unformatted code.
- `cargo clippy --all-targets -- -D warnings`. Don't silence a lint without a ≤3-line comment saying why.
- Line width 100.
- Imports grouped: std, external crates, workspace crates, then `crate::`/`super::`.

---

## 3. Naming

- Types `UpperCamelCase`, functions and variables `snake_case`, constants `SCREAMING_SNAKE_CASE`.
- Units in names when not using a newtype: `timeout_ms`, `size_bytes`, `bandwidth_gbps`.
- Prefer newtypes for units that cross module boundaries: `Bytes`, `Millis`, `TokensPerSec`.
- Booleans read as questions: `is_ready`, `has_swap`, `should_retry`.
- No abbreviations beyond common ones (`ctx`, `cfg`, `tx/rx`, `id`).

---

## 4. Errors

- Library crates: typed errors with `thiserror`. Binary crate: `anyhow` with `.context(...)`.
- No `unwrap()` or `expect()` outside tests, except for invariants that truly can't fail; those use `expect("why this can't fail")`.
- Engine failures are data, not panics. Map them to `FailureReason` and keep going.
- Error messages say what happened and what to do: `"llama-server didn't become ready in 120s; see logs at {path}"`.

---

## 5. Structure

- Functions under ~50 lines; split when longer.
- One concept per module. Files over ~500 lines get split.
- Keep platform code behind `#[cfg(target_os = "...")]` in its own module (`discover/macos.rs`, `discover/linux.rs`).
- Pure logic (config, planner, predictor) has no I/O, so it can be tested without mocks.
- Side effects go through traits (`Engine`, `Clock`, `Fs`, `ProcessRunner`) so tests can swap them.

---

## 6. Async and processes

- tokio everywhere; no blocking calls on async threads. Use `spawn_blocking` for heavy file or probe work.
- Every external wait has a timeout.
- Every spawned process has an owner that kills it on drop and on Ctrl-C.
- Use monotonic time (`Instant`) for measurements; wall-clock only for timestamps in records.

---

## 7. Safety rules for the tool's behaviour

- Never change system settings (GPU memory limit, sysctl, drivers). Detect and explain instead.
- Never write outside shakedown's own directories, except where the user configured a path.
- Only delete files shakedown created; check the ownership record first.
- Never touch the user's own Ollama, Python, or model folders unless they point shakedown at them.
- Never log or store tokens, passwords, hostnames in shared bundles.

---

## 8. Tests

- Unit tests next to code in `#[cfg(test)] mod tests`. End-to-end tests in `/tests`.
- Test names say the behaviour: `trims_variations_before_baselines`.
- Golden files under `testdata/`, one folder per source (`macos/sysctl/`, `llamacpp/b1234/`).
- Property tests with proptest for planner and predictor invariants.
- Tests that need a GPU or real model are `#[ignore]` with a reason and run on hardware CI.
- Each bug fix comes with a test that fails without it.

---

## 9. Dependencies

- Add a crate only when it saves real work; note why in the PR.
- Prefer well-maintained crates with permissive licences (checked by cargo-deny).
- Use rustls, not OpenSSL, for portable builds.
- Pin engine versions in data files, never in code.

---

## 10. Commits and PRs

- Small PRs, one change each.
- Commit messages: imperative summary under 72 chars, e.g. `Add swap watch to macOS telemetry`.
- PR description: what, why, how it was tested. Link the checklist item.
- CI green before merge.

---

## 11. Other file types

### 11.1 Rules for every file
- UTF-8, LF line endings, final newline, no trailing whitespace.
- Indent with spaces, never tabs, except where the format requires tabs (Makefiles).
- Comments at most 3 lines, saying why (§1). Formats without comments (JSON) put explanations in the nearest doc or schema `description`.
- No secrets, tokens, hostnames or personal paths in committed files. Use placeholders like `<HF_TOKEN>` or `~/models`.
- File and folder names: `kebab-case` for data and config files, `snake_case` for Rust modules, as the tool expects otherwise (`Cargo.toml`, `README.md`).
- An `.editorconfig` at the repo root sets these rules for editors.

### 11.2 Formatter and lint per type
Every type below is checked in CI. Run `just fmt` and `just lint` (or the listed tools) before committing.

| Type | Formatter | Linter / check |
|---|---|---|
| Rust | rustfmt | clippy `-D warnings` |
| TOML | taplo fmt | taplo check |
| YAML | prettier (or yamlfmt) | yamllint + JSON schema validation for config, suites, presets, profiles |
| JSON | prettier | JSON schema validation where a schema exists |
| Markdown | prettier | markdownlint, lychee (link check) |
| Shell | shfmt `-i 2` | shellcheck |
| Python (engine helpers only) | ruff format | ruff check |
| Metal / CUDA / C | clang-format | compiler warnings as errors |
| SQL migrations | sqlfluff (sqlite dialect) | sqlfluff lint |
| HTML / CSS / JS (report templates) | prettier | eslint for JS |
| Dockerfile | — | hadolint |
| GitHub Actions | prettier | actionlint |

### 11.3 YAML (config, suites, presets, profiles, CI)
- 2-space indent; no tabs; no document start `---` unless a file holds several documents.
- Keys `snake_case`. Enum values lower `kebab-case`: `one-at-a-time`, `tensor-parallel-2`.
- Quote strings that could be misread: versions (`"0.32"`), `on`/`off`/`yes`/`no`, anything starting with a digit or special character.
- Units written into values or keys, never implied: `disk: 300GB`, `timeout: 20m`, `context: 8k`, or `size_bytes: 1234`.
- Lists of scalars inline when short (`[1, 4, 8]`), block style when long or nested.
- No anchors or aliases (`&`, `*`) in user-facing files; they confuse readers. Fine in CI files if they remove real repetition.
- Every user-facing file has a schema; first line points to it: `# yaml-language-server: $schema=../schemas/config.json`.
- Order keys the same way as the schema, so diffs stay small.

### 11.4 JSON (schemas, results, exports, fixtures)
- 2-space indent, keys `snake_case`, no trailing commas.
- Machine output (results, bundles) uses stable key order and includes a top-level `"schema_version"`.
- Numbers keep their units in the key name: `ttft_ms`, `gen_tokens_per_s`, `peak_mem_bytes`.
- Timestamps in RFC 3339 UTC: `"2026-12-13T18:04:05Z"`.
- No `null` for "not measured"; omit the key, and document that in the schema.
- Golden fixtures are pretty-printed so diffs are readable.

### 11.5 TOML (Cargo, rustfmt, deny, taplo, tool configs)
- Formatted by taplo; tables in a consistent order: `[package]`, `[features]`, `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`.
- Dependencies sorted alphabetically; shared versions in `[workspace.dependencies]` and referenced with `workspace = true`.
- Version requirements as plain `"1.2"`, not `"^1.2"` or `"*"`. Pin exact (`"=1.2.3"`) only with a ≤3-line comment saying why.
- Features named `kebab-case`.

### 11.6 Markdown (README, docs, plan, checklist)
- One `#` title per file; headings increase one level at a time.
- One sentence per line in docs is optional but encouraged: smaller diffs.
- Fenced code blocks always name the language (`rust`, `yaml`, `sh`, `text`).
- Commands shown without a `$` prompt unless output follows.
- Relative links between repo files; check links in CI.
- Tables for comparisons; lists for steps. Keep lines readable without a renderer.
- Checklists use `- [ ]`; each item small enough to tick in one PR.

### 11.7 Shell scripts (install, CI, dev helpers)
- Start with `#!/usr/bin/env bash` and `set -euo pipefail`.
- Quote every variable: `"$var"`. Use `[[ ]]`, not `[ ]`.
- Functions for anything used twice; `main "$@"` at the bottom for scripts over ~30 lines.
- No `curl | sh` of third-party scripts in project scripts. Download, verify a checksum, then run.
- Keep scripts short. Logic over ~100 lines moves into Rust (or `xtask`).
- Must pass shellcheck with no disabled checks unless a ≤3-line comment says why.

### 11.8 Python (only for engine helpers run inside engine environments)
- Python appears only where an engine requires it (e.g. small MLX launch shims). Core logic stays in Rust.
- One file per helper, no shared package; dependencies pinned in the engine's lockfile.
- Type hints on every function; formatted and linted with ruff.
- Talks to shakedown only via arguments, stdout JSON lines and exit codes.

### 11.9 Metal, CUDA and C (probe kernels)
- One kernel per file; file name matches the kernel: `copy_bandwidth.metal`, `matmul_fp16.cu`.
- clang-format with the repo `.clang-format`.
- Every kernel has a matching Rust test that checks results, not just that it runs.
- Sizes, block counts and iterations come from Rust, never hard-coded in the kernel, unless the kernel requires a compile-time constant (comment why).

### 11.10 SQL (SQLite migrations)
- Files numbered and never edited after merge: `0001_init.sql`, `0002_add_power.sql`.
- Keywords uppercase, identifiers `snake_case`, tables plural (`runs`, `metrics`).
- Each migration runs inside a transaction and has a test that applies all migrations to an empty database.
- No data deletion in migrations without a ≤3-line comment and a release note.

### 11.11 HTML templates, CSS, JS (reports)
- Reports are single self-contained files: no CDN links, no external fonts or trackers.
- Templates escape all values by default (askama does); never mark data as safe unless it's generated by our code.
- CSS uses custom properties for colours so light and dark themes work; no inline styles in templates.
- JS is plain ES modules, no framework; data embedded as one JSON block read at startup.
- Reports must open and work offline in current Safari, Chrome and Firefox.

### 11.12 Dockerfiles (Linux engine images)
- Base images pinned by digest, not tag.
- One engine per image; non-root user; no secrets in layers.
- Labels record engine name, version and source commit.
- Must pass hadolint.

### 11.13 CI workflows (GitHub Actions)
- Third-party actions pinned to a full commit SHA, with the version in a trailing comment.
- Least permissions: `permissions: contents: read` by default.
- Jobs named for what they check: `lint`, `test-macos`, `test-linux`, `hardware-mac-mini`.
- Hardware jobs only on self-hosted runners and never on pull requests from forks.

### 11.14 Test data (`testdata/`)
- Real outputs captured from tools, stored unedited, one folder per source and version: `testdata/llamacpp/b1234/server.log`.
- A short `SOURCE.md` per folder: tool version, machine, date, command used.
- Scrub hostnames, usernames and paths before committing; replace with fixed placeholders.
- Large files (over ~1 MB) are trimmed to the part the test needs.

### 11.15 Anything not listed
- Use the format's common formatter if one exists, and add it to the table in §11.2.
- Follow §11.1.
- If a new type shows up more than once, add a short section here in the same PR.


