# Handover

State of shakedown as of 2026-12-14, for picking the work up on a new machine.

## Where things are

- **Code:** all of it is on `main` and pushed. The latest commit is `3d4a635` ("first part of phase 1 has been done"). Phase 0 is done. Phase 1 is fully built, but it has only been tested with a fake engine (see "What's left").
- **Planning docs are not in git.** `docs/` is gitignored on purpose and holds `PLAN.md`, `CHECKLIST.md`, `PHASE1-REPORT.md`, `PRIOR-ART.md` and `STYLE.md`. **Copy the `docs/` folder to the new machine by hand** (AirDrop, USB, scp). `PHASE1-REPORT.md` has the full detail of what was built and verified.
- **Local state that doesn't need moving:** `~/.shakedown/` holds results, probe cache, downloads and engine builds. All of it is per machine and rebuilt automatically. `target/` is build output.

## Setting up the new machine

1. Clone: `git clone git@github.com:MrPoloGit/shakedown.git`, then copy `docs/` in.
2. Rust: install rustup. `rust-toolchain.toml` pins 1.96.0 with clippy and rustfmt, so it installs on first build.
3. Check tools used by CI and the `justfile`:
   - `brew install just taplo`
   - `pipx install yamllint sqlfluff`
   - `cargo install cargo-deny`

   None of these were on the old machine's PATH, so `just lint` and `just deny` have never passed locally. `cargo deny check` may need the `aws-lc-sys` licence (comes in with reqwest's rustls) added to `deny.toml`.
4. Verify: `cargo build && cargo test --workspace`. This needs no model and no network. Expect 165 passing tests: about 20s total, most of it the runner resume test.
5. If you'll download gated models, set `HF_TOKEN` or run `hf auth login`.

## Repo map

| Path | What |
|---|---|
| `src/main.rs`, `src/commands.rs`, `src/render.rs` | CLI: `plan`, `config`, `discover`, `probe`, `run`, `report`, `explain` (`share` exits 2 until Phase 4) |
| `src/config/`, `src/plan/` | Presets, profiles, flags → resolved config → run matrix (Phase 0) |
| `src/discover/` | Machine facts (macOS only so far). Pure parsers in `parse.rs` |
| `src/probe/` | CPU/GPU bandwidth, Metal FP16 matmul, SSD reads. Metal kernels in `src/probe/kernels/` |
| `src/predict/` | Fit and speed predictions, plus calibration |
| `src/models/` | Catalogue types, downloader (resume + SHA-256), owned-file cache |
| `src/engines/` | Engine trait, llama.cpp adapter, process handling, install |
| `src/load/` | Streaming client, workloads, prompts sized to exact token counts, stats |
| `src/telemetry/`, `src/run/` | Memory/swap watch; the resumable runner state machine and its events |
| `src/report/` | HTML, JSON and CSV reports |
| `src/store/` | SQLite results store and migrations |
| `suites/catalog.yaml` | Models pinned to HF repo, revision, file, size and SHA-256 |
| `engines/releases.yaml` | Pinned llama.cpp build (b13171) with checksums |
| `presets/`, `profiles/` | Built-in config layers |
| `crates/shakedown-testkit/` | Fake OpenAI-compatible engine (`fake-engine`), a file server, and the process-level tests |
| `testdata/` | Captured command output (serials scrubbed), resolved-config golden files, llama.cpp log fixtures |

## Things that will trip you up

- **Process-level tests live in the testkit crate:** the engine contract, download, and runner resume tests (`crates/shakedown-testkit/tests/`). Only the package that owns `fake-engine` can find its binary path.
- **`runner_resume` is macOS-only.** Memory telemetry reads `vm_stat`.
- **Environment variables:**
  - `SHAKEDOWN_HOME` moves `~/.shakedown`; the CLI tests point it at a temp dir.
  - `SHAKEDOWN_NO_AUTO_PROFILE=1` turns off machine detection in `plan`.
  - `SHAKEDOWN_UPDATE_GOLDEN=1` (or `just update-golden`) rewrites goldens after an intended change.
  - `HF_ENDPOINT` points downloads elsewhere.
- **Hardware profiles are matched by machine name.** Discovery builds a name from chip, memory and product, like `m2-16gb-macbook-air`.
  - If `profiles/<that-name>.yaml` exists and is registered in `src/config/layers.rs`, it's used.
  - Otherwise Apple Silicon with 24–48 GB falls back to `apple-silicon-32gb`.
  - Anything else gets the base defaults.

  **On the new machine, run `shakedown discover`** to see its name and whether it needs its own profile.
- **`unsafe` is denied workspace-wide.** It's allowed only in `src/sys.rs` and `src/probe/metal.rs`.
- **Settings shakedown never changes:** the GPU wired limit (`iogpu.wired_limit_mb`) is read only.
- **Phase 1 only runs llama.cpp.** mlx and ollama runs in a plan are skipped as unsupported until Phase 2.

## What's left in Phase 1

None of these need code first; they need a real machine and real models.

1. **First real llama-server run.** Running the downloaded binary was blocked on the old machine, so none of the following has been checked against the real engine:
   - the launch flags (`--fit off`, `--no-webui`);
   - the `/tokenize` response;
   - streaming `usage`;
   - OOM messages.

   Start small with `shakedown run --only model=qwen3-1.7b`, then read the report and `shakedown explain <run-id>`.
2. **Replace the hand-written log fixtures** in `testdata/llamacpp/b13171/` with real startup and OOM logs. Its README says how.
3. **Time `shakedown probe`.** The target is under 2 minutes; it hasn't been timed end to end.
4. **Exit check on the 32 GB M4 Mac mini:**
   - `shakedown` runs `quick` end to end with no manual steps;
   - `kill -9` mid-run, run again, and it resumes and finishes.
5. **Check prediction accuracy.** The efficiency defaults (generation 0.7, prompt 0.5) are guesses. Compare "Predicted gen" with measured in the first report; calibration then updates automatically.
6. **Get `just lint` and `just deny` passing locally,** then confirm CI on GitHub is green.

## Open decisions

- Rename `apple-silicon-32gb` to a machine profile (e.g. `m4-32gb-mac-mini`)? If so, keep the size-based fallback for other 24–48 GB Macs.
- TUI: keep it in Phase 6 or bring it forward? The runner already sends structured events (`src/run/events.rs`), so a TUI is another listener.
- Discovery is macOS-only. The node format (board, OS details, memory layout, drives, volumes) is ready for Linux; filling it is Phase 3 work.

## Working with Claude on the new machine

Claude's memory notes are per machine, so they won't come across. The one standing rule: `docs/` stays local and gitignored. Tick `CHECKLIST.md` there, but never link to `docs/` from committed files.
