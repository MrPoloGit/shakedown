# shakedown checklist

Tick items as they land. Each phase ends with its exit check; don't start the next phase until it passes.
See `PLAN.md` for detail and `STYLE.md` for code rules.

---

## Phase 0: Skeleton

### Prior art (before writing config code)
- [x] Read KITT's engine profiles and campaign format; note what to adopt — see PRIOR-ART.md
- [x] Read sparkrun recipe format; confirm it can be imported later — see PRIOR-ART.md
- [ ] Try asiai and LocalBench on the Mac mini; note gaps and good ideas

### Repository
- [x] Cargo workspace with crates from plan §5.2 (empty libs compile)
- [x] `rust-toolchain.toml` pinned to a stable version, 2024 edition
- [x] `rustfmt.toml`, `clippy.toml`, `deny.toml` (cargo-deny for licences and advisories)
- [x] Licence chosen and added (MIT or Apache-2.0)
- [x] README with one-paragraph description and status
- [ ] CI: fmt check, clippy `-D warnings`, tests, on macOS (Apple Silicon) and Linux — workflow written; not yet run on GitHub

### Core types (`shakedown-core`)
- [x] `NodeInfo`, `DeviceInfo`, `RunSpec`, `Metrics`, `RunStatus`, `FailureReason`
- [x] Units as newtypes (`Bytes`, `TokensPerSec`, `Millis`) with conversions tested
- [x] Error types with `thiserror`

### Config (`shakedown-config`)
- [x] Schema: `preset`, `hosts`, `defaults`, `vary`, `mode`, `exclude`, `only`, `limits`
- [x] Presets: `quick`, `standard`, `exhaustive`
- [x] Hardware profile: `apple-silicon-32gb` (others later)
- [x] Merge order: preset → profile → file → CLI flags
- [x] Clear error messages with file location for bad config
- [x] JSON schema export (`shakedown config schema`)
- [x] Resolved config serialises to YAML with every value filled in

### Planner (`shakedown-plan`)
- [x] Modes: `defaults`, `one-at-a-time`, `grid`
- [x] `exclude` and `only` filters
- [x] Run IDs stable across re-planning (hash of resolved run)
- [x] Ordering: baselines first, then smallest model first
- [x] Budget trimming (time, disk) that keeps baselines; reports what was dropped
- [x] proptest: count matches formula; excluded combos never appear; baselines never trimmed before variations

### Store (`shakedown-store`)
- [x] SQLite schema + migrations: plans, runs, transitions, metrics, logs, probes
- [x] Every state transition written before acting
- [x] Resume query: next unfinished run

### Testkit (`shakedown-testkit`)
- [x] Fake OpenAI-compatible server: configurable delay, tokens/s, chunk size
- [x] Fault modes: crash, hang, slow start, OOM-style error, garbage output

### CLI
- [x] `shakedown plan` prints run count, run list, estimated downloads and time (dummy estimates OK)
- [x] `--preset`, `--vary`, `--only`, `--exclude`, `--config`

**Exit check:** `shakedown plan` gives correct counts for every preset × mode; CI green on macOS and Linux.

---

## Phase 1: Mac, one engine (llama.cpp Metal)

### Discovery (macOS)
- [x] Chip name, CPU cores (performance/efficiency), total memory
- [x] GPU wired-memory limit (read only; never changed)
- [x] macOS version, free disk on cache volume, SSD model
- [x] Current memory pressure and swap usage
- [x] Golden-file tests for `sysctl` / `system_profiler` / `vm_stat` output

### Probes
- [x] CPU memory bandwidth (STREAM-style, multithreaded)
- [x] GPU/unified memory bandwidth (Metal copy kernel)
- [x] GPU compute (Metal matmul, FP16)
- [x] SSD sequential and random read (uncached reads, `F_NOCACHE`)
- [x] Probe cache keyed by hardware + OS version; `--thorough` flag
- [x] Plausibility ranges; outliers flagged
- [x] Total default probe time under 2 minutes (3 s on the 32GB M4 Mac mini)

### Prediction (`shakedown-predict`)
- [x] Fit: weights + KV cache at context + overhead vs GPU wired limit
- [x] Generation speed from bandwidth and active bytes per token
- [x] Prompt speed from compute
- [x] Per-engine efficiency factors with defaults
- [x] Every prediction carries its inputs (shown in `shakedown explain <run>`)

### Models (`shakedown-models`)
- [x] Suite file format with pinned repo + revision + file per format
- [x] `quick` suite for 32GB Apple Silicon (plan §5.6)
- [x] Downloader: resume, checksum verify, progress, disk budget
- [x] Cache with ownership record; only delete what shakedown downloaded
- [x] Hugging Face token read from user's existing config if present

### Engine: llama.cpp (Metal)
- [x] Download pinned release binary into shakedown's directory; verify checksum (run against GitHub on the Mac mini)
- [x] Launch `llama-server` with free port, context, GPU layers, logs captured
- [x] Readiness check with timeout
- [x] Clean stop (SIGTERM, then SIGKILL after grace period); confirm process gone
- [x] Contract tests against fake server; golden tests for log parsing (fixtures are real b13171 captures)

### Load generator (`shakedown-load`)
- [x] Streaming client; monotonic timing
- [x] Exact token counts using model tokenizer (via the engine's own `/tokenize`, not the `tokenizers` crate)
- [x] Handles multiple tokens per chunk
- [x] Workloads: prompt-heavy, generation-heavy, mixed; context depths
- [x] Warmup, then ≥3 repeats; mean and spread
- [x] Metrics: prompt tok/s, generation tok/s, TTFT, inter-token p50/p95, load time

### Telemetry
- [x] Peak memory of engine process
- [x] Swap watch: abort run and record `Swapping` if swap grows during run
- [x] Idle check before each run (warn on heavy memory/GPU users)

### Runner (`shakedown-run`)
- [x] State machine from plan §5.4
- [x] Per-run timeout; failure reasons recorded with logs
- [x] Cleanup verified after every run (process gone, memory back near baseline)
- [x] Resume after kill -9 at every state (tested with the fake engine; also on the Mac mini with a real llama-server, which was found and stopped)
- [x] Skip hopeless runs after OOM in same family
- [x] Recalibrate predictions after each run

### Report (`shakedown-report`)
- [x] HTML report: hardware, probes, results table, failures, predicted vs measured
- [x] JSON and CSV export
- [x] Raw logs linked per run

**Exit check (passed 2026-12-15):** on the 32GB M4 Mac mini, `shakedown` ran `quick` end to end with no manual steps; kill -9 mid-run and resume completed correctly. MLX and Ollama runs in `quick` are skipped as unsupported until phase 2.

---

## Phase 2: Mac, three engines (first personally useful release)

- [x] uv bootstrap: download pinned uv into shakedown's directory
- [x] MLX adapter: build isolated env per pinned version; launch mlx-lm server
- [x] Ollama adapter: pinned binary, private model dir and port so the user's Ollama is untouched
- [x] Format mapping: one logical model → GGUF / MLX / Ollama tag; bits per weight recorded
- [x] Comparison labels when formats differ
- [x] Sanity check prompts at temperature 0; flag broken output
- [x] Variance-triggered reruns
- [x] Self-correcting predictions; prediction error in report
- [x] "Best for…" summary (one user, longest context, smallest memory)
- [x] Concurrency sweep (1, 2, 4) on Mac
- [x] Live progress view (simple line output; full TUI later) — carried over from phase 1, unchanged
- [x] llama-bench cross-check: HTTP numbers within documented margin
- [x] Metric definitions match llama-benchy; `--format llama-benchy` export
- [x] Run asiai and LocalBench on the same Mac and models; explain any gaps vs shakedown numbers — see PHASE2-REPORT.md
- [x] Repeatability: same suite twice within 5% generation speed

**Exit check (passed 2026-12-15/16):** MLX, llama.cpp and Ollama compared on the same models on the 32GB M4 Mac mini, with "best for…" and comparison tables in the report. See PHASE2-REPORT.md.

---

## Phase 3: Linux single machine + multi-GPU
- [ ] Linux discovery (CPU, RAM, GPUs, PCIe/NVLink map, drivers)
- [ ] CUDA probes (bandwidth, compute, host↔device, GPU↔GPU)
- [ ] Container runtime detection; engines pinned by digest
- [ ] llama.cpp CUDA adapter; vLLM adapter
- [ ] Topologies: each GPU alone, layer split, tensor parallel, one copy per GPU
- [ ] Aggregate throughput measurement for one-copy-per-GPU

**Exit check:** `quick` runs on an NVIDIA Linux box; multi-GPU setups generated and run.

## Phase 4: Two nodes
- [ ] Agent binary deployed over SSH; JSON-lines protocol; version handshake
- [ ] Preflight: SSH, clocks, link speed, matching memory, driver versions
- [ ] Interconnect probes (wrap nccl-tests / perftest when present)
- [ ] Recipe importer: sparkrun, eugr spark-vllm-docker and NVIDIA recipe files → shakedown setups
- [ ] Imported recipes pinned (image digest, model revision) and used as baseline setups
- [ ] Node-to-node model copy over fast link
- [ ] Topologies: each node alone, tensor parallel across nodes, one copy each
- [ ] Chaos: node dies mid-run, network drop

**Exit check:** two Sparks tested in all three setups from one command.

## Phase 5: SSD streaming
- [ ] Streaming engine adapter(s), Mac first
- [ ] Streaming predictor (range, with cache hit assumptions shown)
- [ ] Cold vs warm runs reported separately
- [ ] Cache size recorded

**Exit check:** model larger than 32GB benchmarked on the Mac mini, predicted range vs measured shown.

## Phase 6: Sharing and polish
- [ ] Signed result bundle; preview before upload; hostnames/usernames/paths/tokens stripped (tested)
- [ ] Compare two bundles
- [ ] Full ratatui live view
- [ ] Notifications (desktop, webhook)
- [ ] Docs: install, quick start, config reference, adding an engine
- [ ] Release binaries for macOS ARM, Linux x86/ARM

**Exit check:** outside testers run it on hardware we don't own.

---

## Every release
- [ ] Unit, property, contract and integration tests green on macOS and Linux
- [ ] Mac mini nightly `quick` green 3 days running
- [ ] No unexplained speed drops vs previous release
- [ ] Prediction error within threshold
- [ ] Chaos suite green
- [ ] After-test checks: no leftover processes, memory back to baseline, no files outside shakedown dirs, no system settings changed

