# shakedown checklist

Tick items as they land. Each phase ends with its exit check; don't start the next phase until it passes.
See `PLAN.md` for detail and `STYLE.md` for code rules.

---

## Phase 0: Skeleton

### Prior art (before writing config code)
- [x] Read KITT's engine profiles and campaign format; note what to adopt — see PRIOR-ART.md
- [x] Read sparkrun recipe format; confirm it can be imported later — see PRIOR-ART.md
- [x] Try asiai and LocalBench on the Mac mini; note gaps and good ideas — done in phase 2, see PHASE2-REPORT.md and PRIOR-ART.md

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

## Phase 2 extras: Mac engine expansion and new features

Started after phase 2's exit check already passed; not required for it, tracked separately so
nothing gets lost. See PRIOR-ART.md for the research behind the engine choices below.

- [x] Connect-only engine plumbing (`Engine::connect_only`, `drive_connect_only`, optional
      process/pid threaded through `guarded`/`Sampler`) — shared groundwork for engines shakedown
      never installs or launches itself
- [x] LM Studio adapter (connect-only) — `src/engines/lmstudio.rs`
- [x] mtplx adapter (pip-installed) — `src/engines/mtplx.rs`
- [x] vmlx adapter (pip-installed) — `src/engines/vmlx.rs`
- [x] vllm-mlx adapter (pip-installed) — `src/engines/vllm_mlx.rs`
- [x] oMLX adapter (connect-only) — `src/engines/omlx.rs`
- [x] Real-hardware verification run of mtplx, vmlx, vllm-mlx (pip-installed): all three ran
      cleanly against `qwen3-1.7b` at both 4k and 16k context with real generation throughput
      measured. Also re-confirmed llama.cpp, mlx and ollama still work correctly after the Part A
      connect-only refactor (`src/run/attempt.rs`, `src/run/mod.rs`, `src/telemetry/mod.rs`).
      A real bug surfaced and was fixed during this: `commands::stress` saved its ladder as a new
      plan but never requeued specs that were already `Done` from an unrelated earlier plan (the
      same engine/model/quant/context/concurrency combo has one global run id across all plans),
      so `run_one` hit an illegal `done → fetching` status transition. Fixed by calling the
      existing `requeue_finished` helper (the same one `run --force` uses) right after
      `store.save_plan` in `commands::stress`.
      LM Studio and oMLX (connect-only) remain unverified against a live server — needs the user
      to have the respective app installed and running first; not done in this pass.
- [x] Burst/concurrency stress test (`shakedown stress --engine <engine> --model <model>
      [--quant <quant>] [--context <context>]`) — escalates concurrency 1, 2, 4, 8, 16, 32, 64, 128,
      stopping at the first failure/skip or once per-request generation speed falls under half the
      concurrency=1 baseline; writes `results-stress.json` and `stress.html` per run. Run for real
      against llama.cpp + qwen3-1.7b: correctly ran levels 1/2/4/8/16, then stopped after level 16
      (26.2 tok/s, 34% of the concurrency=1 baseline of 76.7 tok/s) and reported a saturation point
      of 8 concurrent requests (60% of baseline, still above the 50% cutoff) — confirms it finds a
      real saturation point rather than running forever or stopping too early.
- [x] Qwen4-35B-A3B real-hardware run — added to `suites/catalog.yaml`: a GGUF source
      (unsloth's dynamic `UD-IQ1_S` quant, ~21.3GB, chosen specifically because it fits this Mac
      mini's 26.8GB GPU memory limit) and an MLX source (`mlx-community/Qwen4-35B-A3B-4bit`,
      ~32.2GB, which does not fit and is kept anyway as a deliberate over-capacity data point, per
      the plan file's note that an OOM result here is useful, not just a failure to fix). This
      model's hybrid linear/full-attention architecture doesn't fit the catalog's uniform
      `layers/kv_heads/head_dim` KV-cache formula; see the comment above its catalog entry for how
      that was approximated. See the engine-expansion plan file's final section for the full
      research.
      Real-hardware result: **llama.cpp succeeded** at both 4k and 16k context — 34.3 and
      34.1 tok/s generation, 349 and 306 tok/s prompt processing, ~12.6GB peak process RSS, well
      inside the 26.8GB GPU limit.
      The catalog's MLX source was first the plain `mlx-community/Qwen4-35B-A3B-4bit` (~32.2GB);
      the four MLX-family engines (mlx, mtplx, vmlx, vllm-mlx) were all correctly **skipped as
      won't-fit** by the existing memory predictor before downloading anything (33.4-33.7GB needed
      vs the 26.8GB limit, 125-126%). Swapped it for `mlx-community/Qwen4-35B-A3B-3bit-text`
      (~24.3GB, a real 3-bit dynamic quant with the vision tower dropped — fits with headroom) to
      get a genuine memory-fitting attempt instead. That attempt **downloaded and started** but
      failed to load: `ValueError: Model type qwen4_moe not supported` /
      `ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'`. Checked all four engines'
      installed `mlx_lm` packages directly (mtplx/vmlx bundle 0.31.3, vllm-mlx/mlx bundle 0.32.2) —
      none ships a `qwen4_moe.py` model file, so all four would fail identically; this is an
      external dependency gap (the pinned mlx_lm releases predate this architecture), not a
      shakedown bug, and not something worth fixing here. llama.cpp succeeding is because ggml-org
      (llama.cpp's own org) already added C++ support for this architecture when publishing its
      GGUF quants; the MLX ecosystem hasn't caught up yet. Revisit once mlx-lm adds `qwen4_moe`
      support. Raising `iogpu.wired_limit_mb` via `sudo sysctl` was considered to fit the plain
      4-bit MLX quant instead, but wouldn't have helped (the blocker is unsupported architecture,
      not memory) and is a system-level change outside what this pass makes without the user's
      explicit go-ahead anyway.
- [x] Quant/KV-type sweep (asiai/LocalBench-inspired feature) — `shakedown sweep --engine <e> --model <m>`.
      Tries every quant the catalogue has a source for on the engine's format, and — llama.cpp only,
      the one engine with a documented `--cache-type-k`/`--cache-type-v` flag — every KV-cache type
      (f16/q8_0/q4_0), holding weight quant at 4bit. Verified on real hardware: llama.cpp qwen3-1.7b
      4k, quant sweep gave 76.6/50.1/29.0 tok/s at 4bit/8bit/16bit (3.0/3.7/5.3 GB peak process
      memory, as expected); KV-cache sweep gave 76.1/74.3/73.8 tok/s at f16/q8_0/q4_0 with memory
      dropping from 3.0 GB to 1.8 GB — quantizing the KV cache costs little speed for real memory
      savings. `KvCacheType` (new, in `src/engines/mod.rs`) is carried as an out-of-band override on
      `LaunchSpec`/`run_single`, not a `RunAxes` field, so every KV-cache-type rung shares one `RunId`
      and must be requeued between rungs (same `requeue_if_finished` mechanism as the soak test below).
- [x] Soak/endurance test (asiai/LocalBench-inspired feature) — `shakedown soak --engine <e> --model <m>
      [--iterations N] [--duration DUR]`. Repeats the same measurement until a failure, a budget runs
      out, or peak memory of a later iteration grows past 1.5× the first iteration's (a likely-leak
      signal, checked from the 3rd iteration on). Every iteration reuses one identical `RunSpec`
      (same axes every time), so it's requeued via `Runner::requeue_if_finished` before each run — the
      same fix the stress test needed last session for the same underlying reason (run status is
      global by content hash). Verified on real hardware: llama.cpp qwen3-1.7b 4k, 5/5 iterations
      completed at a steady ~76-77 tok/s with no memory growth, correctly reaching the iteration limit
      without a false leak alarm.
- [x] Agentic prefix-cache reuse test (asiai/LocalBench-inspired feature) — `shakedown prefix-cache
      --engine <e> --model <m>`. Launches the engine once (new `Runner::launch_live`/`stop_live`,
      outside the normal tracked-run lifecycle — no plan/store involvement), then sends 5 completions
      sharing a long fixed "prefix" (simulating an agent's repeated system-prompt/tool-schema block)
      plus a short unique suffix per turn, with the engine's own prompt cache deliberately left on
      (`stream::stream_once_with_cache`, new — every other measurement in shakedown turns the cache
      off for comparability; this is the one exception), then the same against a control sequence with
      no shared prefix. Verified on real hardware: llama.cpp qwen3-1.7b 8k — shared-prefix turns 2-5
      dropped from ~1740ms to ~78ms time-to-first-token with ~1654 of ~1697 prompt tokens reported
      cached; the control sequence stayed flat at ~1740ms throughout with 0-1 cached tokens. Verdict
      correctly said "prefix-cache reuse observed".

### Backlog (blocked on the user, not actionable by shakedown alone)

- [ ] **LM Studio and oMLX real-hardware verification.** Both adapters are built and unit-tested
      (`src/engines/lmstudio.rs`, `src/engines/omlx.rs`), but never run against a live instance.
      Both are deliberately connect-only — shakedown only talks to a server already running, it
      never installs or launches either app itself, because neither ships a pinned/hash-verifiable
      download the way every other engine here does (LM Studio is a signed `.dmg` installer with no
      versioned release feed; oMLX has no pip package or pinned artifact either). Needs the user to:
      LM Studio — install it, load a model, start its local server (Developer tab, or `lms server
      start` with its CLI; default `http://127.0.0.1:1234`); oMLX — install it and start its headless
      CLI or menu-bar server (default `http://127.0.0.1:8000`). Once either is reachable, run
      `shakedown run --engine lm-studio` / `--engine omlx` to verify for real and confirm the
      "known unknowns" flagged when these adapters were built (LM Studio's SSE stream shape, its
      exact "loaded" state string, and oMLX's health-check behavior, none of which are documented).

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

