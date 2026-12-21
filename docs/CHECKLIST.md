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
- [x] Basalt adapter (connect-only) — `src/engines/basalt.rs`. Researched 17 December 2026
      (`jesdga95/basalt`): an NVIDIA-Blackwell-only engine (Linux/Windows x64 sm_120, DGX/RTX Spark
      sm_121) — never runs on this Mac, so unlike LM Studio/oMLX there's no path to ever verify it
      on the hardware this project actually has. Ships pinned, checksummed release archives
      (`release.json` SHA-256 + minisign), which would normally make it an "install it ourselves"
      engine like llama.cpp — but running one of those archives needs the Blackwell GPU this
      machine doesn't have, so connect-only is the only option regardless of how well-pinned the
      download is. Reuses the same `/health`/`/v1/models` endpoints and `keeps_prompt_cache: true`
      choice as the other connect-only engines (its server log reports a cached-token count with no
      documented way to disable caching, same reasoning as Ollama). See PRIOR-ART.md for the fuller
      writeup and what's still unconfirmed (exact `/health` JSON shape, full `serve` flag list,
      OOM error body).
- [x] MAX adapter (pip-installed) — `src/engines/max.rs`. Added 17 December 2026 (user-requested),
      and unlike every other engine added that day, genuinely verified end-to-end on this Mac mini:
      `pip install "max[serve,contrib]"` into its own pinned uv venv (CPU-only — MAX has no Metal
      backend, so Apple Silicon only ever runs this way), real inference against `qwen3-1.7b`
      through shakedown's full download→install→launch→measure→cleanup pipeline — 8.8 tok/s
      generation, 113 tok/s prompt. Surfaced and fixed three real bugs along the way, not just
      adapter-specific quirks:
      1. **`src/models/cache.rs`'s `launch_path()`** treated `ModelFormat::Safetensors` like GGUF
         (a single file) instead of like MLX (a directory with `config.json`/tokenizer files
         alongside the weights) — every prior engine using `Safetensors` (vLLM/SGLang/TensorRT-LLM/
         NInfer) was a placeholder with no adapter, so this never got exercised until now. Fixed by
         matching `Safetensors` to the MLX branch; added a direct unit test
         (`launch_path_is_a_directory_for_every_multi_file_format`).
      2. The shared OpenAI request body (`src/load/stream.rs`'s `body()`) always sent llama.cpp's
         own `cache_prompt` field. Every other OpenAI-compatible engine tested so far silently
         ignored it; MAX's strict pydantic schema rejected it outright with a 400
         (`extra_forbidden`). Fixed by adding `Endpoint::supports_cache_prompt` (true only for
         llama.cpp, since `cache_prompt` was never a real OpenAI field to begin with) and gating the
         body field on it.
      3. MAX forks a "Model Worker" subprocess via Python's `multiprocessing.get_context("spawn")`;
         that respawned child failed to resolve its own standard library
         (`ModuleNotFoundError: No module named '_struct'`) when launched by shakedown, even though
         the identical binary worked fine run directly from a shell. uv's standalone CPython build
         needs `PYTHONHOME` set explicitly for this bootstrap path — fixed in `Max::env()` by reading
         the venv's own `pyvenv.cfg` (`home = <base install>/bin`) and setting `PYTHONHOME` to its
         parent.
      Also needed `max[contrib]` alongside `max[serve]` — the base package alone refuses Qwen3's
      architecture ("Its 'text_generation' implementation ships in the 'max[contrib]' extra"),
      found only by actually running it against a real model. Added a new catalog source
      (`Qwen/Qwen3-1.7B`, plain unquantized HF safetensors, `quant: 16bit`) since nothing in the
      catalog had a `safetensors`-format source before this. NVIDIA/AMD GPU dispatch (`--devices
      gpu`) isn't wired through yet — hardcoded to `--devices cpu`, the only thing this project's
      hardware can exercise; revisit once phase 3 (Linux + NVIDIA) exists.
- [x] LMDeploy adapter (connect-only) — `src/engines/lmdeploy.rs`. Researched 17 December 2026
      (`InternLM/lmdeploy`): genuinely pip-installable with pinned wheels, but PyPI ships no macOS
      wheel at all (only manylinux x86_64/aarch64 and win_amd64), and it needs NVIDIA Linux/Windows
      hardware this project doesn't have — so there's no way to install or verify it from this Mac,
      and connect-only is the only option. Reuses the same `/v1/models` health+model-list pattern as
      LM Studio/oMLX, since no dedicated health endpoint is documented. See PRIOR-ART.md for the
      fuller writeup and what's still unconfirmed (no live `api_server` run, exact `api_server` flag
      list against an installed package).
- [x] TabbyAPI adapter (connect-only) — `src/engines/tabbyapi.rs`. Researched 17 December 2026
      (`theroyallab/tabbyAPI`, the official ExLlamaV3 server): not installed the way mtplx/vmlx/
      vllm-mlx are — its own `start.sh`/`start.bat` clones the repo and, on first run, installs a
      GPU-matched PyTorch/ExLlamaV3 build of its own choosing, so there's no single version
      shakedown can pin and hash-verify. Needs NVIDIA/AMD Linux or NVIDIA Windows, never macOS.
      Requires an API key by default (generated per server start and printed to its console);
      shakedown has no way to read or attach that key, so the user must set `disable_auth: true` in
      its `config.yml` before shakedown can talk to it at all. Same `/v1/models` health+model-list
      pattern as the other connect-only engines. See PRIOR-ART.md for the fuller writeup and what's
      still unconfirmed.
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
- [x] Strata adapter (installed, not connect-only) — `src/engines/strata.rs`. Researched
      21 December 2026, user-requested (`Niko1221/Strata`, the project Basalt was forked from —
      not the unrelated `ro99/strata`). Unlike every connect-only engine added this phase, genuinely
      installable the same way llama.cpp is: both its Python control tool and its native engine
      component ship as pinned, checksummed, signed release archives. The two are independently
      versioned and fetched separately upstream (the control tool documents no download path for
      its own engine component — "There is no download path" — it only looks for one already
      present under `$STRATA_COMPONENTS_DIR/engine/<name>/`), so `ReleaseAsset` gained a new
      optional `extra` field (`src/engines/mod.rs`) for a second checksummed archive extracted into
      its own subdirectory, handled generically in `src/engines/install.rs` alongside the main one;
      `Strata::env()` points `STRATA_COMPONENTS_DIR` at the pre-staged layout so `strata launch`
      never reaches the network. Only macOS (Apple Silicon) is pinned in `engines/releases.yaml` —
      Linux/Windows ship several GPU-specific engine builds (CUDA 12/13, HIP, SYCL) not yet picked
      between. Shares llama.cpp's GGUF format/catalog sources (no new catalog entries needed), but
      Strata's own engine only supports a short, fixed list of model families (see PRIOR-ART.md) —
      every catalog model today falls outside that list except `inkling-2-mini`. See PRIOR-ART.md
      for the fuller writeup and what's still unconfirmed.
      **Real-hardware run, same day**: `shakedown run --engine strata --model inkling-2-mini`
      surfaced and fixed two real bugs the unit tests couldn't catch, both confirmed against the
      live server before fixing:
      1. There is no raw `/v1/completions` path at all (confirmed 404) — only
         `/v1/chat/completions` exists. Added a new `Protocol::OpenAiChat` variant
         (`src/engines/mod.rs`/`src/load/stream.rs`), generic chat-completions over SSE, distinct
         from `MagnitudeChat` since the path differs (`/v1/chat/completions` vs
         `/inference/v1/chat/completions`).
      2. Inkling-2-Mini defaults to reasoning on, which burned the whole completion budget as
         `reasoning_content` with `content` left empty. `extra_body: {"reasoning_effort": "none"}`
         fixes it — confirmed live, real `content` with `reasoning_tokens: 0`.
      Also found and fixed a real orphaning bug: `strata launch --no-tui` exits right after
      starting the real server (by design — "prints the address and returns"), so the process
      shakedown spawned and killed was never the actual server; the real server, its runtime
      supervisor, and a watcher script kept running after a "failed"/"cleaned" run. Added
      `Engine::stop_command()` (`src/engines/mod.rs`, default `None`), run once after the normal
      process stop in `src/run/attempt.rs`; Strata's implementation runs `strata launch --stop`.
      After both fixes, the run reached the chat-completions call successfully but then failed
      with `failed (swapping)` — shakedown's own swap-growth safety check (real swap grew past the
      256MB threshold during warmup), correctly aborting rather than reporting meaningless numbers.
      shakedown's own memory predictor estimated only 18.6GB for this run (weights 17.6GB + a small
      margin) against this Mac mini's 26.8GB GPU limit — predicted to fit comfortably — yet it
      still swapped for real, meaning Strata's actual resident footprint for this looped-MoE family
      (expert-routing/profile tables, draft-vocab data, MTP structures — all real files shipped
      alongside the engine) is materially higher than the naive weights-based estimate, the same
      kind of predictor gap already flagged for Qwen4-35B-A3B's hybrid attention. Not pushed further
      (e.g. raising `iogpu.wired_limit_mb`) without the user's explicit go-ahead; a legitimate data
      point, not a bug to chase blindly. A real orphan-cleanup confirmation came for free: the
      `stop_command` fix left no leftover `strata`/`serve.server`/runtime-supervisor processes
      after this failed run, unlike the first (pre-fix) attempt.
      Still unconfirmed: whether `--context` is per-slot or a shared pool (never reached a context
      large enough to matter before swapping), the exact model name `/v1/chat/completions` must
      send (turned out moot — confirmed live that the request's `model` field is ignored), whether
      the "conversation cache" applies to this path, and its real out-of-memory/swap message text
      from the engine's own logs (both `engine-stdout.log`/`engine-stderr.log` were empty both
      times — Strata's detached server doesn't inherit the launching process's stdio at all, so
      shakedown never captures its logs today; worth a follow-up if a future run needs them).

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
- [ ] **Basalt real-hardware verification.** Built and unit-tested (`src/engines/basalt.rs`), but
      never run against a live instance — and unlike the item above, this isn't just blocked on
      the user starting an app: it needs an NVIDIA Blackwell GPU (or a DGX/RTX Spark), which
      doesn't exist anywhere in this project's current hardware. Revisit once phase 3 (Linux
      single machine + multi-GPU) brings NVIDIA hardware into scope. If/when that happens: start
      `basalt serve --config <file>` on the Blackwell box (default port 8080, per its own example
      config) and run `shakedown run --engine basalt` against it, confirming the "known unknowns"
      from the PRIOR-ART.md writeup (exact `/health` response shape, whether it really can't
      disable prompt caching, the full `serve` flag list beyond `--max-context`/`--max-running`).
- [ ] **LMDeploy and TabbyAPI real-hardware verification.** Both built and unit-tested
      (`src/engines/lmdeploy.rs`, `src/engines/tabbyapi.rs`), neither run against a live instance,
      and neither can be verified on this Mac: LMDeploy's PyPI package has no macOS wheel at all, and
      TabbyAPI never runs on macOS. Both need NVIDIA Linux/Windows hardware (TabbyAPI also runs on
      AMD Linux), which this project doesn't have, so this is phase 3 scope, same as the Basalt item
      above. If/when that hardware exists: for LMDeploy, `pip install lmdeploy` on the box, start
      `lmdeploy serve api_server <model>` (default port 23333), and run `shakedown run --engine
      lmdeploy` against it. For TabbyAPI, the user must first set `disable_auth: true` in its
      `config.yml`, since shakedown can't read or attach the auto-generated API key, then start the
      server (default port 5000) and run `shakedown run --engine tabbyapi`. Confirm the "known
      unknowns" from the PRIOR-ART.md writeups (exact `/v1/models` behavior as a readiness signal,
      the `api_server` flag list, `disable_auth` behavior across TabbyAPI versions).
- [ ] **Strata: real memory footprint vs. this Mac mini's budget.** Real-hardware run done (see
      above) — the protocol/reasoning/orphan bugs are fixed and confirmed, but the run itself
      swapped for real on `inkling-2-mini` at 4bit/4k, the smallest config this project tests with,
      despite shakedown's own predictor estimating a comfortable fit (18.6GB predicted vs. 26.8GB
      limit). Options, needing the user's call: raise `iogpu.wired_limit_mb` (a system-level sysctl
      change, not something to do without asking), try a context even smaller than this project's
      usual floor, or accept that this Mac mini's 32GB isn't enough for this model family under
      Strata's real overhead and move on. Also worth capturing Strata's own stdout/stderr if a
      future attempt needs its exact OOM/swap wording — both logs were empty in both runs so far
      because its detached server doesn't inherit the launching process's stdio.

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

