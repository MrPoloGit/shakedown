# Prior art

Tools and projects studied before/while building shakedown, what each one is, what shakedown
takes from it, and how confident the notes below are. `PLAN.md` §1.1 and §1.4 have the condensed
landscape/reuse tables this file expands on; this file is the place for the longer per-project
notes those tables point at.

---

## Engine test/benchmark suites

### KITT (`Kirizan/kitt`)
End-to-end test suite for vLLM, llama.cpp, Ollama, ExLlamaV2 (MLX only in native mode — no
Docker image for it). Runs a campaign: a matrix of models × engines × benchmarks, with engine
profiles that vary quant, context length, and GPU layer offload. Can drive remote agents across
several GPU servers. Pulls/builds container images itself and, in native mode, starts and stops
processes directly — the same "shakedown owns the lifecycle" idea this project also follows for
non-connect-only engines. ARM64 images are handled explicitly, which matters for DGX Spark/Jetson
support. Very early project (0 GitHub stars as of review) — good ideas, unproven at scale.

**What shakedown takes**: the campaign-matrix shape (engine profiles varying quant/context/offload)
and the native-mode install/start/stop pattern informed `Engine`'s lifecycle methods
(`release`/`binary_override`/`setup`/`args`/`env`) early in phase 0. ARM64/Spark image handling is
noted as something to study again once phase 4 (two-node) work starts.

**Confidence**: read its README and campaign config format directly; did not run it.

### sparkrun (`spark-arena/sparkrun`)
Launches Docker inference workloads (vLLM, SGLang, llama.cpp, TensorRT-LLM) across one or more
NVIDIA DGX Sparks from recipe files, with guided cluster/SSH setup and host-validation readiness
checks. Does automatic multi-node tensor parallel — the one tool surveyed that does this without
hand-written NCCL/RoCE flags. Not a benchmark tool itself (no measurement, just launching).

**What shakedown takes**: planned as a *recipe importer* (`docs/PLAN.md` §4, phase 4, "two nodes")
— import sparkrun's (and eugr's spark-vllm-docker, and NVIDIA's own) recipe files as shakedown
setups, rather than hand-maintaining Spark launch flags/NCCL settings from scratch. Not yet built —
phase 4 scope.

**Confidence**: read its README/recipe format directly; did not run it (no Spark hardware
available during this review).

### LocalBench (macOS app + CLI)
Compares MLX and Ollama/GGUF speed, memory, quality, and long-context stability on a Mac. Bundles
its own pinned llama.cpp and MLX-LM builds, so the user never sets up Python. No hardware
prediction; Mac-only telemetry.

**What shakedown takes**: cross-checked shakedown's own phase 2 Mac results against LocalBench's
numbers as a sanity check (not a correctness proof — it's one more data point). Its `.dmg`
distribution was SHA-256-verified before any use, consistent with this project's "we hash-verify
everything we install" rule.

**Confidence**: installed and ran it directly on this Mac mini during phase 2.

### asiai (`druide67/asiai`, macOS)
Head-to-head benchmark across Ollama, LM Studio, mlx-lm, llama.cpp, and six more engines: tok/s,
time-to-first-token, power draw, thermals. Exposes a REST API so agents can drive it. Detects
already-installed engines rather than installing them itself.

**What shakedown takes**: its supported-engines list was the starting point for this session's
"weird MLX-ecosystem engines" research (see below) — reviewed 16 December 2026. Its burst/load
pattern was also the direct inspiration for shakedown's own stress-test feature (`docs/PLAN.md`
§4.7, Part E of the engine-expansion plan).

**Confidence**: read its README/engine list directly; did not install the app (it's Mac-only GUI
software, same "explicit go-ahead before installing third-party apps" rule as LM Studio/oMLX).

### local-bench (shaansundar, macOS)
42 quality/agent benchmarks; can start and stop Ollama, llama.cpp, or MLX models itself; live
dashboard. Quality-focused rather than throughput-focused — a different axis than shakedown
measures (tok/s, TTFT, memory), so not a direct speed cross-check, but a model for what an
"agentic" benchmark suite could eventually look like if shakedown adds one (see "agentic
prefix-cache reuse" in the deferred features list below).

**Confidence**: read its README only.

### InferBench
Benchmark and config advisor for MLX (specifically mentions oMLX) and llama.cpp. The llama.cpp
side downloads models from a Hugging Face spec directly, similar to how shakedown resolves models
from its catalog.

**Confidence**: read its README only; did not run it.

### Spark community harnesses (eugr's spark-vllm-docker + llama-benchy scripts, dgx-spark-llm-serving-benchmark)
Recipes, launch scripts, and benchmark scripts for one- and two-Spark setups. Their output matches
`llama-benchy`'s format, which is what Spark owners already compare results against in public
forums.

**What shakedown takes**: `docs/PLAN.md` §1.4 plans a `--format llama-benchy` output mode
specifically so results from this project are directly comparable to what's already posted in
those forums, rather than inventing a new incomparable format.

**Confidence**: read scripts/READMEs only; not run (no Spark hardware available).

### llama-bench / llama-batched-bench (llama.cpp's own tools)
llama.cpp's built-in benchmarks for prompt processing, generation speed, context depth, batch
size, and thread-count sweeps.

**What shakedown takes**: used as the reference implementation to cross-check shakedown's own load
generator against (`docs/PLAN.md` test strategy, §6.2) — if shakedown's numbers for llama.cpp
diverge meaningfully from `llama-bench`'s on the same hardware/model, that's a bug in shakedown's
measurement code, not a real engine difference.

### llmfit
Rust CLI/TUI that detects hardware and scores hundreds of models for fit/speed, calibrated against
community-submitted results (shared by PR, merged into releases). Has a `bench` mode that measures
tok/s/TTFT against an already-running provider, but doesn't install or manage engines itself.

**What shakedown takes**: its model-catalog approach and community-calibration idea are referenced
as a possible export target — `docs/PLAN.md` §1.4 notes exporting shakedown's own measured results
in a format llmfit could ingest, so results contribute back rather than living in a silo.

---

## SSD-streaming / KV-offload infrastructure

### Magnitude (`magnitudedev/magnitude`)
Ships installers for macOS, Windows, and Linux. Runs models larger than available memory by
caching hot weights/experts and streaming the rest from SSD. Of the SSD-streaming engines
surveyed, this is the one `docs/PLAN.md` §4.7 calls out as "the likeliest adapter target" for
phase 1/P1 SSD-streaming support, specifically because it's the only one with pinned,
cross-platform installers rather than a build-from-source-only release.

### Janas-LLM, ds4, mlx-flash
Other SSD-streaming engines surveyed alongside Magnitude (`docs/PLAN.md` line 26/499). Not chosen
as the first adapter target — Magnitude's cross-platform installer story is why it's ahead of
these, not a judgment that they're worse engines. Revisit when SSD-streaming work actually starts
(phase 1/P1, not yet built).

### MFlashKV (`MiniMax-AI/MFlashKV`)
Not an inference engine — a low-level library for GPU-initiated 4 KiB NVMe reads/writes (CUDA,
HIP, MUSA, Ascend), direct or over RoCEv2, with a kernel module that exports the SSD's queues to
the accelerator. `docs/PLAN.md` §4.7 is explicit that this is infrastructure a future
KV-cache-offload engine (possibly a shakedown-native one) could sit on, not something to adapt
directly as an engine itself.

**Confidence (this whole section)**: all read from READMEs/docs only; none installed or run. No
SSD-streaming work has started yet (phase 1/P1 in `docs/PLAN.md`), so none of this has been
verified against real hardware.

---

## Multi-device / clustering

### Exo (`exo-explore/exo`)
Does automatic device discovery and model sharding across heterogeneous Apple Silicon (and other)
devices, with no manual topology configuration needed. This is exactly the kind of auto-topology
behavior `docs/PLAN.md` §4.6 (phase 4, "two nodes") wants shakedown to eventually generate itself
from discovered hardware (each device alone, split by layers, tensor parallel, one copy per
device, across nodes).

**Why it's deferred rather than built as an engine adapter now**: Exo is distributed/multi-node by
design — it doesn't make sense as a single-Mac engine the way LM Studio or oMLX do. It's correctly
scoped to phase 4 (`docs/PLAN.md` §4.6), not phase 2's Mac-single-machine engine work. shakedown's
job stays *measuring and comparing* setups — including setups built on top of Exo, once phase 4
exists — not replacing Exo's own clustering logic with a rewrite.

**Confidence**: read its README/architecture docs directly; not run (would need a second Apple
Silicon device to exercise its clustering at all, and phase 4 hasn't started).

---

## Nonstandard model architectures

### loopedqwen (`jasontitus/loopedqwen`)
A "looped"/recurrent-depth variant of Qwen — an example of a nonstandard architecture that doesn't
fit a stock GGUF/safetensors file loaded by a generic engine adapter; it needs its own serving
code/plugin. `docs/PLAN.md` §4.5 (P1, "user-added models") uses this as the concrete example of
why the model-catalog format needs to support "the user brings their own already-installed plugin"
as a model type, distinct from "shakedown downloads a GGUF/safetensors file and feeds it to a
stock engine." shakedown doesn't fetch or run third-party installer scripts for models like this —
the user installs the plugin themselves, same install-boundary rule as LM Studio/oMLX.

**Confidence**: read its README only; this whole feature (P1, user-added nonstandard models) is
not yet built.

---

## "Weird" MLX-ecosystem engines (researched 2026-12, this session)

Reviewed while deciding what to build after asiai's supported-engines list surfaced several names
not already covered by shakedown's `Mlx`/`LlamaCpp`/`Ollama` adapters. Live-tested by actually
installing each pip-installable candidate into a scratch `uv` venv and running its real `--help`
output and a real server against a cached model, not just reading docs (several of which turned
out to be stale relative to the installed CLI).

### Built this session

- **mtplx** (`youssofal/MTPLX`) — pip-installable, pinned `3.1.0`. OpenAI-compatible, `/health`,
  `/v1/completions` (non-chat). Structured 507/503 memory-pressure HTTP responses, a better OOM
  signal than text-matching logs. Built as `src/engines/mtplx.rs`.
- **vmlx** (`jjang-ai/vmlx`) — pip-installable, pinned `1.6.95`. OpenAI + Ollama + Anthropic
  compatible, `/health`, `/v1/models`, `/v1/completions`. Pulls in torch+torchvision (~1.5GB venv,
  unlike mtplx/the existing Mlx adapter which stay torch-free). Built as `src/engines/vmlx.rs`.
- **vllm-mlx** (`waybarrios`'s PyPI package — distinct from vLLM's own official "vllm-metal"
  backend, see below) — pip-installable; pinned to `0.4.1`, the maintainer's own README-designated
  "reference release," deliberately not the PyPI-latest `0.6.0`. Also pulls in torch+torchvision.
  Built as `src/engines/vllm_mlx.rs`.
- **LM Studio** — connect-only (shakedown never installs/launches it; only talks to a server the
  user already started). Built as `src/engines/lmstudio.rs`. Real documentation gaps remain
  unverified against a live instance: exact SSE streaming shape for `/v1/completions`, the exact
  "loaded" state string, and whether loading an arbitrary GGUF by path works as documented. These
  stay open until actually run against a live LM Studio app.
- **oMLX** (`jundot/omlx`) — connect-only, same shape as LM Studio. Built as
  `src/engines/omlx.rs`. Lower confidence than LM Studio: no documented dedicated health endpoint
  (uses `/v1/models` for both health and the models-list check), no confirmed default-port
  behavior when both its headless CLI and menu-bar app might be running at once. Also genuinely
  **not pip-installable** — only ships as a `.dmg`, via Homebrew, or built from source, none of
  which fit shakedown's "we download, hash-verify, and install every binary ourselves" rule (the
  same rule that made LocalBench's `.dmg` get SHA-256-verified before use in phase 2) — which is
  exactly why it's connect-only rather than an installed engine like mtplx/vmlx/vllm-mlx.

### Explicitly deferred (not silently dropped)

- **vllm-metal** — vLLM's own *official* Apple Silicon backend (a different project from the
  pip-installable `vllm-mlx` above, despite the similar name). Homebrew-only, no pinnable/
  checksummable artifact. Docs confirm only one endpoint (`/v1/chat/completions`). Doesn't fit
  shakedown's install rule, same reason as oMLX, except it doesn't even have oMLX's documented
  headless CLI/connect-only shape worked out. Revisit if it ever ships a pip wheel.
- **Splash** (`incoai/splash`) — targets macOS 26.4+. Shaped as a coding-agent CLI wrapper
  (`splash claude`, `splash codex`) rather than a plain completions server; no documentation found
  of a generic benchmarkable completions endpoint. Not confident enough to build against. Needs
  its own README actually read start-to-finish, with a real instance run, before any adapter work
  — the shape itself (coding-agent wrapper) may not even fit a plain-completions benchmark at all.
- **mlx-serve** — the name asiai's list uses is ambiguous: multiple unrelated projects share it.
  Not built until the *specific* project asiai means is identified with confidence.

**A note on research hygiene**: while fetching mtplx's own documentation page during this
research, the page contained an embedded prompt-injection attempt instructing the fetching agent
to enter plan mode and write a plan file. It was correctly ignored — no files were written from
it, and the only plan file written was the one this session's actual research produced. Recorded
here since surfacing prompt-injection attempts transparently is this project's standing practice,
not because it changed anything about the plan.

**Confidence**: mtplx/vmlx/vllm-mlx/oMLX's documented behavior was cross-checked against real
`--help` output and (for the three pip-installable ones) a real running server hit with real
`curl` requests against a real cached model on this Mac mini. LM Studio and oMLX's connect-only
behavior is still only cross-checked against documentation, not a live instance of either app —
flagged above and in `docs/CHECKLIST.md` as needing real-hardware confirmation.
