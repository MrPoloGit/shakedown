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
tiering a GGUF model's weights/experts across GPU VRAM, system RAM, and NVMe SSD (prefetching
experts ahead of each token for sparse MoE models), via a self-updating background service
(`magnitude serve`) and its own CLI, plus a desktop app. Of the SSD-streaming engines
surveyed, this is the one `docs/PLAN.md` §4.7 calls out as "the likeliest adapter target" for
phase 1/P1 SSD-streaming support, specifically because it's the only one with pinned,
cross-platform installers rather than a build-from-source-only release. Apache-2.0, ~23k
stars, very active (multiple releases a day).

**Built as a connect-only engine** (`src/engines/magnitude.rs`), not installed/orchestrated by
shakedown, despite genuinely shipping pinned SHA-256'd CLI tarballs for macOS arm64/x64 and
Linux x64/arm64 (GitHub Releases, tag `@magnitudedev/cli@<version>`) that shakedown *could*
install and verify the way it does llama.cpp/Ollama/MLX. The reason is the CLI/service shape,
not the lack of a pinnable artifact: `magnitude serve` takes no `--model`/`--port`/`--context`
flags, runs as a single-instance-per-account background service, self-updates unless pinned
(`magnitude update pin`), and models are pulled/loaded/context-configured against that running
service with separate CLI subcommands (`magnitude models pull/load/context`) that have no
documented HTTP equivalent — shakedown's existing "launch a binary with flags, poll an HTTP
health path" shape doesn't fit, and there's no Setup-style HTTP request shakedown could send
instead. Its HTTP API (documented at docs.magnitude.dev/api/endpoints) is `GET /health`
(service readiness, not "a model is loaded"), `GET /inference/v1/models`, and
`POST /inference/v1/chat/completions` — no raw/completions endpoint, so unlike every other
engine here the prompt is sent as a single chat message and goes through the model's chat
template (new `Protocol::MagnitudeChat`, `src/load/stream.rs`). Not yet verified against a
live instance — needs the user to run `magnitude serve` and load a model themselves first.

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

## Basalt (`jesdga95/basalt`, researched 2026-12-17, user-requested)

NVIDIA-Blackwell-only local inference engine: Linux/Windows x64 with an sm_120 Blackwell GPU, or
the integrated Blackwell on a DGX Spark/RTX Spark (Arm64, sm_121). Never runs on macOS or any
non-Blackwell NVIDIA card — this is the one hard constraint that shapes everything else below.
Serves its own `.basalt` file format (version 2), converted from GGUF/safetensors sources by its
own tooling, not something shakedown's catalog produces directly. Real, active project: ~8.9k
stars, ~1.3k forks, 6,900+ commits, releases moving from v0.6.1 to v0.8.0 across December 2026
alone — fast-moving, so pin a tag and re-test on upgrade rather than tracking latest. MIT-licensed;
forked from Strata, with kernels from Infernix, NInfer, and ggml/llama.cpp.

**Installation**: ships prebuilt, checksummed archives per release — each one's SHA-256 and the
CUDA/driver floor it needs are listed in a `release.json`, signed with minisign. This is actually
*better* pinning than LM Studio or oMLX have (a real manifest + signature, not just a bare `.dmg`
or no artifact at all) and would normally qualify it as an "shakedown installs and verifies it"
engine like llama.cpp. The blocker is different: even a perfectly hash-verified archive needs a
Blackwell GPU to actually launch, and this project has none. So it's connect-only for the same
practical reason as LM Studio/oMLX (no way to exercise an install here), even though the
*download* itself would have been the most verifiable of the three. Revisit once phase 3 (Linux +
NVIDIA) brings real GPU hardware into scope — at that point, if it's still Blackwell-only, it may
be worth building toward a real install rather than staying connect-only, since the archives are
there for it.

**API**: OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), plus
Anthropic (`/v1/messages`) and llama.cpp/KoboldCpp compatibility routes. Real documented
`GET /health` endpoint reporting a `loaded` field — better than LM Studio/oMLX, neither of which
documents a dedicated health path. `GET /v1/models` for the models list. SSE streaming per the API
docs. Server logs show a `pp=<prompt tokens>/<cached>c` line on every completion with no
documented way to turn prompt caching off (no `cache_prompt`-style request field found), so
`src/engines/basalt.rs` sets `keeps_prompt_cache: true` — same treatment as Ollama — rather than
assuming it behaves like llama.cpp's opt-in cache. Not yet confirmed against a live server.

**Not confirmed** (would need the real Blackwell hardware this project doesn't have): the exact
`/health` JSON shape beyond the `loaded` field, the full `basalt serve` flag list (only
`--max-context`/`--max-running`/`--kv`/`--config` were documented well enough to be confident
about), and whether it ever emits a structured OOM error body (no HTTP 507 found; "start refused
for its settings" exits with code 78 instead, which isn't a runtime OOM signal).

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

## MAX (`modular/modular`, researched and verified 2026-12-17, user-requested)

Modular's own inference server (`max serve`), distinct from the `max/python/max/pipelines` model
library it's built on. Unlike every other engine added this session, genuinely installed and run
end-to-end against a real model on this Mac mini — not just researched from docs.

**Installation**: `pip install "max[serve,contrib]"` (the `contrib` extra is required too; the base
`max[serve]` package refuses some architectures — found by actually running it, see below). PyPI
ships real macOS arm64 wheels (`macosx_13_0_arm64`) alongside manylinux x86_64/aarch64, but no
Windows wheel and no Intel Mac wheel. Installed into shakedown's own pinned uv venv, same mechanism
as mtplx/vmlx/vllm-mlx (`src/engines/max.rs`, `engines/max.yaml`, `engines/max-requirements.txt`).

**Hardware**: `--devices=cpu` works everywhere, including this Mac — MAX has no Metal backend, so
CPU is the only mode Apple Silicon can use at all. `--devices=gpu` targets NVIDIA/AMD, not wired
into the adapter yet (this project has no such hardware to test it against); revisit at phase 3.

**API**: OpenAI-compatible (`/v1/completions`, `/v1/chat/completions`, `/v1/responses`), plus a
real `GET /health` (plain 200, confirmed from the installed package's own source,
`max/serve/api_server.py`) and `GET /v1/models`. Response `usage.prompt_tokens_details.cached_tokens`
exists; launched with `--no-enable-prefix-caching` so this project's own measurements aren't
affected by it. `--model-path` accepts a local directory (standard HF safetensors layout:
`config.json` + tokenizer files + sharded `.safetensors`) or a HF repo id.

**Real bugs found by actually running it**, not just adapter code: MAX needed the `Safetensors`
model format treated as a directory (like MLX), not a single file (like GGUF) —
`src/models/cache.rs`'s `launch_path()` was wrong for every format but GGUF/MLX, just never
exercised since nothing used `Safetensors` before. MAX's strict pydantic request schema 400'd on
llama.cpp's `cache_prompt` field, which the shared OpenAI request body sent unconditionally to
every engine — fixed by gating it behind a new `Endpoint::supports_cache_prompt` (true only for
llama.cpp). And MAX's own "Model Worker" subprocess (`multiprocessing.get_context("spawn")`)
couldn't resolve its standard library when launched by shakedown specifically — needed `PYTHONHOME`
set explicitly, read from the venv's own `pyvenv.cfg`. None of these were MAX-specific
adapter bugs; all three were latent gaps in shared code that this was simply the first engine to
exercise.

**Confidence**: high — this is the one engine added in this session with a full real-hardware
verification run through shakedown's actual CLI, not just documentation research or a manual
`curl` test against a hand-started server.

## LMDeploy (`InternLM/lmdeploy`, researched 2026-12-17)

Inference and serving toolkit from InternLM, built around TurboMind (its own CUDA kernels) with a
PyTorch backend as an alternative. Linux and Windows with NVIDIA GPUs only. Shakedown talks to it
through its `api_server` (`lmdeploy serve api_server`, default port 23333), and never installs or
launches it.

**Installation**: genuinely pip-installable with pinned wheels (`pip install lmdeploy`, CUDA 12.8
prebuilt), which is better pinning than LM Studio or oMLX have. The blocker is platform: PyPI ships
no macOS wheel at all, only `manylinux` x86_64/aarch64 and `win_amd64`. There is no way to install
it, or even check its exact `api_server` flags against a real package, on this Mac. So it's
connect-only, the same practical reasoning as oMLX and Basalt, even though its own install story is
more verifiable than either. Revisit once phase 3 (Linux + NVIDIA) brings real GPU hardware into
scope, at which point a pinned-wheel install may become practical.

**API**: OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`). No dedicated
health endpoint is documented, so `/v1/models` serves as both the health check and the models list,
the same pattern as LM Studio and oMLX. Adapter is `src/engines/lmdeploy.rs`, configured by
`SHAKEDOWN_LMDEPLOY_URL` (default `http://127.0.0.1:23333`).

**Not confirmed** (would need an NVIDIA box and a running `api_server`): whether `/v1/models` is
reliable as a readiness signal while the model is still loading, the exact `api_server` flag list
against an installed package, and whether it emits a structured OOM error body rather than text
only.

## TabbyAPI (`theroyallab/tabbyAPI`, researched 2026-12-17)

The official server for ExLlamaV3, the EXL3 quantized-model inference library. Linux with an
NVIDIA or AMD GPU, or Windows with NVIDIA. Never macOS. Shakedown talks to a TabbyAPI server the
user already started, default `http://127.0.0.1:5000` (`SHAKEDOWN_TABBYAPI_URL` overrides it), and
never installs or launches it.

**Installation**: not installed the way mtplx, vmlx or vllm-mlx are. Its own `start.sh` /
`start.bat` clones the repo and, on first run, detects the GPU and installs whichever
CUDA/ROCm-matched PyTorch/ExLlamaV3 build it picks. So there is no single version shakedown can
pin and hash-verify itself. A GHCR Docker image exists too, but this project has no
container-based install mechanism yet. Connect-only for those reasons, same as oMLX and Basalt.

**API**: OpenAI-compatible, with `/v1/models` serving as the health and models-list check, the
same pattern as the other connect-only engines. No dedicated health endpoint is documented.

**Authentication**: TabbyAPI requires an API key by default, generated fresh on each server start
and printed to its console. Shakedown has no way to read that key, and no mechanism yet to attach an
`Authorization` header to requests. So the user must set `disable_auth: true` in their TabbyAPI
`config.yml` before shakedown can talk to it at all. This is the one setup step beyond starting the
server, and it's called out in `docs/CHECKLIST.md`'s backlog.

**Not confirmed** (would need an NVIDIA/AMD box and a running TabbyAPI): the exact `/v1/models`
response shape, whether `disable_auth` behaves identically across TabbyAPI versions, and whether it
emits a structured OOM error body.

## Strata (`Niko1221/Strata`, researched 2026-12-21, user-requested)

The project Basalt (above) was forked from. MIT-licensed, cross-platform (Windows/Linux x86-64,
Apple Silicon macOS, via Metal): a custom C++ engine plus a Python "Terminal" control tool
(`strata` CLI, `strata launch`), ships both a one-installer desktop app and a terminal-only route.
Real, active project (a release, v0.2.37/engine 0.1.89, was cut the same day this was researched).
Supports a short, fixed list of model families with its own packs (NemoChonk-Nano-95B-A7B,
Qwen4-35B-A3B, Qwen3.8-Flash-Next, Tencent Hy4-Flash, Qwen3.6-35B-A3B/Ornith-1.5, Inkling-2-Mini,
Ling-3.2-Air) — not a general GGUF-architecture engine like llama.cpp. Note: a second, unrelated
project also named Strata exists (`ro99/strata`, Apache-2.0, C++20/CUDA); `Niko1221/Strata` is the
one Basalt's own README names as its fork origin and the one built here.

**Installation**: unlike LM Studio/oMLX/Basalt/TabbyAPI, genuinely installable the way llama.cpp
is — both pieces ship as pinned, checksummed release archives shakedown downloads and verifies
itself, never running the vendor's own `install.sh`: `strata-control-<ver>-<platform>.tar.gz` (the
Python control tool plus a bundled private Python 3.12 runtime; real source, not an opaque binary —
read start to finish before trusting it) and, separately, `strata-engine-<ver>-<platform>-<backend>
.tar.gz` (the native engine binary and Metal kernel sources, with its own signed, per-file-hashed
`engine-component.json` manifest). The two are independently versioned upstream and normally
fetched separately (the control tool only knows how to *find* an already-present engine component
under `$STRATA_COMPONENTS_DIR/engine/<name>/`; it documents no download path for it at all — "There
is no download path" is the engine_component.py docstring's own words). shakedown pre-stages both
into that exact layout at install time (`src/engines/mod.rs`'s new `ReleaseAsset.extra` field, a
second checksummed archive extracted into its own subdirectory, handled generically in
`src/engines/install.rs`) and points `STRATA_COMPONENTS_DIR` at it via `env()`, so `strata launch`
finds everything already in place and never reaches the network. Only macOS (Apple Silicon) is
pinned in `engines/releases.yaml` so far — the Linux/Windows releases ship several GPU-specific
engine builds (CUDA 12/13, multiple HIP targets, SYCL) this project hasn't picked a variant for.

**API**: OpenAI-compatible, but **not** at `/v1/completions` — confirmed live that path answers
404. Only `/v1/chat/completions` exists, so shakedown sends the prompt as one chat message
(`Protocol::OpenAiChat`, new, since the path differs from Magnitude's own chat protocol). Also
confirmed live: the request's `model` field is ignored (the response always names whatever
`--model-path` actually loaded), and the served model defaults to reasoning on, which burns the
whole completion budget as `reasoning_content` while `content` stays empty unless the request sets
`reasoning_effort: "none"` (confirmed fixes it — real `content`, `reasoning_tokens: 0`). Plus an
Anthropic-compatible route at the server root. `GET /health` and `GET /v1/models` both confirmed
live. `strata launch --model-path <file> --context <tokens> --port <port> --parallel <n> --vision
off --no-tui --yes --output json` loads an arbitrary model file directly (bypassing Strata's own
named "family/model" pack catalog); works as documented. Default port 8080
(`strata_cli/launch/settings.py`'s `DEFAULT_PORT`), confirmed by example only (shakedown always
passes its own `--port`).

**A real orphaning bug, found and fixed**: `--no-tui` exits the launched process right after
starting the real server ("prints the address and returns"), so the process shakedown spawned and
killed was never the actual server — confirmed live, the real server, its Python runtime
supervisor, and a watcher script all kept running after a "failed"/"cleaned" run, until killed by
hand. Fixed with a new `Engine::stop_command()` hook (`src/engines/mod.rs`, default `None`
everywhere else), run once after the normal process stop in `src/run/attempt.rs`; Strata's
implementation runs `strata launch --stop`, confirmed to leave no orphans on the next run.

**Real-hardware result**: `shakedown run --engine strata --model inkling-2-mini` (4bit, 4k context,
the smallest config this project tests with) got through download, install, launch, and — after
the two protocol fixes above — a real chat-completions call, then failed with `failed (swapping)`:
shakedown's own swap-growth safety check caught real swap growth past its 256MB threshold during
warmup and correctly aborted rather than report meaningless numbers. shakedown's own memory
predictor estimated only 18.6GB (weights 17.6GB plus a small margin) against this Mac mini's
26.8GB GPU limit — predicted to fit comfortably — yet it still swapped, meaning Strata's real
resident footprint for this looped-MoE family (expert-routing/profile tables, draft-vocab data, MTP
structures — all real files shipped with the engine) is materially higher than a naive
weights-based estimate, the same class of predictor gap already known for Qwen4-35B-A3B's hybrid
attention. Not pushed further (e.g. raising `iogpu.wired_limit_mb`) without the user's go-ahead — a
legitimate data point about this model/engine/hardware combination, not a bug.

**Still not confirmed**: whether `--context` is a per-slot or shared-pool budget (the run never got
far enough past warmup to matter); whether the documented "conversation cache" applies to the chat
completions path (kept on the conservative `keeps_prompt_cache: true` side); and the engine's own
out-of-memory/swap wording from its logs — `engine-stdout.log`/`engine-stderr.log` were empty in
every run so far, because the detached server doesn't inherit the launching process's stdio at all,
so shakedown never actually captures anything from it today.

## Desktop-app and alternative-serving engines (researched 2026-12-21, user-requested)

A follow-up pass through names that came up as plausible candidates but had never actually been
looked into — everything here was verified against the real GitHub API (repo status, stars,
license, push dates), real release/PyPI asset listings, and real README/doc content, not
remembered or assumed. None of these have an adapter; this is purely "what's actually there."

- **KTransformers** (`kvcache-ai/ktransformers`) — real and active: 19.8k stars, Apache-2.0,
  latest release v0.7.2. CPU/GPU hybrid inference for large MoE models (hot experts on GPU, cold
  experts on CPU), with its own `kt-kernel` CPU library (AMX INT4/INT8 on Intel, an AVX2-only
  backend added March 2026). Ships its own OpenAI- and Ollama-compatible server
  (`doc/en/api/server/server.md`), not just a library plugged into something else. PyPI ships only
  one wheel: `manylinux_2_35_x86_64` — confirmed no macOS build, and the README's CUDA/ROCm
  mentions confirm it needs an NVIDIA or AMD GPU. Never runs on this Mac; would need phase 3
  Linux+NVIDIA/AMD hardware, same bucket as LMDeploy/FreeToken.
- **llamafile** (`mozilla-ai/llamafile`) — real and active: 26.9k stars, latest release v0.10.7
  (5 December 2026), rebuilt from scratch around llama.cpp as a submodule in 2026. Ships as a
  single Cosmopolitan-libc APE binary that runs unmodified on macOS/Linux/Windows/BSD, with its
  own `--server`/`--host` flags and an OpenAI-compatible API plus a custom `/v1/systemone`
  endpoint. No vendor-published checksum file in the release (shakedown would pin its own observed
  hash, same as it already does for llama.cpp and uv). Functionally this *is* llama.cpp
  repackaged — building a separate adapter would mostly duplicate the `llama.cpp` adapter already
  built, for a different distribution format rather than a different engine.
- **Jan** (`janhq/jan`) — real and very active: 46.8k stars, latest release v0.8.8, genuine macOS
  universal `.dmg`/`.app.tar.gz`. Local API server (port 1337, `/v1` prefix, OpenAI-compatible) is
  real and documented, but only as a GUI toggle (Settings → Local API Server) — no documented
  headless CLI or launch flag was found anywhere in the repo. Same connect-only shape as LM
  Studio, but with less confidence even than that: there's no observed way to start it
  programmatically at all, only by hand in the app.
- **GPT4All** (`nomic-ai/gpt4all`) — real but stale: 77.3k stars (not archived), but the latest
  desktop release is v3.10.0 from **25 February 2025** — about 22 months old at the time of this
  research, suggesting the desktop app itself is in very slow or stalled maintenance even though
  the repo stays open. Its pip package (`gpt4all` 2.8.2) does ship a macOS universal2 wheel, but
  it's Python bindings for embedding inference in a script, not a standalone server — the only
  real HTTP server (port 4891, OpenAI-subset API) lives inside the desktop app, behind a GUI
  toggle only, same as Jan. Lowest-confidence candidate of this batch given the staleness.
- **text-generation-webui**, now renamed **textgen** (`oobabooga/textgen` — confirmed via a real
  HTTP redirect from the old `oobabooga/text-generation-webui` URL, not just a claim) — real and
  active: 47.8k stars, AGPL-3.0, pushed 17 August 2026. The strongest candidate found in this
  batch: a genuine portable macOS arm64 tarball (`textgen-portable-4.9-macos-arm64.tar.gz`) in its
  latest release (v4.9), and real, well-documented headless flags confirmed straight from its own
  `--help` text: `--portable --api --nowebui --api-port <N> --listen-host <host>`, with
  OpenAI/Anthropic-compatible endpoints over several backends (Transformers, llama.cpp, ExLlamaV2/
  V3). No vendor-published checksum for the release either (self-pin, same as llamafile). Worth a
  real build pass if this project wants another cross-backend GGUF/safetensors server beyond
  llama.cpp/vLLM.
- **Aphrodite Engine**, renamed **Sonar** (`dphnAI/sonar` — confirmed by following GitHub's own
  repository-ID redirect from `PygmalionAI/aphrodite-engine`, not a third-party claim) — real and
  active: 1,921 stars post-rename, AGPL-3.0, pushed 4 December 2026. A vLLM fork that, unlike
  plain vLLM, **explicitly supports Apple Silicon macOS via a Metal backend**
  (`install.sh --backend metal`) alongside Linux CUDA/ROCm and Linux Arm64 — the only vLLM-lineage
  engine found so far with real Mac support. Not on plain PyPI (the `sonar` PyPI package is an
  unrelated HPC profiling tool); installs via its own `curl | bash` installer into a managed `uv`
  venv, same install-script complication as Strata/TabbyAPI. `sonar serve <model> --port/--host`,
  default port 2242, OpenAI-compatible. Interesting enough (real Mac Metal support, explicit
  backend selection rather than TabbyAPI's opaque auto-detect) to be worth a closer look if this
  project wants a second vLLM-lineage engine that actually runs here.
- **MLC-LLM** (`mlc-ai/mlc-llm`) — real and active: 23.5k stars, Apache-2.0, pushed 12 December
  2026. Ships no real GitHub Releases (one leftover `v0.1.dev0` tag from 2023) — distributed
  entirely as nightly wheels from its own custom index at `mlc.ai/wheels`, not PyPI. Confirmed a
  real macOS Apple Silicon arm64 wheel exists there (`mlc_llm_nightly_cpu-...-macosx_*_arm64.whl`
  — "cpu" is TVM's build-variant naming, not a claim it's CPU-only; Metal is TVM's actual backend
  for Apple GPUs). `mlc_llm serve <model>`, port 8000 by default, OpenAI-compatible. Pinning would
  mean locking one exact nightly wheel URL/version rather than a GitHub release tag — doable, just
  a different shape than every other pinned engine here.
- **PowerInfer** — the GitHub repo moved during this research (a redirect was hit resolving
  `SJTU-IPADS/PowerInfer`; not chased further since the next finding made it moot). Its own README
  says plainly: "Apple M Chips (CPU only) on macOS. (As we do not optimize for Mac, the performance
  improvement is not significant now.)", and lists "Support Metal for Mac" as an unchecked,
  unscheduled TODO item. Low priority for a Mac-focused project by the maintainers' own admission.
- **ipex-llm** (`intel/ipex-llm`) — the GitHub repo is now **archived** (confirmed via the API:
  `archived: true`), last pushed 28 January 2026. Intel-hardware-specific throughout (CPU/Arc/Flex/
  Max GPUs, NPUs); no macOS mention anywhere in the README. Dead end for this project, and
  possibly for the project itself.
- **ramalama** (`containers/ramalama`) — real and very active: 3,141 stars, MIT, pushed the same
  day as this research. Ships a genuine macOS installer (`.pkg`) and, more interestingly, an
  explicitly documented **non-container path on Apple Silicon**: `ramalama serve --runtime=mlx
  --nocontainer`, which its own `docs/MACOS_INSTALL.md` says needs `brew install mlx-lm` on the
  host — i.e. on a Mac, RamaLama is a thin CLI wrapper around the *same* `mlx-lm` package
  shakedown's own `Mlx` adapter already drives directly (and, when it does use a container, wraps
  llama.cpp or vLLM instead). A RamaLama adapter would mostly be orchestrating engines shakedown
  already adapts, not adding new inference capability, the same conclusion as llamafile.

**Confidence**: every repo/release/PyPI claim above was checked directly against the GitHub API,
PyPI's JSON API, or a project's own custom wheel index at the time of writing — not taken from
search-result summaries alone, several of which (surfaced while researching this) turned out to
be stale, third-party, or outright wrong (e.g. one source's claim that Aphrodite's rename was
unconfirmed; it's confirmed here via GitHub's own redirect). None of these are installed, run, or
verified beyond that — "real and active" here means confirmed to exist and be maintained, not
confirmed to work as a shakedown engine.
