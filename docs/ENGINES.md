# Engines

Every inference engine shakedown knows about or has looked at, grouped by status: implemented,
researched but not implemented, and not yet researched. This is an inventory, not a verification
report — it doesn't say whether an engine's adapter has actually been run successfully against
real hardware. For that, see `docs/CHECKLIST.md` (what's been verified, and the backlog of what
still needs a live run) and `docs/PRIOR-ART.md` (the research behind each choice, in more detail).

Benchmark/test-suite prior art (KITT, sparkrun, LocalBench, asiai, InferBench, ...) and
non-engine infrastructure (MFlashKV, a GPU-initiated NVMe I/O library) live in `docs/PRIOR-ART.md`
too, but aren't engines themselves, so they're left out of this list.

## Implemented

Nineteen names exist in `EngineKind` (`src/core/axes.rs`); fifteen have a real adapter
(`src/engines/mod.rs`'s `adapter()`). The other four are placeholders — see "Researched, not
implemented" below.

### Installed (shakedown downloads, verifies and launches it itself)

| Engine | Mechanism | Platform |
|---|---|---|
| **llama.cpp** (`llama-server`) | pinned release binary | all |
| **Ollama** | pinned release binary, run as a private server (own `HOME`/store/port — the user's own Ollama install is never touched) | all |
| **MLX** (mlx-lm) | pip install into a pinned `uv` venv | Apple Silicon only |
| **mtplx** (`youssofal/MTPLX`) | pip/`uv` venv; native MTP speculative decoding, structured 507/503 memory-pressure responses | Apple Silicon only |
| **vmlx** (`jjang-ai/vmlx`) | pip/`uv` venv; OpenAI/Anthropic/Ollama-compatible | Apple Silicon only |
| **vllm-mlx** (`waybarrios`'s package — not vLLM's own official backend, see below) | pip/`uv` venv; vLLM-inspired MLX backend | Apple Silicon only |
| **MAX** (`modular/modular`) | pip/`uv` venv (`max[serve,contrib]`) | all; CPU-only on Mac (no Metal backend) |
| **Strata** (`Niko1221/Strata`) | two pinned, checksummed release archives: a Python control tool (`bin/strata`) plus a separately-versioned native engine component | macOS pinned so far; Linux/Windows ship several GPU-specific builds not yet picked between |

### Connect-only (shakedown never installs or launches it — talks to a server already running)

| Engine | Why connect-only | Platform |
|---|---|---|
| **LM Studio** | no versioned/pinnable release feed (signed `.dmg` installer only) | runs on macOS, never installed by shakedown |
| **oMLX** (`jundot/omlx`) | no pip package or pinned artifact at all (`.dmg`/Homebrew/source only); also no documented dedicated health endpoint | runs on macOS, never installed by shakedown |
| **Basalt** (`jesdga95/basalt`) | ships pinned/checksummed/signed archives (genuinely installable in principle) but needs an NVIDIA Blackwell GPU (sm_120) or DGX/RTX Spark (sm_121) this project doesn't have | Linux/Windows NVIDIA Blackwell only |
| **LMDeploy** (`InternLM/lmdeploy`) | PyPI ships no macOS wheel | Linux/Windows NVIDIA |
| **TabbyAPI** (`theroyallab/tabbyAPI`) | its own installer picks a GPU-matched PyTorch/ExLlamaV3 build at runtime, so there's no single version to pin; also requires `disable_auth: true` since shakedown can't read its auto-generated API key | Linux NVIDIA/AMD, Windows NVIDIA |
| **FreeToken** (`FlashML-org/FreeToken`) | PyPI ships only `manylinux` CUDA-13 wheels | Linux x86_64 NVIDIA |
| **Magnitude** (`magnitudedev/magnitude`) | self-updating, single-instance-per-account background service driven by its own CLI, not a flags-launched binary — ships pinned/checksummed CLI tarballs (including macOS arm64) so it's actually installable in principle, but kept connect-only anyway | macOS, Linux x64/arm64, Windows |

## Researched, not implemented

### Axis placeholders (named in `EngineKind`, no adapter code — phase 3 Linux+NVIDIA scope)

| Engine | Platform | Notes |
|---|---|---|
| **vLLM** | Linux NVIDIA/AMD, NVIDIA Spark (tensor parallel across nodes) | P1 in `docs/PLAN.md` |
| **SGLang** | Linux | P2 |
| **TensorRT-LLM** | Linux NVIDIA | P2 |
| **NInfer** | NVIDIA RTX 5090, DGX Spark | P2 plugin; specialized C++/CUDA engine for select Qwen-family checkpoints |

### Explicitly deferred after real research (not in `EngineKind` at all)

| Engine | Why deferred |
|---|---|
| **vllm-metal** | vLLM's own *official* Apple Silicon backend (distinct from the pip-installable `vllm-mlx` that *is* built) — Homebrew-only, no pinnable/checksummable artifact |
| **Splash** (`incoai/splash`) | shaped as a coding-agent CLI wrapper (`splash claude`, `splash codex`); no documented plain-completions endpoint found |
| **Exo** (`exo-explore/exo`) | automatic multi-device clustering/sharding — distributed by design, correctly scoped to phase 4 (two nodes), not phase 2's single-Mac engine work |
| **mlx-serve** | the name asiai's list uses is ambiguous — multiple unrelated projects share it; never pinned down which one was meant |
| **Janas-LLM, ds4, mlx-flash** | other SSD-streaming/KV-offload engines surveyed alongside Magnitude; not chosen as the first adapter target (Magnitude's cross-platform installer story put it ahead), not a verdict that they're worse |

### Desktop-app and alternative-serving engines (researched 2026-12-21)

Ten names that were only guessed at before now have real findings — verified against the GitHub
API, PyPI, and each project's own docs, not assumed. Full detail in `docs/PRIOR-ART.md`.

| Engine | Platform/install reality | Verdict |
|---|---|---|
| **KTransformers** (`kvcache-ai/ktransformers`) | real, active, 19.8k★; PyPI ships only a `manylinux_x86_64` wheel; needs NVIDIA/AMD GPU | Linux-only, same phase-3 bucket as LMDeploy/FreeToken |
| **textgen**, formerly text-generation-webui (`oobabooga/textgen`) | real, active, 47.8k★; genuine portable **macOS arm64** tarball; real headless flags (`--portable --api --nowebui --api-port`) | **strongest candidate found** — worth a real build pass |
| **Sonar**, formerly Aphrodite Engine (`dphnAI/sonar`) | real, active, renamed (confirmed via GitHub's own redirect); explicit **Apple Silicon Metal backend** (`install.sh --backend metal`), unlike plain vLLM | only vLLM-lineage engine with real Mac support found so far — worth a closer look |
| **MLC-LLM** (`mlc-ai/mlc-llm`) | real, active, 23.5k★; no GitHub Releases, nightly wheels only, from its own index (`mlc.ai/wheels`) — confirmed a real macOS arm64 wheel exists | pinnable (one exact nightly wheel), just a different shape than every other pinned engine here |
| **llamafile** (`mozilla-ai/llamafile`) | real, active, 26.9k★, rebuilt around llama.cpp in 2026; single cross-platform binary incl. macOS | functionally llama.cpp repackaged — would mostly duplicate the `llama.cpp` adapter |
| **ramalama** (`containers/ramalama`) | real, very active, 3.1k★; macOS installer; on Apple Silicon can run `--runtime=mlx --nocontainer`, documented to need `brew install mlx-lm` | a thin wrapper around engines already adapted (MLX, llama.cpp, vLLM) — little new capability |
| **Jan** (`janhq/jan`) | real, very active, 46.8k★; genuine macOS `.dmg`; local server is real but GUI-toggle only, no headless CLI found | same connect-only shape as LM Studio, lower confidence (no programmatic launch at all) |
| **GPT4All** (`nomic-ai/gpt4all`) | real but stale — latest desktop release is from **Feb 2025** (~22 months old); pip package is Python bindings, not a server | lowest-confidence candidate; desktop app looks stalled |
| **PowerInfer** | repo moved during this research; its own README: "we do not optimize for Mac... Metal for Mac" is an unchecked TODO | deprioritized by its own maintainers for this exact use case |
| **ipex-llm** (`intel/ipex-llm`) | repo is now **archived** on GitHub; Intel-hardware-specific, no macOS anywhere | dead end |

## Not yet researched

Nothing left from the original candidate list — everything above has now been looked into for
real. Future names to check as they come up belong here.
