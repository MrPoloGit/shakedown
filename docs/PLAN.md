# shakedown: plan, features, implementation and test strategy

*Name: shakedown. Draft 4, 13 December 2026. Decisions: written in Rust; one crate plus a test kit; one tool for all setups; first target is a 32GB M4 Mac mini; reuse existing recipes and formats where they're good.*

**One line:** point it at your hardware (one machine, several GPUs, or linked machines such as two DGX Sparks), pick a suite, and come back to a full report. The tool handles hardware probing, prediction, downloads, engine setup, runs, cleanup and comparison by itself.

---

## 1. Survey of existing tools

### 1.1 Landscape

| Tool | What it does | Hardware probe | Predicts fit/speed | Installs engines | Downloads models | Sweeps setups | Multi-GPU / multi-node | SSD streaming | Shares results |
|---|---|---|---|---|---|---|---|---|---|
| **llmfit** (Rust CLI/TUI) | Detects hardware, scores hundreds of models for fit and speed. `bench` measures tok/s and TTFT on a provider that is already running | Spec detection | Yes, calibrated by community results | No | In the TUI flow | No | Fit estimates only | No | Yes, by PR; merged results ship in releases |
| **llm-checker** (Node CLI) | Ranks Ollama models for your hardware and shows live tok/s while running one | Spec detection | Yes | Needs Ollama already | Via Ollama | No | No | No | No |
| **LocalScore** (Mozilla, built on Llamafile) | Fixed test battery on one GGUF model; public result database | Minimal | No | Bundled (portable binary) | Ships its own test models | No | Single GPU only | No | Yes |
| **homebench** | Finds models in your local runner, measures speed, memory and a quality suite, shows a TUI leaderboard | No | No | No | No | Across installed models | No | No | Local |
| **llm-bench.io client** | Detects a running server (Ollama, llama.cpp, MLX, vLLM, SGLang…), sends test prompts, uploads automatically | No | No | No | No | No | No | No | Yes, public |
| **Anubis** (macOS app) | Benchmarks any OpenAI-compatible endpoint with live hardware telemetry; community leaderboard | Live telemetry | No | No | Can pull Ollama models | No | No | No | Yes |
| **llama-bench / llama-batched-bench** | llama.cpp's own benchmarks: prompt processing, generation, context depth, batch and thread sweeps; every combination of the listed options | No | No | No | No | Yes, within llama.cpp | Via llama.cpp flags | No | No |
| **llama-benchy** | llama-bench style measurements (prompt length, generation length, context depth, concurrency) against any OpenAI-compatible server | No | No | No | No | Load shape only | No | No | No |
| **GuideLLM / `vllm bench sweep`** | Serving load tests: concurrency, request-rate and Poisson profiles, SLO-oriented. `vllm bench sweep serve` starts vLLM for each server config | No | No | No (vLLM sweep starts vLLM) | No | Server flags + load | Whatever vLLM is given | No | No |
| **Leaderboard sites** (localmaxxing, llamaperf, localai.computer, local-bench.ai) | Collect results, mostly pasted or submitted by hand; some do review | No | Some | No | No | No | Reported, not run | Reported, not run | That's the product |
| **NVIDIA Spark recipes / playbooks** | Pinned vLLM images and flags for one or two Sparks, including tensor parallel across a pair | No | No | Containers per recipe | Per recipe | No | Yes (2–4 Sparks) | No | No |
| **SSD-streaming engines** (Magnitude, Janas-LLM, ds4 streaming, mlx-flash, ssd-llm…) | Run models larger than memory by caching hot weights/experts and reading the rest from SSD | No | No | They are the engine | No | No | Varies | Yes | Self-reported numbers |
| **MFlashKV** (MiniMax-AI) | Low-level library: GPU-initiated 4 KiB NVMe reads/writes (CUDA, HIP, MUSA, Ascend), direct or over RoCEv2; a kernel module exports the SSD's queues to the accelerator. Not an inference engine itself — infrastructure a KV-cache-offload engine could sit on | No | No | N/A (library, no server) | No | No | No | Yes, by design | No |
| **NInfer** | Specialised C++/CUDA engine for selected Qwen-family checkpoints on RTX 5090 and DGX Spark (forks for other cards) | No | No | It is the engine | No | No | 1–2 Sparks | No | No |
| **KITT** (closest overall) | End-to-end test suite for vLLM, llama.cpp, Ollama, ExLlamaV2 (MLX native-only). Campaigns run a matrix of models × engines × benchmarks; engine profiles vary quant, context, GPU layers. Remote agents on several GPU servers | Fingerprint only | No | Yes: pulls/builds images, native mode starts/stops processes; ARM64 images for Spark/Jetson | No (scans local dir; NFS copy; separate tool downloads) | Yes, campaign matrix | Several servers, but no stated runs across GPUs or Sparks | No | No; very early (0 stars) |
| **sparkrun** | Launches Docker inference workloads (vLLM, SGLang, llama.cpp, TensorRT-LLM) on one or more Sparks from recipes; guided cluster/SSH setup; readiness checks | Host validation | No | Yes, containers | Yes, distributes models and containers across nodes | No | **Yes: automatic multi-node tensor parallel** | No | No (launcher, not a benchmark) |
| **LocalBench** (macOS app + CLI) | Compares MLX and Ollama/GGUF speed, memory, quality, long-context stability. Bundles pinned llama.cpp and MLX-LM, no Python setup | Mac telemetry | No | Yes, bundled | Managed engines | Across chosen models | No | No | No |
| **asiai** (macOS) | Head-to-head benchmark of Ollama, LM Studio, mlx-lm, llama.cpp and six more engines: tok/s, TTFT, power, thermals; REST API for agents | Live telemetry | No | Detects installed | No | Across engines | No | No | No |
| **local-bench** (shaansundar, macOS) | 42 quality/agent benchmarks; can start and stop Ollama, llama.cpp or MLX models itself; live dashboard | No | No | Uses installed engines | Via engines | Quality-focused | No | No | No |
| **InferBench** | Benchmark and config advisor for MLX (oMLX) and llama.cpp; llama.cpp side downloads from HF spec | No | Advisor | No | llama.cpp only | Limited | No | No | No |
| **Spark community harnesses** (eugr's spark-vllm-docker + llama-benchy scripts; dgx-spark-llm-serving-benchmark) | Recipes, launch scripts and benchmark scripts for one and two Sparks; standard llama-benchy output that Spark owners compare | NCCL microbenchmarks (some) | No | Scripts / containers | Scripts | Scripted | Yes, 2 Sparks | No | Informal (forum) |

### 1.2 What's missing

The pieces exist, spread across tools. **KITT** covers engine installs and campaign matrices; **sparkrun** covers multi-Spark launching and model distribution; **LocalBench / asiai** cover Mac engine comparisons; **llmfit** covers prediction. None combines them, and none does all of these:

1. **Measures the hardware** (memory bandwidth, compute, SSD speed, interconnect) instead of reading spec sheets.
2. **Installs and starts the engines itself**, with pinned versions, and tears them down afterwards.
3. **Downloads and manages models** within a disk budget.
4. **Generates setups from the topology**: each GPU alone, split across GPUs, one copy per GPU, across linked machines.
5. **Runs a controlled matrix** from defaults plus chosen variations, and survives crashes, out-of-memory errors and hangs.
6. **Compares engines fairly** with the same load generator and a check that the output isn't broken.
7. **Tests SSD streaming as a first-class setup**, checking the claims made by the new streaming engines.
8. **Records everything needed to rerun** the exact suite elsewhere.

### 1.3 Positioning

**shakedown is one tool for every setup**: the same command and config on a Mac mini, a multi-GPU Linux box and a Spark cluster, producing results in one comparable format. Its distinct parts are:

- **Cross-platform in one tool.** Mac tools stop at the Mac; KITT and sparkrun target Linux/NVIDIA. shakedown covers both.
- **Topology generation.** Given discovered hardware, it creates the setups (each device alone, split, one copy per device, across nodes) instead of the user writing them.
- **Measure → predict → correct.** Hardware probes feed predictions; each real run recalibrates the rest of the plan. No benchmark tool above does this.
- **Models handled end to end** in every engine's format, from one logical model name.
- **SSD streaming as a normal setup.**

### 1.4 Reuse, don't rebuild

| From | Take | How |
|---|---|---|
| **sparkrun / eugr spark-vllm-docker / NVIDIA recipes** | Tested multi-Spark launch flags, images and NCCL/RoCE settings | Import their recipe files as shakedown setups (recipe importer); don't hand-maintain Spark flags |
| **llama-benchy** | Its measurement definitions (pp, tg, depth, concurrency) and output format | Match its metric definitions and offer `--format llama-benchy` so Spark users can compare with forum results |
| **llama-bench** | Reference numbers for llama.cpp | Cross-check the load generator against it (test strategy §6.2) |
| **KITT** | Engine profile and campaign ideas; ARM64 image handling for Spark/Jetson | Study before finalising config format; credit in docs |
| **LocalBench / asiai** | Mac telemetry and engine-detection ideas; asiai's engine list | Benchmark shakedown's Mac results against theirs during phase 2 to check our numbers |
| **GuideLLM / `vllm bench`** | Load profiles (Poisson, rate sweeps) | Add as optional workload shapes later (P2) |
| **llmfit** | Model catalogue ideas; community calibration data | Export measured results in a format llmfit can ingest |
| **Leaderboards** (localscore, llm-bench.io, localmaxxing) | Reach | Optional exporters in phase 6 |

**Rule:** adopt existing formats and recipes where they're good; shakedown's own code goes into what nobody else does (topology generation, prediction, cross-platform orchestration, SSD streaming).

---

## 2. Goals and non-goals

**Goals**
- One command from a bare machine (with drivers) to a finished report.
- Works on Linux (NVIDIA, AMD, CPU), macOS (Apple Silicon) and Windows (later, mostly via WSL).
- Handles one machine, several GPUs in one machine, and several linked machines.
- Default suites are sensible; every setting can be varied; the number of runs is always shown before starting.
- Results are reproducible and comparable across machines.
- Ships as a single binary per platform.
- **First target: Apple Silicon Mac (32GB M4 Mac mini).** It must be useful there on its own before multi-GPU or multi-node work starts.

**Non-goals (for now)**
- Training or fine-tuning benchmarks.
- Measuring model intelligence in depth. Only a quick sanity check so broken setups are caught.
- Fixing drivers, firmware or cabling. shakedown checks and explains, but doesn't change system settings.
- Custom or fine-tuned models in default suites. Users can add them in their own config.

---

## 3. How it works

```
shakedown discover   # find machines, GPUs, memory, SSDs, links
shakedown probe      # measure bandwidth, compute, SSD, interconnect
shakedown plan       # resolve config into runs, with size, time, predictions
shakedown run        # download, launch, measure, clean up; resumable
shakedown report     # compare setups; export HTML / JSON / CSV
shakedown share      # optional upload of a signed result bundle
```

`shakedown` with no subcommand runs discover → probe → plan → (confirm) → run → report.

### 3.1 Pipeline

1. **Discover.** List devices, memory, storage, links, OS, driver versions. For extra machines: SSH into hosts named in config, confirm access, Docker or native runtime, and link health.
2. **Probe.** Short measured tests (section 4.2). Results cached per machine and redone when drivers or hardware change.
3. **Predict.** For each model × engine × quantization × setup: will it fit, and estimated prompt speed, generation speed and time to first token.
4. **Plan.** Resolve defaults + variations + exclusions into a run list. Drop what won't fit. Order smallest-first. Show count, downloads, disk peak and time. Trim to budgets, keeping baselines first.
5. **Run.** For each run: make sure the model is present, start the engine, warm up, measure, sanity-check output, record, stop the engine, free memory. Use each result to recalibrate predictions for the rest of the plan.
6. **Report.** Tables and charts per setup, best setup per goal (single user, many users, longest context, lowest memory), prediction vs measured, failures with reasons.

### 3.2 Architecture

```
            ┌───────────────────────── controller ─────────────────────────┐
            │ config resolver → planner → scheduler → results store (SQLite)│
            │ predictor ← probe cache          report builder               │
            └───────────────┬────────────────────────────┬─────────────────┘
                            │ SSH (+ agent RPC)          │
                  ┌─────────▼────────┐          ┌────────▼─────────┐
                  │ agent: node A     │◄──link──►│ agent: node B    │
                  │ probes, telemetry │          │ probes, telemetry│
                  │ engine adapters   │          │ engine adapters  │
                  │ model cache       │          │ model cache      │
                  └───────────────────┘          └──────────────────┘
```

- **Controller** runs on any machine (including a laptop). It owns the plan and the results.
- **Agent** is a small process deployed over SSH to each node. It runs probes, starts and stops engines, samples telemetry, manages the local model cache, and reports back. On a single machine, controller and agent are the same process.
- **Engine adapters** each implement one interface (section 5.3). Containers on Linux; native isolated environments on macOS, where containers can't use the GPU.
- **Load generator** is shakedown's own, run from the controller or the head node, talking to an OpenAI-compatible endpoint so every engine is measured the same way. Native tools like llama-bench are optional extra measurements.

---

## 4. Features

Priority: **P0** first release, **P1** next, **P2** later.

### 4.1 Discovery
- P0: CPU model and cores, RAM size, GPU model/count/memory, unified memory detection, OS, driver and runtime versions.
- P0: Storage devices, free space, which drive holds the model cache.
- P0: Inventory of hosts from config, SSH reachability, clock offset.
- P1: GPU interconnect map (NVLink, PCIe generation and lanes, peer access).
- P1: Machine-to-machine link detection and health (ConnectX/RoCE on Sparks, Ethernet speed elsewhere).
- P1: Power and thermal readout sources (nvidia-smi, rocm-smi, macOS powermetrics where allowed).
- P2: Hardware profile fingerprint so results group correctly across users.

### 4.2 Probes (measured, not looked up)
- P0: **Memory bandwidth**: CPU (STREAM-style) and GPU/unified memory (device copy kernels).
- P0: **Compute**: matrix multiply throughput at the precisions engines use (FP16/BF16, FP8, FP4 where supported).
- P0: **SSD**: sequential and random read speed with direct I/O, at the block sizes weight streaming uses.
- P1: **Host to GPU** transfer speed (matters for offload and streaming).
- P1: **GPU to GPU** and **node to node** bandwidth and latency (wrap nccl-tests / perftest where present).
- P1: Thermal soak: does speed drop after a few minutes? Flag laptops and small boxes that throttle.
- All probes: short by default (under two minutes total), cached, with `--thorough` for longer runs.

### 4.3 Prediction
- P0: **Fit**: weights + KV cache at chosen context + engine overhead, against available memory per device. Reasons shown when it doesn't fit.
- P0: **Generation speed**: bytes read per token (active parameters for MoE) ÷ measured bandwidth × engine efficiency factor.
- P0: **Prompt speed**: FLOPs per token ÷ measured compute × efficiency.
- P1: **Concurrency**: how throughput and per-user speed change with simultaneous requests.
- P1: **SSD streaming**: resident share, expected cache hit rate for MoE experts, SSD reads per token, resulting speed range. Shown as a range, not a point.
- P1: **Multi-device**: split overhead from measured interconnect.
- P0: **Self-correction**: after each run, refit efficiency factors per engine and device, and update remaining predictions and the time estimate.
- P1: Prediction accuracy shown in the report (predicted vs measured, error per engine).

### 4.4 Engines
| Engine | Platforms | Priority |
|---|---|---|
| MLX / mlx-lm server | macOS Apple Silicon | P0 |
| llama.cpp (llama-server, plus llama-bench extras) | macOS Metal first; then Linux CUDA/ROCm/Vulkan/CPU, Windows | P0 |
| Ollama | macOS first, then all | P0 |
| vLLM (incl. NVIDIA Spark recipes, tensor parallel across nodes) | Linux NVIDIA/AMD, Spark | P1 |
| SGLang | Linux | P2 |
| LM Studio (headless) | All | P2 — **built**, connect-only: shakedown never installs/launches it, only talks to a server the user already started. Not yet verified against a live instance — needs the user to install the app and start its local server first |
| Magnitude (`magnitudedev/magnitude`, SSD-streaming) | macOS (Apple Silicon/Intel), Linux x64/arm64, Windows | P1 plugin — **built**, connect-only: it's a self-updating, single-instance-per-account background service (`magnitude serve`) driven by its own CLI (`magnitude models pull/load/context`), not a flags-launched binary — no documented HTTP equivalent for pulling/loading models, so shakedown can't own its lifecycle the way it does llama.cpp/Ollama/MLX. Ships pinned, SHA-256'd CLI tarballs per platform (including macOS arm64), so it's actually installable/verifiable here unlike most other connect-only engines, but was kept connect-only anyway for the reasons above. Only exposes chat completions (`/inference/v1/chat/completions`), no raw/completions endpoint, so its measured prompt token counts include its chat-template wrapper — new `Protocol::MagnitudeChat` (`src/load/stream.rs`). Not yet verified against a live instance — needs the user to run `magnitude serve` and load a model themselves first |
| Other SSD-streaming engines (Janas-LLM, ds4, mlx-flash) | Varies | P1, deferred — see PRIOR-ART.md |
| NInfer | RTX 5090, DGX Spark | P2 plugin |
| TensorRT-LLM | Linux NVIDIA | P2 |
| Basalt (`jesdga95/basalt`) | Linux/Windows NVIDIA Blackwell (sm_120), DGX/RTX Spark (sm_121) | P2 plugin — **built**, connect-only, same shape as LM Studio/oMLX: ships pinned/checksummed release archives, but running one needs Blackwell hardware this project doesn't have, so there's no way to install/verify it from here. Not yet verified against a live instance — needs a Blackwell box with `basalt serve` running |
| Modular MAX (`modular/modular`) | CPU everywhere this builds for (Linux x86_64/aarch64, macOS Apple Silicon); NVIDIA/AMD GPU dispatch not yet wired through | P2 plugin — **built and verified on real hardware**: `pip install max[serve,contrib]` into its own pinned uv venv (`src/engines/max.rs`), real end-to-end run against qwen3-1.7b on this Mac mini (CPU-only, no Metal backend) — 8.8 tok/s generation, 113 tok/s prompt. Needed a new safetensors catalog source (`Qwen/Qwen3-1.7B`, plain HF checkpoint) since nothing in the catalog had used `ModelFormat::Safetensors` before. Surfaced and fixed two real shared-infra bugs along the way: `launch_path()` treated `Safetensors` like GGUF (one file) instead of like MLX (a directory with `config.json`/tokenizer files) — fixed in `src/models/cache.rs`; and the shared OpenAI request body always sent llama.cpp's own `cache_prompt` field, which every other OpenAI-compatible engine so far silently ignored but MAX's strict pydantic schema rejected with 400 — fixed by adding `Endpoint::supports_cache_prompt` (true only for llama.cpp) and gating the field on it in `src/load/stream.rs`. Also needed `PYTHONHOME` set explicitly (`Max::env()`, read from the venv's own `pyvenv.cfg`): MAX forks a "Model Worker" subprocess via Python's `multiprocessing.get_context("spawn")`, and uv's standalone CPython build can't resolve its own stdlib for that respawned child without it. |
| LMDeploy (`InternLM/lmdeploy`) | Linux/Windows NVIDIA (no macOS wheel on PyPI) | P2 plugin — **built**, connect-only: pip-installable with pinned wheels, but PyPI ships no macOS build and it needs NVIDIA hardware this project doesn't have, so there's no way to install/verify it from here. Not yet verified against a live instance — needs an NVIDIA box with `lmdeploy serve api_server` running |
| TabbyAPI (`theroyallab/tabbyAPI`, ExLlamaV3 server) | Linux NVIDIA/AMD, Windows NVIDIA (never macOS) | P2 plugin — **built**, connect-only: its `start.sh`/`start.bat` auto-detects the GPU and installs its own PyTorch/ExLlamaV3 build at first run, so there's no single pinnable version shakedown can install itself. Requires `disable_auth: true` in its `config.yml` (shakedown can't supply the auto-generated API key). Not yet verified against a live instance — needs an NVIDIA/AMD box with TabbyAPI running |
| FreeToken (`FlashML-org/FreeToken`, edge-native MoE server offloading experts to host RAM) | Linux x86_64 NVIDIA, CUDA 13 (no macOS/Metal, no CPU mode) | P2 plugin — **built**, connect-only: pip-installable with pinned wheels and published sha256 digests (better pinning than LMDeploy/TabbyAPI have), but PyPI ships only `manylinux_2_27_x86_64` CUDA-13 wheels, so there's no way to install/verify it from here. Has a real dedicated `/health` endpoint, unlike LM Studio/oMLX/LMDeploy. Not yet verified against a live instance — needs an NVIDIA box with `ft serve` running |
| Exo (automatic multi-device clustering and model sharding) | Apple Silicon, heterogeneous | P1 plugin — see §4.6 note below |
| vllm-mlx, vmlx, MTPLX (pip-installable MLX-backend servers) | macOS Apple Silicon | P2 plugin — **built and verified** (`src/engines/vllm_mlx.rs`, `vmlx.rs`, `mtplx.rs`): all three ran real inference against qwen3-1.7b at 4k and 16k context on this Mac mini |
| oMLX (niche MLX-backend server, no pinnable pip release) | macOS Apple Silicon | P2 plugin — **built**, connect-only, lower confidence than LM Studio (fewer documented endpoints). Not yet verified against a live instance — needs the user to start its headless server first |
| mlx-serve, Splash (niche MLX-backend servers) | macOS Apple Silicon | P2 plugin, deferred — see PRIOR-ART.md |

Found reviewing asiai's (druide67/asiai) supported-engines list, 16 December 2026 — see PRIOR-ART.md for what each one is and how sure I am of that.

- P0: Each engine **pinned by version** (container digest or lockfile). Users can add versions to compare, e.g. two llama.cpp builds.
- P0: Engines installed on demand into isolated environments; never into the user's system Python or PATH.
- P1: Plugin interface so others can add engines without changing core code.

### 4.5 Models
- P0: **Default suites** of general open models, pinned to exact repository revisions. Mix of sizes and both dense and MoE, e.g. a small dense model, a mid dense model, one or two MoE models with few active parameters, one large model for big machines.
- P0: Mapping from one logical model to each engine's format (GGUF quant, MLX quant, FP8/FP4 checkpoint), with a note when formats aren't equivalent.
- P0: Download with resume and checksum verification; shared cache; disk budget; only delete files shakedown downloaded.
- P1: Copy models between nodes over the fast link instead of downloading twice.
- P1: Gated models: use the user's own Hugging Face token if present, skip with a clear message if not.
- P1: User-added models in config (custom models allowed, just not in default suites). Covers nonstandard architectures served through a custom plugin rather than a stock GGUF/safetensors file (e.g. a "looped"/recurrent-depth model like jasontitus/loopedqwen) — the user brings the plugin already installed; shakedown doesn't fetch or run third-party installer scripts for it. See PRIOR-ART.md.

### 4.6 Setups (topologies)
Generated from discovery, then filtered by config:

| Hardware | Setups |
|---|---|
| One GPU / Mac / CPU | Fully resident; partial offload to CPU; SSD streaming |
| Several GPUs, one machine | Each GPU alone; split by layers; tensor parallel; one copy per GPU (aggregate) |
| Linked machines (e.g. 2 Sparks) | Each node alone; one model across nodes (tensor or pipeline parallel); one copy per node |
| Mixed (e.g. Mac + PC) | Each machine alone; llama.cpp RPC across them (P2) |

- P0: single device setups and SSD streaming placeholder in plan.
- P1: multi-GPU and two-node setups.
- P2: 3–4 nodes, heterogeneous clusters.
- **Exo** (exo-explore/exo) does exactly this kind of automatic device discovery and model sharding across heterogeneous Apple Silicon (and other) devices already, with no manual topology config. Worth studying for phase 4's node discovery and auto-topology before writing shakedown's own from scratch — see PRIOR-ART.md. shakedown's own job stays measuring and comparing setups, including Exo's, not replacing it.

### 4.7 Workloads and metrics
- P0 workloads: prompt-heavy (long input, short output), generation-heavy (short input, long output), chat-like mixed; each at several context depths.
- P0 metrics: prompt tokens/s, generation tokens/s, time to first token, time between tokens (median and p95), total throughput at each concurrency, model load time, peak memory per device.
- P1: power draw and tokens per joule; thermal throttling flag.
- P1: concurrency sweep with a target (e.g. "fastest setup where each user still gets ≥ 20 tok/s").
- P1: **Burst/concurrency stress test** — **built**, `shakedown stress --engine <engine> --model <model> [--quant <quant>] [--context <context>]` (`src/stress/mod.rs`, `src/report/stress.rs`). Fixes engine/model/quant/context, escalates concurrency geometrically (1, 2, 4, 8, 16, 32, 64, 128), and stops at the first hard failure/skip or once per-request generation speed falls under half the concurrency=1 baseline — the point where more concurrency stops helping and starts hurting. Writes `results-stress.json` and a standalone `stress.html` page per run. Inspired by asiai's burst/load testing — see PRIOR-ART.md. Run for real against llama.cpp + qwen3-1.7b: ran levels 1/2/4/8/16, correctly stopped after 16 (34% of baseline) and reported a saturation point of 8 concurrent requests (60% of baseline) — confirms it finds a real saturation point rather than running forever or stopping too early.
- P1: **Quant/KV-cache-type sweep** — **built**, `shakedown sweep --engine <engine> --model <model> [--context <context>] [--concurrency <n>]` (`src/sweep/mod.rs`, `src/report/sweep.rs`). Tries every weight quant the catalogue has a source for on the engine's format, plus — llama.cpp only, via a new `KvCacheType` (`src/engines/mod.rs`) carried as an out-of-band override on `LaunchSpec` rather than a `RunAxes` field — every KV-cache quantization (f16/q8_0/q4_0), holding weight quant at 4bit. Run for real against llama.cpp + qwen3-1.7b at 4k: quant sweep gave 76.6/50.1/29.0 tok/s at 4/8/16-bit; KV-cache sweep gave 76.1/74.3/73.8 tok/s at f16/q8_0/q4_0 while peak process memory dropped from 3.0 GB to 1.8 GB.
- P1: **Soak/endurance test** — **built**, `shakedown soak --engine <engine> --model <model> [--iterations <n>] [--duration <dur>]` (`src/soak/mod.rs`, `src/report/soak.rs`). Repeats the identical measurement until a failure, a budget runs out, or a later iteration's peak memory grows past 1.5× the first iteration's (checked from the 3rd iteration on, to avoid flagging normal warm-up as a leak). Every iteration shares one `RunSpec`/`RunId` and is requeued via a new `Runner::requeue_if_finished` between runs. Run for real against llama.cpp + qwen3-1.7b at 4k: 5/5 iterations held steady at ~76-77 tok/s with no memory growth.
- P1: **Agentic prefix-cache reuse test** — **built**, `shakedown prefix-cache --engine <engine> --model <model> [--quant <quant>] [--context <context>]` (`src/prefix_cache/mod.rs`, `src/report/prefix_cache.rs`). Launches the engine once via a new `Runner::launch_live`/`stop_live` pair (outside the normal tracked-run/plan lifecycle), then sends 5 completions sharing a long fixed prefix (simulating an agent's repeated system-prompt/tool-schema block) plus a unique short suffix per turn, with the engine's prompt cache deliberately left on (new `stream::stream_once_with_cache` — every other measurement in shakedown turns the cache off for comparability; this is the one exception), compared against a same-length control sequence with no shared prefix. Run for real against llama.cpp + qwen3-1.7b at 8k: shared-prefix turns 2-5 dropped from ~1740ms to ~78ms time-to-first-token with ~1654 of ~1697 prompt tokens cached; the control sequence stayed flat with 0-1 cached tokens throughout. Correctly verdicted "prefix-cache reuse observed".
- P0: **Repeats and variance**: at least 3 measured repeats after warmup; report mean and spread; rerun automatically if spread is too high.
- P0: **Output sanity check**: a fixed set of short prompts with checkable answers, run at temperature 0. Flags garbage output from broken quantization or engine bugs. Not a quality leaderboard.

### 4.8 Configuration
- P0: YAML config with `preset`, `defaults`, `vary`, `mode` (`defaults` | `one-at-a-time` | `grid`), `exclude`, `only`, `limits` (time, disk, per-run timeout).
- P0: Presets: `quick` (~15 min, 1–2 models, no big downloads), `standard` (a few hours), `exhaustive` (overnight+).
- P0: Hardware profiles that set sensible defaults per machine type, chosen by `discover`.
- P0: Command-line overrides: `--preset`, `--vary key=a,b`, `--only key=v`, `--exclude ...`.
- P0: `plan` shows run count, downloads, peak disk, estimated time; budget trimming shown explicitly.
- P0: The **resolved config** (every value, versions, hashes) is saved with results.

Example:

```yaml
preset: standard
hosts:
  - name: spark-a
    ssh: user@spark-a
  - name: spark-b
    ssh: user@spark-b
defaults:
  engines: [llama.cpp, vllm]
  models: suite/standard
  quant: 4bit
  context: 8k
  concurrency: 1
  topology: auto
vary:
  concurrency: [1, 4, 8]
  context: [8k, 32k]
  topology: [single-node, tensor-parallel-2]
mode: one-at-a-time
exclude:
  - {engine: llama.cpp, topology: tensor-parallel-2}
limits:
  time: 8h
  disk: 400GB
  per_run_timeout: 20m
```

### 4.9 Running
- P0: **Resumable**: state in SQLite; `shakedown run` continues where it stopped; finished runs aren't repeated unless forced.
- P0: **Failure handling**: timeouts, out-of-memory, crash, hang, bad output; each recorded with reason and logs, then cleanup and move on.
- P0: **Clean state between runs**: engine stopped, GPU memory confirmed free, optional page cache drop for cold-load tests (only with permission, since it needs root).
- P0: **Skip hopeless runs**: if a smaller config already failed for memory, skip larger ones in the same family.
- P1: Live terminal view: current run, progress, measured vs predicted, remaining time.
- P1: Notifications when done or stuck (desktop / webhook).
- P0: Idle check: warn if other processes are using lots of memory or the GPU before a run starts.
- P0 (macOS): **Swap watch**. If the system starts swapping during a run, stop it and record "swapping" as the reason; those numbers are meaningless.
- P0 (macOS): Report the GPU wired-memory limit and use it for fit checks. Explain the setting that raises it, but never change it.
- P1 (macOS): Power readings via powermetrics, only when the user opts in to running it with admin rights.

### 4.10 Reports and sharing
- P0: Local HTML report and JSON/CSV export; raw logs per run.
- P0: Comparison views: engine vs engine on same hardware; setup vs setup; concurrency curves; context curves.
- P0: "Best for…" summary: one user, many users, longest context, smallest memory.
- P1: Compare two result bundles (two machines, or before/after a driver update).
- P1: `share`: signed bundle with resolved config, hardware fingerprint, versions, metrics and logs. Opt-in, with a preview of what's sent and no hostnames or usernames.
- P2: Public site, or feed into existing leaderboards (llmfit's calibration data, localscore, etc.) where they accept it.

---

## 5. Implementation

### 5.1 Technology choices
| Part | Choice | Why |
|---|---|---|
| Language | **Rust (stable, 2024 edition)** | Single binary per platform; strong error handling for crashy engines; easy cross-compiling to macOS, Linux x86/ARM (incl. Spark), Windows |
| Async runtime | tokio | Many processes, streams and timers at once |
| HTTP / streaming | reqwest (rustls) + eventsource parsing | OpenAI-compatible streaming endpoints |
| Config and schemas | serde + serde_yaml, schemars | Validation, clear errors, JSON schema for editors |
| CLI / TUI | clap; ratatui for the live view | Standard, well maintained |
| Errors / logging | thiserror in libraries, anyhow in the binary; tracing | Typed errors where they matter, readable traces |
| Results store | SQLite via rusqlite (bundled) | One file, resumable state, easy to ship in bundles |
| Tokenizers | `tokenizers` crate | Exact token counts per model |
| Hugging Face downloads | hf-hub crate, or own client with resume + checksum | Resumable, verifiable downloads |
| Remote execution | System `ssh` (respects user config), agent speaks JSON lines over the channel; russh later if needed | No open ports or daemons; works with existing keys |
| Engines on macOS | Release binaries (llama.cpp, Ollama) and uv-built venvs (MLX), all inside shakedown's own directory | Containers can't use the Mac GPU; never touch the user's Python |
| Engines on Linux | Containers (Docker/Podman) pinned by digest | Isolation and exact versions |
| Probes | Metal compute shaders via objc2-metal (macOS); cudarc or a small CUDA helper (NVIDIA); pure Rust for CPU and SSD | Accurate bandwidth numbers need native GPU code |
| Load generator | Own, on tokio + reqwest | Same measurement for every engine |
| Reports | Static HTML (askama templates) with embedded JSON and charts | Opens anywhere, easy to share |
| Python engines | uv binary downloaded on demand into shakedown's directory | Isolated per engine and version |

### 5.2 Code layout (one crate plus a test kit)

One `shakedown` crate with a module per area, plus a separate `shakedown-testkit` crate so the fake engine server never ships in the release binary.
Modules marked *(phase N)* are added when that phase first gives them code; there are no empty placeholders.

```text
shakedown/
  Cargo.toml                 shakedown package + workspace (with the test kit)
  src/
    main.rs                  binary: commands (TUI later)
    lib.rs                   declares the modules below, so tests/ can use them
    core/                    shared types: RunSpec, NodeInfo, Metrics, units, errors
    config/                  schema, presets, profiles, resolver, CLI flag parsing
    models.rs                catalogue and suites (downloader and cache in phase 1)
    plan/                    matrix expansion, exclusions, budget trimming, ordering
    store/                   SQLite schema, migrations, resume (bundles in phase 6)
    discover/                per-OS hardware and host discovery (phase 1)
    probe/                   bandwidth, compute, ssd, interconnect + Metal/CUDA kernels (phase 1)
    predict/                 fit, speed, streaming, calibration (phase 1)
    run/                     scheduler, state machine, cleanup, retries (phase 1)
    engines/                 Engine trait + llamacpp, mlx, ollama, vllm, ... (phase 1)
    load/                    load generator, workloads, sanity prompts (phase 1)
    telemetry/               memory, swap, power, temperature samplers (phase 1)
    report/                  HTML/JSON/CSV builders (phase 1)
    agent/                   remote agent and protocol (phase 4)
  crates/
    shakedown-testkit/       fake engine server (library + `fake-engine` binary), fixtures
  suites/                    model catalogue and suites (YAML)
  presets/                   quick / standard / exhaustive
  profiles/                  hardware profiles
  schemas/                   JSON schemas for config and catalogue
  testdata/                  golden files
  tests/                     integration and end-to-end tests
```

- **The remote agent is the same binary.** The controller copies `shakedown` (built for the node's platform) over SSH and starts it with a hidden `shakedown agent` subcommand.
- **Pure modules stay pure by convention.** `config`, `models`, `plan` and later `predict` take what they need as arguments and do no I/O. Nothing in the build enforces this; see §9.

### 5.3 Engine trait
```rust
#[async_trait]
pub trait Engine: Send + Sync {
    fn name(&self) -> &'static str;
    fn supported(&self, node: &NodeInfo) -> Support;            // yes/no + reason
    fn formats(&self) -> &[ModelFormat];                        // gguf, mlx, hf-fp8, ...
    async fn install(&self, node: &NodeInfo, version: &str) -> Result<Install>;
    async fn launch(&self, run: &RunSpec, nodes: &[NodeInfo]) -> Result<Endpoint>;
    async fn ready(&self, ep: &Endpoint, timeout: Duration) -> Result<()>;
    async fn stop(&self, ep: Endpoint) -> Result<()>;
    fn memory_estimate(&self, run: &RunSpec) -> MemoryEstimate;
    async fn native_bench(&self, _run: &RunSpec) -> Result<Option<NativeResult>> {
        Ok(None)
    }
}
```

### 5.4 Run state machine
```
PLANNED → FETCHING → STARTING → WARMING → MEASURING → CHECKING → DONE
     \_______\__________\__________\_________\____________\→ FAILED(reason) → CLEANED
                                                            SKIPPED(reason)
```
Each transition is written to SQLite before acting, so a crash at any point can be resumed or cleaned up.

### 5.5 Phases

| Phase | Scope | Exit criteria |
|---|---|---|
| **0. Skeleton** (1–2 wks) | Cargo workspace, CI (macOS + Linux), clap CLI, config schema, resolver, planner with counts, SQLite store, fake engine server | `shakedown plan` prints correct counts for every preset and mode; tests green on CI |
| **1. Mac, one engine** (3–4 wks) | macOS discovery (chip, memory, GPU wired limit, SSD), Metal bandwidth/compute probes, SSD probe, fit + speed prediction, downloader, **llama.cpp (Metal)** adapter, load generator, swap watch, resumable runner, basic HTML report | On the 32GB M4 Mac mini, `shakedown` runs `quick` end to end with no manual steps; kill -9 mid-run then resume works |
| **2. Mac, three engines** (2–3 wks) | **MLX** (uv-built env) and **Ollama** adapters, format mapping, sanity check, variance reruns, self-correcting predictions, "best for…" summary, llama-benchy-compatible output, numbers checked against asiai/LocalBench on the same Mac | Same models compared across MLX, llama.cpp and Ollama on the Mac mini; prediction error shown in report. **First personally useful release.** |
| **3. Linux single machine + multi-GPU** (3 wks) | Linux discovery, CUDA probes, containers, vLLM adapter, multi-GPU topologies | `quick` runs on an NVIDIA Linux box; multi-GPU setups generated and run |
| **4. Two nodes** (3–4 wks) | Agent over SSH, interconnect probes, **recipe importer** (sparkrun / spark-vllm-docker / NVIDIA recipes), node-to-node model copy | Two Sparks: each alone, tensor parallel across both, one copy each, from one command |
| **5. SSD streaming** (3 wks) | Streaming engine adapter(s) (Mac first), streaming predictor, cold vs warm runs | Report shows predicted range vs measured for a model larger than 32GB on the Mac mini |
| **6. Sharing and polish** (3 wks) | Signed bundles, compare view, live TUI, notifications, docs | External testers run it on hardware we don't own |
| **7. Plugins and extras** | SGLang, LM Studio, NInfer, TensorRT-LLM, Windows, 3–4 nodes | Driven by demand |

Rough timing: personally useful on the Mac after phase 2 (about 6–9 weeks); solid public release after phase 6 (about 5 months) for one or two people.

### 5.6 Mac mini first targets
For a 32GB M4 Mac mini (about 120 GB/s memory bandwidth), the `quick` preset should:
- Stay under ~15 minutes and ~30 GB of downloads.
- Use a small dense model, a mid dense model (~8–14B), and a MoE model with ~3B active parameters that fits in the GPU memory limit at 4-bit.
- Test MLX, llama.cpp and Ollama at 4-bit, contexts 4k and 16k, concurrency 1.
- Report the GPU wired-memory limit and how much headroom each model left.

---

## 6. Test strategy

### 6.1 Layers

| Layer | What it covers | Where it runs |
|---|---|---|
| **Unit** | Config resolver, preset merging, `vary` modes, exclusions, budget trimming, plan ordering, fit and speed math, unit conversions, parsers | Every commit, all OSes, no GPU |
| **Golden files** | Parsing real outputs from each engine version (logs, llama-bench JSON, nvidia-smi, system_profiler, lspci); expected resolved configs for each preset × profile | Every commit |
| **Property-based** (proptest) | Planner: run count matches formula for any config; no excluded combo appears; trimming never drops a baseline before a variation; predictions monotone (more memory never makes something stop fitting) | Every commit |
| **Contract** | Each engine adapter against a **fake engine server** that can be slow, stream oddly, crash, hang, or run out of memory on cue | Every commit |
| **Integration, tiny models** | Full pipeline with a sub-1B model on llama.cpp (Metal on macOS runners, CPU on Linux): discover → probe → plan → run → report; resume after kill; disk-budget enforcement | Every PR, macOS + Linux CI |
| **Mac mini** | Real `quick` run on the 32GB M4 Mac mini; swap-watch test that deliberately loads a model too large for memory | Nightly (self-hosted runner), before every release |
| **Remote / multi-node simulation** | Two containers acting as nodes over SSH; network drops, one node dying mid-run, clock skew | Nightly |
| **Hardware in the loop** | Real runs on a small fleet: one NVIDIA box, one Mac, one AMD box, a Spark pair | Nightly `quick`, weekly `standard`, before every release |
| **Chaos** | Kill engine, kill agent, fill disk, revoke SSH, pull network, run out of GPU memory; each must end in a recorded failure and clean state | Nightly on simulation, weekly on hardware |

### 6.2 Measurement correctness
- **Cross-check the load generator**: for llama.cpp, shakedown's numbers through the HTTP endpoint must agree with llama-bench on the same model and settings within a stated margin (HTTP adds overhead; the margin is measured and documented).
- **Token counting**: verify counts with each model's own tokenizer, not character estimates; test with streams that send several tokens per chunk (speculative decoding, multi-token prediction).
- **Timing**: monotonic clocks only; test time to first token with a fake server that has known delays.
- **Repeatability**: on fixed hardware, the same suite run twice must land within a set variation (e.g. under 5% for generation speed); tracked over time to catch noisy setups.
- **Probe sanity**: bandwidth and compute results must fall within known plausible ranges for detected hardware; flag outliers instead of silently using them.

### 6.3 Prediction quality
- Keep a dataset of (hardware, engine, model, setup) → measured results from the hardware fleet and opted-in shared bundles.
- Track prediction error per engine and per hardware class on every release; fail the release if error grows past a threshold.
- Test the self-correction: after one measured run, predictions for the rest of the plan should get closer, never worse on average.

### 6.4 Safety and cleanliness
- After every test, assert: no engine processes left, GPU memory back to baseline, no files outside shakedown's directories, no system settings changed.
- Deletion tests: shakedown never removes models it didn't download, even if they share the cache folder.
- Shared bundles: test that hostnames, usernames, paths and tokens are stripped.

### 6.5 Release checklist
1. Unit, property, contract and integration suites green on Linux and macOS.
2. Nightly hardware `quick` green on every fleet machine for 3 days.
3. Weekly `standard` run compared with previous release: no unexplained speed drops beyond noise.
4. Prediction error within threshold.
5. Chaos suite green.

---

## 7. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Engines change flags and output often | Adapters break | Pin versions; golden-file tests per version; adapters declare which versions they support |
| Not the same model across engines (different quant formats) | Unfair comparisons | Show format and bits per weight in every row; sanity check catches broken outputs; label comparisons "same family, different format" |
| Too many runs | Suites never finish | `one-at-a-time` default, budgets, plan preview, skip hopeless runs |
| Downloads are huge | Users give up | Quick preset avoids big models; disk budget; node-to-node copy; reuse existing cache |
| Multi-node setup is fragile | Failures look like shakedown bugs | Thorough preflight check with clear explanation of what's wrong; use NVIDIA's tested recipes as the baseline |
| SSD streaming results vary wildly with cache state | Misleading numbers | Report cold and warm separately; show ranges; record cache size used |
| Thermal throttling and background load | Noisy results | Soak probe, idle check before runs, variance-triggered reruns |
| Gated models and licences | Default suite can't run for everyone | Default suites use ungated models; gated ones only when user has access |

---

## 8. Open questions

1. Stay independent, but offer an export to llmfit's calibration data? (Both are Rust, so sharing crates is possible.)
2. Run our own public results site, or feed existing leaderboards?
3. Which SSD-streaming engines are mature enough for the first streaming release? (Magnitude ships installers for all four OSes and is the likeliest adapter target; MFlashKV is lower-level NVMe I/O that Magnitude or a future shakedown-native path could build on, not an engine to adapt directly; see PRIOR-ART.md.)
4. Windows: native support or WSL only?
5. Licence: MIT or Apache-2.0?

---

## 9. Ideas to consider later

### 9.1 Split into separate crates

The original draft had a workspace of 16 crates (cli, core, config, discover, probe, predict, plan, run, engines, models, load, telemetry, agent, store, report, testkit).
Phase 0 started that way and then collapsed it to one crate plus the test kit (§5.2), because most crates were empty and the boundaries were guesses.

What separate crates would give:

- **Enforced purity.** A crate can only use the libraries its `Cargo.toml` lists, so `plan` or `predict` without rusqlite, reqwest or tokio can't do database or network I/O by mistake. `std` I/O (files, clock, processes) would still compile.
- **One-way dependencies.** E.g. `store` can't reach into `plan`'s internals, only shared types in `core`.
- **A lean agent binary.** A separate `shakedown-agent` crate copied to nodes wouldn't carry the controller's SQLite, reports or planner.
- **Faster incremental builds** once the probe kernels and engine adapters add a lot of code.

What it costs: a manifest per crate, doc comments on everything made `pub` to cross a boundary, and harder refactoring across boundaries.

When to reconsider: build times hurt, I/O creeps into the pure modules, or the agent binary's size or dependencies become a problem when copying it to nodes.
A cheaper first step for purity alone is a test that scans the pure modules' source for `crate::store`, `rusqlite`, `reqwest`, `tokio`, `std::fs`, `std::net`, `std::process` and `Instant::now`.
If splitting, split along the boundaries that enforce something real: `core`, the pure logic, `store`, `agent` and the CLI. Don't split one crate per module.

---

## Sources

- llmfit: https://github.com/AlexsJones/llmfit and https://docs.rs/crate/llmfit
- llm-checker: https://github.com/Pavelevich/llm-checker
- LocalScore: https://github.com/cjpais/LocalScore and https://localscore.ai
- homebench: https://github.com/david-g-3654/homebench
- llm-bench.io client: https://llm-bench.io/benchmark-client
- Anubis: https://dev.to/uncsoft/open-source-local-ll-benchmarking-and-leaderboards-on-macos-4a28
- llama-bench: https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- llama-benchy: https://github.com/eugr/llama-benchy
- GuideLLM: https://github.com/vllm-project/guidellm
- vLLM sweeps: https://docs.vllm.ai/en/v0.29.0/benchmarking/sweeps/
- NVIDIA vLLM across Sparks: https://build.nvidia.com/playbooks/vllm-cluster
- localmaxxing, llamaperf, localai.computer, local-bench.ai: https://llamaperf.com, https://localai.computer, https://local-bench.ai
- SSD streaming: Magnitude (https://github.com/magnitudedev/magnitude), Janas-LLM (https://runaihome.com/blog/janas-llm-ssd-streaming-moe-80b-laptop-guide-2026/), ds4 (https://github.com/antirez/ds4), mlx-flash (https://github.com/matt-k-wong/mlx-flash)
- MFlashKV: https://github.com/MiniMax-AI/MFlashKV
- NInfer: https://github.com/Neroued/ninfer
- KITT: https://github.com/Kirizan/kitt
- sparkrun: https://github.com/spark-arena/sparkrun
- LocalBench: https://github.com/FLAMINGOFF/LocalBench
- asiai: https://asiai.dev
- local-bench: https://github.com/shaansundar/local-bench
- InferBench: https://glama.ai/mcp/servers/RudrenduPaul/InferBench
- Spark serving benchmark harness: https://github.com/kevinhbhimani/dgx-spark-llm-serving-benchmark

