# How shakedown measures each engine

What a number means depends on where it's measured. This page says exactly what shakedown times, what it excludes, and how each engine is driven — so a number from shakedown can be compared honestly against a number from somewhere else, instead of assuming "tok/s" means the same thing everywhere.

## The one rule that matters most

**Every number is the client's wall-clock view of a real request over the real connection the engine would actually be served through.** `src/load/stream.rs` times from sending a request to each chunk's arrival, using a monotonic clock, over the engine's real HTTP endpoint. It never reads an engine's own self-reported speed field.

This matters because engines report their own speed differently, and usually *faster* than a client actually experiences:

- **llama.cpp** streams a `timings` object with its own `predicted_per_second` figure, computed from the time the server itself spent generating, not including the time spent serialising and writing each SSE chunk to the socket.
- **Ollama**'s `/api/generate` final response carries `eval_count`/`eval_duration` (nanoseconds the server itself spent decoding), same idea.
- **MLX-LM**'s Python API returns a `generation_tps` on its own result object, computed inside the library's generation loop — this one excludes *all* network and serialisation, because if you call it in-process (not through `mlx_lm.server` at all) there isn't any.

None of those are wrong, exactly — they're measuring the engine's own internal loop, which is a legitimate thing to want to know. They're just not what a real client gets. shakedown reports the latter on purpose, because "what would a user seated at this setup actually see" is the question the whole project exists to answer. See docs/PHASE2-REPORT.md's LocalBench comparison for a worked example of this gap: 30%+ on MLX (no HTTP layer to exclude from, plus self-reported timing — both effects compound), smaller but still present on llama.cpp and Ollama (self-reported timing alone).

## Shared method, every engine

- **No prompt or response caching between repeats.** Every repeat of every workload is sized and sent so caching can't make a later repeat look artificially fast. How this is done differs by engine (below), because not every engine has a flag for it.
- **Raw completions, not chat.** Prompts go in as plain text with no chat template wrapped around them, so the prompt length sent is the prompt length measured. (Ollama is the partial exception — see below.)
- **Fixed-length replies.** Every request asks for an exact number of output tokens and is told not to stop early, so the generation phase is always the length the plan says it is.
- **Exact token counts**, from whatever the engine itself considers a token — never estimated from word or character counts. See "Sizing a prompt," below.
- **Warmup, then ≥3 repeats**, mean and spread reported; a workload whose relevant speed varies more than 10% across repeats is measured again (`src/load/mod.rs`).
- **A workload that reuses most of its prompt from the engine's cache is rejected outright** (`StreamError::PromptCached`), not silently included — see Ollama below for why this check exists.

## llama.cpp (`src/engines/llamacpp.rs`)

- **Endpoint:** `POST /v1/completions`, SSE streaming.
- **No chat template:** the endpoint llama.cpp calls "raw completion."
- **No caching between repeats:** `"cache_prompt": false` in every request body.
- **Fixed length:** `"ignore_eos": true`.
- **Token counts:** llama.cpp's own `/tokenize` endpoint — exact, for whatever model is actually loaded, with no extra tokenizer dependency.
- **OOM detection:** llama.cpp stays alive in an error state after a Metal allocation failure rather than exiting; shakedown reads its log for the known error strings in that case, not just the exit code.

## MLX (`src/engines/mlx.rs`)

- **Endpoint:** `mlx_lm.server`'s OpenAI-compatible `POST /v1/completions`, SSE streaming — a real HTTP server, launched and torn down by shakedown, not an in-process call. (This is the opposite choice from LocalBench's MLX backend, which skips the server and calls `mlx_lm`'s Python API directly — see "The one rule that matters most," above, for what that trades away.)
- **No caching between repeats:** launched with `--prompt-cache-size 0`.
- **No chat template:** raw completion, same as llama.cpp.
- **Fixed length:** MLX has no `ignore_eos` equivalent, so the model's own end-of-text token IDs (read from the model's `config.json`) are banned via `logit_bias` instead.
- **Token counts:** MLX-LM has no `/tokenize` endpoint. A one-token completion's `usage.prompt_tokens` gives an exact count for whatever's loaded; the words-to-tokens ratio for each workload's prompt size is learned once (from one such probe) and reused for every other seed at that size, so a 16k-context prompt doesn't cost a full prefill on every repeat just to be sized (`src/load/prompt.rs`).
- **Concurrency:** `--decode-concurrency`/`--prompt-concurrency` are set to the run's user count, so MLX actually batches the concurrent requests a run asks for.

## Ollama (`src/engines/ollama.rs`)

- **Endpoint:** Ollama's **native** `POST /api/generate`, with `"raw": true` — not its OpenAI-compatible endpoint. The OpenAI-compatible one wraps every prompt in the model's chat template even when the Modelfile's own template is a raw pass-through; this was found by running real models and watching a "What is the capital of France?" prompt come back as `<think>\nOkay, the user is asking...`, which also makes the sanity check fail. `raw: true` skips templating entirely. See `testdata/ollama/v0.40.22/generate-raw-stream.ndjson` for a real captured stream in this mode.
- **Model import:** the already-downloaded GGUF is **hard-linked** (not copied) into Ollama's own private blob store, named by its SHA-256, then `/api/create` registers it with a pass-through template.
- **Caching: can't be told off**, and this is the one real gap in "no caching between repeats" above. Ollama keeps a prompt cache with no flag to disable it. Two things guard against it mattering:
  - **The measured prompt is never used to learn its own size.** For engines with no `/tokenize` (Ollama included), sizing-by-usage normally sends the real prompt once to see how many tokens it became. For an engine that keeps a cache, that would mean the "real" measured request is a second, now-cached hit. Instead, a *different* seed's text (XORed into the seed) sets the words-to-tokens ratio, so the text actually measured is never sent to the server beforehand.
  - **`StreamResult::ensure_uncached()` checks the real response anyway.** Ollama's `/v1/completions` response includes `prompt_tokens_details.cached_tokens`; if more than half the prompt came from cache, the run fails with `StreamError::PromptCached` rather than silently reporting a number that isn't comparable to the other repeats.
- **Token counts:** read from `usage` the same way as MLX, since Ollama's OpenAI-compatible tokenizer endpoint isn't used (raw mode is a different endpoint entirely).

## Sizing a prompt, in general (`src/load/prompt.rs`)

Three different situations, by what the engine offers:

1. **Has `/tokenize` (llama.cpp):** send candidate texts, ask the engine how many tokens each became, adjust until it matches the target — exact, a handful of cheap calls.
2. **No `/tokenize`, no cache to worry about (MLX):** same idea, but the "ask the engine" step is a one-token completion read from `usage.prompt_tokens` instead of a dedicated endpoint; the resulting ratio is cached per workload size so it isn't re-learned every repeat.
3. **No `/tokenize`, and a cache that can't be disabled (Ollama):** the ratio comes from a *different* seed's sample text, so the real prompt is sized without ever being sent to the server until it's the one actually being measured.

## Exporting as llama-benchy (`src/report/llama_benchy.rs`)

`shakedown report --format llama-benchy` writes one `BenchmarkReport` JSON object
per finished run in [llama-benchy](https://github.com/eugr/llama-benchy)'s own
shape, for comparison with forum results. What doesn't map cleanly:

- **`ttfr`/`est_ppt`**: llama-benchy probes idle latency separately to compute
  these; shakedown doesn't, so only `e2e_ttft` (shakedown's `ttft_p50`) is filled in.
- **`peak_throughput`**: llama-benchy's sliding 1-second-window peak. shakedown
  doesn't keep a per-second timeseries, so this is left out rather than guessed.
- **`values`** (every raw per-repeat sample): always `[]` — shakedown keeps only
  the mean and spread per workload, not each repeat. `mean`/`std` are real.
- **`pp_throughput`/`pp_req_throughput`**: shakedown measures prompt speed once
  per request, not separately as a concurrency total, so both carry the same value.
- **`tg_throughput`**: `concurrency × tg_req_throughput`, not shakedown's own
  `total_tokens_per_s` (that field includes prefill time, undercounting decode
  whenever the prompt is long and the reply short).

## What this means when comparing against another tool

Before trusting a speed gap between shakedown and something else as a real difference in engine or hardware performance, check first whether the two tools are measuring the same thing: same endpoint (HTTP server vs. in-process call), same point of measurement (client-observed vs. engine-self-reported), same prompt shape (raw vs. chat-templated, cached vs. not). The LocalBench comparison in `docs/PHASE2-REPORT.md` is a concrete example where all three differences were present at once for MLX, and the gap it produced (30%+) was fully explained by them — not by MLX actually running faster.
