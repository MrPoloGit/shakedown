# Using shakedown

A practical how-to for running the tool. For *what the numbers mean* (how each
engine is driven, what's excluded from timing), see
[`docs/MEASUREMENT.md`](MEASUREMENT.md). For project status and history, see
[`docs/PLAN.md`](PLAN.md) and the phase reports.

## Install / build

```sh
cargo build --release
./target/release/shakedown --help
```

Or run straight from source with `cargo run -- <args>` (used throughout this
doc).

Everything shakedown writes — downloaded models, installed engine builds, run
logs, the results database, generated reports — lives under one root
directory: `$SHAKEDOWN_HOME`, or `~/.shakedown` if that's unset. Deleting that
directory removes everything shakedown has ever done; nothing it writes lives
outside it.

## The core idea

1. **A catalog** (`suites/catalog/*.yaml`, one file per company — `qwen.yaml`,
   `meta.yaml`, `openai.yaml`, ...) lists logical models (`qwen3-8b`,
   `gpt-oss-20b`, ...) and, for each, the exact pinned file(s) for every
   format/quantization it has a source for. `suites/catalog.yaml` itself only
   holds the named suites built from those models.
2. **A config** picks which models, engines, quantizations, context lengths
   and concurrency levels to test, and how to combine them into a list of
   runs (the "plan").
3. **`shakedown run`** downloads what's needed, launches each engine,
   measures it, cleans up, and resumes automatically if interrupted.
4. **`shakedown report`** turns the finished runs into an HTML report plus
   JSON/CSV exports.

Config comes together in layers, each overriding the last:
`built-in base` → `preset` (`quick`/`standard`/`exhaustive`) → `hardware
profile` → your `--config` file → command-line flags. Presets live in
[`presets/`](../presets), profiles in [`profiles/`](../profiles).

## Everyday commands

```sh
# What hardware did shakedown detect?
shakedown discover

# Measure memory bandwidth / GPU compute / SSD speed (cached after the first run)
shakedown probe
shakedown probe --thorough --force

# See what a config resolves to without running anything
shakedown plan
shakedown plan --preset standard --vary concurrency=1,4 --exclude engine=ollama
shakedown plan --summary            # totals only, no run list
shakedown plan --format json

# Actually run it — downloads, launches, measures, cleans up, resumes on its own
shakedown run
shakedown run --preset quick
shakedown run --force               # re-run runs already marked finished
shakedown run --no-report           # skip writing the report at the end

# Regenerate the report for the last run (or a specific plan number)
shakedown report
shakedown report --plan 3

# Inspect one run: prediction, inputs, status history, results
shakedown explain <run-id>

# Inspect configuration itself
shakedown config schema             # JSON schema for config files
shakedown config resolve --preset exhaustive
```

`shakedown` with no subcommand is the same as `shakedown run`.

`report` prints the paths it wrote — an `index.html` plus `results.json` and
`results.csv` alongside it, under `$SHAKEDOWN_HOME/reports/`.

## Targeted single-engine tests

These skip the plan/catalog-suite machinery and just point straight at one
engine + model:

```sh
# Escalate concurrency until it fails or stops helping (saturation point)
shakedown stress --engine llama.cpp --model qwen3-8b --quant 4bit --context 8k

# Does the engine reuse a shared prompt prefix across requests? (agentic workloads)
shakedown prefix-cache --engine mlx --model qwen3-8b --context 16k

# Repeat a measurement until it fails or memory creeps — a leak smell test
shakedown soak --engine ollama --model qwen3-8b --concurrency 4 --iterations 20 --duration 30m

# Try every quant (and, llama.cpp only, every KV-cache quant) for one model
shakedown sweep --engine llama.cpp --model qwen3-8b --context 8k
```

`shakedown share` (uploading a signed result bundle) isn't built yet — it
currently just prints a message and exits.

## Writing a config file

A config file only needs the keys you want to set — anything else is
inherited from the base/preset/profile layers. Point any command at one with
`--config`:

```yaml
# yaml-language-server: $schema=../schemas/config.json
defaults:
  engines: [llama.cpp, mlx]
  models: [qwen3-8b]        # or: suite/standard, or: [qwen3-8b, suite/quick]
  quant: 4bit
  context: 8k
  concurrency: 1
vary:
  quant: [8bit]
  context: [4k, 32k]
  concurrency: [4, 8]
mode: one-at-a-time         # defaults | one-at-a-time | grid
exclude:
  - engine=ollama
limits:
  time: 6h
  disk: 250GB
  per_run_timeout: 20m
```

```sh
shakedown run --config my-config.yaml
```

It's a plain file you point `--config` at — there's no fixed location it
needs to live in. The project's own `presets/standard.yaml` and
`presets/exhaustive.yaml` are good fuller examples to copy from.

- `vary` + `mode: one-at-a-time` tests each varied axis independently against
  the defaults (what `standard`/`exhaustive` presets do); `mode: grid` tests
  every combination of every varied axis (combinatorially larger); `mode:
  defaults` ignores `vary` entirely.
- `only`/`exclude` filter the resulting run list by `axis=value` pairs
  (`--only engine=mlx,context=4k`, `--exclude engine=ollama`), also settable
  on the CLI directly.
- `models` accepts a logical model name, `suite/<name>` (pulling a model list
  from `suites/catalog.yaml`'s `suites:` section), or a list mixing both.

## Engines

Full list: `llama.cpp`, `mlx`, `ollama`, `vllm`, `sglang`, `lm-studio`,
`tensorrt-llm`, `ninfer`, `mtplx`, `vmlx`, `vllm-mlx`, `omlx`, `basalt`,
`max`, `lmdeploy`, `tabbyapi`, `freetoken`, `magnitude`, `strata`.

Most of these shakedown installs and launches itself (downloading a pinned
build, or `pip install`-ing into its own isolated `uv` venv — never touching
anything already on your system). A few are **connect-only**: shakedown never
installs or starts them, only talks to a server you already have running, at
a configurable URL:

| Engine | Env var | Default |
|---|---|---|
| `lm-studio` | `SHAKEDOWN_LM_STUDIO_URL` | `http://127.0.0.1:1234` |
| `omlx` | `SHAKEDOWN_OMLX_URL` | `http://127.0.0.1:8000` |
| `basalt` | `SHAKEDOWN_BASALT_URL` | `http://127.0.0.1:8080` |
| `lmdeploy` | `SHAKEDOWN_LMDEPLOY_URL` | `http://127.0.0.1:23333` |
| `tabbyapi` | `SHAKEDOWN_TABBYAPI_URL` | `http://127.0.0.1:5000` |
| `freetoken` | `SHAKEDOWN_FREETOKEN_URL` | `http://127.0.0.1:1919` |
| `magnitude` | `SHAKEDOWN_MAGNITUDE_URL` | `http://127.0.0.1:10100` |

For these, start the real app/server yourself first (with a model loaded),
then run shakedown against it. For `magnitude` specifically, that means
installing the CLI yourself (`curl -fsSL https://magnitude.dev/install.sh | sh`),
running `magnitude serve`, then `magnitude models pull <model>` and
`magnitude models load <model-id>` — shakedown never drives any of this, it's a
self-updating, single-instance-per-account background service managed entirely
by its own CLI, not a binary shakedown can launch with flags. It also has no
raw/completions endpoint, only chat completions, so unlike every other engine
here the prompt goes through its chat template — measured prompt token counts
include that wrapper, not just the raw prompt text.

### Using your own llama.cpp build

`llama.cpp` normally runs the pinned upstream release shakedown downloads and
hash-verifies itself. If a catalog model needs a `llama-server` built from
source with a patch no upstream release ships (e.g. `loyal-6gb`, whose weights
need a specific commit + patch to decode correctly), build that binary
yourself and point shakedown at it instead:

```sh
export SHAKEDOWN_LLAMACPP_BINARY=/path/to/your/llama-server
shakedown run --config bench.yaml
```

When set, shakedown skips the pinned-release install entirely and launches
that binary as-is. Unset it to go back to the pinned release.

## Adding a model to the catalog

Models are hash-pinned in `suites/catalog/<company>.yaml` — no live "point at
a repo and go," since every download is verified against an exact size and
SHA-256 before use.

1. **Find or create the right file** in `suites/catalog/`: the company's own
   file (e.g. `qwen.yaml`, `meta.yaml`; create a new one for a company that
   isn't there yet, same `models:` shape as the others) if the model is an
   official release of that company — a GGUF/MLX conversion hosted by someone
   else (unsloth, mlx-community, ggml-org, ...) still counts as official,
   since the underlying model is the company's own. Otherwise, for a
   third-party fine-tune or distillation not released by the company whose
   base model it builds on, use `suites/catalog/extrallms.yaml` instead (see
   `loyal-6gb` and the `qwen4-35b-a3b-f5d-*` entries there for examples).
   Then **add the model entry** (architecture metadata, used for KV-cache
   size estimates):
   ```yaml
   - name: my-model-7b
     family: my-model
     params_b: 7.0
     # active_params_b: 1.2   # MoE only
     layers: 32
     kv_heads: 8
     head_dim: 128
     sources: []
   ```
   `layers`/`kv_heads`/`head_dim` come from the HF repo's `config.json`
   (`num_hidden_layers`, `num_key_value_heads`, `hidden_size /
   num_attention_heads`).

2. **Add a source per format/quant** you want tested (`format`: `gguf` /
   `mlx` / `safetensors`; `quant`: `2bit` / `4bit` / `nvfp4` / `8bit` /
   `16bit`). Multi-file sources (MLX, safetensors, split GGUF) list the rest
   under `extra_files`.

3. **Get `revision`/`size_bytes`/`sha256` without downloading the weights** —
   Hugging Face LFS files already carry their SHA-256 as the LFS `oid`:
   ```sh
   # pin an exact commit
   curl -s "https://huggingface.co/api/models/ORG/REPO" | jq -r '.sha'

   # size + sha256 for every file at that revision
   curl -s "https://huggingface.co/api/models/ORG/REPO/tree/REVISION" \
     | jq '.[] | {path, size, sha256: .lfs.oid}'
   ```
   `size` → `size_bytes` directly. Small non-LFS files (occasionally
   `config.json`/tokenizer files) have no `.lfs.oid` — download and hash
   those yourself (`curl -sL ".../resolve/REVISION/FILE" -o FILE && shasum
   -a 256 FILE`).

4. **Optionally add it to a suite** in `suites/catalog.yaml`'s `suites:`
   section so `--preset` picks it up, or just list it directly under
   `defaults.models` in your own config.

5. **Verify**:
   ```sh
   just lint                 # schema validation
   cargo test --workspace    # catalog-shape tests
   shakedown run --config my-config.yaml   # real download + hash check
   ```
   The first real run is the actual proof — a typo'd hash or size fails
   loudly there instead of silently benchmarking the wrong weights.
