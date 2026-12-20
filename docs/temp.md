# Phase 2 extras report: engine expansion, stress test, Qwen4-35B-A3B

## Hardware and OS

```
Machine   Mac mini (Mac16,10), Apple M4
Board     J773gAP (Apple)
OS        macOS 26.5.1 build 25F80, Darwin 25.5.0, aarch64
CPU       4 performance + 6 efficiency cores
Memory    32 GiB LPDDR5 (Micron), on package, unified with the GPU, not upgradeable
GPU       Apple M4, 10 cores
          memory limit 26.8 GB (Metal recommended working set, macOS default)
Drive     APPLE SSD AP1024Z 1.0 TB SSD, NVMe (Apple Fabric), internal
Profile   apple-silicon-32gb
```

## Engine results: qwen3-1.7b, 4-bit, 1 user

| Engine | Context | Gen tok/s | Prompt tok/s | TTFT p50 | Peak process memory |
|---|---|---|---|---|---|
| llama.cpp | 4k | 76.7 | 982.8 | 489ms | 2.9 GB |
| mlx | 4k | 70.0 | 998.8 | 489ms | 1.2 GB |
| ollama | 4k | 76.7 | 971.7 | 492ms | 3.0 GB |
| mtplx | 4k | 61.8 | 881.2 | 595ms | 1.3 GB |
| mtplx | 16k | 61.9 | 716.2 | 2363ms | 1.3 GB |
| vmlx | 4k | 93.4 | 1077.5 | 479ms | 1.9 GB |
| vmlx | 16k | 93.0 | 885.2 | 1933ms | 1.9 GB |
| vllm-mlx | 4k | 92.3 | 1000.6 | 490ms | 1.6 GB |
| vllm-mlx | 16k | 92.7 | 829.5 | 2062ms | 1.5 GB |

## Stress test: llama.cpp, qwen3-1.7b, 4-bit, 4k context

| Concurrency | Gen tok/s (per request) | % of baseline | Aggregate tok/s | TTFT p50 |
|---|---|---|---|---|
| 1 (baseline) | 76.7 | 100% | 75.3 | 489ms |
| 2 | 62.8 | 82% | 121.9 | 973ms |
| 4 | 54.4 | 71% | 206.6 | 1955ms |
| 8 | 46.1 | 60% | 336.6 | 2126ms |
| 16 | 26.2 | 34% | 375.2 | 6373ms |

Stopped after concurrency=16; saturation point 8.

## Qwen4-35B-A3B, 1 user

| Engine | Format/quant | Context | Gen tok/s | Prompt tok/s | TTFT p50 | Peak process memory |
|---|---|---|---|---|---|---|
| llama.cpp | GGUF, UD-IQ1_S (~1.6 bit) | 4k | 34.3 | 349.2 | 1429ms | 12.6 GB |
| llama.cpp | GGUF, UD-IQ1_S (~1.6 bit) | 16k | 34.1 | 305.9 | 5865ms | 14.1 GB |
| mlx | MLX, 3-bit-text | 4k/16k | — | — | — | failed to load (unsupported architecture) |
| mtplx | MLX, 3-bit-text | 4k/16k | — | — | — | failed to load (unsupported architecture) |                                                             | vmlx | MLX, 3-bit-text | 4k/16k | — | — | — | failed to load (unsupported architecture) |                                                              | vllm-mlx | MLX, 3-bit-text | 4k/16k | — | — | — | failed to load (unsupported architecture) |