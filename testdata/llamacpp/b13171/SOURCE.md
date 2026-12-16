# llama.cpp b13171 logs

- Tool: llama-server build 13171 (commit 88405c1af), pinned release for macOS arm64.
- Machine: Mac mini (Mac16,10), Apple M4, 32 GB, macOS 26.5.1.
- Captured: 2026-12-15, unedited except the home directory replaced by `~`.
- `startup-metal.log`: Qwen3-1.7B Q4_K_M, `--ctx-size 4096 --n-gpu-layers 999 --fit off --no-webui -lv 4`, stopped by SIGTERM after it was ready.
- `oom-metal.log`: same model with `--ctx-size 600000`. The server did not exit; it sat in an error state until killed after 30 s.
