# `llama.cpp` Integration (`skv_llamacpp.patch`)

Links `packages/skv-engine` (C99 v2.0.0) directly into `llama.cpp` as a static library
(`libskv_engine.a`) for **CPU**, **CUDA GPU (dense 7B)**, and **35B 256-expert hybrid MoE**
(`Qwen4-35B-A3B` 4-stream Hyper-Connections) inference with **+287 / -1 lines** across 7 core
`llama.cpp` files (**0 lines** in `ggml/` or `src/models/*.cpp`) plus a self-contained adapter
(`src/llama-skv.h`, `src/llama-skv.cpp`, including `+33 / -8` lines for `hc_mixed` + `ffn_out`).

## Hook Architecture

1. **CPU inline hook (`LLAMA_SKV_HOOK_L_OUT`, default when `!has_gpu`):** Hooks the post-layer
   residual inside `llm_graph_context::build_cvec` via `ggml_custom_inplace` (zero graph splits).
2. **CUDA zero-rebuild hook (`LLAMA_SKV_HOOK_MLP_IO` / GPU `eval_callback`):** Keeps transformer
   layers in one CUDA graph with zero recompilation on attach, detach, or hot-swap. When the entity
   allowlist is closed (`n_allowed == 0`), `sched->callback_eval` bypasses completely (`0 B` PCIe).
3. **4-Stream Hyper-Connection MoE support (`Qwen4-35B-A3B`):** Records the first `hc_mixed-{il}`
   pointer per ubatch and hooks only the second `hc_mixed-{il}` (pre-FFN/MoE input) paired with
   additive injection into `ffn_out-{il}`, supporting Qwen4 assistant/thinking decision markers.
4. **Sub-millisecond live hot-swap:** Pre-load shards via `llama_skv_shard_load()` and hot-swap on
   a live GPU/CPU context via `llama_set_adapter_skv_shard()` in `8.8–49.8 µs` (`10.6–13.0 µs` on
   35B MoE) with zero cross-shard bleed.

## Files

- `skv_llamacpp.patch`: Unified CPU + CUDA + Qwen4-35B MoE git patch targeting stock `llama.cpp` commit `a5377922f`.
- `skv_llamacpp_harness.cpp`: Standalone CPU verification & benchmark harness.
- `skv_cuda_harness.cpp`: Standalone CUDA GPU (7B dense) verification, scope verifier, throughput, VRAM, and hot-swap harness.
- `skv_qwen4_harness.cpp`: Standalone CUDA + `--moe-cache-fit` harness for 35B MoE (`Qwen4-35B-A3B`) + `gguf-cassette` composition.

## Build & Apply Instructions

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-skv
cd llama.cpp-skv
git checkout a5377922f

git apply --check /path/to/skv-nm/integrations/llamacpp/skv_llamacpp.patch
git apply /path/to/skv-nm/integrations/llamacpp/skv_llamacpp.patch

# CPU build
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SKV_DIR=/path/to/skv-nm/packages/skv-engine
cmake --build build-cpu --target llama -j8

# CUDA GPU build
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DLLAMA_SKV_DIR=/path/to/skv-nm/packages/skv-engine
cmake --build build-cuda --target llama -j8
```

## Verified Parity & Performance

### 35B Sparse MoE (`Qwen4-35B-A3B-UD-Q4_K_XL`, single RTX 4090 `--moe-cache-fit`)

| Metric | Result | Notes |
| --- | --- | --- |
| Detached parity vs. stock (`24.83M` f32 logits) | **`0.0` (`memcmp==0`)** | Never-attached & attach->detach |
| Unseen personal QA (`200`, eval1 / eval2) | **`94.5%` / `95.5%`** | `100.0%` SE locality (`0` fires), `16.78 MB` `c6` |
| Zero-context code-gotcha adherence (`60`) | **`98.3%`** (`95.0%` exact) | `100.0%` untouched coding (`0` fires), `8.39 MB` `c6` |
| General Chat KL (`64`) / `U1` (`100`) | **`0.000000`** / **`+0.00 pp`** | `0` fires, `0 B` D2H |
| Single-4090 decode & live hot-swap | **`137.83 tok/s`** chat (`99.93%`), `135.61` 50/50 (`1.032×`) | **`10.6 / 13.0 / 3.0 µs`** swap; `+0.00 MB` attach (`+82.0 MB` peak CUDA-graph cache) |
| Orthogonal `gguf-cassette` composition | **`90/90`** byte-exact `0.436×` math (`97.8%` acc) + **`95.5%`** SKV QA | Zero interference across overlapping `L24–L31` (`+201.0 MB` peak, `1.063×` 100%-firing QA) |

### 7B Dense CUDA (`Qwen2.5-7B-Instruct` GGUFs, RTX 3090 `-ngl 99`, zero retraining)

| Metric | `F16` GGUF | `Q8_0` GGUF | `Q4_K_M` GGUF |
| --- | ---: | ---: | ---: |
| Detached parity vs. stock (`15.21M` f32) | `0.0` (`memcmp==0`) | `0.0` (`memcmp==0`) | `0.0` (`memcmp==0`) |
| Zero-retrain QA EM (`500` Qs, `+O2` / raw) | `91.80%` / `92.40%` | `91.80%` / `93.00%` | **`95.40%`** / `95.40%` |
| Seen-entity locality (`150`, `+O2` / raw) | `99.33%` / `95.33%` | `98.67%` / `95.33%` | `97.33%` / `94.67%` |
| Overall decode vs. stock (`tok/s`, ratio) | `56.27` (`1.005×`) | `95.35` (`1.001×`) | **`129.50` (`1.004×`)** |
| Extra GPU VRAM (attach / peak meta) | `+0.0 / +4.0 MB` | `+0.0 / +8.0 MB` | `+0.0 / +8.0 MB` |
| Live hot-swap p50 (`2K` / `Code`, `0` bleed) | — | `8.8 / 11.5 µs` | `49.8 / 16.6 µs` |
