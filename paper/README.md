# SKV-NM Preprint & Publication Figures

- **Zenodo Preprint DOI:** [`10.5281/zenodo.25769942`](https://doi.org/10.5281/zenodo.25769942)
- **Preprint PDF:** [`skv-neural-memory-paper.pdf`](skv-neural-memory-paper.pdf) (compiled deterministically with offline pdfLaTeX + BibTeX; SHA-256: `2f6315b2cfa68133f450a08dfbceae412945fc4677e86e92d078bea29c8daa05`).
- **Vector Figures (`figures/`):** All 8 publication-grade PDF figures (embedded CID TrueType fonts, zero Type 3 bitmap fonts):
  1. [`figures/fig1_scale.pdf`](figures/fig1_scale.pdf): Multi-seed `300 -> 10,020` zero-retrain scaling, fact isolation, and 4-bit parity.
  2. [`figures/fig2_arch_scaling.pdf`](figures/fig2_arch_scaling.pdf): Cross-architecture scaling law across 7 models / 3 families (`0.49B-8.49B`).
  3. [`figures/fig3_public_benchmarks.pdf`](figures/fig3_public_benchmarks.pdf): Public `CounterFact` (`N=2,000`), `zsRE` (`N=1,000`), and `MQuAKE-CF-3k-v2` (`B=500`) comparison.
  4. [`figures/fig4_rag_division.pdf`](figures/fig4_rag_division.pdf): RAG vs. SKV-NM division of labor (diaries, prior overrides, Code-API).
  5. [`figures/fig5_lifecycle_engine.pdf`](figures/fig5_lifecycle_engine.pdf): 100-day / `3,000`-fact edge lifecycle, 3-namespace hot-swap, and C99 `skv-engine` scaling to `10M` keys.
  6. [`figures/fig6_llamacpp_cuda.pdf`](figures/fig6_llamacpp_cuda.pdf): Native CUDA `llama.cpp` zero-retrain GGUF survival (`F16` / `Q8_0` / `Q4_K_M`), throughput, VRAM, and hot-swap.
  7. [`figures/fig7_qwen4_35b_moe.pdf`](figures/fig7_qwen4_35b_moe.pdf): 35B sparse MoE (`Qwen4-35B-A3B`) single-4090 capabilities and stacking with `gguf-cassette`.
  8. [`figures/fig8_limits_transfer.pdf`](figures/fig8_limits_transfer.pdf): Zero-retrain shard transfer boundaries and rate-distortion floor.

## Rebuilding Figures & Macros From Raw Run Artifacts

```bash
SKV_RUNS_ROOT=./runs SKV_FIGS_OUT_DIR=./paper/figures \
  python scripts/skv_paper/build_figures.py
```
