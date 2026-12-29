# skv-nm: External Sparse Key-Value Neural Memory

**SKV-NM** (*Sparse Key-Value Neural Memory*) is an external 4-bit key-value fact bank that plugs into the middle layers of a frozen language model (**not** attention KV-cache compression).
Base weights never change, unrelated prompts bypass the memory completely (`0.000000` general-chat KL drift), and detaching a shard puts the model back to its exact original outputs (`max |Δ logit| = 0.0`).

The full preprint PDF is included at [`paper/skv-neural-memory-paper.pdf`](paper/skv-neural-memory-paper.pdf) (Zenodo DOI: [`10.5281/zenodo.25769942`](https://doi.org/10.5281/zenodo.25769942)) alongside all 8 vector figures in [`paper/figures/`](paper/figures/).

---

## How It Works

1. **Early gating (zero cost on normal chat):** A lexical allowlist and early-layer entity gate check whether a prompt mentions a stored entity. If not, memory stays closed and normal chat or coding runs completely untouched.
2. **Scope check:** When an entity matches, a lightweight relation gate and triggered single-token verifier check whether the question actually asks about a stored attribute before injecting anything.
3. **Mid-layer residual update:** Active slots are read from a memory-mapped 4-bit C99 file (`skv-engine`) and added to middle-layer feed-forward outputs, using zero prompt tokens and swapping domain shards in microseconds in native C++/CUDA.

---

## Repository Contents

| Path | What's Inside |
| --- | --- |
| [`packages/skv-engine/`](packages/skv-engine/) | Standalone C99/OpenMP memory engine (`libskv_engine.so`) with AVX2/AVX-512 4-bit kernels, zero-copy `mmap` 2-level IVF indexing, lock-free live compaction, Python bindings, and test/fuzz suites. |
| [`integrations/llamacpp/`](integrations/llamacpp/) | Unified CPU, CUDA (7B dense), and 35B sparse MoE `llama.cpp` patch (`skv_llamacpp.patch`, zero changes to `ggml/` or model graph files) plus verification harnesses. |
| [`src/skv_eval/`](src/skv_eval/) | Evaluation CLI (`skv-eval`) with XXH64 shard verification, Wilson confidence intervals, and summary tables ([`docs/skv_eval_cli.md`](docs/skv_eval_cli.md)). |
| [`paper/`](paper/) & [`scripts/skv_paper/`](scripts/skv_paper/) | Preprint PDF, 8 vector figures, and deterministic scripts that rebuild every macro and figure from raw JSON run outputs. |
| [`MODEL_PINS.md`](MODEL_PINS.md) & [`MODELS.json`](MODELS.json) | Exact Hugging Face commit SHAs and base-model fingerprints for all evaluated checkpoints. |
| [`CITATION.cff`](CITATION.cff) & [`LICENSE`](LICENSE) | Citation metadata and MIT License. |

---

## Key Verified Results

All numbers match the generated tables in [`paper/skv-neural-memory-paper.pdf`](paper/skv-neural-memory-paper.pdf).

| Area | Highlight |
| --- | --- |
| **Scale without retraining** | Scales to `10,020` sequential facts across `334` frozen slices on Qwen2.5-7B (`92.0%` / `95.9%` unseen exact match across two seeds, `0.000000` Chat KL, `1.43 GB` on disk). |
| **Public editing benchmarks** | Leads CounterFact (`N=2,000`: `87.98%` paraphrase EM, `98.89%` specificity, `0.00` forgetting on Qwen-7B; `87.25%` paraphrase / `98.61%` specificity on Ministral-8B), zsRE (`N=1,000`: `>91%` on both paraphrase and locality), and MQuAKE (`B=500`: `54.8%` multi-hop EM vs. `47.6%` RAG-MeLLo at `87.5%` vs. `36.5%` locality). |
| **C99 engine throughput** | Standalone `skv-engine` queries `10,000,000` memory-mapped keys (`19.4 GB`) in `0.060 ms` (8 threads) at `100.0%` Recall@1 (`136 GB/s` AVX-512). |
| **Native CUDA `llama.cpp` (7B dense)** | A single BF16-trained `2,010`-fact shard runs unchanged on `Q4_K_M` at `95.4%` QA exact match, `97.3%` locality, `129.5 tok/s` (`1.004×` stock), `+0.0 MB` attach VRAM, and `16–50 µs` hot-swap. |
| **35B sparse MoE + `gguf-cassette`** | On `Qwen4-35B-A3B-UD-Q4_K_XL` (single RTX 4090), reaches `94.5%–95.5%` personal QA, `98.3%` zero-context code-gotcha adherence, `137.8 tok/s` chat, and `11–13 µs` hot-swap, while stacking cleanly with `gguf-cassette` (`90/90` byte-identical compressed math outputs alongside `95.5%` QA). |
| **8 GB consumer edge lifecycle** | `100`-day / `3,000`-fact stream with `4` live compactions on 4-bit Ministral-3-3B runs inside `4.4 GB` VRAM with `0.00 pp` Days 1–10 anchor decay and `0.17 ms` 3-namespace hot-swaps (`0.0%` cross-namespace bleed). |

### Public Benchmark Snapshot (`CounterFact N=2,000` & `zsRE N=1,000`)

*SAHS is the Safety-Adjusted Harmonic Score combining efficacy, paraphrase accuracy, specificity, chat KL, coding parity, and fluency.*

| Model | Method | CF Eff | CF Para | CF Spec | CF Forget | CF KL | CF SAHS | zsRE Para | zsRE Loc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen-7B | **SKV-NM (Multi-View)** | **98.65%** | **87.98%** | 98.89% | **0.00** | **0.000000** | **95.62** | — | — |
| Qwen-7B | SKV-NM (1-View) | 97.65% | 71.62% | 98.92% | 1.00 | 0.0000 | 89.97 | 91.5% | **93.5%** |
| Qwen-7B | RAG (`BM25+bge-m3`) | 90.35% | 78.83% | 82.10% | 2.00 | 0.1237 | 84.09 | **93.6%** | 23.4% |
| Qwen-7B | AlphaEdit (ICLR '25) | 94.65% | 77.98% | 70.88% | 5.00 | 0.2852 | 78.66 | 71.2% | 22.4% |
| Qwen-7B | Seq. LoRA (`r=16`) | 26.40% | 15.15% | 49.69% | 84.00 | 0.8276 | 26.69 | 27.8% | 3.1% |
| Qwen-7B | GRACE (NeurIPS '23) | 98.45% | 0.62% | **99.47%** | 0.00 | 0.0000 | 2.45 | 12.4% | 93.4% |
| Qwen-7B | MEMIT (ICLR '23) | 12.20% | 11.28% | 53.71% | 96.00 | 6.0145 | 0.04 | 20.7% | 1.3% |
| Ministral-8B | **SKV-NM (1-View)** | **99.80%** | **87.25%** | 98.61% | **0.00** | **0.0000** | **91.15** | **94.7%** | **99.4%** |
| Ministral-8B | RAG (`BM25+bge-m3`) | 76.85% | 68.45% | 86.16% | 2.00 | 0.0601 | 80.05 | 74.3% | 45.9% |
| Ministral-8B | GRACE (NeurIPS '23) | 97.95% | 0.88% | **99.79%** | 0.00 | 0.0000 | 3.41 | 6.9% | 99.4% |
| Ministral-8B | AlphaEdit (ICLR '25) | 0.00% | 0.03% | 53.93% | 97.00 | 8.9601 | 0.02 | 0.0% | 0.0% |
| Ministral-8B | MEMIT (ICLR '23) | 0.00% | 0.10% | 52.92% | 98.00 | 9.3384 | 0.02 | 0.0% | 0.0% |

---

## Where SKV-NM Does Not Win

- **Unstructured narrative text belongs in RAG:** On free-text personal diaries, RAG scores `81.25%` vs. `5.00%` for SKV-NM. Use SKV-NM for structured facts, overrides, and breaking rules; use RAG for open-ended prose.
- **4-bit storage sits near a hard compression limit:** Trained keys and values are near-full-rank Gaussian (Shannon lower bound `2.21–2.69 bpw`), so sub-4-bit codecs lose accuracy.
- **Transfer limits:** Shards survive quantization on the same base model (e.g., BF16 to `Q4_K_M` on Qwen-7B or NF4 on Ministral-3B), and linear alignment transfers entity routing across model sizes and families (`46.3%–58.3%` cross-family Recall@1). Raw values, however, stay tied to the checkpoint's upper layers (`0.00%` cross-family EM), so moving to a new checkpoint or family still requires rewriting values from a compact text manifest.
- **40-layer MoE CUDA-graph overhead:** Attaching a shard adds `+0.00 MB` VRAM, though chunked CUDA-graph caching on active 40-layer MoE callback passes adds `+82–201 MB` peak runtime VRAM.

---

## Quick Start

### 1. Build & Test the C99 Engine

```bash
cd packages/skv-engine
make test          # C unit tests across 5 builds (446,060 checks)
make asan          # Unit tests + concurrent stress + 1,000-case fuzzer (ASan + UBSan)
```

### 2. Run the Python Tests & Evaluator CLI

```bash
PYTHONPATH=packages/skv-engine/python pytest packages/skv-engine/tests/python
PYTHONPATH=src:packages/skv-engine/python pytest tests/test_skv_eval.py

PYTHONPATH=src:packages/skv-engine/python python -m skv_eval \
  --shard path/to/bank.skv \
  --trace path/to/eval_trace.json \
  --profile flagship \
  --verify-shard \
  --out-json scorecard.json \
  --out-md table1_row.md
```

### 3. Build With `llama.cpp` (CPU, CUDA 7B, and 35B MoE)

See [`integrations/llamacpp/README.md`](integrations/llamacpp/README.md) for applying `skv_llamacpp.patch` and compiling with `-DLLAMA_SKV_DIR=/path/to/skv-nm/packages/skv-engine`.

### 4. Rebuild Figures From Raw Run Artifacts

```bash
SKV_RUNS_ROOT=./runs SKV_FIGS_OUT_DIR=./paper/figures \
  python scripts/skv_paper/build_figures.py
```

---

## Citation & License

- **Citation:** See [`CITATION.cff`](CITATION.cff) or cite the Zenodo preprint ([`10.5281/zenodo.25769942`](https://doi.org/10.5281/zenodo.25769942), also included at [`paper/skv-neural-memory-paper.pdf`](paper/skv-neural-memory-paper.pdf)).
- **License:** MIT License (see [`LICENSE`](LICENSE) and [`packages/skv-engine/LICENSE`](packages/skv-engine/LICENSE)).
