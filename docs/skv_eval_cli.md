# `skv-eval`: Consolidated 6-Axis SKV Evaluation CLI

`python -m skv_eval` inspects any v2/v3 `.skv` shard together with a saved evaluation trace across all 6 standard Sparse Key-Value (`SKV`) axes in one command, outputting a canonical JSON scorecard (`skv-eval/1.0`) and a publication-ready Markdown Table-1 row.

## The 6 Standard Axes

| Axis | Metric(s) | Mechanical Pass Bar (`flagship` / `edge8gb` / `strict`) |
|---:|---|---|
| **1. EM** | Stored-fact or task Exact Match (`ok/n`, 95% Wilson CI, Days 1–10 retention) | `>= 89%` / `>= 75%` / `>= 90%` |
| **2. Seen Locality** | Same-entity non-leak + neighbour retention (`ok/n`, 95% Wilson CI) | `>= 96%` / `>= 90%` / `>= 97%` |
| **3. U1/U2 Unknown-Lookalike** | Unknown-lookalike hallucination delta vs stock (`Δ pp`) & spurious fires | `<= +6.0 pp` / `<= +6.0 pp` / `<= +2.0 pp` |
| **4. Unseen-Relation OOD** | Seen OOD suite (Near/Far) + Blind LDO near-synonym non-leak locality | `>= 85%` / `>= 85%` / `>= 90%` |
| **5. Chat KL** | Mean general-chat KL divergence & spurious fired steps | `<= 5e-4` / `<= 5e-4` / `<= 1e-4` |
| **6. System Footprint & Integrity** | Decode overhead `×`, `.skv` disk MB (verified against header), uninstall `== 0.0`, base SHA drift `== 0` | `<= 1.22×` / `<= 1.25×` / `<= 1.20×`, `0.0` uninstall |

Missing axes are never silently passed: if any axis is absent in a trace, its check status is reported as `not_evaluated` and the overall verdict becomes `PARTIAL` (or `FAIL` if any evaluated axis misses its bar).

## Usage

### Single Run Evaluation

```bash
python -m skv_eval \
  --shard /path/to/bank.skv \
  --trace /path/to/eval_trace.json \
  --preds /path/to/preds.jsonl \
  --seed s1 \
  --profile flagship \
  --verify-shard \
  --out-json scorecard.json \
  --out-md table1_row.md
```

- `--format auto|canonical|32e2|32o_facts|32o_code`: auto-detects canonical `skv-eval-trace/1.0` traces as well as saved `32e2` and `32o` JSON artifacts.
- `--verify-shard`: runs full C99 `packages/skv-engine` section-by-section XXH64 verification in addition to the built-in pure-Python 4 KiB header XXH64 check.
- `--preds`: for `32e2` traces, independently re-aggregates Axis 1 EM and Axis 4 OOD from per-example JSONL predictions and flags any discrepancy.
- `--fail-on-error`: exits with code `2` when the verdict is `FAIL`.

### Batch Multi-Row Table-1 Mode

```bash
python -m skv_eval \
  --batch batch_manifest.json \
  --out-json table1_batch.json \
  --out-md table1_batch.md
```

Where `batch_manifest.json` contains:

```json
{
  "entries": [
    {"label": "Qwen-7B Unified (s1)", "shard": "bank2k_s1.skv", "trace": "unified32e2.json", "seed": "s1", "profile": "flagship"},
    {"label": "Ministral-3B Edge NF4", "shard": "facts_1020.skv", "trace": "facts_min3b.json", "profile": "edge8gb"}
  ]
}
```
