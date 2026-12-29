# skv-engine

An exact, read-mostly 4-bit sparse key-value memory engine for language-model memory layers:
C99 + POSIX core, a stable C ABI (`include/skv_engine.h`), and a ctypes Python package with no
runtime dependency beyond NumPy (PyTorch optional, zero-copy CPU helper).

**v2.0.0** includes the U1 top-1/top-2 entity margin gate + per-session allowed-entity filters,
native AutoDecoy + per-relation (Mondrian) relation veto, turn-scoped anaphora carry-over sessions,
online tombstone compaction (`skv_compact` / `skv_compact_shard`), the lock-free `skv_live` handle
for atomic shard swaps under concurrent readers, fused AVX2/AVX-512 4-bit `c6` dot-product kernels,
and a standalone zero-copy `mmap` 2-level coarse-centroid `c6` IVF index (`SKVIVF01`) scaling to
10M keys (`0.060 ms` @ 8 threads, `100.0%` Recall@1).

## What it does

A bank stores **facts**. Each fact belongs to one **entity** and one **relation** and owns `kpf`
key rows and `kpf` (or 1) value rows in every memory layer. One lookup (`step`, one token) runs
three stages:

1. **Entity routing** -- the token's entity query is scored against one 4-bit key per entity
   through a balanced two-level IVF index (coarse lists -> fine lists -> entity rows). Only
   entities with at least one live fact are scored. A session routes to its top-k entities (k = 1
   by default) or, in THRESH mode, opens every entity whose exact score reaches `tau_e`. Optional:
   top-1 vs top-2 margin gate (`ent_margin`, U1 look-alike guard) and a per-session allowed-entity
   filter (`allow` / `allow_bitmap`, FILTER or ONLY mode).
2. **Relation gate** -- the whitened relation query picks the best stored relation; an open-set
   veto (score floor, margin, residual energy, plus optional single-pass AutoDecoy prototypes and
   per-relation Mondrian threshold table) refuses relations the bank has never seen.
3. **Read** -- the routed entities' facts of the open relation are scored in every requested
   memory layer (SIC greedy residual pursuit, or top-k with threshold) and the fired value rows are
   summed into the memory delta.

**Exactness.** Rows are stored as 4-bit codes with one fp16 scale per 64 elements (the "c6"
layout). A fast integer pass (AVX-512 VNNI, AVX2 or plain C) only discards rows whose certified
score interval cannot matter; every decision is taken on exact float64 scores in a fixed order.
All builds, thread counts, RAM and mmap engines give **bit-identical** results, equal to the
float64 NumPy reference in `skv_engine.reference`.

## Install

Needs gcc (C99 + OpenMP) and NumPy.

```bash
pip install --no-build-isolation ./packages/skv-engine      # compiles vnni, avx2, scalar
SKV_ENGINE_BUILD_VARIANTS=avx2,scalar pip install ...        # pick the variants to compile
```

At import the best variant the CPU supports is chosen (`SKV_ENGINE_VARIANT=vnni|avx2|scalar|native`
overrides it). Without installed libraries (e.g. running from the source tree with
`PYTHONPATH=packages/skv-engine/python`) the library is compiled on first use into
`$SKV_ENGINE_BUILD_DIR` (default `$XDG_CACHE_HOME/skv-engine`). Every load checks the struct
sizes against the C library (`skv_sizeof`) and the SIMD path.

C only: `make lib` builds `build/libskv_engine.so`; `make test` runs the C test matrix (see Tests).
`examples/quickstart.c` shows the C API (open + verify a shard, use its fast preset, a 2-turn
session with top-2 routing); `examples/quickstart.py` builds, calibrates and queries a small bank.

## Quick start (Python)

```python
import numpy as np
import skv_engine as skv

# your data (float32): one key per entity, the entity / relation of every fact, relation
# prototypes, and per-layer key / value rows of every fact (A arenas, kpf keys per fact)
bank, maps = skv.build_bank(ent_keys, fact_ent, fact_rel, rel_protos, keys, vals,
                            n_layers=8, view_shift=0, index="balanced", nthreads=16)
eng = skv.Engine.from_bank(bank)          # zero-copy over the bank's NumPy arrays

# probe presets: calibrate on a few thousand entity mentions, then save a shard
skv.calibrate_presets(eng, mention_queries, eng.params(), nthreads=16)
eng.save("bank.skv")                       # atomic; presets and tombstones are stored

eng = skv.Engine.open("bank.skv", verify=True, nthreads=16)   # mmap, checksums checked
p = eng.params("fast")                    # or "balanced", "strict", "exact"

sess = eng.session(top_k=1)               # one per conversation (one thread at a time)
for token in conversation:
    if token.new_user_turn:
        sess.reset_turn()                 # drops the routes; turn counter + 1
    res = eng.step(sess, p, token.q_ent, token.q_rel, token.q_mid)   # q_mid: (n_layers, d)
    hidden[layers] += res.delta           # or pass out=... to write in place
```

Ids: the engine stores entities in IVF order and facts entity-major. `maps.ent_row[e]` /
`maps.fact_row[f]` turn your ids into engine ids (`maps.ent_order` / `maps.fact_order` back).

PyTorch (CPU tensors, no copies):

```python
from skv_engine import torch_bridge
delta, res = torch_bridge.step(eng, sess, p, q_ent_t, q_rel_t, q_mid_t, out=delta_t)
```

## Sessions: multi-turn, multi-entity routing

| call | effect |
|---|---|
| `eng.session(top_k=k)` / `sess.top_k = k` | route to the top-k entities (1..8); shrinking drops routes beyond k at once |
| `Params.route_latest = 1` | each token that mentions an entity (score >= `tau_e`) replaces the routes by its own top-k |
| `Params.route_latest = 0` | running max: routes keep each entity's best score since the last reset / turn; with k routes held a new entity needs a strictly higher score than the worst |
| `sess.reset_turn()` / `sess.begin_turn(carry_if_empty=True)` | new user turn: routes / open entities dropped, `turn` + 1; with `carry_if_empty=True` the previous effective routes are kept aside for pronoun follow-ups until the new turn names an entity |
| `sess.allow(ids, mode)` / `sess.allow_bitmap(bits, nbits, mode)` | restrict entity routing to caller-supplied candidate entities (`ALLOW_FILTER` or `ALLOW_ONLY`, e.g. lexical root-token guard) |
| `sess.rebind(new_eng, ent_map)` | move a session onto a compacted shard, remapping routes / carried routes / open set / allowed set through `ent_map` |
| `sess.reset()` | new conversation: everything dropped, counters zeroed |
| `sess.routes()`, `sess.top_entities()`, `sess.route()`, `sess.open_set()` | current / effective routes (best first, with carried flag) / best route / THRESH open set |

`top_k = 1` with `route_latest = 1` selects standard single-entity top-1 routing.

## Probe presets

| preset | rule (on calibration mentions) |
|---|---|
| `fast` | cheapest probe setting with routing recall >= 99.0 % vs an exhaustive scan |
| `balanced` | >= 99.3 % |
| `strict` | >= 99.5 % |
| `exact` | every list (identical to an exhaustive scan) |

Recall = fraction of the entities an exhaustive scan routes to that the probed scan also returns;
cost = entity rows scanned x row bytes + centroids scored x centroid bytes. Uncalibrated presets
scan everything. Presets are stored in the shard header; `skv_engine.probe_grid` returns the whole
recall / cost grid.

## Measured performance (AMD Threadripper 7970X)

2,000,000 keys (304,609 entities, 500,000 facts, d = 3584, 8 layers), memory-mapped 8.24 GB v3
shard, median question token with 256 MB cache flush, 10,000 fresh test mentions (seed 3232):

| preset / config | probes | recall vs exhaustive | 16 threads (p50 / p99) | 1 thread (p50 / p99) |
|---|---|---|---|---|
| fast | (1, 2) | 99.11 % | **0.0935 / 0.1112 ms** | **0.2630 / 0.2860 ms** |
| fast_v2 (U1 margin + 96 decoys + Mondrian) | (1, 2) | 99.05 % | **0.1028 / 0.1201 ms** | **0.2712 ms** |
| balanced | (1, 32) | — | 0.1484 ms | — |
| strict | (1, 192) | — | 0.3791 ms | — |
| exact | all | 100 % | 6.29 ms | — |

Opening the 8.24 GB shard takes 2.16 ms (1.27 s with `verify=True`). At 1M keys, enabling the U1
margin gate + 96 AutoDecoys + per-relation Mondrian veto adds +0.0102 ms (16T) / +0.0067 ms (1T)
to `fast` (+0.0080 ms at 2M). Compaction of 100K facts (400K keys, 20 % tombstones) completes in
**0.705 s** (1M keys / 250K facts: **1.676 s**) with 0 row mismatches, identical SHA-256 to an
independent NumPy compaction, and 0 bit differences on lookups. 16 concurrent reader sessions
sustain 128K–161K tokens/s on 100K–2M shards. The standalone 2-level AVX-512 `c6` IVF index
scales to **10,000,000 keys** (`19.41 GB` pure `mmap`, `d = 3584`) at **`0.060 ms`** (8T) /
**`0.407 ms`** (1T) with **`100.0%` Recall@1** vs. exact brute-force SIMD.

## Threading contract & online compaction swaps

- Any number of threads may call `step` / `route_batch` / `bench_tokens` on one engine at the same
  time, each with its **own** session (the GIL is released inside the C call).
- `tombstone` / `restore` / `append_entity` / `append_fact` are safe concurrently with lookups and
  with each other (writers serialise on a mutex, readers never block). A step sees every mutation
  that completed before it started, and each concurrent mutation entirely or not at all.
- For zero-downtime replacement with a compacted shard under live concurrent readers, publish the
  engine through `Live` (`skv_live`): readers pin/unpin the current generation lock-free per step
  (hazard-pointer slots) and `rebind` sessions on generation change; `swap` publishes the new
  engine and frees the old one once no active step pins it.
- `reserve_append`, `set_preset` / `calibrate_presets` and `close` must not overlap with anything
  else on the same engine; `save` and `compact` must not overlap with mutations.
- `nthreads > 1` inside one step splits the work deterministically (OpenMP). With many concurrent
  sessions use `nthreads = 1` per step.

## Shard format (v3; v2 backwards-compatible)

One file: a 4 KiB header (magic `SKVENGv2`, version 3; v2 files from 1.x still open), geometry,
31 core sections + 4 v3 extension sections (decoy codes / scales / l1, per-relation veto table),
per-section XXH64 checksums, probe presets, tombstone count; the header itself XXH64-checked,
followed by page-aligned sections with the memory-layer group on a 2 MiB boundary. `open` validates
the header, section tables, exact file size, NaN-free veto table, and every index array before any
pointer is used (`EFORMAT`, `ECHECKSUM`, `EVERSION`; fuzzed on 2,000 corrupted shards including v3
extension mutations under ASan/UBSan and native with 0 crashes). `verify=True` checks every
section checksum and zero gaps. `save` and `compact` are atomic (temp file, fsync, rename, dir
fsync). Shards are immutable once published.

## Errors

C calls return `SKV_OK` (0) or a negative code; Python raises `skv_engine.SkvError` (`.code`):
`EINVAL` (bad argument, non-finite query, bad params), `ENOMEM`, `ERANGE` (id out of range),
`EFULL` (append capacity), `EIO`, `EFORMAT`, `ECHECKSUM`, `EVERSION` (e.g. an unsupported v1 file),
`ESTATE` (call not valid in this state). A failed `step` leaves the session unchanged.

## Tests

```bash
make test          # C unit tests on vnni, avx2, scalar, native, no-OpenMP builds (89.2k checks each)
make asan tsan     # unit tests + stress (incl. Phase L live compaction swaps) under ASan+UBSan and TSan
make stress        # 16 concurrent sessions + tombstone/append writers + 8-gen live compaction swaps
make fuzz          # 1,000 corrupted shards (12 mutation classes incl. v3 ext), fork-isolated
PYTHONPATH=python pytest tests/python   # 156 Python tests: v1+v2 float64 parity, shards, compaction, Live, torch, c6 IVF
```

`tests/c/stress_concurrency.c --shard bank.skv --queries q.skvq` runs the stress test on an
existing shard (e.g. a 1M-key bank).
