"""skv-engine quick start: build a small random bank, calibrate presets, save / map a shard and run
a short multi-turn conversation with top-2 entity routing. Runs in a few seconds on any x86-64 CPU.

    PYTHONPATH=packages/skv-engine/python python packages/skv-engine/examples/quickstart.py [DIR]
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import skv_engine as skv


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(0)
    E, F, R, d, n_layers, kpf = 2000, 8000, 16, 256, 4, 2
    centers = unit(rng.standard_normal((40, d)))  # entities come in 40 topical clusters (an IVF needs structure)
    ent_keys = unit(centers[rng.integers(0, 40, E)] + rng.standard_normal((E, d)) / np.sqrt(d))
    fact_ent = np.concatenate([np.arange(E), rng.integers(0, E, F - E)])  # every entity owns >= 1 fact
    fact_rel = rng.integers(0, R, F)
    rel_protos = unit(rng.standard_normal((R, 128)))
    keys = unit(rng.standard_normal((n_layers, F, kpf, d)))  # one arena per layer
    vals = (0.05 * rng.standard_normal((n_layers, F, kpf, d))).astype(np.float32)

    bank, maps = skv.build_bank(ent_keys, fact_ent, fact_rel, rel_protos, keys, vals, nthreads=8)
    eng = skv.Engine.from_bank(bank)
    print(skv.build_info(), "| variant", eng.variant, "|", eng.counts())

    # presets from 2,000 noisy entity mentions
    mentions = unit(ent_keys[rng.integers(0, E, 2000)] + 0.3 * rng.standard_normal((2000, d)) / np.sqrt(d))
    cal = skv.calibrate_presets(eng, mentions, eng.params(tau_e=0.5), nthreads=8)
    pr = {n: (p["nprobe1"], p["nprobe2"], round(p["recall"], 4), p["fallback"]) for n, p in cal["presets"].items()}
    print("presets (p1, p2, recall, fallback):", pr)
    print("entity rows scanned per query: exhaustive", cal["info"]["exhaustive_rows"])

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="skv-quickstart-"))
    path = out_dir / "bank.skv"
    eng.save(path)
    eng.close()
    eng = skv.Engine.open(path, verify=True)
    print(f"shard {path} ({path.stat().st_size / 1e6:.1f} MB), presets kept: {eng.presets()['fast']}")

    p = eng.params("fast", tau_e=0.5, tau=0.3)
    sess = eng.session(top_k=2)
    for turn in range(3):
        if turn:
            sess.reset_turn()
        f = int(rng.integers(0, F))  # ask about fact f (caller id)
        e, r = int(fact_ent[f]), int(fact_rel[f])
        fe = int(maps.fact_row[f])  # engine fact id
        q_ent = unit(ent_keys[e] + 0.3 * rng.standard_normal(d) / np.sqrt(d))
        q_rel = unit(rel_protos[r] + 0.05 * rng.standard_normal(128))
        q_mid = unit(keys[:, f, 0] + 0.05 * rng.standard_normal((n_layers, d)))
        res = eng.step(sess, p, q_ent, q_rel, q_mid)
        fired = sorted({int(x) // kpf for li in range(n_layers) for x in res.rows[li, : res.n_fired[li]]})
        print(
            f"turn {sess.turn}: routes {[(int(maps.ent_order[x]), round(s, 3)) for x, s in sess.routes()]} "
            f"(asked entity {e}), fired facts {fired} (asked {fe}), |delta| {np.linalg.norm(res.delta):.4f}"
        )
    eng.close()


if __name__ == "__main__":
    main()
