"""Probe presets: how many IVF lists to scan for a given entity-routing recall.

Recall of a probe setting (nprobe1, nprobe2) on a set of entity queries = the fraction of the
entities an exhaustive scan routes to (top-k, exact scores, ``tau_e``) that the probed scan also
returns; queries the exhaustive scan routes nowhere are left out (a probed scan can never route
them either). Cost = mean bytes touched per query: entity rows scanned x row bytes + centroids
scored x centroid bytes (estimated from the list counts). A preset is the cheapest grid point that
meets its target on the calibration queries (fast >= 99.0 %, balanced >= 99.3 %, strict >= 99.5 %);
``exact`` always scans every list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .engine import ENT_C6, Engine, Params

P1_GRID = (1, 2, 3)
P2_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
TARGETS = {"fast": 0.990, "balanced": 0.993, "strict": 0.995}


@dataclass
class ProbePoint:
    nprobe1: int
    nprobe2: int
    recall: float
    rows: float  # mean entity rows scanned per query
    cents: float  # mean centroids scored per query (estimate)
    cost: float  # mean bytes touched per query

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def row_bytes(engine: Engine) -> tuple[int, int]:
    """(bytes of one entity row, bytes of one centroid row) read by the integer pass."""
    dg = engine.geom["d_gate"]
    ent = dg // 2 + 2 * (dg // 64) if engine.geom["ent_fmt"] == ENT_C6 else 2 * dg
    return ent, dg // 2


def routing_recall(ref: np.ndarray, got: np.ndarray) -> tuple[float, int]:
    """(recall, number of reference routes): fraction of ref's routed entities (>= 0) that got
    also returns for the same query."""
    hit = tot = 0
    for r, g in zip(ref, got, strict=True):
        rs = {int(x) for x in r if x >= 0}
        tot += len(rs)
        hit += len(rs & {int(x) for x in g if x >= 0})
    return (hit / tot if tot else 1.0), tot


def probe_grid(
    engine: Engine,
    q_ent: Any,
    params: Params | None = None,
    *,
    p1_grid: tuple[int, ...] = P1_GRID,
    p2_grid: tuple[int, ...] = P2_GRID,
    k: int = 1,
    nthreads: int = 1,
    ref_params: Params | None = None,
) -> tuple[list[ProbePoint], dict[str, Any]]:
    """Recall and cost of every (nprobe1, nprobe2) grid point against the exhaustive scan
    (``ref_params``: the reference scan's params, default ``params`` with every list probed; pass
    e.g. ``tau_c1=-3`` there to also charge the coarse gate's losses to every grid point)."""
    g = engine.geom
    nc, nfine = g["n_coarse"], g["n_fine"]
    if nc == 0:
        raise ValueError("the bank has no IVF index: nothing to calibrate")
    p = (params or engine.params()).replace(nprobe1=0, nprobe2=0)
    rp = p if ref_params is None else ref_params.replace(nprobe1=0, nprobe2=0)
    ref, _, scanned_all = engine.route_batch(rp, q_ent, k=k, nthreads=nthreads)
    rb, cb = row_bytes(engine)
    fine_per = nfine / nc
    pts: list[ProbePoint] = []
    seen: set[tuple[int, int]] = set()
    for p1 in p1_grid:
        e1 = 0 if p1 >= nc else p1
        for p2 in p2_grid:
            cand = fine_per * (e1 or nc)
            e2 = 0 if p2 >= cand and e1 == 0 else p2
            if (e1, e2) in seen:
                continue
            seen.add((e1, e2))
            got, _, scanned = engine.route_batch(p.replace(nprobe1=e1, nprobe2=e2), q_ent, k=k, nthreads=nthreads)
            rec, _ = routing_recall(ref, got)
            cents = (nc if e1 else 0) + (cand if e2 and e2 < cand else 0)
            rows = float(scanned.mean())
            pts.append(ProbePoint(e1, e2, rec, rows, float(cents), rows * rb + cents * cb))
    info = {
        "n_queries": int(np.asarray(q_ent).shape[0]),
        "n_routed": int(sum(1 for r in ref if r[0] >= 0)),
        "exhaustive_rows": float(scanned_all.mean()),
        "exhaustive_cost": float(scanned_all.mean()) * rb,
        "row_bytes": rb,
        "cent_bytes": cb,
        "k": k,
    }
    return pts, info


def pick(points: list[ProbePoint], target: float) -> ProbePoint | None:
    """Cheapest point with recall >= target (ties: higher recall, then fewer probes)."""
    ok = [q for q in points if q.recall >= target]
    if not ok:
        return None
    return min(ok, key=lambda q: (q.cost, -q.recall, q.nprobe1, q.nprobe2))


def calibrate_presets(
    engine: Engine,
    q_ent: Any,
    params: Params | None = None,
    *,
    targets: dict[str, float] | None = None,
    p1_grid: tuple[int, ...] = P1_GRID,
    p2_grid: tuple[int, ...] = P2_GRID,
    k: int = 1,
    nthreads: int = 1,
    apply: bool = True,
    ref_params: Params | None = None,
) -> dict[str, Any]:
    """Calibrates fast / balanced / strict on the entity queries q_ent (n, d_gate) and, with
    ``apply``, stores them in the engine (saved with the shard by :meth:`Engine.save`). A target
    no grid point meets falls back to scanning every list. Not thread-safe with lookups."""
    tg = dict(TARGETS if targets is None else targets)
    pts, info = probe_grid(engine, q_ent, params, p1_grid=p1_grid, p2_grid=p2_grid, k=k, nthreads=nthreads, ref_params=ref_params)
    out: dict[str, Any] = {"grid": [q.to_dict() for q in pts], "info": info, "presets": {}}
    for name, t in tg.items():
        best = pick(pts, t)
        if best is None:
            sel = {"nprobe1": 0, "nprobe2": 0, "target": t, "recall": 1.0, "cost": info["exhaustive_cost"], "fallback": True}
        else:
            sel = {
                "nprobe1": best.nprobe1,
                "nprobe2": best.nprobe2,
                "target": t,
                "recall": best.recall,
                "cost": best.cost,
                "fallback": False,
            }
        out["presets"][name] = sel
        if apply:
            engine.set_preset(name, sel["nprobe1"], sel["nprobe2"], t, sel["recall"])
    if apply:
        engine.set_preset("exact", 0, 0, 1.0, 1.0)
    return out
