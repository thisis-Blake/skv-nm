"""Float64 NumPy reference of skv-engine, written independently of the C code from the documented
formats and fixed summation orders (``include/skv_engine.h``); ported from the lab's skv30g
reference and extended to top-k / running / per-turn entity routing and tombstones:

* c6 packing (keys: absmax/7 fp16 scales, unbiased u; values: 13-ratio MSE grid, zero flags);
* exact scores (c6 per-group 4 partial sums, u4 8 partial sums, 8-lane dot), whitening;
* the engine's stage-1 probe plan (integer centroid scores, float32), top-1 / threshold entity
  gate (top-k latest / running, THRESH), relation INSTANT / ARGMAX + open-set veto (Cholesky
  residual), stage-3 SIC / Top-K reads, tombstones;
* 29c's trained SIC read with the MAD threshold (``sic_mad_ref``);
* v2 (Job 32p): live-only routing (entities without a live fact are never scored), allowed-entity
  filters (FILTER / ONLY), the top-1 / top-2 entity margin gate (+ shadow mode), turn carry-over
  (``begin_turn(carry_if_empty)``), decoy relation prototypes and the per-relation (Mondrian) veto
  table.

Sequential sums use ``np.add.accumulate`` / explicit loops (never pairwise ``np.sum``) so every
float64 result is bit-identical to the engine's. Appended facts / entities are not modelled (the C
test suite's reference covers them). Slow (pure NumPy): meant for tests on small banks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]

MSE_GRID = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4], dtype=np.float32)


# ----------------------------------------------------------------------------- nibbles
def unpack(codes: U8) -> npt.NDArray[np.int8]:
    """(m, d/2) nibble codes -> (m, d) int8 of c - 8 in element order (byte j of 128-block b: low
    nibble = element 128b + j, high nibble = element 128b + 64 + j)."""
    codes = np.asarray(codes, dtype=np.uint8)
    m, half = codes.shape
    c = codes.reshape(m, half // 64, 64)
    lo = (c & 0x0F).astype(np.int8) - 8
    hi = (c >> 4).astype(np.int8) - 8
    return np.concatenate([lo, hi], axis=2).reshape(m, 2 * half)


def pack(cm8: npt.NDArray[np.integer]) -> U8:
    """inverse of :func:`unpack` (values c - 8 in [-8, 7])."""
    m, d = cm8.shape
    c = (np.asarray(cm8, dtype=np.int16) + 8).astype(np.uint8).reshape(m, d // 128, 2, 64)
    out: U8 = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).astype(np.uint8).reshape(m, d // 2)
    return out


def h2f(h: npt.NDArray[np.uint16]) -> F32:
    return np.asarray(h, dtype=np.uint16).view(np.float16).astype(np.float32)


def f2h(x: F32) -> npt.NDArray[np.uint16]:
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def seqsum(x: F64, axis: int = -1) -> F64:
    """left-to-right float64 sum (the engine's order)."""
    out: F64 = np.add.accumulate(np.asarray(x, dtype=np.float64), axis=axis).take(-1, axis=axis)
    return out


# ----------------------------------------------------------------------------- c6 packing
def quant_c6_keys_ref(x: F32) -> tuple[U8, npt.NDArray[np.uint16], F32, F32]:
    x = np.ascontiguousarray(x, dtype=np.float32)
    m, d = x.shape
    G = d // 64
    xg = x.reshape(m, G, 64)
    amax = np.abs(xg).max(-1)
    s = h2f(f2h((amax * np.float32(1.0)) / np.float32(7.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.rint(xg / s[..., None])
    v = np.where(s[..., None] > 0, np.clip(v, -7, 7), 0).astype(np.int8)
    codes = pack(v.reshape(m, d))
    hs = f2h(s)
    sd = h2f(hs).astype(np.float64)
    xd = x.astype(np.float64)
    cd = v.reshape(m, d).astype(np.float64)
    num = seqsum(xd * xd)
    den = seqsum(np.repeat(sd, 64, axis=1) * cd * xd)
    sa = seqsum(np.abs(v).astype(np.float64), axis=2)  # (m, G), small integers: exact
    a1 = seqsum(sd * sa)
    with np.errstate(divide="ignore", invalid="ignore"):
        uu = np.where(den != 0.0, num / den, 1.0)
    u = uu.astype(np.float32)
    l1 = ((np.abs(u.astype(np.float64)) * a1) * (1.0 + 1e-6)).astype(np.float32)
    return codes, hs, u, l1


def quant_c6_vals_ref(x: F32) -> tuple[U8, npt.NDArray[np.uint16], U8]:
    x = np.ascontiguousarray(x, dtype=np.float32)
    m, d = x.shape
    G = d // 64
    xg = x.reshape(m, G, 64)
    amax = np.abs(xg).max(-1)
    xd = xg.astype(np.float64)
    best_e = np.zeros((m, G))
    best_s = np.zeros((m, G), dtype=np.float32)
    for r, ratio in enumerate(MSE_GRID):
        s = h2f(f2h((amax * ratio) / np.float32(7.0)))
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.rint(xg / s[..., None])
        c = np.where(s[..., None] > 0, np.clip(v, -7, 7), 0).astype(np.float32)
        y = (c * s[..., None]).astype(np.float64)
        e = seqsum((y - xd) ** 2, axis=2)
        upd = (e < best_e) if r else np.ones_like(e, dtype=bool)
        best_e = np.where(upd, e, best_e)
        best_s = np.where(upd, s, best_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.rint(xg / best_s[..., None])
    ci = np.where(best_s[..., None] > 0, np.clip(v, -7, 7), 0).astype(np.int8).reshape(m, d)
    codes = pack(ci)
    nz = (codes != 0x88).any(1).astype(np.uint8)
    return codes, f2h(best_s), nz


# ----------------------------------------------------------------------------- exact scores
def c6_exact(codes: U8, hs: npt.NDArray[np.uint16], u: F32, q: F64) -> F64:
    """exact scores of c6 rows (m, d/2) against one float64 query (d,), the engine's order."""
    codes = np.atleast_2d(codes)
    m = codes.shape[0]
    d = q.shape[0]
    G = d // 64
    cv = unpack(codes).astype(np.float64).reshape(m, G, 16, 4)
    prod = q.reshape(1, G, 16, 4) * cv
    a = np.zeros((m, G, 4))
    for t in range(16):
        a = a + prod[:, :, t, :]
    p = (a[..., 0] + a[..., 1]) + (a[..., 2] + a[..., 3])
    s = h2f(np.atleast_2d(hs)).astype(np.float64)
    acc = np.zeros(m)
    for g in range(G):
        acc = acc + s[:, g] * p[:, g]
    out: F64 = acc * np.asarray(u, dtype=np.float32).astype(np.float64).reshape(m)
    return out


def u4_exact(codes: U8, scale: F32, q: F64) -> F64:
    codes = np.atleast_2d(codes)
    m, half = codes.shape
    nb = half // 64
    c = codes.reshape(m, nb, 64)
    lo = ((c & 0x0F).astype(np.float64) - 8).reshape(m, nb, 16, 4)
    hi = ((c >> 4).astype(np.float64) - 8).reshape(m, nb, 16, 4)
    qb = q.reshape(nb, 2, 16, 4)
    pl = (qb[None, :, 0] * lo).reshape(m, nb * 16, 4)
    ph = (qb[None, :, 1] * hi).reshape(m, nb * 16, 4)
    al = np.zeros((m, 4))
    ah = np.zeros((m, 4))
    for i in range(nb * 16):
        al = al + pl[:, i]
        ah = ah + ph[:, i]
    tot = ((al[:, 0] + al[:, 1]) + (al[:, 2] + al[:, 3])) + ((ah[:, 0] + ah[:, 1]) + (ah[:, 2] + ah[:, 3]))
    out: F64 = tot * np.asarray(scale, dtype=np.float32).astype(np.float64).reshape(m)
    return out


def odot8(a: F64, b: F64) -> float:
    d = a.shape[0]
    n8 = d - d % 8
    c = np.zeros(8)
    pr = (a[:n8] * b[:n8]).reshape(-1, 8)
    for i in range(pr.shape[0]):
        c = c + pr[i]
    for j in range(n8, d):
        c[j % 8] += a[j] * b[j]
    return float(((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7])))


def f32_exact(rows: F32, q: F64) -> F64:
    rows = np.atleast_2d(rows)
    m, d = rows.shape
    pr = (q[None, :] * rows.astype(np.float64)).reshape(m, d // 8, 8)
    c = np.zeros((m, 8))
    for i in range(d // 8):
        c = c + pr[:, i]
    return ((c[:, 0] + c[:, 1]) + (c[:, 2] + c[:, 3])) + ((c[:, 4] + c[:, 5]) + (c[:, 6] + c[:, 7]))


def bf16_exact(rows: npt.NDArray[np.uint16], q: F64) -> F64:
    x = (np.atleast_2d(rows).astype(np.uint32) << np.uint32(16)).view(np.float32)
    return f32_exact(x, q)


def whiten(q: F32, w_diag: F64 | None, w_u: F64 | None) -> F64:
    w = np.asarray(q, dtype=np.float32).astype(np.float64)
    if w_diag is not None:
        w = w_diag * w
    if w_u is not None and w_u.shape[0] > 0:
        c = [odot8(w_u[i], w) for i in range(w_u.shape[0])]
        for i in range(w_u.shape[0]):
            w = w - c[i] * w_u[i]
    n2 = odot8(w, w)
    if n2 > 0.0:
        w = w / math.sqrt(n2)
    return w


def quantize_query(q: F64) -> tuple[npt.NDArray[np.int64], float, int]:
    mx = float(np.abs(q).max())
    s = mx / 127.0 if mx > 0.0 else 1.0
    q8 = np.clip(np.rint(q / s), -127, 127).astype(np.int64)
    return q8, s, int(q8.sum())


def u4_approx_scores(codes: U8, scale: F32, q8: npt.NDArray[np.int64]) -> F32:
    """the engine's centroid ranking score: float32(scale) * float32(sum (c - 8) q8)."""
    dots = unpack(codes).astype(np.int64) @ q8
    return np.asarray(scale, dtype=np.float32) * dots.astype(np.float32)


def resid_energy(gram: F64, top: list[int], s: list[float]) -> float:
    m = len(top)
    L = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1):
            v = float(gram[top[i], top[j]])
            for k in range(j):
                v -= L[i][k] * L[j][k]
            if i == j:
                if not v > 1e-12:
                    return 1.0
                L[i][i] = math.sqrt(v)
            else:
                L[i][j] = v / L[j][j]
    en = 0.0
    y = [0.0] * m
    for i in range(m):
        v = s[i]
        for k in range(i):
            v -= L[i][k] * y[k]
        y[i] = v / L[i][i]
        en += y[i] * y[i]
    return 1.0 - en


# ----------------------------------------------------------------------------- engine reference
@dataclass
class RefSession:
    """Routing state of one reference session (mirrors ``skv_session``)."""

    k: int = 1
    routes: list[int] = field(default_factory=list)  # best first
    route_s: list[float] = field(default_factory=list)
    open: set[int] = field(default_factory=set)
    turn: int = 0
    tokens: int = 0
    carry: list[int] = field(default_factory=list)  # v2: routes carried over by begin_turn(1)
    carry_s: list[float] = field(default_factory=list)
    allow_mode: int = 0  # 0 all, 1 FILTER, 2 ONLY
    allow: set[int] = field(default_factory=set)

    @property
    def route(self) -> int:
        return self.routes[0] if self.routes else -1

    def reset(self) -> None:
        self.routes, self.route_s, self.open = [], [], set()
        self.carry, self.carry_s = [], []
        self.allow_mode, self.allow = 0, set()
        self.turn = self.tokens = 0

    def begin_turn(self, carry_if_empty: bool = False) -> None:
        if not carry_if_empty:
            self.carry, self.carry_s = [], []
        elif self.routes:  # else: keep what this turn was carrying
            self.carry, self.carry_s = list(self.routes), list(self.route_s)
        self.routes, self.route_s, self.open = [], [], set()
        self.turn += 1

    def reset_turn(self) -> None:
        self.begin_turn(False)

    def top_entities(self) -> tuple[list[tuple[int, float]], bool]:
        """Effective routes (this turn's, else the carried ones) and whether they are carried."""
        if not self.routes and self.carry:
            return list(zip(self.carry, self.carry_s, strict=True)), True
        return list(zip(self.routes, self.route_s, strict=True)), False

    def set_allow(self, ids: Any, mode: int) -> None:
        if mode == 0 or ids is None:
            self.allow_mode, self.allow = 0, set()
        else:
            self.allow_mode, self.allow = int(mode), {int(i) for i in np.asarray(ids).ravel().tolist()}

    def set_top_k(self, k: int) -> None:
        self.k = k
        self.routes, self.route_s = self.routes[:k], self.route_s[:k]


def _ranked(items: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """score desc, ties to the lower id."""
    return sorted(items, key=lambda t: (-t[0], t[1]))


class Reference:
    """Reference of one bank (the geometry and arrays of a :class:`skv_engine.Bank`).
    ``ent_deq`` (float32 dequantised entity rows) only shortlists entities (|float32 BLAS - exact|
    << ``margin``); every decision uses exact fixed-order scores."""

    def __init__(self, geom: dict[str, int], a: dict[str, Any], margin: float = 2e-3) -> None:
        self.g = geom
        self.a = a
        self.margin = margin
        nf = geom["n_facts"]
        self.dead: set[int] = set()
        if a.get("dead") is not None:
            bits = np.unpackbits(np.asarray(a["dead"]).view(np.uint8), bitorder="little")[:nf]
            self.dead = set(np.nonzero(bits)[0].tolist())
        E = geom["n_ent"]
        if geom["ent_fmt"] == 0:
            s = np.repeat(h2f(a["ent_hs"]), 64, axis=1)
            self.ent_deq = (unpack(a["ent_codes"]).astype(np.float32) * s) * a["ent_u"][:, None]
        else:
            self.ent_deq = (a["ent_hs"].astype(np.uint32) << np.uint32(16)).view(np.float32)
        assert self.ent_deq.shape[0] == E
        vnz = a["val_nz"]
        A = geom["n_arena"]
        VR = nf * geom["vpf"]
        bits = np.unpackbits(vnz.view(np.uint8).reshape(A, -1), axis=1, bitorder="little")[:, :VR]
        self.val_slot = np.where(bits == 1, np.cumsum(bits, axis=1) - 1 + a["val_base"][:A, None], -1)

    def session(self, k: int = 1) -> RefSession:
        return RefSession(k=k)

    def live_mask(self) -> npt.NDArray[np.bool_]:
        """[n_ent] True where the entity has at least one live (not tombstoned) fact."""
        key = (len(self.dead), hash(frozenset(self.dead)))
        if getattr(self, "_live_key", None) != key:
            nf = self.g["n_facts"]
            alive = np.ones(nf, dtype=np.int64)
            if self.dead:
                alive[np.fromiter(self.dead, dtype=np.int64, count=len(self.dead))] = 0
            off = np.asarray(self.a["ent_fact_off"], dtype=np.int64)
            cs = np.concatenate([[0], np.cumsum(alive)])
            self._live: npt.NDArray[np.bool_] = np.asarray((cs[off[1:]] - cs[off[:-1]]) > 0, dtype=bool)
            self._live_key = key
        return self._live

    # ------------------------------------------------------------------ stage 1
    def plan(self, p: dict[str, Any], q8: npt.NDArray[np.int64], sq: float) -> tuple[list[tuple[int, int]], dict[str, Any]]:
        g, a = self.g, self.a
        nc = g["n_coarse"]
        info: dict[str, Any] = {"c1_best": -math.inf, "c1_gated": 0}
        if nc == 0:
            return [(0, g["n_ent"])], info
        cs1 = None
        if (0 < p["nprobe1"] < nc) or np.float32(p["tau_c1"]) > np.float32(-2.0):
            cs1 = u4_approx_scores(a["c1_codes"], a["c1_scale"], q8)
            info["c1_best"] = sq * float(np.max(cs1))
            if np.float32(p["tau_c1"]) > np.float32(-2.0) and sq * float(np.max(cs1)) < float(np.float32(p["tau_c1"])):
                info["c1_gated"] = 1
                return [], info
        if 0 < p["nprobe1"] < nc:
            assert cs1 is not None
            sel1 = np.sort(np.lexsort((np.arange(nc), -cs1))[: p["nprobe1"]])
        else:
            sel1 = np.arange(nc)
        cand2 = np.concatenate([np.arange(a["c1_off"][i], a["c1_off"][i + 1]) for i in sel1])
        if 0 < p["nprobe2"] < cand2.size:
            cs2 = u4_approx_scores(a["c2_codes"][cand2], a["c2_scale"][cand2], q8)
            sel2 = np.sort(cand2[np.lexsort((cand2, -cs2))[: p["nprobe2"]]])
        else:
            sel2 = cand2
        segs: list[tuple[int, int]] = []
        for l2 in sel2.tolist():
            a0, b0 = int(a["c2_off"][l2]), int(a["c2_off"][l2 + 1])
            if segs and segs[-1][1] == a0:
                segs[-1] = (segs[-1][0], b0)
            else:
                segs.append((a0, b0))
        return segs, info

    def ent_exact(self, ids: I64, q: F64) -> F64:
        a = self.a
        if self.g["ent_fmt"] == 0:
            return c6_exact(a["ent_codes"][ids], a["ent_hs"][ids], a["ent_u"][ids], q)
        return bf16_exact(a["ent_hs"][ids], q)

    def stage1(self, s: RefSession, p: dict[str, Any], q_ent: F32) -> dict[str, Any]:
        q = np.asarray(q_ent, dtype=np.float32).astype(np.float64)
        q8, sq, _ = quantize_query(q)
        if s.allow_mode == 2:  # ONLY: exactly the allowed entities, no IVF / coarse gate
            info: dict[str, Any] = {"c1_best": -math.inf, "c1_gated": 0}
            ids = np.array(sorted(i for i in s.allow if i < self.g["n_ent"]), dtype=np.int64)
        else:
            segs, info = self.plan(p, q8, sq)
            ids = np.concatenate([np.arange(x, y) for x, y in segs]) if segs else np.zeros(0, np.int64)
            if s.allow_mode == 1:
                ids = ids[np.isin(ids, np.fromiter(s.allow, dtype=np.int64, count=len(s.allow)))]
        if ids.size:
            ids = ids[self.live_mask()[ids]]
        tau = float(np.float32(p["tau_e"]))
        m2 = 2.0 * self.margin
        if p["route"] == 1:
            k = s.k
            mgn = float(np.float32(p.get("ent_margin", 0.0)))
            mgn = mgn if mgn > 0.0 else 0.0
            floor_c = tau - mgn
            shadow = bool(int(p.get("veto_flags", 0)) & 4)
            held = dict(zip(s.routes, s.route_s, strict=True))
            cands: list[tuple[float, int]] = []
            if ids.size:
                appr = self.ent_deq[ids] @ q.astype(np.float32)
                kk = k + 1
                ak = float(np.partition(appr, appr.size - kk)[appr.size - kk]) if appr.size >= kk else -math.inf
                keep = appr >= max(floor_c, ak) - m2
                keep |= np.isin(ids, np.fromiter(held, dtype=np.int64, count=len(held)))
                sh = ids[keep]
                ex = self.ent_exact(sh, q) if sh.size else np.zeros(0)
                cands = [(float(x), int(e)) for x, e in zip(ex.tolist(), sh.tolist(), strict=True) if x >= floor_c]
            topc = _ranked(cands)[: k + 1]
            info["ent_top1"] = topc[0][1] if topc else -1
            info["ent_top2"] = topc[1][1] if len(topc) > 1 else -1
            info["ent_s1"] = topc[0][0] if topc else -math.inf
            info["ent_s2"] = topc[1][0] if len(topc) > 1 else -math.inf
            info["ent_margin"] = -math.inf if not topc else (math.inf if len(topc) == 1 else topc[0][0] - topc[1][0])
            qual = [(x, e) for x, e in topc if x >= tau]
            veto = bool(qual) and mgn > 0.0 and len(topc) > 1 and not (topc[0][0] - topc[1][0] >= mgn)
            info["ent_veto"] = int(veto)
            if veto and not shadow:
                qual = []
            cands = qual
            if p["route_latest"]:
                if cands:
                    top = _ranked(cands)[:k]
                    s.routes, s.route_s = [e for _, e in top], [x for x, _ in top]
            else:
                full = len(s.routes) >= k
                worst = s.route_s[k - 1] if full else -math.inf
                union = dict(held)
                for x, e in cands:
                    if e in union and e in held:
                        union[e] = max(union[e], x)
                    elif e not in held and (not full or x > worst):
                        union[e] = x
                top = _ranked([(x, e) for e, x in union.items()])[:k]
                s.routes, s.route_s = [e for _, e in top], [x for x, _ in top]
        else:
            ids = np.array([i for i in ids.tolist() if i not in s.open], dtype=np.int64)
            if ids.size:
                appr = self.ent_deq[ids] @ q.astype(np.float32)
                sh = ids[appr >= tau - m2]
                if sh.size:
                    ex = self.ent_exact(sh, q)
                    for e in sh[ex >= tau].tolist():
                        s.open.add(int(e))
        if s.routes if p["route"] == 1 else s.open:  # this turn routed an entity: drop the carry
            s.carry, s.carry_s = [], []
        info["scanned"] = int(ids.size)
        return info

    # ------------------------------------------------------------------ stage 2
    def stage2(self, p: dict[str, Any], q_rel: F32 | None) -> tuple[set[int] | None, dict[str, Any]]:
        a = self.a
        info: dict[str, Any] = {}
        if p["rel_mode"] == 0 or q_rel is None:
            return None, info
        w = whiten(q_rel, a.get("w_diag"), a.get("w_u"))
        ex = u4_exact(a["rel_codes"], a["rel_scale"], w)
        R = ex.shape[0]
        if p["rel_mode"] == 1:
            return set(np.nonzero(ex >= float(np.float32(p["tau_r"])))[0].tolist()), info
        m = min(max(p["res_m"], 1), 8)
        mm = min(max(m, 2), R)
        order = np.lexsort((np.arange(R), -ex))[:mm].tolist()
        s1 = float(ex[order[0]])
        s2 = float(ex[order[1]]) if len(order) > 1 else -math.inf
        flags = int(p.get("veto_flags", 0))
        n_dec = int(self.g.get("n_dec", 0))
        use_dec = bool(flags & 1) and n_dec > 0
        T = None
        if (flags & 2) and int(self.g.get("has_rel_veto", 0)):
            T = [float(np.float32(x)) for x in np.asarray(a["rel_veto"]).reshape(R, 4)[order[0]].tolist()]
        shadow = bool(flags & 4)
        veto = 0
        if not s1 >= float(np.float32(p["tau_r"])):
            veto |= 1
        if not s1 >= float(np.float32(p["tau_ood"])):
            veto |= 1
        if np.float32(p["rel_margin"]) > 0 and not (s1 - s2 >= float(np.float32(p["rel_margin"]))):
            veto |= 2
        resid = 0.0
        rmax = float(np.float32(p["res_max"]))
        if rmax < 1.0 or (T is not None and T[3] < 1.0):
            mres = min(m, len(order))
            resid = resid_energy(a["rel_gram"], order[:mres], [float(ex[t]) for t in order[:mres]])
        if rmax < 1.0 and not resid <= rmax:
            veto |= 4
        if T is not None:
            if not s1 >= T[0]:
                veto |= 32
            if not s1 - s2 >= T[1]:
                veto |= 64
            if T[3] < 1.0 and not resid <= T[3]:
                veto |= 128
        dbi, dbest = -1, -math.inf
        if use_dec:
            dex = u4_exact(a["dec_codes"], a["dec_scale"], w)
            dbi = int(np.argmax(dex))  # first maximum: ties to the lower id
            dbest = float(dex[dbi])
            thr = T[2] if T is not None else float(np.float32(p.get("dec_margin", 0.0)))
            if not s1 - dbest >= thr:
                veto |= 16
        block = (veto & 15) != 0 or (not shadow and veto != 0)
        info = {
            "rel_best": order[0],
            "rel_s1": s1,
            "rel_s2": s2,
            "rel_resid": resid,
            "rel_veto": veto,
            "dec_best": dbi,
            "dec_s": dbest,
            "dec_margin": s1 - dbest if use_dec else math.inf,
        }
        return (set() if block else {order[0]}), info

    # ------------------------------------------------------------------ stage 3
    def read_layer(self, layer: int, facts: list[int], q_mid: F32, p: dict[str, Any]) -> tuple[list[int], list[float], F32]:
        g, a = self.g, self.a
        kpf, nf = g["kpf"], g["n_facts"]
        arena = layer % g["n_arena"]
        shift = (layer // g["n_arena"]) * g["view_shift"]
        KR = nf * kpf
        rows, krs = [], []
        for f in facts:
            gf = (f + shift) % nf
            for j in range(kpf):
                rows.append(f * kpf + j)
                krs.append(arena * KR + gf * kpf + j)
        rows_a = np.array(rows, dtype=np.int64)
        kr = np.array(krs, dtype=np.int64)
        kc, kh, ku = a["key_codes"][kr], a["key_hs"][kr], a["key_u"][kr]
        r = np.asarray(q_mid, dtype=np.float32).astype(np.float64)
        tau = float(np.float32(p["tau"]))
        k = p["k"]
        fr: list[int] = []
        fw: list[float] = []
        fi: list[int] = []
        if rows_a.size and p["mode"] == 0:
            ex = c6_exact(kc, kh, ku, r)
            ok = np.nonzero(ex > tau)[0]
            order = sorted(ok.tolist(), key=lambda i: (-ex[i], rows[i]))[:k]
            fr = [rows[i] for i in order]
            fw = [float(ex[i]) for i in order]
            fi = order
        elif rows_a.size:
            done = np.zeros(rows_a.size, dtype=bool)
            for _ in range(k):
                ex = c6_exact(kc, kh, ku, r)
                cand = [i for i in range(rows_a.size) if not done[i]]
                if not cand:
                    break
                bi = min(cand, key=lambda i: (-ex[i], rows[i]))
                be = float(ex[bi])
                if not be > tau:
                    break
                fr.append(rows[bi])
                fw.append(be)
                fi.append(bi)
                done[bi] = True
                bu = be * float(ku[bi])
                s = h2f(kh[bi]).astype(np.float64)
                amp = np.repeat(bu * s, 64)
                r = r - amp * unpack(kc[bi : bi + 1])[0].astype(np.float64)
        acc = np.zeros(g["d"])
        for t in range(len(fi)):
            f, kj = fr[t] // kpf, fr[t] % kpf
            gf = (f + shift) % nf
            vr = gf * g["vpf"] + (kj if g["vpf"] == kpf else 0)
            slot = int(self.val_slot[arena, vr])
            if slot < 0:
                continue
            s = h2f(a["val_hs"][slot]).astype(np.float64)
            coef = np.repeat(fw[t] * s, 64)
            acc = acc + coef * unpack(a["val_codes"][slot : slot + 1])[0].astype(np.float64)
        return fr, fw, acc.astype(np.float32)

    def step(
        self,
        s: RefSession,
        p: dict[str, Any],
        q_ent: F32 | None,
        q_rel: F32 | None,
        q_mid: F32,
        layer0: int = 0,
    ) -> dict[str, Any]:
        """One token (``p``: a :class:`skv_engine.Params` as dict). Returns rows / w / delta per
        layer and the routing / candidate counters the engine reports in its stats."""
        g, a = self.g, self.a
        out: dict[str, Any] = {}
        s.tokens += 1
        if p["gated"] and q_ent is not None:
            out.update(self.stage1(s, p, q_ent))
        facts: list[int] = []
        topk = p["route"] == 1
        if p["gated"]:
            use_carry = topk and not s.routes and bool(s.carry)
            out["ent_carried"] = int(use_carry)
            croutes = s.carry if use_carry else s.routes
            routed = len(croutes) > 0 if topk else len(s.open) > 0
            ents = (list(croutes) if topk else sorted(s.open)) if routed else []
            rel_open, rinfo = self.stage2(p, q_rel) if routed else (set(), {})
            out.update(rinfo)
            if routed and (rel_open is None or rel_open):
                for e in ents:
                    for f in range(int(a["ent_fact_off"][e]), int(a["ent_fact_off"][e + 1])):
                        if f in self.dead:
                            continue
                        if rel_open is not None and int(a["fact_rel"][f]) not in rel_open:
                            continue
                        facts.append(f)
                facts.sort()
        else:
            facts = [f for f in range(g["n_facts"]) if f not in self.dead]
        q_mid = np.asarray(q_mid, dtype=np.float32).reshape(-1, g["d"])
        nl = q_mid.shape[0]
        out["rows"], out["w"], out["delta"] = [], [], np.zeros((nl, g["d"]), np.float32)
        for li in range(nl):
            fr, fw, dl = self.read_layer(layer0 + li, facts, q_mid[li], p) if facts else ([], [], np.zeros(g["d"], np.float32))
            out["rows"].append(fr)
            out["w"].append(fw)
            out["delta"][li] = dl
        out["route_ent"] = s.route if topk else -1
        out["route_score"] = (s.route_s[0] if s.route_s else -math.inf) if topk else -math.inf
        out["routes"] = list(zip(s.routes, s.route_s, strict=True)) if topk else []
        out["n_open"] = len(s.routes) if topk else len(s.open)
        out["n_cand"] = len(facts)
        return out


# ----------------------------------------------------------------------------- 29c decoder
def sic_mad_ref(
    q: F32,
    mask: U8 | None,
    kind: U8,
    idx: I64,
    kcodes: U8 | None,
    khs: Any,
    ku: F32 | None,
    frow: F32 | None,
    vkind: int,
    vcodes: U8 | None,
    vhs: Any,
    vnz: U8 | None,
    vf: F32 | None,
    tau: float,
    kappa: float,
    n_steps: int,
) -> tuple[I64, F64, F64, F32]:
    q = np.atleast_2d(q)
    nq, d = q.shape
    m = kind.shape[0]
    ulog = math.sqrt(2.0 * math.log(float(max(m, 2))))
    rows = np.full((nq, n_steps), -1, np.int64)
    wts = np.zeros((nq, n_steps))
    s1 = np.full(nq, -math.inf)
    delta = np.zeros((nq, d), np.float32)
    k6 = np.nonzero(kind == 0)[0]
    kf = np.nonzero(kind == 1)[0]
    if k6.size:
        assert kcodes is not None and khs is not None and ku is not None
    if kf.size:
        assert frow is not None
    kc_: Any = kcodes
    kh_: Any = khs
    ku_: Any = ku
    fr_: Any = frow
    vc_: Any = vcodes
    vh_: Any = vhs
    vnz_: Any = vnz
    vf_: Any = vf
    mask_: Any = mask

    def scores(r: F64) -> F64:
        c = np.empty(m)
        if k6.size:
            c[k6] = c6_exact(kc_[idx[k6]], kh_[idx[k6]], ku_[idx[k6]], r)
        if kf.size:
            c[kf] = f32_exact(fr_[idx[kf]], r)
        return c

    for qi in range(nq):
        r = q[qi].astype(np.float32).astype(np.float64)
        sel = (mask_[qi] == 0) if mask_ is not None else np.zeros(m, dtype=bool)
        fr: list[int] = []
        fw: list[float] = []
        for step in range(n_steps):
            c = scores(r)
            thr = tau
            if kappa > 0.0:
                srt = np.sort(c)
                med = srt[(m - 1) // 2]
                mad = np.sort(np.abs(c - med))[(m - 1) // 2]
                t2 = (kappa * (1.4826 * mad)) * ulog
                thr = max(thr, t2)
            open_ = np.nonzero(~sel)[0]
            if open_.size == 0:
                break
            bj = int(open_[np.argmax(c[open_])])  # first max
            best = float(c[bj])
            if step == 0:
                s1[qi] = best
            if not best > thr:
                break
            fr.append(bj)
            fw.append(best)
            sel[bj] = True
            if kind[bj] == 0:
                j = idx[bj]
                amp = np.repeat((best * float(ku_[j])) * h2f(kh_[j]).astype(np.float64), 64)
                r = r - amp * unpack(kc_[j : j + 1])[0].astype(np.float64)
            else:
                r = r - best * fr_[idx[bj]].astype(np.float64)
        rows[qi, : len(fr)] = fr
        wts[qi, : len(fw)] = fw
        acc = np.zeros(d)
        for t, vr in enumerate(fr):
            if vkind == 0:
                if not vnz_[vr]:
                    continue
                coef = np.repeat(fw[t] * h2f(vh_[vr]).astype(np.float64), 64)
                acc = acc + coef * unpack(vc_[vr : vr + 1])[0].astype(np.float64)
            else:
                acc = acc + fw[t] * vf_[vr].astype(np.float64)
        delta[qi] = acc.astype(np.float32)
    return rows, wts, s1, delta
