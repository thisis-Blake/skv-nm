"""Building an skv-engine bank from float32 arrays.

:func:`build_bank` takes entity keys, the entity / relation of every fact, relation prototypes and
per-layer key / value rows, and returns a :class:`skv_engine.Bank` plus the id maps between your
ids and the engine's (the engine stores entities in IVF order and facts entity-major).

The entity index is the capacity-balanced two-level spherical IVF of the lab's skv30g job
(:func:`build_ivf`): k-means++ / k-means into ``n_coarse`` coarse lists (near-duplicate centroids
merged), then inside each coarse list k-means on the rows projected off the coarse centroid into
about ``size / (0.8 lmax)`` fine lists, every list over ``lmax`` rows bisected by 2-means.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _lib as L
from .engine import ENT_BF16, ENT_C6, Bank, _check

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]
U16 = npt.NDArray[np.uint16]
U64 = npt.NDArray[np.uint64]


# ----------------------------------------------------------------------------- packing (C)
def quant_c6_keys(x: Any, nthreads: int = 1, variant: str | None = None) -> tuple[U8, U16, F32, F32]:
    """c6 key rows: (codes (m, d/2), fp16 scales (m, d/64), unbiased factor u (m,), l1 bound (m,))."""
    lib = L.load(variant)
    x = np.ascontiguousarray(x, dtype=np.float32)
    m, d = x.shape
    c = np.empty((m, d // 2), np.uint8)
    h = np.empty((m, d // 64), np.uint16)
    u = np.empty(m, np.float32)
    l1 = np.empty(m, np.float32)
    rc = lib.skv_quant_c6_keys(x.ctypes.data, m, d, c.ctypes.data, h.ctypes.data, u.ctypes.data, l1.ctypes.data, nthreads)
    _check(lib, rc, "quant_c6_keys")
    return c, h, u, l1


def quant_c6_vals(x: Any, nthreads: int = 1, variant: str | None = None) -> tuple[U8, U16, U8]:
    """c6 value rows: (codes, fp16 scales, nz flags) -- nz[i] = 0 for an all-zero row."""
    lib = L.load(variant)
    x = np.ascontiguousarray(x, dtype=np.float32)
    m, d = x.shape
    c = np.empty((m, d // 2), np.uint8)
    h = np.empty((m, d // 64), np.uint16)
    nz = np.empty(m, np.uint8)
    _check(
        lib, lib.skv_quant_c6_vals(x.ctypes.data, m, d, c.ctypes.data, h.ctypes.data, nz.ctypes.data, nthreads), "quant_c6_vals"
    )
    return c, h, nz


def quant_u4(x: Any, nthreads: int = 1, variant: str | None = None) -> tuple[U8, F32, F32]:
    """unit 4-bit rows (centroids, relation prototypes): (codes, scale, l1)."""
    lib = L.load(variant)
    x = np.ascontiguousarray(x, dtype=np.float32)
    m, d = x.shape
    c = np.empty((m, d // 2), np.uint8)
    s = np.empty(m, np.float32)
    l1 = np.empty(m, np.float32)
    _check(lib, lib.skv_quant_u4(x.ctypes.data, m, d, c.ctypes.data, s.ctypes.data, l1.ctypes.data, nthreads), "quant_u4")
    return c, s, l1


def u4_gram(codes: U8, scale: F32, variant: str | None = None) -> F64:
    lib = L.load(variant)
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    n, half = codes.shape
    g = np.empty((n, n), np.float64)
    _check(lib, lib.skv_u4_gram(codes.ctypes.data, scale.ctypes.data, n, 2 * half, g.ctypes.data), "u4_gram")
    return g


def bf16_rows(x: Any) -> tuple[U16, F32]:
    """bf16 entity rows (round to nearest even) and their L2 norms rounded up (the engine's l1)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    hs = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nrm = np.linalg.norm((hs.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64), axis=1)
    l1 = np.nextafter(nrm.astype(np.float32), np.float32(np.inf))
    return hs, l1


def compact_values(codes: U8, hs: U16, nz: U8, n_arena: int) -> tuple[U8, U16, U64, I64, I64]:
    """Compacts value rows of ``n_arena`` arenas stacked on axis 0 (VR rows each) to the engine's
    layout: (val_codes, val_hs of the non-zero rows, val_nz bits [A][W], val_rank [A][W],
    val_base [A+1])."""
    rows = codes.shape[0]
    vr = rows // n_arena
    w = (vr + 63) // 64
    keep = nz.astype(bool)
    bits = np.zeros((n_arena, w * 64), dtype=bool)
    bits[:, :vr] = keep.reshape(n_arena, vr)
    words = np.packbits(bits.reshape(n_arena, w, 64), axis=-1, bitorder="little")
    val_nz = np.ascontiguousarray(words).view("<u8").reshape(n_arena, w).astype(np.uint64)
    cnt = bits.reshape(n_arena, w, 64).sum(-1)
    val_rank = np.zeros((n_arena, w), np.int64)
    val_rank[:, 1:] = np.cumsum(cnt, axis=1)[:, :-1]
    per = keep.reshape(n_arena, vr).sum(1)
    val_base = np.zeros(n_arena + 1, np.int64)
    val_base[1:] = np.cumsum(per)
    return (
        np.ascontiguousarray(codes[keep]),
        np.ascontiguousarray(hs[keep]),
        np.ascontiguousarray(val_nz),
        val_rank,
        val_base,
    )


def dead_bitmap(dead_facts: Any, n_facts: int) -> U64:
    """Tombstone bitmap (bit f % 64 of word f / 64) of engine fact ids."""
    w = (n_facts + 63) // 64
    bits = np.zeros(w * 64, dtype=bool)
    ids = np.asarray(dead_facts, dtype=np.int64).ravel()
    if ids.size and (ids.min() < 0 or ids.max() >= n_facts):
        raise ValueError("dead fact id out of range")
    bits[ids] = True
    return (
        np.ascontiguousarray(np.packbits(bits.reshape(w, 64), axis=-1, bitorder="little"))
        .view("<u8")
        .reshape(w)
        .astype(np.uint64)
    )


def whiten_rows(x: Any, w_diag: F64 | None = None, w_u: F64 | None = None) -> F64:
    """The engine's relation whitening, row-wise: unit((D x) projected off the w_u rows)."""
    w = np.asarray(x, dtype=np.float32).astype(np.float64)
    if w.ndim == 1:
        w = w[None]
    if w_diag is not None:
        w = w * np.asarray(w_diag, dtype=np.float64)[None]
    if w_u is not None and len(w_u):
        u = np.asarray(w_u, dtype=np.float64)
        w = w - (w @ u.T) @ u
    n = np.linalg.norm(w, axis=1, keepdims=True)
    out: F64 = np.where(n > 0, w / np.where(n > 0, n, 1.0), w)
    return out


# ----------------------------------------------------------------------------- IVF
def unit_rows(x: Any) -> F32:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    out: F32 = (x / np.maximum(n, 1e-30)).astype(np.float32)
    return out


def assign_ip(x: F32, c: F32, bs: int = 32768) -> I64:
    """argmax_j <x_i, c_j> (ties: lowest j)."""
    out = np.empty(x.shape[0], dtype=np.int64)
    for a in range(0, x.shape[0], bs):
        out[a : a + bs] = np.argmax(x[a : a + bs] @ c.T, axis=1)
    return out


def _cluster_sums(x: F32, lab: I64, k: int, chunk: int = 8192) -> tuple[F64, I64]:
    """Per-cluster float64 sums of the rows (fixed order: rows sorted by (label, index))."""
    order = np.argsort(lab, kind="stable")
    cnt = np.bincount(lab, minlength=k)
    acc = np.zeros((k, x.shape[1]), dtype=np.float64)
    for a in range(0, order.size, chunk):
        o = order[a : a + chunk]
        lb = lab[o]
        starts = np.concatenate([[0], np.nonzero(np.diff(lb))[0] + 1])
        acc[lb[starts]] += np.add.reduceat(x[o].astype(np.float64), starts, axis=0)
    return acc, cnt


def kmeans_sph(x: F32, k: int, iters: int, seed: int) -> tuple[F32, I64]:
    """Spherical k-means (random init, empty clusters re-seeded); (centroids, labels)."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    k = max(1, min(k, n))
    cent = x[np.sort(rng.choice(n, k, replace=False))].astype(np.float32)
    lab = assign_ip(x, cent)
    for _ in range(iters):
        acc, cnt = _cluster_sums(x, lab, k)
        empty = np.nonzero(cnt == 0)[0]
        if empty.size:
            acc[empty] = x[rng.choice(n, empty.size, replace=False)]
        cent = unit_rows(acc)
        new = assign_ip(x, cent)
        if np.array_equal(new, lab):
            break
        lab = new
    return cent, lab


def _bisect(x: F32, idx: I64, lmax: int, seed: int) -> list[I64]:
    """Splits idx (rows of x) by 2-means until every part has <= lmax rows."""
    out: list[I64] = []
    stack = [idx]
    it = 0
    while stack:
        s = stack.pop()
        if s.size <= lmax:
            if s.size:
                out.append(s)
            continue
        it += 1
        _, lb = kmeans_sph(x[s], 2, 6, seed + it)
        if np.min(lb) == np.max(lb):
            lb = (np.arange(s.size) >= s.size // 2).astype(np.int64)
        stack += [s[lb == 1], s[lb == 0]]
    return out


def kmeanspp_init(x: F32, k: int, rng: np.random.Generator, sample: int = 20000) -> F32:
    """k-means++ seeding (cosine distance) on a random sample of the rows."""
    n = x.shape[0]
    xs = x[np.sort(rng.choice(n, min(sample, n), replace=False))]
    cent = [xs[int(rng.integers(0, xs.shape[0]))]]
    dist = 1.0 - xs @ cent[0]
    for _ in range(1, k):
        p = np.maximum(dist, 0).astype(np.float64)
        tot = p.sum()
        cent.append(xs[int(rng.choice(xs.shape[0], p=p / tot))] if tot > 0 else xs[int(rng.integers(0, xs.shape[0]))])
        dist = np.minimum(dist, 1.0 - xs @ cent[-1])
    return np.stack(cent).astype(np.float32)


def kmeans_init(x: F32, init: F32, iters: int) -> tuple[F32, I64]:
    cent = init.astype(np.float32)
    k = cent.shape[0]
    lab = assign_ip(x, cent)
    for _ in range(iters):
        acc, cnt = _cluster_sums(x, lab, k)
        keep = cnt > 0
        cent = unit_rows(acc[keep])
        new = assign_ip(x, cent)
        k = cent.shape[0]
        if new.shape == lab.shape and np.array_equal(new, lab) and keep.all():
            break
        lab = new
    return cent, lab


@dataclass
class IVF:
    order: I64  # IVF position -> input row
    c1: F32 = field(repr=False)  # (n_coarse, d) unit centroids
    c2: F32 = field(repr=False)  # (n_fine, d) unit centroids
    c1_off: I32 = field(repr=False)  # (n_coarse + 1) fine-list ranges
    c2_off: I64 = field(repr=False)  # (n_fine + 1) row ranges (IVF positions)
    secs: float = 0.0

    @property
    def sizes(self) -> I64:
        return np.diff(self.c2_off)

    def summary(self) -> dict[str, Any]:
        s = self.sizes
        c = np.diff(self.c1_off)
        return {
            "n_coarse": int(self.c1.shape[0]),
            "n_fine": int(self.c2.shape[0]),
            "max_list": int(np.max(s)),
            "min_list": int(np.min(s)),
            "mean_list": float(s.mean()),
            "p99_list": float(np.quantile(s, 0.99)),
            "fine_per_coarse_max": int(c.max()),
            "build_secs": self.secs,
        }


def build_ivf(
    x: Any,
    n_coarse: int = 32,
    lmax: int = 64,
    seed: int = 0,
    iters1: int = 10,
    iters2: int = 6,
    merge_cos: float = 0.5,
) -> IVF:
    """Capacity-balanced two-level spherical IVF over the rows of x (normalised here)."""
    t0 = time.time()
    x = unit_rows(x)
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    c1, l1 = kmeans_init(x, kmeanspp_init(x, max(1, min(n_coarse, n)), rng), iters1)
    k1 = c1.shape[0]
    par = list(range(k1))

    def find(i: int) -> int:
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    cc = c1 @ c1.T
    for i in range(k1):
        for j in range(i + 1, k1):
            if cc[i, j] > merge_cos:
                par[find(j)] = find(i)
    roots = sorted({find(i) for i in range(k1)})
    remap = {r: t for t, r in enumerate(roots)}
    l1 = np.array([remap[find(int(v))] for v in range(k1)], dtype=np.int64)[l1]
    order: list[I64] = []
    c2: list[np.ndarray] = []
    c1_off = [0]
    c2_off = [0]
    c1_keep: list[np.ndarray] = []
    for a in range(len(roots)):
        idx = np.nonzero(l1 == a)[0]
        if idx.size == 0:
            continue
        cen = unit_rows(x[idx].astype(np.float64).sum(0, keepdims=True))[0]
        xa = x[idx].astype(np.float64)
        xp = (xa - np.outer(xa @ cen.astype(np.float64), cen)).astype(np.float32)
        xc = unit_rows(xp)
        k = int(np.ceil(idx.size / (0.8 * lmax)))
        if k > 1:
            _, l2 = kmeans_sph(xc, k, iters2, seed + 1000 + a)
            parts = [np.nonzero(l2 == j)[0] for j in range(k)]
        else:
            parts = [np.arange(idx.size)]
        lists: list[I64] = []
        for j, sp in enumerate(parts):
            lists += _bisect(xc, sp, lmax, seed + 100_000 * (a + 1) + j)
        for sp in lists:
            sp = np.sort(sp)
            order.append(idx[sp])
            c2.append(unit_rows(xp[sp].astype(np.float64).sum(0, keepdims=True))[0])
            c2_off.append(c2_off[-1] + sp.size)
        c1_off.append(c1_off[-1] + len(lists))
        c1_keep.append(cen)
    return IVF(
        order=np.concatenate(order).astype(np.int64),
        c1=np.stack(c1_keep).astype(np.float32),
        c2=np.stack(c2).astype(np.float32),
        c1_off=np.array(c1_off, dtype=np.int32),
        c2_off=np.array(c2_off, dtype=np.int64),
        secs=time.time() - t0,
    )


def flat_ivf(x: Any, nlist: int, seed: int = 0, sample: int = 65536, iters: int = 10) -> IVF:
    """One-level index (k-means on a sample, every row to its nearest centroid) stored as one
    coarse list owning every fine list."""
    t0 = time.time()
    x = unit_rows(x)
    rng = np.random.default_rng(seed)
    samp = np.sort(rng.choice(x.shape[0], min(sample, x.shape[0]), replace=False))
    cent, _ = kmeans_sph(x[samp], nlist, iters, seed)
    lab = assign_ip(x, cent)
    keep = [j for j in range(cent.shape[0]) if (lab == j).any()]
    order = np.concatenate([np.nonzero(lab == j)[0] for j in keep]).astype(np.int64)
    sizes = np.array([(lab == j).sum() for j in keep], dtype=np.int64)
    return IVF(
        order=order,
        c1=unit_rows(x.astype(np.float64).sum(0, keepdims=True)),
        c2=cent[keep],
        c1_off=np.array([0, len(keep)], dtype=np.int32),
        c2_off=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        secs=time.time() - t0,
    )


# ----------------------------------------------------------------------------- bank
@dataclass
class BankMaps:
    """Id maps between the caller's ids and the engine's."""

    ent_order: I64  # engine entity row -> caller entity id
    ent_row: I64  # caller entity id -> engine entity row
    fact_order: I64  # engine fact id -> caller fact id
    fact_row: I64  # caller fact id -> engine fact id
    ivf: IVF | None = None


def build_bank(
    ent_keys: Any,
    fact_ent: Any,
    fact_rel: Any,
    rel_protos: Any,
    keys: Any,
    vals: Any,
    *,
    n_layers: int | None = None,
    view_shift: int = 0,
    ent_fmt: str = "c6",
    index: str | None = "balanced",
    n_coarse: int = 32,
    lmax: int = 64,
    nlist: int = 1024,
    w_diag: Any = None,
    w_u: Any = None,
    dead_facts: Any = None,
    decoys: Any = None,
    rel_veto: Any = None,
    seed: int = 0,
    nthreads: int = 1,
    variant: str | None = None,
) -> tuple[Bank, BankMaps]:
    """Builds a bank.

    ent_keys (E, d_gate) entity keys (one per entity; every entity must own >= 1 fact);
    fact_ent / fact_rel (F,) each fact's entity and relation; rel_protos (R, d_rel) relation
    prototypes (raw: whitened here with w_diag / w_u exactly as the engine whitens queries);
    keys (A, F, kpf, d) or (F, kpf, d) and vals (A, F, vpf, d) or (F, vpf, d) float32 memory-layer
    rows of A arenas (vpf = kpf or 1). ``index``: "balanced" (two-level IVF), "flat" (one level,
    ``nlist`` lists) or None (every entity scanned). ``dead_facts``: caller fact ids to tombstone.
    v2: ``decoys`` (D, d_rel) raw decoy relation prototypes (whitened like rel_protos; AutoDecoy
    veto) and ``rel_veto`` (R, 4) per-relation (Mondrian) veto table (see :func:`add_decoys`).
    Dimensions must be multiples of 128."""
    ek = np.ascontiguousarray(ent_keys, dtype=np.float32)
    fe = np.asarray(fact_ent, dtype=np.int64).ravel()
    fr = np.asarray(fact_rel, dtype=np.int64).ravel()
    rp = np.ascontiguousarray(rel_protos, dtype=np.float32)
    kk = np.asarray(keys, dtype=np.float32)
    vv = np.asarray(vals, dtype=np.float32)
    if kk.ndim == 3:
        kk = kk[None]
    if vv.ndim == 3:
        vv = vv[None]
    E, dg = ek.shape
    F = fe.size
    R, dr = rp.shape
    A, F2, kpf, d = kk.shape
    if fr.size != F or F2 != F or vv.shape[:2] != (A, F) or vv.shape[3] != d:
        raise ValueError(f"inconsistent shapes: fact_ent {fe.shape}, fact_rel {fr.shape}, keys {kk.shape}, vals {vv.shape}")
    vpf = vv.shape[2]
    if vpf not in (1, kpf):
        raise ValueError(f"vals: {vpf} rows per fact (need 1 or kpf={kpf})")
    for name, dim in (("d", d), ("d_gate", dg), ("d_rel", dr)):
        if dim % 128:
            raise ValueError(f"{name}={dim} is not a multiple of 128")
    if F < 1 or E < 1:
        raise ValueError("need at least one entity and one fact")
    if fe.min() < 0 or fe.max() >= E or fr.min() < 0 or fr.max() >= R:
        raise ValueError("fact_ent / fact_rel out of range")
    cnt0 = np.bincount(fe, minlength=E)
    if (cnt0 == 0).any():
        raise ValueError(f"{int((cnt0 == 0).sum())} entities own no fact (drop them first)")
    if not (np.isfinite(ek).all() and np.isfinite(rp).all() and np.isfinite(kk).all() and np.isfinite(vv).all()):
        raise ValueError("non-finite input rows")
    nl = A if n_layers is None else int(n_layers)
    fmt = {"c6": ENT_C6, "bf16": ENT_BF16}[ent_fmt]
    # entity order (IVF-major)
    ivf: IVF | None = None
    if index == "balanced":
        ivf = build_ivf(ek, n_coarse, lmax, seed)
    elif index == "flat":
        ivf = flat_ivf(ek, nlist, seed)
    elif index is not None:
        raise ValueError(f"index={index!r}: expected 'balanced', 'flat' or None")
    ent_order = ivf.order if ivf is not None else np.arange(E, dtype=np.int64)
    ent_row = np.empty(E, np.int64)
    ent_row[ent_order] = np.arange(E)
    # facts entity-major, then by relation, then by caller id
    erow = ent_row[fe]
    forder = np.lexsort((np.arange(F), fr, erow)).astype(np.int64)
    fact_row = np.empty(F, np.int64)
    fact_row[forder] = np.arange(F)
    fact_ent_e = erow[forder].astype(np.int32)
    fact_off = np.concatenate([[0], np.cumsum(np.bincount(fact_ent_e, minlength=E))]).astype(np.int64)
    # entity rows
    eko = np.ascontiguousarray(ek[ent_order])
    arrays: dict[str, Any] = {}
    if fmt == ENT_C6:
        arrays["ent_codes"], arrays["ent_hs"], arrays["ent_u"], arrays["ent_l1"] = quant_c6_keys(eko, nthreads, variant)
    else:
        arrays["ent_codes"], arrays["ent_u"] = None, None
        arrays["ent_hs"], arrays["ent_l1"] = bf16_rows(eko)
    arrays["ent_fact_off"] = fact_off
    if ivf is not None:
        arrays["c1_codes"], arrays["c1_scale"], arrays["c1_l1"] = quant_u4(ivf.c1, nthreads, variant)
        arrays["c2_codes"], arrays["c2_scale"], arrays["c2_l1"] = quant_u4(ivf.c2, nthreads, variant)
        arrays["c1_off"], arrays["c2_off"] = ivf.c1_off, ivf.c2_off
    # relations
    wd = None if w_diag is None else np.ascontiguousarray(w_diag, dtype=np.float64)
    wu = None if w_u is None else np.ascontiguousarray(np.atleast_2d(w_u), dtype=np.float64)
    if wd is not None and wd.shape != (dr,):
        raise ValueError(f"w_diag: expected ({dr},)")
    if wu is not None and (wu.shape[1] != dr or wu.shape[0] > 64):
        raise ValueError(f"w_u: expected (rank <= 64, {dr})")
    pw = whiten_rows(rp, wd, wu).astype(np.float32)
    rc, rs, rl = quant_u4(pw, nthreads, variant)
    arrays.update(rel_codes=rc, rel_scale=rs, rel_l1=rl, rel_gram=u4_gram(rc, rs, variant), w_diag=wd, w_u=wu)
    arrays["fact_rel"] = fr[forder].astype(np.int32)
    arrays["fact_ent"] = fact_ent_e
    # memory-layer arenas
    kq = quant_c6_keys(np.ascontiguousarray(kk[:, forder]).reshape(A * F * kpf, d), nthreads, variant)
    arrays["key_codes"], arrays["key_hs"], arrays["key_u"], arrays["key_l1"] = kq
    vc, vh, vnz = quant_c6_vals(np.ascontiguousarray(vv[:, forder]).reshape(A * F * vpf, d), nthreads, variant)
    arrays["val_codes"], arrays["val_hs"], arrays["val_nz"], arrays["val_rank"], arrays["val_base"] = compact_values(
        vc, vh, vnz, A
    )
    arrays["dead"] = None if dead_facts is None else dead_bitmap(fact_row[np.asarray(dead_facts, dtype=np.int64)], F)
    geom = {
        "d": d,
        "d_gate": dg,
        "d_rel": dr,
        "n_layers": nl,
        "n_arena": A,
        "kpf": kpf,
        "vpf": vpf,
        "ent_fmt": fmt,
        "n_facts": F,
        "n_ent": E,
        "n_rel": R,
        "n_coarse": 0 if ivf is None else int(ivf.c1.shape[0]),
        "n_fine": 0 if ivf is None else int(ivf.c2.shape[0]),
        "w_rank": 0 if wu is None else int(wu.shape[0]),
        "has_wdiag": int(wd is not None),
        "view_shift": int(view_shift),
    }
    bank = Bank(geom=geom, arrays=arrays)
    bank.validate()
    if decoys is not None or rel_veto is not None:
        add_decoys(bank, decoys, rel_veto, nthreads=nthreads, variant=variant)
    return bank, BankMaps(ent_order=ent_order, ent_row=ent_row, fact_order=forder, fact_row=fact_row, ivf=ivf)


def add_decoys(
    bank: Bank,
    decoys: Any = None,
    rel_veto: Any = None,
    *,
    nthreads: int = 1,
    variant: str | None = None,
) -> Bank:
    """v2: installs decoy relation prototypes and / or the per-relation veto table in a bank (in
    place; returns it). ``decoys`` (D, d_rel) raw prototypes are whitened with the bank's w_diag /
    w_u exactly as the engine whitens queries and the stored prototypes, then packed as unit 4-bit
    rows. ``rel_veto`` (n_rel, 4) float32 columns (floor, cb_margin, dec_margin, res_max); -inf (or
    res_max >= 1) switches an entry off; NaN is refused. ``None`` removes the respective part."""
    g, a = bank.geom, bank.arrays
    dr = int(g["d_rel"])
    if decoys is None:
        a["dec_codes"] = a["dec_scale"] = a["dec_l1"] = None
        g["n_dec"] = 0
    else:
        dx = np.ascontiguousarray(np.atleast_2d(decoys), dtype=np.float32)
        if dx.shape[1] != dr or not 0 < dx.shape[0] <= 65536:
            raise ValueError(f"decoys: expected (1..65536, {dr}), got {dx.shape}")
        dw = whiten_rows(dx, a.get("w_diag"), a.get("w_u")).astype(np.float32)
        a["dec_codes"], a["dec_scale"], a["dec_l1"] = quant_u4(dw, nthreads, variant)
        g["n_dec"] = int(dx.shape[0])
    if rel_veto is None:
        a["rel_veto"] = None
        g["has_rel_veto"] = 0
    else:
        t = np.ascontiguousarray(rel_veto, dtype=np.float32)
        if t.shape != (int(g["n_rel"]), 4) or np.isnan(t).any():
            raise ValueError(f"rel_veto: expected ({g['n_rel']}, 4) without NaN, got {t.shape}")
        a["rel_veto"] = t
        g["has_rel_veto"] = 1
    bank.validate()
    return bank
