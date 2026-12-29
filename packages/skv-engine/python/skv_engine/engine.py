"""skv-engine Python API (ctypes, zero-copy NumPy).

* :class:`Bank` -- geometry + every engine array in RAM (NumPy, referenced, never copied);
* :class:`Engine` -- an engine over a bank, or a mapped v2 shard (:meth:`Engine.open`);
* :class:`Session` -- one conversation's routing state (top-k entities, turn resets);
* :class:`Params` -- the operating point (thresholds, routing / relation / read modes, probes).

Threading: any number of sessions may call :meth:`Engine.step` concurrently on one engine (the
GIL is released inside the C call); tombstones and appends are safe during lookups. Creating the
append tier, changing presets and closing the engine must not overlap with lookups.
"""

from __future__ import annotations

import ctypes as ct
import threading
import weakref
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _lib as L

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]
U16 = npt.NDArray[np.uint16]

OK, EINVAL, ENOMEM, ERANGE, EFULL, EIO, EFORMAT, ECHECKSUM, EVERSION, ESTATE = (
    0,
    -1,
    -2,
    -3,
    -4,
    -5,
    -6,
    -7,
    -8,
    -9,
)
TOPK_TAU, SIC = 0, 1
ROUTE_THRESH, ROUTE_TOPK = 0, 1
REL_OFF, REL_INSTANT, REL_ARGMAX = 0, 1, 2
ENT_C6, ENT_BF16 = 0, 1
GATE, KV = 1, 2
MAX_ROUTE = 8
PRESETS = {"fast": 0, "balanced": 1, "strict": 2, "exact": 3}
# v2: relation-veto flags (Params.veto_flags), stats rel_veto bits, veto-table columns, allow modes
VETO_DECOY, VETO_MONDRIAN, VETO_SHADOW = 1, 2, 4
RV_FLOOR, RV_MARGIN, RV_RESID, RV_NONFINITE, RV_DECOY, RV_M_FLOOR, RV_M_MARGIN, RV_M_RESID = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
)
VT_FLOOR, VT_CB_MARGIN, VT_DEC_MARGIN, VT_RES_MAX, VT_COLS = 0, 1, 2, 3, 4
ALLOW_ALL, ALLOW_FILTER, ALLOW_ONLY = 0, 1, 2

ARRAY_DTYPES: dict[str, Any] = {
    "ent_codes": np.uint8,
    "ent_hs": np.uint16,
    "ent_u": np.float32,
    "ent_l1": np.float32,
    "ent_fact_off": np.int64,
    "c1_codes": np.uint8,
    "c1_scale": np.float32,
    "c1_l1": np.float32,
    "c1_off": np.int32,
    "c2_codes": np.uint8,
    "c2_scale": np.float32,
    "c2_l1": np.float32,
    "c2_off": np.int64,
    "rel_codes": np.uint8,
    "rel_scale": np.float32,
    "rel_l1": np.float32,
    "rel_gram": np.float64,
    "w_diag": np.float64,
    "w_u": np.float64,
    "fact_rel": np.int32,
    "fact_ent": np.int32,
    "key_codes": np.uint8,
    "key_hs": np.uint16,
    "key_u": np.float32,
    "key_l1": np.float32,
    "val_codes": np.uint8,
    "val_hs": np.uint16,
    "val_nz": np.uint64,
    "val_rank": np.int64,
    "val_base": np.int64,
    "dead": np.uint64,
    "dec_codes": np.uint8,
    "dec_scale": np.float32,
    "dec_l1": np.float32,
    "rel_veto": np.float32,
}


class SkvError(RuntimeError):
    """A C call returned an SKV_E* code (``.code``)."""

    def __init__(self, code: int, what: str, message: str) -> None:
        super().__init__(f"skv-engine {what}: {message} ({code})")
        self.code = code


def _check(lib: ct.CDLL, rc: int, what: str) -> int:
    if rc < 0:
        raise SkvError(int(rc), what, lib.skv_strerror(int(rc)).decode())
    return int(rc)


def _f32(x: Any, shape: tuple[int, ...], name: str) -> F32:
    """C-contiguous float32 view (copy only if needed) with an exact element count check."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.size != int(np.prod(shape)):
        raise ValueError(f"{name}: expected {shape} ({int(np.prod(shape))} values), got shape {a.shape}")
    return a


def _ptr(a: np.ndarray | None) -> int | None:
    return None if a is None else int(a.ctypes.data)


# ----------------------------------------------------------------------------- params
@dataclass
class Params:
    """Operating point of a lookup (mirrors ``skv_params``; defaults = ``skv_params_init``)."""

    mode: int = SIC
    k: int = 3
    tau: float = 0.40
    tau_e: float = 0.53
    route: int = ROUTE_TOPK
    route_latest: int = 1
    tau_c1: float = -3.0
    nprobe1: int = 0
    nprobe2: int = 0
    rel_mode: int = REL_ARGMAX
    tau_r: float = 0.50
    tau_ood: float = 0.50
    rel_margin: float = 0.0
    res_max: float = 1.0
    res_m: int = 4
    gated: int = 1
    accumulate: int = 0
    ent_margin: float = 0.0  # v2 U1 gate: top-1 - top-2 entity margin (<= 0: off)
    veto_flags: int = 0  # v2: VETO_DECOY | VETO_MONDRIAN | VETO_SHADOW (ARGMAX)
    dec_margin: float = 0.0  # v2: s1 - best decoy >= dec_margin (without a Mondrian table)

    def to_c(self) -> L.Params:
        return L.Params(**{f.name: getattr(self, f.name) for f in fields(self)})

    def replace(self, **kw: Any) -> Params:
        return replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class StepResult:
    delta: F32  # (nl, d) memory delta per layer
    rows: I64  # (nl, k) fired rows f*kpf+j in firing order, -1 padded
    weights: F64  # (nl, k) their exact scores
    n_fired: I32  # (nl,)
    stats: dict[str, Any] = field(default_factory=dict)

    def fired_facts(self, kpf: int) -> list[list[int]]:
        return [[int(r) // kpf for r in self.rows[li, : self.n_fired[li]]] for li in range(self.rows.shape[0])]


# ----------------------------------------------------------------------------- bank
@dataclass
class Bank:
    """Geometry (``skv_geom`` field names) + every engine array (``skv_arrays`` names, NumPy,
    C-contiguous). Optional arrays (bf16 entity codes, IVF, whitener, dead bitmap) may be None."""

    geom: dict[str, int]
    arrays: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.geom.setdefault("n_dec", 0)
        self.geom.setdefault("has_rel_veto", 0)
        for n, a in self.arrays.items():
            if n not in ARRAY_DTYPES:
                raise KeyError(f"unknown array {n!r}")
            if a is None:
                continue
            if not isinstance(a, np.ndarray) or a.dtype != np.dtype(ARRAY_DTYPES[n]) or not a.flags["C_CONTIGUOUS"]:
                raise TypeError(f"{n}: need C-contiguous {np.dtype(ARRAY_DTYPES[n])}, got {getattr(a, 'dtype', type(a))}")
        missing = [n for n in L.Geom._fields_ if n[0] not in self.geom]
        if missing:
            raise KeyError(f"geometry misses {[m[0] for m in missing]}")

    def nbytes(self) -> dict[str, int]:
        return {n: int(a.nbytes) for n, a in self.arrays.items() if a is not None}


# ----------------------------------------------------------------------------- session
class Session:
    """Routing state of one conversation. Not thread-safe by itself: one thread per session."""

    def __init__(self, engine: Engine, top_k: int = 1) -> None:
        self.engine = engine
        self._lib = engine.lib
        self.ptr: int | None = self._lib.skv_session_new(engine.ptr)
        if not self.ptr:
            raise MemoryError("skv_session_new")
        engine._sessions.add(self)
        self.top_k = top_k

    @property
    def top_k(self) -> int:
        return int(self._lib.skv_session_get_top_k_entities(self.ptr))

    @top_k.setter
    def top_k(self, k: int) -> None:
        _check(self._lib, self._lib.skv_session_set_top_k_entities(self.ptr, int(k)), "set_top_k_entities")

    def reset(self) -> None:
        """Forget everything (a new conversation)."""
        self._lib.skv_session_reset(self.ptr)

    def reset_turn(self) -> None:
        """A new user turn: routes / open entities are dropped, the turn counter advances."""
        self._lib.skv_session_reset_turn(self.ptr)

    def begin_turn(self, carry_if_empty: bool = False) -> None:
        """A new user turn; with ``carry_if_empty`` the previous turn's routes are read while the
        new turn has not routed any entity yet (anaphora carry-over, TOPK routing only)."""
        _check(self._lib, self._lib.skv_session_begin_turn(self.ptr, int(bool(carry_if_empty))), "begin_turn")

    def get_top_entities(self, k: int = MAX_ROUTE) -> list[int]:
        """Effective routed entity ids (this turn's, else the carried ones), best first."""
        ids = np.empty(max(k, 1), np.int64)
        n = _check(self._lib, self._lib.skv_session_get_top_entities(self.ptr, ids.ctypes.data, int(k)), "top_entities")
        return [int(x) for x in ids[:n]]

    def top_entities(self, k: int = MAX_ROUTE) -> tuple[list[tuple[int, float]], bool]:
        """Effective routes with scores and whether they are carried over from a previous turn."""
        ids = np.empty(max(k, 1), np.int64)
        sc = np.empty(max(k, 1), np.float64)
        car = ct.c_int32()
        n = _check(
            self._lib,
            self._lib.skv_session_top_entities(self.ptr, ids.ctypes.data, sc.ctypes.data, int(k), ct.byref(car)),
            "top_entities",
        )
        return [(int(ids[i]), float(sc[i])) for i in range(n)], bool(car.value)

    def allow(self, ids: Any | None, mode: int = ALLOW_FILTER) -> None:
        """Allowed-entity set (any order, duplicates ignored); ``None`` / ALLOW_ALL removes it."""
        if ids is None or mode == ALLOW_ALL:
            _check(self._lib, self._lib.skv_session_allow(self.ptr, None, -1, ALLOW_ALL), "allow")
            return
        a = np.ascontiguousarray(ids, dtype=np.int64).ravel()
        _check(self._lib, self._lib.skv_session_allow(self.ptr, a.ctypes.data if a.size else None, a.size, int(mode)), "allow")

    def allow_bitmap(self, bits: Any, nbits: int, mode: int = ALLOW_FILTER) -> None:
        """Allowed-entity set from a uint64 bitmap (bit e%64 of word e/64)."""
        b = np.ascontiguousarray(bits, dtype=np.uint64).ravel()
        if b.size * 64 < nbits:
            raise ValueError("bits: too few words for nbits")
        _check(
            self._lib,
            self._lib.skv_session_allow_bitmap(self.ptr, b.ctypes.data if b.size else None, int(nbits), int(mode)),
            "allow_bitmap",
        )

    def allowed(self) -> I64 | None:
        """The allowed set (sorted), or None without a filter."""
        n = int(self._lib.skv_session_allowed(self.ptr, None, 0))
        if n < 0:
            return None
        ids = np.empty(max(n, 1), np.int64)
        self._lib.skv_session_allowed(self.ptr, ids.ctypes.data, n)
        return ids[:n]

    def rebind(self, engine: Engine, ent_map: Any | None = None) -> None:
        """Moves this session to another engine (e.g. a compacted shard), remapping routes,
        carried routes, the open set and the allowed set through ``ent_map[old] = new or -1``."""
        m = None if ent_map is None else np.ascontiguousarray(ent_map, dtype=np.int64)
        _check(
            self._lib,
            self._lib.skv_session_rebind(self.ptr, engine.ptr, _ptr(m), 0 if m is None else m.size),
            "rebind",
        )
        self.engine._sessions.discard(self)
        self.engine = engine
        engine._sessions.add(self)

    def routes(self) -> list[tuple[int, float]]:
        ents = np.empty(MAX_ROUTE, np.int64)
        sc = np.empty(MAX_ROUTE, np.float64)
        n = _check(self._lib, self._lib.skv_session_routes(self.ptr, ents.ctypes.data, sc.ctypes.data, MAX_ROUTE), "routes")
        return [(int(ents[i]), float(sc[i])) for i in range(n)]

    def route(self) -> tuple[int, float]:
        s = ct.c_double()
        e = int(self._lib.skv_session_route(self.ptr, ct.byref(s)))
        return e, float(s.value)

    def open_set(self) -> I64:
        """THRESH routing: the open entities, in opening order."""
        n = _check(self._lib, int(self._lib.skv_session_open(self.ptr, None, 0)), "open")
        ids = np.empty(max(n, 1), np.int64)
        self._lib.skv_session_open(self.ptr, ids.ctypes.data, n)
        return ids[:n]

    @property
    def turn(self) -> int:
        return int(self._lib.skv_session_turn(self.ptr))

    @property
    def tokens(self) -> int:
        return int(self._lib.skv_session_tokens(self.ptr))

    def step(self, params: Params, q_ent: Any, q_rel: Any, q_mid: Any, **kw: Any) -> StepResult:
        return self.engine.step(self, params, q_ent, q_rel, q_mid, **kw)

    def close(self) -> None:
        if self.ptr:
            self._lib.skv_session_free(self.ptr)
            self.ptr = None

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- engine
class Engine:
    """An skv-engine over a :class:`Bank` (zero-copy) or a mapped shard file."""

    def __init__(self, lib: ct.CDLL, ptr: int, keep: Any = None, info: dict[str, int] | None = None) -> None:
        self.lib = lib
        self.ptr: int | None = ptr
        self._keep = keep  # the bank whose arrays the C engine points into
        self._sessions: weakref.WeakSet[Session] = weakref.WeakSet()
        self.info = info or {}
        g = L.Geom()
        _check(lib, lib.skv_geometry(ptr, ct.byref(g)), "geometry")
        self.geom: dict[str, int] = {f[0]: int(getattr(g, f[0])) for f in L.Geom._fields_}

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_bank(cls, bank: Bank, variant: str | None = None) -> Engine:
        lib = L.load(variant)
        bank.validate()
        g = L.Geom(**{f[0]: int(bank.geom[f[0]]) for f in L.Geom._fields_})
        a = L.Arrays(**{n: _ptr(bank.arrays.get(n)) for n in L.ARRAY_FIELDS})
        err = ct.c_int()
        ptr = lib.skv_new(ct.byref(g), ct.byref(a), ct.byref(err))
        if not ptr:
            raise SkvError(err.value, "new", lib.skv_strerror(err.value).decode())
        return cls(lib, ptr, keep=bank)

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        verify: bool = False,
        willneed: bool = False,
        kv_random: bool = False,
        populate: bool = False,
        nthreads: int = 1,
        variant: str | None = None,
    ) -> Engine:
        """Maps a v2 shard. ``verify`` checks every section checksum (reads the whole file)."""
        lib = L.load(variant)
        o = L.OpenOpts(int(willneed), int(kv_random), int(populate), int(verify), int(nthreads))
        inf = L.Info()
        err = ct.c_int()
        ptr = lib.skv_open(str(path).encode(), ct.byref(o), ct.byref(inf), ct.byref(err))
        if not ptr:
            raise SkvError(err.value, f"open({path})", lib.skv_strerror(err.value).decode())
        return cls(lib, ptr, info={f[0]: int(getattr(inf, f[0])) for f in L.Info._fields_})

    def close(self) -> None:
        if self.ptr:
            for s in list(self._sessions):
                s.close()
            if not getattr(self, "_live_owned", False):
                self.lib.skv_free(self.ptr)
            self.ptr = None

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- facts
    @property
    def variant(self) -> str:
        return str(getattr(self.lib, "_skv_variant", "?"))

    @property
    def is_shard(self) -> bool:
        return bool(self.lib.skv_is_shard(self.ptr))

    def save(self, path: str | Path) -> None:
        """Atomic v2 shard (tmp file + fsync + rename). Not allowed once facts were appended."""
        _check(self.lib, self.lib.skv_save(self.ptr, str(path).encode()), "save")

    def verify(self, nthreads: int = 1) -> None:
        """Re-checks every section checksum of a mapped shard (raises on corruption)."""
        _check(self.lib, self.lib.skv_verify(self.ptr, nthreads), "verify")

    def counts(self) -> dict[str, int]:
        nf, ne, nd = ct.c_int64(), ct.c_int64(), ct.c_int64()
        _check(self.lib, self.lib.skv_counts(self.ptr, ct.byref(nf), ct.byref(ne), ct.byref(nd)), "counts")
        return {"n_facts": nf.value, "n_ent": ne.value, "n_dead": nd.value}

    def fact_info(self, f: int) -> tuple[int, int]:
        ent, rel = ct.c_int64(), ct.c_int32()
        _check(self.lib, self.lib.skv_fact_info(self.ptr, int(f), ct.byref(ent), ct.byref(rel)), "fact_info")
        return ent.value, rel.value

    def tombstone(self, f: int) -> None:
        _check(self.lib, self.lib.skv_tombstone_fact(self.ptr, int(f)), "tombstone")

    def restore(self, f: int) -> None:
        _check(self.lib, self.lib.skv_restore_fact(self.ptr, int(f)), "restore")

    def is_dead(self, f: int) -> bool:
        return bool(_check(self.lib, self.lib.skv_is_dead(self.ptr, int(f)), "is_dead"))

    def reserve_append(self, max_facts: int, max_entities: int = 0) -> None:
        """Creates the append tier (once, before concurrent use)."""
        _check(self.lib, self.lib.skv_reserve_append(self.ptr, int(max_facts), int(max_entities)), "reserve_append")

    def append_entity(self, key: Any) -> int:
        k = _f32(key, (self.geom["d_gate"],), "key")
        return _check(self.lib, int(self.lib.skv_append_entity(self.ptr, k.ctypes.data)), "append_entity")

    def append_fact(self, entity: int, rel: int, keys: Any, vals: Any) -> int:
        """keys (n_layers, kpf, d) and vals (n_layers, vpf, d) float32; returns the fact id."""
        g = self.geom
        k = _f32(keys, (g["n_layers"], g["kpf"], g["d"]), "keys")
        v = _f32(vals, (g["n_layers"], g["vpf"], g["d"]), "vals")
        return _check(
            self.lib,
            int(self.lib.skv_append_fact(self.ptr, int(entity), int(rel), k.ctypes.data, v.ctypes.data)),
            "append_fact",
        )

    # ---------------------------------------------------------------- presets / params
    def get_preset(self, name: str | int) -> dict[str, Any]:
        p = L.Preset()
        _check(self.lib, self.lib.skv_get_preset(self.ptr, PRESETS.get(str(name), name), ct.byref(p)), "get_preset")
        return {"nprobe1": p.nprobe1, "nprobe2": p.nprobe2, "target": p.target, "recall": p.recall}

    def set_preset(self, name: str | int, nprobe1: int, nprobe2: int, target: float = 0.0, recall: float = -1.0) -> None:
        p = L.Preset(int(nprobe1), int(nprobe2), float(target), float(recall))
        _check(self.lib, self.lib.skv_set_preset(self.ptr, PRESETS.get(str(name), name), ct.byref(p)), "set_preset")

    def presets(self) -> dict[str, dict[str, Any]]:
        return {n: self.get_preset(n) for n in PRESETS}

    def params(self, preset: str | None = None, **overrides: Any) -> Params:
        """Default params (``skv_params_init``), probes from a preset (uncalibrated = exhaustive)."""
        c = L.Params()
        self.lib.skv_params_init(ct.byref(c))
        if preset is not None:
            _check(self.lib, self.lib.skv_params_use_preset(self.ptr, PRESETS[preset], ct.byref(c)), "params_use_preset")
        p = Params(**{f[0]: getattr(c, f[0]) for f in L.Params._fields_})
        return p.replace(**overrides) if overrides else p

    # ---------------------------------------------------------------- sessions / lookups
    def session(self, top_k: int = 1) -> Session:
        return Session(self, top_k)

    def step(
        self,
        sess: Session,
        p: Params,
        q_ent: Any | None,
        q_rel: Any | None,
        q_mid: Any,
        *,
        layer0: int = 0,
        nthreads: int = 1,
        out: F32 | None = None,
    ) -> StepResult:
        """One token: q_ent (d_gate,) or None, q_rel (d_rel,) or None, q_mid (nl, d) for layers
        layer0 .. layer0+nl-1. ``out`` (nl, d) float32 C-contiguous receives the delta in place."""
        g = self.geom
        qm = np.ascontiguousarray(q_mid, dtype=np.float32)
        if qm.ndim == 1:
            qm = qm.reshape(1, -1)
        nl = qm.shape[0]
        qm = _f32(qm, (nl, g["d"]), "q_mid")
        qe = None if q_ent is None else _f32(q_ent, (g["d_gate"],), "q_ent")
        qr = None if q_rel is None else _f32(q_rel, (g["d_rel"],), "q_rel")
        if out is None:
            delta = np.empty((nl, g["d"]), np.float32)
        else:
            if out.dtype != np.float32 or not out.flags["C_CONTIGUOUS"] or out.size != nl * g["d"] or not out.flags["WRITEABLE"]:
                raise ValueError(f"out: need a writeable C-contiguous float32 array of {nl * g['d']} values")
            delta = out
        rows = np.full((nl, p.k), -1, np.int64)
        w = np.zeros((nl, p.k), np.float64)
        nf = np.zeros(nl, np.int32)
        st = L.Stats()
        pc = p.to_c()
        _check(
            self.lib,
            self.lib.skv_step(
                self.ptr,
                sess.ptr,
                ct.byref(pc),
                _ptr(qe),
                _ptr(qr),
                qm.ctypes.data,
                layer0,
                nl,
                delta.ctypes.data,
                rows.ctypes.data,
                w.ctypes.data,
                nf.ctypes.data,
                ct.byref(st),
                nthreads,
            ),
            "step",
        )
        return StepResult(delta.reshape(nl, g["d"]), rows, w, nf, {n: getattr(st, n) for n in L.STAT_NAMES})

    def route_batch(self, p: Params, q_ent: Any, k: int = 1, nthreads: int = 1) -> tuple[I64, F64, I64]:
        """Independent routing of n queries (fresh state each, latest mode): (ents, scores) (n, k)
        best first (-1 / -inf padded) and entity rows scanned per query."""
        qe = np.ascontiguousarray(q_ent, dtype=np.float32)
        n = qe.shape[0] if qe.ndim == 2 else 1
        qe = _f32(qe, (n, self.geom["d_gate"]), "q_ent")
        ents = np.empty((n, k), np.int64)
        sc = np.empty((n, k), np.float64)
        scanned = np.empty(n, np.int64)
        pc = p.to_c()
        _check(
            self.lib,
            self.lib.skv_route_batch(
                self.ptr, ct.byref(pc), n, qe.ctypes.data, k, ents.ctypes.data, sc.ctypes.data, scanned.ctypes.data, nthreads
            ),
            "route_batch",
        )
        return ents, sc, scanned

    def bench_tokens(
        self,
        p: Params,
        q_ent: Any | None,
        q_rel: Any | None,
        q_mid: Any,
        reset: Any,
        timed: Any,
        *,
        flush_bytes: int = 256 << 20,
        n_warm: int = 8,
        top_k: int = 1,
        nthreads: int = 1,
        keep_delta: bool = False,
        layer0: int = 0,
    ) -> dict[str, Any]:
        """Token stream timed in C (see ``skv_bench_tokens``): reset[i] 1 = new session, 2 = new
        turn, 3 = new turn with carry-over; ns[i] = step wall clock (-1 untimed)."""
        g = self.geom
        qm = np.ascontiguousarray(q_mid, dtype=np.float32)
        ntok, nl = qm.shape[0], qm.shape[1]
        qm = _f32(qm, (ntok, nl, g["d"]), "q_mid")
        qe = None if q_ent is None else _f32(q_ent, (ntok, g["d_gate"]), "q_ent")
        qr = None if q_rel is None else _f32(q_rel, (ntok, g["d_rel"]), "q_rel")
        rs = np.ascontiguousarray(reset, dtype=np.int32)
        tm = np.ascontiguousarray(timed, dtype=np.int32)
        if rs.size != ntok or tm.size != ntok:
            raise ValueError("reset / timed: one entry per token")
        ns = np.empty(ntok, np.int64)
        nf = np.zeros((ntok, nl), np.int32)
        rows = np.full((ntok, nl, p.k), -1, np.int64)
        w = np.zeros((ntok, nl, p.k), np.float64)
        delta = np.empty((ntok, nl, g["d"]), np.float32) if keep_delta else None
        st = (L.Stats * ntok)()
        pc = p.to_c()
        _check(
            self.lib,
            self.lib.skv_bench_tokens(
                self.ptr,
                ct.byref(pc),
                ntok,
                _ptr(qe),
                _ptr(qr),
                qm.ctypes.data,
                layer0,
                nl,
                rs.ctypes.data,
                tm.ctypes.data,
                int(flush_bytes),
                int(n_warm),
                int(top_k),
                int(nthreads),
                ns.ctypes.data,
                nf.ctypes.data,
                rows.ctypes.data,
                w.ctypes.data,
                _ptr(delta),
                ct.addressof(st),
            ),
            "bench_tokens",
        )
        stats = {n: np.array([getattr(st[i], n) for i in range(ntok)]) for n in L.STAT_NAMES}
        return {"ns": ns, "n_fired": nf, "rows": rows, "w": w, "delta": delta, "stats": stats}

    # ---------------------------------------------------------------- shard memory
    def prefault(self, which: int = GATE | KV, nthreads: int = 1) -> int:
        return _check(self.lib, int(self.lib.skv_prefault(self.ptr, which, nthreads)), "prefault")

    def evict(self, which: int = KV, mode: int = 1) -> None:
        _check(self.lib, self.lib.skv_evict(self.ptr, which, mode), "evict")

    def resident(self, which: int = GATE | KV) -> int:
        return _check(self.lib, int(self.lib.skv_resident(self.ptr, which)), "resident")

    # ---------------------------------------------------------------- helpers
    def whiten(self, q_rel: Any) -> F64:
        q = _f32(q_rel, (self.geom["d_rel"],), "q_rel")
        w = np.empty(self.geom["d_rel"], np.float64)
        _check(self.lib, self.lib.skv_whiten(self.ptr, q.ctypes.data, w.ctypes.data), "whiten")
        return w

    def relation_check(self, sess: Session, p: Params, q_rel: Any) -> dict[str, Any]:
        """Stage 2 alone (veto calibration): the relation gate of ``p`` for ``q_rel`` -> stats
        (``rel_open`` = open relations, -1 gate off; rel_* / dec_* fields)."""
        q = _f32(q_rel, (self.geom["d_rel"],), "q_rel")
        st = L.Stats()
        pc = p.to_c()
        _check(
            self.lib, self.lib.skv_relation_check(self.ptr, sess.ptr, ct.byref(pc), q.ctypes.data, ct.byref(st)), "relation_check"
        )
        return {n: getattr(st, n) for n in L.STAT_NAMES}

    def entity_live(self, en: int) -> int:
        """Live (not tombstoned) facts of an entity; 0 = never routed."""
        return _check(self.lib, int(self.lib.skv_entity_live(self.ptr, int(en))), "entity_live")

    def compact(
        self,
        dst: str | Path,
        *,
        verify_dst: bool = True,
        compare_rows: bool = True,
        nthreads: int = 1,
    ) -> tuple[dict[str, int], I64, I64]:
        """Writes a compacted shard (no tombstoned facts, no entities without a live fact; every
        surviving row byte for byte) atomically at ``dst``. Returns (info, fact_map, ent_map):
        new id or -1 per old id."""
        o = L.CompactOpts(0, int(verify_dst), int(compare_rows), int(nthreads))
        inf = L.CompactInfo()
        fm = np.empty(self.geom["n_facts"], np.int64)
        em = np.empty(self.geom["n_ent"], np.int64)
        _check(
            self.lib,
            self.lib.skv_compact(self.ptr, str(dst).encode(), ct.byref(o), ct.byref(inf), fm.ctypes.data, em.ctypes.data),
            "compact",
        )
        return {n: int(getattr(inf, n)) for n in L.COMPACT_INFO_NAMES}, fm, em

    def view_fact(self, layer: int, f: int) -> int:
        return int(self.lib.skv_view_fact(self.ptr, layer, f))

    def view_map(self) -> I64:
        """(n_layers, n_facts): the arena fact layer l reads for fact f."""
        nf, nl = self.geom["n_facts"], self.geom["n_layers"]
        na, sh = self.geom["n_arena"], self.geom["view_shift"]
        f = np.arange(nf, dtype=np.int64)
        return np.stack([(f + ((layer // na) * sh) % nf) % nf for layer in range(nl)])


# ----------------------------------------------------------------------------- module helpers
def compact_shard(
    src: str | Path,
    dst: str | Path,
    *,
    verify_src: bool = True,
    verify_dst: bool = True,
    compare_rows: bool = True,
    nthreads: int = 1,
    variant: str | None = None,
) -> tuple[dict[str, int], I64, I64]:
    """``skv_compact_shard_ex``: opens ``src`` (checksums verified), writes the compacted shard
    at ``dst`` (atomic; may equal ``src``). Returns (info, fact_map, ent_map)."""
    lib = L.load(variant)
    o = L.OpenOpts(0, 0, 0, 0, 1)
    inf0 = L.Info()
    err = ct.c_int()
    ptr = lib.skv_open(str(src).encode(), ct.byref(o), ct.byref(inf0), ct.byref(err))
    if not ptr:
        raise SkvError(err.value, f"open({src})", lib.skv_strerror(err.value).decode())
    g = L.Geom()
    lib.skv_geometry(ptr, ct.byref(g))
    lib.skv_free(ptr)
    fm = np.empty(int(g.n_facts), np.int64)
    em = np.empty(int(g.n_ent), np.int64)
    co = L.CompactOpts(int(verify_src), int(verify_dst), int(compare_rows), int(nthreads))
    inf = L.CompactInfo()
    rc = lib.skv_compact_shard_ex(
        str(src).encode(), str(dst).encode(), ct.byref(co), ct.byref(inf), fm.ctypes.data, em.ctypes.data
    )
    _check(lib, rc, "compact_shard")
    return {n: int(getattr(inf, n)) for n in L.COMPACT_INFO_NAMES}, fm, em


class Live:
    """Lock-free live engine handle (``skv_live``): readers pin the current engine per step,
    :meth:`swap` publishes a new one and frees the old one once no reader pins it. The handle
    OWNS every engine given to it (do not close them yourself; sessions of a swapped-out engine
    must be rebound or closed before the swap)."""

    def __init__(self, engine: Engine, max_readers: int = 64) -> None:
        self.lib = engine.lib
        err = ct.c_int()
        self.ptr: int | None = self.lib.skv_live_new(engine.ptr, int(max_readers), ct.byref(err))
        if not self.ptr:
            raise SkvError(err.value, "live_new", self.lib.skv_strerror(err.value).decode())
        engine._live_owned = True  # type: ignore[attr-defined]
        self._engines: dict[int, Engine] = {int(engine.ptr or 0): engine}
        self._lock = threading.Lock()

    def slot(self) -> int:
        return _check(self.lib, int(self.lib.skv_live_slot(self.ptr)), "live_slot")

    def unslot(self, slot: int) -> None:
        self.lib.skv_live_unslot(self.ptr, int(slot))

    def acquire(self, slot: int) -> tuple[Engine, int]:
        g = ct.c_int64()
        p = self.lib.skv_live_acquire(self.ptr, int(slot), ct.byref(g))
        if not p:
            raise SkvError(EINVAL, "live_acquire", "bad slot")
        with self._lock:
            return self._engines[int(p)], int(g.value)

    def release(self, slot: int) -> None:
        self.lib.skv_live_release(self.ptr, int(slot))

    def swap(self, engine: Engine) -> int:
        g = ct.c_int64()
        with self._lock:
            old = {k: v for k, v in self._engines.items()}
            self._engines[int(engine.ptr or 0)] = engine
        engine._live_owned = True  # type: ignore[attr-defined]
        rc = self.lib.skv_live_swap(self.ptr, engine.ptr, ct.byref(g))
        if rc < 0:
            with self._lock:
                self._engines = old
            engine._live_owned = False  # type: ignore[attr-defined]
            _check(self.lib, rc, "live_swap")
        with self._lock:
            for k, e in old.items():
                if k != int(engine.ptr or 0):
                    e.ptr = None  # freed by skv_live_swap
                    del self._engines[k]
        return int(g.value)

    @property
    def gen(self) -> int:
        return int(self.lib.skv_live_gen(self.ptr))

    def close(self) -> None:
        if self.ptr:
            for e in self._engines.values():
                for s in list(e._sessions):
                    s.close()
                e.ptr = None
            self.lib.skv_live_free(self.ptr)
            self.ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def version(variant: str | None = None) -> str:
    return str(L.load(variant).skv_version().decode())


def build_info(variant: str | None = None) -> str:
    return str(L.load(variant).skv_build_info().decode())


def xxh64(data: bytes | np.ndarray, seed: int = 0) -> int:
    lib = L.load()
    if isinstance(data, np.ndarray):
        a = np.ascontiguousarray(data)
        return int(lib.skv_xxh64(a.ctypes.data, a.nbytes, seed))
    buf = ct.create_string_buffer(bytes(data), len(data))
    return int(lib.skv_xxh64(buf, len(data), seed))


def sic_mad(
    q: Any,
    kind: Any,
    idx: Any,
    *,
    mask: Any = None,
    kcodes: Any = None,
    khs: Any = None,
    ku: Any = None,
    frow: Any = None,
    vkind: int = 0,
    vcodes: Any = None,
    vhs: Any = None,
    vnz: Any = None,
    vf: Any = None,
    tau: float = 0.0,
    kappa: float = 0.0,
    n_steps: int = 3,
    nthreads: int = 1,
    variant: str | None = None,
) -> tuple[I64, F64, F64, F32]:
    """27b / 21c's trained SIC read with the MAD threshold over M candidate key rows (see
    ``skv_sic_mad`` in skv_engine.h): (rows (nq, n_steps), weights, first-step best score, delta)."""
    lib = L.load(variant)
    q = np.ascontiguousarray(q, dtype=np.float32)
    if q.ndim == 1:
        q = q[None]
    nq, d = q.shape
    kind_a = np.ascontiguousarray(kind, dtype=np.uint8)
    m = int(kind_a.shape[0])
    conv = {
        "mask": (mask, np.uint8),
        "idx": (idx, np.int64),
        "kcodes": (kcodes, np.uint8),
        "khs": (khs, np.uint16),
        "ku": (ku, np.float32),
        "frow": (frow, np.float32),
        "vcodes": (vcodes, np.uint8),
        "vhs": (vhs, np.uint16),
        "vnz": (vnz, np.uint8),
        "vf": (vf, np.float32),
    }
    arr = {n: (None if x is None else np.ascontiguousarray(x, dtype=dt)) for n, (x, dt) in conv.items()}
    rows = np.empty((nq, n_steps), np.int64)
    wts = np.empty((nq, n_steps), np.float64)
    s1 = np.empty(nq, np.float64)
    delta = np.empty((nq, d), np.float32)
    rc = lib.skv_sic_mad(
        nq,
        d,
        m,
        q.ctypes.data,
        _ptr(arr["mask"]),
        kind_a.ctypes.data,
        _ptr(arr["idx"]),
        _ptr(arr["kcodes"]),
        _ptr(arr["khs"]),
        _ptr(arr["ku"]),
        _ptr(arr["frow"]),
        int(vkind),
        _ptr(arr["vcodes"]),
        _ptr(arr["vhs"]),
        _ptr(arr["vnz"]),
        _ptr(arr["vf"]),
        float(tau),
        float(kappa),
        int(n_steps),
        int(nthreads),
        rows.ctypes.data,
        wts.ctypes.data,
        s1.ctypes.data,
        delta.ctypes.data,
    )
    _check(lib, rc, "sic_mad")
    return rows, wts, s1, delta
