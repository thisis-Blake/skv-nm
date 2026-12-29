"""Shared fixtures: small synthetic banks and token streams aimed at stored facts."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

try:  # the installed package if there is one, else the source tree
    import skv_engine  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import skv_engine as skv  # noqa: E402

VARIANTS = skv.supported_variants()


def unit(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


@dataclass
class World:
    ek: np.ndarray
    fe: np.ndarray
    fr: np.ndarray
    rp: np.ndarray
    keys: np.ndarray
    vals: np.ndarray
    bank: skv.Bank
    maps: skv.BankMaps
    n_layers: int
    extra: dict[str, Any] = field(default_factory=dict)


def make_world(
    seed: int = 0,
    E: int = 120,
    F: int = 480,
    R: int = 6,
    d: int = 256,
    dg: int = 256,
    dr: int = 128,
    kpf: int = 2,
    vpf: int | None = None,
    A: int = 2,
    n_layers: int = 3,
    view_shift: int = 29,
    index: str | None = "balanced",
    ent_fmt: str = "c6",
    whiten: bool = True,
    dead: Any = None,
) -> World:
    rng = np.random.default_rng(seed)
    ek = unit(rng.standard_normal((E, dg)))
    fe = np.concatenate([np.arange(E), rng.integers(0, E, F - E)])
    fr = rng.integers(0, R, F)
    rp = unit(rng.standard_normal((R, dr)))
    keys = unit(rng.standard_normal((A, F, kpf, d)))
    vals = (0.05 * rng.standard_normal((A, F, vpf or kpf, d))).astype(np.float32)
    vals[:, ::7] = 0.0  # some all-zero value rows (not stored)
    w_diag = (0.5 + rng.random(dr)) if whiten else None
    w_u = np.linalg.qr(rng.standard_normal((dr, 2)))[0].T.copy() if whiten else None
    bank, maps = skv.build_bank(
        ek,
        fe,
        fr,
        rp,
        keys,
        vals,
        n_layers=n_layers,
        view_shift=view_shift if n_layers > A else 0,
        index=index,
        n_coarse=4,
        lmax=16,
        nlist=8,
        ent_fmt=ent_fmt,
        w_diag=w_diag,
        w_u=w_u,
        dead_facts=dead,
        seed=seed,
        nthreads=2,
    )
    return World(ek, fe, fr, rp, keys, vals, bank, maps, n_layers)


def make_tokens(w: World, n: int, seed: int = 1, noise_e: float = 0.6, p_none: float = 0.1) -> list[dict[str, Any]]:
    """Tokens: mostly mention an entity (noisy key), ask a relation of one of its facts and aim the
    memory-layer queries at that fact's keys (engine view: layer l reads arena fact (f + shift))."""
    rng = np.random.default_rng(seed)
    g = w.bank.geom
    dg, dr, d = g["d_gate"], g["d_rel"], g["d"]
    nl, A, nf, sh = g["n_layers"], g["n_arena"], g["n_facts"], g["view_shift"]
    out = []
    for i in range(n):
        tok: dict[str, Any] = {"reset_turn": i % 9 == 8}
        f = int(rng.integers(0, nf))  # caller fact id
        e = int(w.fe[f])
        if rng.random() < p_none:
            tok["q_ent"] = None
        else:
            tok["q_ent"] = unit(w.ek[e] + noise_e * rng.standard_normal(dg) / np.sqrt(dg))
        tok["q_rel"] = None if i % 13 == 5 else unit(w.rp[w.fr[f]] + 0.3 * rng.standard_normal(dr) / np.sqrt(dr))
        fe_ = int(w.maps.fact_row[f])  # engine fact id
        qm = np.empty((nl, d), np.float32)
        for li in range(nl):
            af = (fe_ + (li // A) * sh) % nf  # arena fact (engine order)
            cf = int(w.maps.fact_order[af])  # back to caller order for the float keys
            j = int(rng.integers(0, w.keys.shape[2]))
            qm[li] = unit(w.keys[li % A, cf, j] + 0.5 * rng.standard_normal(d) / np.sqrt(d))
        tok["q_mid"] = qm
        out.append(tok)
    return out


@pytest.fixture(scope="session")
def world() -> World:
    return make_world()


@pytest.fixture(scope="session")
def tokens(world: World) -> list[dict[str, Any]]:
    return make_tokens(world, 64)
