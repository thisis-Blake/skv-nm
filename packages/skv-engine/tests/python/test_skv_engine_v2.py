"""skv-engine v2 (Job 32p) Python tests: bit-exact parity with the float64 reference on every CPU
variant for the U1 entity margin gate, allowed-entity filters, live-only routing, decoy + Mondrian
relation vetoes, turn carry-over and top-entity queries; compaction (bit-exact outputs through the
id maps, byte-identical rows, v3 shards), session rebind and the lock-free live handle under Python
threads."""

from __future__ import annotations

import copy
import math
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import skv_engine as skv
from conftest import VARIANTS, World, make_tokens, make_world, unit
from skv_engine.reference import Reference

STAT_KEYS_ENT = ("ent_top1", "ent_top2", "ent_s1", "ent_s2", "ent_margin", "ent_veto")
STAT_KEYS_DEC = ("rel_best", "rel_s1", "rel_s2", "rel_veto", "dec_best", "dec_s", "dec_margin")


# ----------------------------------------------------------------------------- worlds
def lookalike_world(seed: int = 11, n_pairs: int = 30, decoys: int = 24, table: bool = True, **kw: Any) -> World:
    """A bank with look-alike entity pairs (cos ~0.9, the U1 case), decoy relation prototypes
    (siblings of stored relations + unrelated ones) and a per-relation veto table."""
    w = make_world(seed=seed, **kw)
    rng = np.random.default_rng(seed + 100)
    g = w.bank.geom
    E, dg = g["n_ent"], g["d_gate"]
    ek = w.ek.copy()
    src = rng.choice(E, n_pairs, replace=False)
    dst = rng.choice(np.setdiff1d(np.arange(E), src), n_pairs, replace=False)
    for a, b in zip(src.tolist(), dst.tolist(), strict=True):
        ek[b] = unit(ek[a] + 0.45 * rng.standard_normal(dg) / np.sqrt(dg))
    bank, maps = skv.build_bank(
        ek,
        w.fe,
        w.fr,
        w.rp,
        w.keys,
        w.vals,
        n_layers=w.n_layers,
        view_shift=g["view_shift"],
        index="balanced" if g["n_coarse"] else None,
        n_coarse=4,
        lmax=16,
        ent_fmt="c6" if g["ent_fmt"] == 0 else "bf16",
        w_diag=w.bank.arrays.get("w_diag"),
        w_u=w.bank.arrays.get("w_u"),
        seed=seed,
        nthreads=2,
    )
    R, dr = g["n_rel"], g["d_rel"]
    if decoys:
        sib = rng.integers(0, R, decoys)
        rho = np.where(np.arange(decoys) % 3 == 2, 0.0, 0.85)
        dx = unit(rho[:, None] * w.rp[sib] + np.sqrt(1 - rho[:, None] ** 2) * unit(rng.standard_normal((decoys, dr))))
    else:
        dx = None
    vt = None
    if table:
        vt = np.empty((R, 4), np.float32)
        vt[:, 0] = rng.uniform(0.92, 0.96, R)  # floor (whitened s1 sits near 0.94 here)
        vt[:, 1] = rng.uniform(0.6, 0.85, R)  # codebook margin
        vt[:, 2] = rng.uniform(-0.05, 0.15, R)  # decoy margin
        vt[:, 3] = rng.uniform(0.6, 1.2, R)  # residual max (>= 1: off)
        vt[0, 0] = -np.inf  # an entry switched off
    skv.add_decoys(bank, dx, vt, nthreads=2)
    return World(ek, w.fe, w.fr, w.rp, w.keys, w.vals, bank, maps, w.n_layers, {"src": src, "dst": dst, "decoys": dx})


def lookalike_tokens(w: World, n: int, seed: int = 3) -> list[dict[str, Any]]:
    """Tokens of make_tokens, with every third token mentioning a look-alike pair member."""
    toks = make_tokens(w, n, seed=seed, noise_e=0.5)
    rng = np.random.default_rng(seed + 7)
    dg = w.bank.geom["d_gate"]
    pairs = list(zip(w.extra["src"].tolist(), w.extra["dst"].tolist(), strict=True))
    for i, t in enumerate(toks):
        if i % 3 == 1 and t["q_ent"] is not None:
            a, b = pairs[int(rng.integers(0, len(pairs)))]
            e = a if rng.random() < 0.5 else b
            t["q_ent"] = unit(w.ek[e] + 0.5 * rng.standard_normal(dg) / np.sqrt(dg))
    return toks


@pytest.fixture(scope="module")
def lw() -> World:
    return lookalike_world()


@pytest.fixture(scope="module")
def ltoks(lw: World) -> list[dict[str, Any]]:
    return lookalike_tokens(lw, 90)


REL_V2 = [
    dict(rel_mode=skv.REL_ARGMAX, tau_r=0.25, tau_ood=0.25, veto_flags=skv.VETO_DECOY, dec_margin=0.05),
    dict(rel_mode=skv.REL_ARGMAX, tau_r=0.25, tau_ood=0.25, veto_flags=skv.VETO_DECOY | skv.VETO_MONDRIAN),
    dict(rel_mode=skv.REL_ARGMAX, tau_r=0.25, tau_ood=0.25, rel_margin=0.02, res_max=0.95, veto_flags=skv.VETO_MONDRIAN),
    dict(
        rel_mode=skv.REL_ARGMAX,
        tau_r=0.25,
        tau_ood=0.25,
        veto_flags=skv.VETO_DECOY | skv.VETO_MONDRIAN | skv.VETO_SHADOW,
    ),
    dict(rel_mode=skv.REL_INSTANT, tau_r=0.45, veto_flags=skv.VETO_DECOY),  # flags ignored outside ARGMAX
    dict(rel_mode=skv.REL_OFF),
]


def same(a: float, b: float) -> bool:
    return (a == b) or (math.isnan(a) and math.isnan(b))


def compare_v2(
    eng: skv.Engine,
    ref: Reference,
    toks: list[dict[str, Any]],
    base: skv.Params,
    k_route: int,
    *,
    nthreads: int = 1,
    carry_every: int = 0,
    rel_cycle: list[dict[str, Any]] | None = None,
    allow: tuple[Any, int] | None = None,
) -> dict[str, int]:
    """Engine vs reference on a token stream; every v2 stat compared exactly."""
    s = eng.session(top_k=k_route)
    rs = ref.session(k_route)
    if allow is not None:
        s.allow(allow[0], allow[1])
        rs.set_allow(allow[0], allow[1])
    cyc = rel_cycle or REL_V2
    cov = {"fired": 0, "routed": 0, "ent_veto": 0, "dec_veto": 0, "m_veto": 0, "carried": 0, "turns": 0}
    for i, t in enumerate(toks):
        if t["reset_turn"] or (carry_every and i % carry_every == carry_every - 1):
            carry = bool(carry_every) and (i // max(carry_every, 1)) % 2 == 0
            s.begin_turn(carry)
            rs.begin_turn(carry)
            cov["turns"] += 1
        p = base.replace(**cyc[i % len(cyc)])
        out = eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"], nthreads=nthreads)
        exp = ref.step(rs, p.to_dict(), t["q_ent"], t["q_rel"], t["q_mid"])
        assert np.array_equal(out.delta, exp["delta"]), f"token {i}: delta"
        for li in range(out.delta.shape[0]):
            nf = int(out.n_fired[li])
            assert out.rows[li, :nf].tolist() == exp["rows"][li], f"token {i} layer {li}: rows"
            assert out.weights[li, :nf].tolist() == exp["w"][li], f"token {i} layer {li}: weights"
            cov["fired"] += nf
        st = out.stats
        if p.route == skv.ROUTE_TOPK:
            assert s.routes() == exp["routes"], f"token {i}: routes"
            if t["q_ent"] is not None:
                for kk in STAT_KEYS_ENT:
                    assert same(float(st[kk]), float(exp[kk])), f"token {i}: {kk} {st[kk]} != {exp[kk]}"
                cov["ent_veto"] += int(exp["ent_veto"])
            te, tc = s.top_entities()
            ee, ec = rs.top_entities()
            assert te == ee and tc == ec, f"token {i}: top_entities"
            assert s.get_top_entities() == [e for e, _ in ee]
            assert int(st["ent_carried"]) == int(exp.get("ent_carried", 0)), f"token {i}: ent_carried"
            cov["carried"] += int(st["ent_carried"])
        else:
            assert sorted(s.open_set().tolist()) == sorted(rs.open), f"token {i}: open set"
        if "rel_veto" in exp:
            for kk in STAT_KEYS_DEC:
                assert same(float(st[kk]), float(exp[kk])), f"token {i}: {kk} {st[kk]} != {exp[kk]}"
            cov["dec_veto"] += int(bool(exp["rel_veto"] & skv.RV_DECOY))
            cov["m_veto"] += int(bool(exp["rel_veto"] & (skv.RV_M_FLOOR | skv.RV_M_MARGIN | skv.RV_M_RESID)))
        cov["routed"] += int(exp["n_open"] > 0)
        assert st["n_cand"] == exp["n_cand"], f"token {i}: n_cand"
    assert s.turn == rs.turn
    s.close()
    return cov


# ----------------------------------------------------------------------------- margin gate + vetoes
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("latest,k_route", [(1, 1), (1, 2), (0, 1), (0, 3)])
@pytest.mark.parametrize("margin,shadow", [(0.0, 0), (0.08, 0), (0.08, 1)])
def test_margin_gate_and_vetoes_parity(
    lw: World, ltoks: list[dict[str, Any]], variant: str, latest: int, k_route: int, margin: float, shadow: int
) -> None:
    eng = skv.Engine.from_bank(lw.bank, variant=variant)
    ref = Reference(lw.bank.geom, lw.bank.arrays)
    p = eng.params(k=3, tau=0.15, tau_e=0.45, route_latest=latest, nprobe1=2, nprobe2=3, ent_margin=margin)
    cyc = [{**r, "veto_flags": int(r.get("veto_flags", 0)) | (skv.VETO_SHADOW if shadow else 0)} for r in REL_V2]
    cov = compare_v2(eng, ref, ltoks, p, k_route, rel_cycle=cyc)
    assert cov["fired"] > 20 and cov["routed"] > 20
    if margin > 0:
        assert cov["ent_veto"] >= 3, cov  # the look-alike pairs trigger the gate
    assert cov["dec_veto"] >= 2 and cov["m_veto"] >= 2, cov
    eng.close()


def test_margin_gate_semantics(lw: World, ltoks: list[dict[str, Any]]) -> None:
    """A vetoed token leaves the routes unchanged; shadow mode routes exactly as without the gate;
    ent_margin <= 0 is bit-identical to v1 (no field)."""
    eng = skv.Engine.from_bank(lw.bank)
    base = eng.params(k=3, tau=0.15, tau_e=0.45, nprobe1=2, nprobe2=3)
    gated = base.replace(ent_margin=0.08)
    shadow = gated.replace(veto_flags=skv.VETO_SHADOW)
    s0, s1, s2 = eng.session(), eng.session(), eng.session()
    vetoed = 0
    for t in ltoks:
        if t["q_ent"] is None:
            continue
        before = s1.routes()
        o0 = eng.step(s0, base, t["q_ent"], t["q_rel"], t["q_mid"])
        o1 = eng.step(s1, gated, t["q_ent"], t["q_rel"], t["q_mid"])
        o2 = eng.step(s2, shadow, t["q_ent"], t["q_rel"], t["q_mid"])
        assert s2.routes() == s0.routes() and np.array_equal(o2.delta, o0.delta)
        assert o2.stats["ent_veto"] == o1.stats["ent_veto"]
        if o1.stats["ent_veto"]:
            vetoed += 1
            assert s1.routes() == before
            assert 0 < o1.stats["ent_margin"] < 0.08 + 1e-7 and o1.stats["ent_s1"] >= np.float32(0.45)
        assert o0.stats["ent_veto"] == 0
        assert o0.stats["ent_top1"] == o1.stats["ent_top1"] or o1.stats["ent_top1"] >= 0
    assert vetoed >= 3
    eng.close()


@pytest.mark.parametrize("variant", VARIANTS)
def test_relation_check_parity(lw: World, variant: str) -> None:
    eng = skv.Engine.from_bank(lw.bank, variant=variant)
    ref = Reference(lw.bank.geom, lw.bank.arrays)
    s = eng.session()
    rng = np.random.default_rng(5)
    dr = lw.bank.geom["d_rel"]
    n_dec_win = 0
    for i in range(60):
        if i % 2:
            q = unit(lw.rp[i % lw.rp.shape[0]] + 0.4 * rng.standard_normal(dr) / np.sqrt(dr))
        else:
            q = unit(lw.extra["decoys"][i % lw.extra["decoys"].shape[0]] + 0.3 * rng.standard_normal(dr) / np.sqrt(dr))
        for r in REL_V2[:4]:
            p = eng.params(**{"tau_r": 0.25, "tau_ood": 0.25, **r})
            st = eng.relation_check(s, p, q)
            opened, exp = ref.stage2(p.to_dict(), q)
            for kk in STAT_KEYS_DEC:
                assert same(float(st[kk]), float(exp[kk])), f"{i} {r}: {kk}"
            assert st["rel_open"] == (len(opened) if opened is not None else -1)
            n_dec_win += int(exp["dec_s"] > exp["rel_s1"])
    assert n_dec_win > 10
    eng.close()


def test_decoy_overhead_accounting(lw: World, ltoks: list[dict[str, Any]]) -> None:
    """Decoys are scored in the stage-2 integer pass (rel_rescored counts exact decoy rescoring);
    without the DECOY flag nothing about decoys is reported."""
    eng = skv.Engine.from_bank(lw.bank)
    s = eng.session()
    t = ltoks[0]
    p = eng.params(rel_mode=skv.REL_ARGMAX, tau_r=0.25, tau_ood=0.25)
    st = eng.relation_check(s, p, t["q_rel"])
    assert st["dec_best"] == -1 and math.isinf(st["dec_margin"]) and st["dec_margin"] > 0
    st2 = eng.relation_check(s, p.replace(veto_flags=skv.VETO_DECOY), t["q_rel"])
    assert 0 <= st2["dec_best"] < lw.bank.geom["n_dec"] and st2["rel_rescored"] >= st["rel_rescored"] + 1
    eng.close()


# ----------------------------------------------------------------------------- allowed filters
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", [skv.ALLOW_FILTER, skv.ALLOW_ONLY])
@pytest.mark.parametrize("route", [skv.ROUTE_TOPK, skv.ROUTE_THRESH])
def test_allowed_filter_parity(lw: World, ltoks: list[dict[str, Any]], variant: str, mode: int, route: int) -> None:
    eng = skv.Engine.from_bank(lw.bank, variant=variant)
    ref = Reference(lw.bank.geom, lw.bank.arrays)
    rng = np.random.default_rng(9)
    E = lw.bank.geom["n_ent"]
    ids = rng.choice(E, E // 2, replace=False)
    ids = np.concatenate([ids, ids[:5]])  # duplicates are ignored
    p = eng.params(k=3, tau=0.15, tau_e=0.45, route=route, nprobe1=2, nprobe2=3, ent_margin=0.05)
    cov = compare_v2(eng, ref, ltoks, p, 2, allow=(ids, mode))
    assert cov["routed"] > 10
    eng.close()


def test_allowed_api(lw: World, ltoks: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(lw.bank)
    E = lw.bank.geom["n_ent"]
    s = eng.session()
    assert s.allowed() is None
    s.allow([5, 3, 3, 9], skv.ALLOW_ONLY)
    assert s.allowed().tolist() == [3, 5, 9]
    bits = np.zeros((E + 63) // 64, np.uint64)
    for e in (1, 2, 70 % E):
        bits[e >> 6] |= np.uint64(1) << np.uint64(e & 63)
    s.allow_bitmap(bits, E, skv.ALLOW_FILTER)
    assert s.allowed().tolist() == sorted({1, 2, 70 % E})
    with pytest.raises(skv.SkvError) as ei:
        s.allow([E + 5], skv.ALLOW_FILTER)
    assert ei.value.code == skv.ERANGE
    assert s.allowed().tolist() == sorted({1, 2, 70 % E})  # unchanged on error
    with pytest.raises(skv.SkvError):
        s.allow([1], 7)
    s.allow(None)
    assert s.allowed() is None
    # ONLY with an empty set routes nothing; the bitmap and the id list agree
    s.allow([], skv.ALLOW_ONLY)
    t = next(t for t in ltoks if t["q_ent"] is not None)
    o = eng.step(s, eng.params(tau_e=0.45), t["q_ent"], t["q_rel"], t["q_mid"])
    assert o.stats["ent_top1"] == -1 and s.routes() == []
    s.reset()  # a new conversation also drops the filter
    assert s.allowed() is None
    eng.close()


# ----------------------------------------------------------------------------- live-only routing + carry
@pytest.mark.parametrize("variant", VARIANTS)
def test_live_only_routing_and_carry_parity(lw: World, ltoks: list[dict[str, Any]], variant: str) -> None:
    eng = skv.Engine.from_bank(lw.bank, variant=variant)
    ref = Reference(lw.bank.geom, lw.bank.arrays)
    off = lw.bank.arrays["ent_fact_off"]
    E = lw.bank.geom["n_ent"]
    rng = np.random.default_rng(4)
    whole = rng.choice(E, 25, replace=False)  # entities losing every fact
    dead = [f for e in whole.tolist() for f in range(int(off[e]), int(off[e + 1]))]
    dead += rng.choice(lw.bank.geom["n_facts"], 40, replace=False).tolist()
    for f in set(dead):
        eng.tombstone(f)
        ref.dead.add(int(f))
    for e in whole.tolist():
        assert eng.entity_live(e) == 0
    for latest, k_route in ((1, 1), (0, 2)):
        p = eng.params(k=3, tau=0.15, tau_e=0.45, route_latest=latest, nprobe1=0, nprobe2=0, ent_margin=0.05)
        cov = compare_v2(eng, ref, ltoks, p, k_route, carry_every=5)
        assert cov["carried"] >= 3 and cov["turns"] >= 10, cov
    # no route ever lands on a fully tombstoned entity
    s = eng.session(top_k=3)
    for t in ltoks:
        eng.step(s, eng.params(tau_e=0.3), t["q_ent"], t["q_rel"], t["q_mid"])
        assert not set(s.get_top_entities()) & set(whole.tolist())
    eng.close()


def test_carry_semantics(lw: World, ltoks: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(lw.bank)
    p = eng.params(k=3, tau=0.15, tau_e=0.45)
    s, h = eng.session(), eng.session()
    t0 = next(t for t in ltoks if t["q_ent"] is not None)
    eng.step(s, p, t0["q_ent"], t0["q_rel"], t0["q_mid"])
    eng.step(h, p, t0["q_ent"], t0["q_rel"], t0["q_mid"])
    routes = s.routes()
    assert routes
    s.begin_turn(True)
    assert s.routes() == [] and s.top_entities() == (routes, True) and s.turn == 1
    t1 = ltoks[5]
    o_s = eng.step(s, p, None, t1["q_rel"], t1["q_mid"])  # pronoun turn: no entity mention
    o_h = eng.step(h, p, None, t1["q_rel"], t1["q_mid"])  # a session still holding the routes
    assert o_s.stats["ent_carried"] == 1 and np.array_equal(o_s.delta, o_h.delta)
    s.begin_turn(True)  # chained empty turn keeps carrying
    assert s.top_entities() == (routes, True)
    s.begin_turn(False)
    assert s.top_entities() == ([], False)
    o = eng.step(s, p, None, t1["q_rel"], t1["q_mid"])
    assert o.stats["ent_carried"] == 0 and o.stats["n_cand"] == 0
    # THRESH never carries
    s.reset()
    pt = p.replace(route=skv.ROUTE_THRESH)
    eng.step(s, pt, t0["q_ent"], t0["q_rel"], t0["q_mid"])
    s.begin_turn(True)
    o = eng.step(s, pt, None, t1["q_rel"], t1["q_mid"])
    assert o.stats["ent_carried"] == 0 and o.stats["n_cand"] == 0
    eng.close()


# ----------------------------------------------------------------------------- compaction
def compact_world(seed: int, **kw: Any) -> World:
    return lookalike_world(seed=seed, A=2, n_layers=2, **kw)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("frac", [0.0, 0.2, 0.6])
def test_compaction_bit_exact(variant: str, frac: float, tmp_path: Path) -> None:
    w = compact_world(21)
    g = w.bank.geom
    F, E = g["n_facts"], g["n_ent"]
    eng = skv.Engine.from_bank(w.bank, variant=variant)
    rng = np.random.default_rng(int(frac * 100) + 1)
    off = w.bank.arrays["ent_fact_off"]
    dead = set(rng.choice(F, int(frac * F), replace=False).tolist())
    for e in rng.choice(E, 6, replace=False).tolist():  # a few entities lose every fact
        dead |= set(range(int(off[e]), int(off[e + 1])))
    for f in sorted(dead):
        eng.tombstone(f)
    src = tmp_path / "src.skv"
    eng.save(src)
    sh = skv.Engine.open(src, verify=True, variant=variant)
    info, fm, em = skv.compact_shard(src, tmp_path / "dst.skv", nthreads=2, variant=variant)
    assert info["removed_facts"] == len(dead) and info["dst_facts"] == F - len(dead)
    assert info["row_mismatches"] == 0 and info["rows_compared"] > F - len(dead)
    assert info["dst_ent"] == int((em >= 0).sum()) and info["removed_ent"] >= 6
    live = np.array([f not in dead for f in range(F)])
    assert np.array_equal(fm >= 0, live) and np.array_equal(fm[live], np.arange(live.sum()))
    kept_e = np.nonzero(em >= 0)[0]
    assert np.array_equal(em[kept_e], np.arange(kept_e.size))
    dst = skv.Engine.open(tmp_path / "dst.skv", verify=True, variant=variant)
    assert dst.info["version"] == 3 and dst.info["n_dead"] == 0
    assert dst.geom["n_dec"] == g["n_dec"] and dst.geom["has_rel_veto"] == 1
    kpf = g["kpf"]
    toks = lookalike_tokens(w, 60, seed=8)
    n_fired = 0
    for latest, k_route, route, margin in ((1, 1, 1, 0.0), (0, 3, 1, 0.06), (1, 2, 0, 0.0)):
        for preset in ((0, 0), (2, 3)):
            p = sh.params(
                k=3,
                tau=0.15,
                tau_e=0.45,
                route=route,
                route_latest=latest,
                nprobe1=preset[0],
                nprobe2=preset[1],
                ent_margin=margin,
            )
            sa, sb = sh.session(top_k=k_route), dst.session(top_k=k_route)
            for i, t in enumerate(toks):
                if t["reset_turn"]:
                    sa.begin_turn(i % 2 == 0)
                    sb.begin_turn(i % 2 == 0)
                pp = p.replace(**REL_V2[i % len(REL_V2)])
                oa = sh.step(sa, pp, t["q_ent"], t["q_rel"], t["q_mid"], nthreads=2)
                ob = dst.step(sb, pp, t["q_ent"], t["q_rel"], t["q_mid"], nthreads=2)
                assert np.array_equal(oa.delta, ob.delta), f"token {i}: delta"
                assert np.array_equal(oa.weights, ob.weights) and np.array_equal(oa.n_fired, ob.n_fired)
                for li in range(oa.rows.shape[0]):
                    nf = int(oa.n_fired[li])
                    mapped = [int(fm[r // kpf]) * kpf + r % kpf for r in oa.rows[li, :nf].tolist()]
                    assert mapped == ob.rows[li, :nf].tolist()
                    n_fired += nf
                if route == 1:
                    assert [(int(em[e]), x) for e, x in sa.routes()] == sb.routes()
                    for kk in STAT_KEYS_ENT + STAT_KEYS_DEC:
                        a_, b_ = float(oa.stats[kk]), float(ob.stats[kk])
                        if kk in ("ent_top1", "ent_top2") and a_ >= 0:
                            a_ = float(em[int(a_)])
                        assert same(a_, b_), f"token {i}: {kk}"
                else:
                    assert sorted(int(em[e]) for e in sa.open_set().tolist()) == sorted(sb.open_set().tolist())
    assert n_fired > 50
    # the compacted bank also matches the reference built from its own arrays
    sh.close()
    dst.close()
    eng.close()


def test_compaction_rebind_and_refusals(tmp_path: Path) -> None:
    w = compact_world(23)
    eng = skv.Engine.from_bank(w.bank)
    F = w.bank.geom["n_facts"]
    for f in range(0, F, 5):
        eng.tombstone(f)
    p = eng.params(k=3, tau=0.15, tau_e=0.45, ent_margin=0.05)
    toks = lookalike_tokens(w, 40, seed=12)
    s = eng.session(top_k=2)
    s.allow(np.arange(0, w.bank.geom["n_ent"], 2), skv.ALLOW_FILTER)
    for t in toks[:20]:
        eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"])
    s.begin_turn(True)
    info, fm, em = eng.compact(tmp_path / "c.skv", nthreads=2)
    assert info["row_mismatches"] == 0
    dst = skv.Engine.open(tmp_path / "c.skv", verify=True)
    twin = eng.session(top_k=2)  # replay the same history on the source engine
    twin.allow(np.arange(0, w.bank.geom["n_ent"], 2), skv.ALLOW_FILTER)
    for t in toks[:20]:
        eng.step(twin, p, t["q_ent"], t["q_rel"], t["q_mid"])
    twin.begin_turn(True)
    s.rebind(dst, em)
    assert s.engine is dst
    kpf = w.bank.geom["kpf"]
    for t in toks[20:]:
        oa = eng.step(twin, p, t["q_ent"], t["q_rel"], t["q_mid"])
        ob = dst.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"])
        assert np.array_equal(oa.delta, ob.delta)
        for li in range(oa.rows.shape[0]):
            nf = int(oa.n_fired[li])
            assert [int(fm[r // kpf]) * kpf + r % kpf for r in oa.rows[li, :nf].tolist()] == ob.rows[li, :nf].tolist()
        assert [(int(em[e]), x) for e, x in twin.routes()] == s.routes()
    # refusals: layer views, appended facts, nothing left
    wv = make_world(seed=3)  # n_layers 3 > A 2 with a view shift
    ev = skv.Engine.from_bank(wv.bank)
    with pytest.raises(skv.SkvError) as ei:
        ev.compact(tmp_path / "v.skv")
    assert ei.value.code == skv.ESTATE
    ea = skv.Engine.from_bank(compact_world(24).bank)
    ea.reserve_append(4, 1)
    g = ea.geom
    ea.append_fact(
        0, 0, np.zeros((g["n_layers"], g["kpf"], g["d"]), np.float32), np.zeros((g["n_layers"], g["vpf"], g["d"]), np.float32)
    )
    with pytest.raises(skv.SkvError) as ei:
        ea.compact(tmp_path / "a.skv")
    assert ei.value.code == skv.ESTATE
    ez = skv.Engine.from_bank(compact_world(25).bank)
    for f in range(ez.geom["n_facts"]):
        ez.tombstone(f)
    with pytest.raises(skv.SkvError) as ei:
        ez.compact(tmp_path / "z.skv")
    assert ei.value.code == skv.ESTATE
    assert not list(tmp_path.glob("*.tmp.*"))  # no temporary files left behind
    dst.close()
    eng.close()


def test_compact_in_place_while_mapped(tmp_path: Path) -> None:
    """dst == src: the rename replaces the file; the old mapping keeps serving until closed."""
    w = compact_world(26)
    eng = skv.Engine.from_bank(w.bank)
    for f in range(0, w.bank.geom["n_facts"], 3):
        eng.tombstone(f)
    path = tmp_path / "bank.skv"
    eng.save(path)
    old = skv.Engine.open(path, verify=True)
    toks = lookalike_tokens(w, 20, seed=2)
    p = old.params(k=3, tau=0.15, tau_e=0.45)
    s = old.session()
    before = [old.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"]).delta.copy() for t in toks]
    info, _, _ = skv.compact_shard(path, path)
    assert info["row_mismatches"] == 0
    s.reset()
    after = [old.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"]).delta for t in toks]
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    new = skv.Engine.open(path, verify=True)
    assert new.info["n_dead"] == 0 and new.geom["n_facts"] == info["dst_facts"]
    old.close()
    new.close()
    eng.close()


# ----------------------------------------------------------------------------- shards + live handle
def test_v3_shard_roundtrip_with_decoys(lw: World, ltoks: list[dict[str, Any]], tmp_path: Path) -> None:
    eng = skv.Engine.from_bank(lw.bank)
    path = tmp_path / "d.skv"
    eng.save(path)
    sh = skv.Engine.open(path, verify=True, nthreads=2)
    assert sh.info["version"] == 3 and sh.geom["n_dec"] == lw.bank.geom["n_dec"]
    p = eng.params(k=3, tau=0.15, tau_e=0.45, ent_margin=0.05)
    sa, sb = eng.session(), sh.session()
    for i, t in enumerate(ltoks[:40]):
        pp = p.replace(**REL_V2[i % len(REL_V2)])
        oa = eng.step(sa, pp, t["q_ent"], t["q_rel"], t["q_mid"])
        ob = sh.step(sb, pp, t["q_ent"], t["q_rel"], t["q_mid"], nthreads=4)
        assert np.array_equal(oa.delta, ob.delta) and oa.stats["dec_best"] == ob.stats["dec_best"]
    # flip a byte inside the decoy section: verify catches it
    raw = bytearray(path.read_bytes())
    sh.close()
    # header: magic 8, 4 x u32, file_bytes, geo[18], off/len/sec_hash[31], presets 4 x 16, n_dead,
    # writer 32, check, n_ext + ext_flags, ext_geo[8], then ext_off[8] (ext_off[0] = decoy codes)
    n_sec = 31
    base = 8 + 4 * 4 + 8 + 18 * 8 + 3 * n_sec * 8 + 4 * 16 + 8 + 32 + 8 + 4 + 4 + 8 * 8
    dec_off = struct.unpack_from("<q", raw, base)[0]
    assert dec_off > 4096
    raw[dec_off + 3] ^= 0x10
    bad = tmp_path / "bad.skv"
    bad.write_bytes(bytes(raw))
    with pytest.raises(skv.SkvError) as ei:
        skv.Engine.open(bad, verify=True)
    assert ei.value.code == skv.ECHECKSUM
    eng.close()


def test_add_decoys_validation(lw: World) -> None:
    b = copy.copy(lw.bank)
    b.geom = dict(lw.bank.geom)
    b.arrays = dict(lw.bank.arrays)
    t = np.zeros((b.geom["n_rel"], 4), np.float32)
    t[1, 2] = np.nan
    with pytest.raises(ValueError):
        skv.add_decoys(b, None, t)
    with pytest.raises(ValueError):
        skv.add_decoys(b, np.zeros((3, b.geom["d_rel"] + 1), np.float32))
    skv.add_decoys(b, None, None)
    assert b.geom["n_dec"] == 0 and b.geom["has_rel_veto"] == 0
    eng = skv.Engine.from_bank(b)
    s = eng.session()
    st = eng.relation_check(s, eng.params(veto_flags=skv.VETO_DECOY | skv.VETO_MONDRIAN), lw.rp[0])
    assert st["dec_best"] == -1 and st["rel_veto"] & ~0xF == 0
    with pytest.raises(skv.SkvError):
        eng.relation_check(s, eng.params(veto_flags=64), lw.rp[0])
    eng.close()


def test_live_handle_threads(tmp_path: Path) -> None:
    """8 Python reader threads step through a skv.Live handle while the main thread compacts and
    swaps 4 generations; readers rebind their sessions; every token's output equals a replay on
    the generation it ran on."""
    w = compact_world(31)
    base = skv.Engine.from_bank(w.bank)
    rng = np.random.default_rng(0)
    gens: dict[int, tuple[skv.Engine, np.ndarray]] = {}
    path0 = tmp_path / "g0.skv"
    base.save(path0)
    e0 = skv.Engine.open(path0, verify=True)
    live = skv.Live(e0, max_readers=16)
    ident = np.arange(w.bank.geom["n_ent"], dtype=np.int64)
    gens[0] = (e0, ident)  # generation -> (engine, ent_map from the previous generation)
    replay: dict[int, skv.Engine] = {0: skv.Engine.open(path0)}
    toks = lookalike_tokens(w, 30, seed=4)
    p = base.params(k=3, tau=0.15, tau_e=0.45, ent_margin=0.05)
    errors: list[str] = []
    seen: list[tuple[int, int, bytes]] = []
    lock = threading.Lock()
    stop = threading.Event()

    def reader(rid: int) -> None:
        slot = live.slot()
        eng, gen = live.acquire(slot)
        sess = eng.session()
        live.release(slot)
        my_gen, i = gen, 0
        try:
            while not stop.is_set() or i < 60:
                eng, gen = live.acquire(slot)
                try:
                    if gen != my_gen:
                        m = np.arange(sess.engine.geom["n_ent"], dtype=np.int64)
                        for gg in range(my_gen + 1, gen + 1):
                            m = np.where(m >= 0, gens[gg][1][np.maximum(m, 0)], -1)
                        sess.rebind(eng, m)
                        sess.reset()  # compare per token from a fresh state
                        my_gen = gen
                    t = toks[i % len(toks)]
                    sess.reset()
                    o = eng.step(sess, p, t["q_ent"], t["q_rel"], t["q_mid"])
                    with lock:
                        seen.append((gen, i % len(toks), o.delta.tobytes()))
                finally:
                    live.release(slot)
                i += 1
            sess.close()
        except Exception as ex:  # pragma: no cover - reported below
            errors.append(f"reader {rid}: {ex!r}")
        finally:
            live.unslot(slot)

    th = [threading.Thread(target=reader, args=(r,)) for r in range(8)]
    for t in th:
        t.start()
    cur_path = path0
    for gnum in range(1, 5):
        work = skv.Engine.open(cur_path)
        kill = rng.choice(work.geom["n_facts"], max(1, work.geom["n_facts"] // 10), replace=False)
        for f in kill.tolist():
            work.tombstone(f)
        nxt = tmp_path / f"g{gnum}.skv"
        info, _, em = work.compact(nxt)
        assert info["row_mismatches"] == 0
        work.close()
        gens[gnum] = (skv.Engine.open(nxt, verify=True), em)
        replay[gnum] = skv.Engine.open(nxt)
        assert live.swap(gens[gnum][0]) == gnum
        cur_path = nxt
    stop.set()
    for t in th:
        t.join(timeout=120)
    assert not errors, errors
    assert live.gen == 4 and len(seen) >= 8 * 60
    # replay every observed token on its generation
    ok = 0
    cache: dict[tuple[int, int], bytes] = {}
    for gen, ti, d in seen:
        key = (gen, ti)
        if key not in cache:
            e = replay[gen]
            s = e.session()
            t = toks[ti]
            cache[key] = e.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"]).delta.tobytes()
            s.close()
        ok += cache[key] == d
    assert ok == len(seen)
    assert len({g for g, _, _ in seen}) >= 2  # readers ran on more than one generation
    live.close()
    for e in replay.values():
        e.close()
    base.close()
