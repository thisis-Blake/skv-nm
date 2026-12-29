"""skv-engine Python tests: bit-exact parity with the float64 reference on every CPU variant, the
session API (top-k, turns), shards, presets, tombstones, appends, threads and error handling."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import skv_engine as skv
from conftest import VARIANTS, World, make_tokens, make_world, unit
from skv_engine import _lib
from skv_engine.reference import Reference, quant_c6_keys_ref, quant_c6_vals_ref, sic_mad_ref

REL_CYCLE = [
    dict(rel_mode=skv.REL_ARGMAX, tau_r=0.3, tau_ood=0.3, rel_margin=0.02, res_max=0.9, res_m=3),
    dict(rel_mode=skv.REL_INSTANT, tau_r=0.45),
    dict(rel_mode=skv.REL_ARGMAX),
    dict(rel_mode=skv.REL_OFF),
]


def run_compare(
    eng: skv.Engine,
    ref: Reference,
    toks: list[dict[str, Any]],
    base: skv.Params,
    k_route: int,
    nthreads: int = 1,
) -> dict[str, int]:
    s = eng.session(top_k=k_route)
    rs = ref.session(k_route)
    cov = {"fired": 0, "routed": 0, "multi": 0, "veto": 0}
    for i, t in enumerate(toks):
        if t["reset_turn"]:
            s.reset_turn()
            rs.reset_turn()
        p = base.replace(**REL_CYCLE[i % len(REL_CYCLE)])
        out = eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"], nthreads=nthreads)
        exp = ref.step(rs, p.to_dict(), t["q_ent"], t["q_rel"], t["q_mid"])
        assert np.array_equal(out.delta, exp["delta"]), f"token {i}: delta"
        for li in range(out.delta.shape[0]):
            nf = int(out.n_fired[li])
            assert out.rows[li, :nf].tolist() == exp["rows"][li], f"token {i} layer {li}: rows"
            assert out.weights[li, :nf].tolist() == exp["w"][li], f"token {i} layer {li}: weights"
            cov["fired"] += nf
        if p.route == skv.ROUTE_TOPK:
            assert s.routes() == exp["routes"], f"token {i}: routes"
            assert out.stats["n_open"] == exp["n_open"]
            cov["routed"] += exp["n_open"] > 0
            cov["multi"] += exp["n_open"] > 1
        else:
            assert sorted(s.open_set().tolist()) == sorted(rs.open), f"token {i}: open set"
            cov["routed"] += len(rs.open) > 0
            cov["multi"] += len(rs.open) > 1
        assert out.stats["n_cand"] == exp["n_cand"]
        cov["veto"] += int(exp.get("rel_veto", 0) != 0)
    assert s.turn == rs.turn and s.tokens == len(toks) == rs.tokens
    return cov


# ----------------------------------------------------------------------------- reference parity
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "route,latest,k_route",
    [(skv.ROUTE_THRESH, 1, 1), (skv.ROUTE_TOPK, 1, 1), (skv.ROUTE_TOPK, 1, 3), (skv.ROUTE_TOPK, 0, 1), (skv.ROUTE_TOPK, 0, 3)],
)
@pytest.mark.parametrize("mode", [skv.SIC, skv.TOPK_TAU])
@pytest.mark.parametrize("probes", [(0, 0), (2, 3)])
def test_reference_parity(
    world: World,
    tokens: list[dict[str, Any]],
    variant: str,
    route: int,
    latest: int,
    k_route: int,
    mode: int,
    probes: tuple[int, int],
) -> None:
    eng = skv.Engine.from_bank(world.bank, variant=variant)
    ref = Reference(world.bank.geom, world.bank.arrays)
    p = eng.params(mode=mode, k=3, tau=0.15, tau_e=0.45, route=route, route_latest=latest, nprobe1=probes[0], nprobe2=probes[1])
    cov = run_compare(eng, ref, tokens, p, k_route)
    assert cov["fired"] > 20 and cov["routed"] > 20
    if route == skv.ROUTE_TOPK and k_route == 3 and not latest:
        assert cov["multi"] > 5
    eng.close()


@pytest.mark.parametrize("kind", ["bf16", "flat", "noivf", "vpf1", "onearena"])
def test_reference_parity_bank_shapes(kind: str) -> None:
    kw: dict[str, Any] = {
        "bf16": dict(ent_fmt="bf16"),
        "flat": dict(index="flat"),
        "noivf": dict(index=None, whiten=False),
        "vpf1": dict(vpf=1),
        "onearena": dict(A=1, n_layers=2, view_shift=11),
    }[kind]
    w = make_world(seed=5, **kw)
    toks = make_tokens(w, 40, seed=6)
    eng = skv.Engine.from_bank(w.bank)
    ref = Reference(w.bank.geom, w.bank.arrays)
    for latest, k_route in ((1, 1), (0, 2)):
        p = eng.params(k=3, tau=0.15, tau_e=0.45, route_latest=latest)
        cov = run_compare(eng, ref, toks, p, k_route)
        assert cov["fired"] > 10


def test_ungated_and_accumulate(world: World, tokens: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(world.bank)
    ref = Reference(world.bank.geom, world.bank.arrays)
    s, rs = eng.session(), ref.session()
    p = eng.params(gated=0, mode=skv.TOPK_TAU, k=4, tau=0.3)
    for t in tokens[:6]:
        out = eng.step(s, p, None, None, t["q_mid"])
        exp = ref.step(rs, p.to_dict(), None, None, t["q_mid"])
        assert np.array_equal(out.delta, exp["delta"])
    t = tokens[0]
    buf = np.ones((world.n_layers, eng.geom["d"]), np.float32)
    s2 = eng.session()
    one = eng.step(s2, p, None, None, t["q_mid"]).delta.copy()
    eng.step(eng.session(), p.replace(accumulate=1), None, None, t["q_mid"], out=buf)
    assert np.array_equal(buf, np.float32(1.0) + one)


# ----------------------------------------------------------------------------- variants / threads
def test_variants_bit_identical(world: World) -> None:
    toks = make_tokens(world, 200, seed=11)
    g = world.bank.geom
    qe = np.stack([t["q_ent"] if t["q_ent"] is not None else np.zeros(g["d_gate"], np.float32) for t in toks])
    qr = np.stack([t["q_rel"] if t["q_rel"] is not None else unit(np.ones(g["d_rel"])) for t in toks])
    qm = np.stack([t["q_mid"] for t in toks])
    reset = np.array([2 if t["reset_turn"] else 0 for t in toks], np.int32)
    reset[0] = 1
    timed = np.ones(len(toks), np.int32)
    outs = []
    for v in VARIANTS:
        eng = skv.Engine.from_bank(world.bank, variant=v)
        for nt in (1, 4):
            p = eng.params(tau_e=0.45, tau=0.15, nprobe1=2, nprobe2=3)
            r = eng.bench_tokens(p, qe, qr, qm, reset, timed, flush_bytes=0, n_warm=4, top_k=2, nthreads=nt, keep_delta=True)
            outs.append((v, nt, r))
            # bench_tokens == the equivalent step loop
            if nt == 1:
                s = eng.session(top_k=2)
                for i in range(len(toks)):
                    if reset[i] == 1:
                        s.reset()
                    elif reset[i] == 2:
                        s.reset_turn()
                    o = eng.step(s, p, qe[i], qr[i], qm[i])
                    assert np.array_equal(o.delta, r["delta"][i])
                    assert np.array_equal(o.n_fired, r["n_fired"][i])
    v0, _, r0 = outs[0]
    assert r0["n_fired"].sum() > 50
    assert (r0["ns"] > 0).all()
    for v, nt, r in outs[1:]:
        for key in ("n_fired", "rows", "w", "delta"):
            assert np.array_equal(r[key], r0[key]), f"{v} nt={nt}: {key} differs from {v0}"


def test_python_threads_shared_engine(world: World) -> None:
    """16 Python threads, each with its own session on one engine (the GIL is released inside C),
    while a writer thread churns tombstones on facts no reader can reach: every thread's outputs
    equal the sequential run's."""
    eng = skv.Engine.from_bank(world.bank)
    g = eng.geom
    p = eng.params(tau_e=0.45, tau=0.15)
    streams = [make_tokens(world, 40, seed=100 + j) for j in range(16)]
    # facts of entities none of the streams mentions -> churn targets
    mentioned: set[int] = set()
    for st in streams:
        for t in st:
            if t["q_ent"] is not None:
                sc = world.ek @ t["q_ent"]
                mentioned |= {int(x) for x in np.nonzero(sc > 0.3)[0]}
    quiet = [int(world.maps.fact_row[f]) for f in range(g["n_facts"]) if int(world.fe[f]) not in mentioned]

    def run(j: int) -> list[np.ndarray]:
        s = eng.session(top_k=1 + j % 3)
        res = []
        for t in streams[j]:
            if t["reset_turn"]:
                s.reset_turn()
            res.append(eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"]).delta.copy())
        s.close()
        return res

    seq = [run(j) for j in range(16)]
    got: list[list[np.ndarray] | None] = [None] * 16
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set() and quiet:
            f = quiet[i % len(quiet)]
            eng.tombstone(f)
            eng.restore(f)
            i += 1

    def worker(j: int) -> None:
        got[j] = run(j)

    wt = threading.Thread(target=writer)
    wt.start()
    ths = [threading.Thread(target=worker, args=(j,)) for j in range(16)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    stop.set()
    wt.join()
    for j in range(16):
        res = got[j]
        assert res is not None
        assert all(np.array_equal(a, b) for a, b in zip(res, seq[j], strict=True)), f"thread {j}"
    assert eng.counts()["n_dead"] == 0


# ----------------------------------------------------------------------------- sessions
def test_session_api(world: World, tokens: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(world.bank)
    s = eng.session()
    assert s.top_k == 1 and s.turn == 0 and s.tokens == 0 and s.routes() == [] and s.route() == (-1, -math.inf)
    for bad in (0, 9, -1):
        with pytest.raises(skv.SkvError) as ei:
            s.top_k = bad
        assert ei.value.code == skv.EINVAL
    s.top_k = 4
    p = eng.params(tau_e=0.2, route_latest=0)
    for t in tokens[:30]:
        if t["q_ent"] is not None:
            eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"])
    r = s.routes()
    assert 2 <= len(r) <= 4
    assert [x for _, x in r] == sorted((x for _, x in r), reverse=True)
    assert s.route() == r[0]
    s.top_k = 2  # drops the routes beyond k at once
    assert s.routes() == r[:2]
    tok = s.tokens
    s.reset_turn()
    assert s.routes() == [] and s.turn == 1 and s.tokens == tok and s.top_k == 2
    s.reset()
    assert s.turn == 0 and s.tokens == 0 and s.top_k == 2
    # THRESH open set
    s.reset()
    pt = eng.params(route=skv.ROUTE_THRESH, tau_e=0.3)
    for t in tokens[:10]:
        if t["q_ent"] is not None:
            eng.step(s, pt, t["q_ent"], None, t["q_mid"])
    assert len(s.open_set()) >= 1


def test_route_batch(world: World) -> None:
    eng = skv.Engine.from_bank(world.bank)
    ref = Reference(world.bank.geom, world.bank.arrays)
    rng = np.random.default_rng(3)
    q = unit(world.ek[rng.integers(0, world.bank.geom["n_ent"], 50)] + 0.7 * rng.standard_normal((50, 256)) / 16)
    for probes in ((0, 0), (1, 2)):
        p = eng.params(tau_e=0.05, nprobe1=probes[0], nprobe2=probes[1])
        ents, sc, scanned = eng.route_batch(p, q, k=3, nthreads=4)
        multi = 0
        for i in range(q.shape[0]):
            rs = ref.session(3)
            ref.stage1(rs, p.to_dict(), q[i])
            n = len(rs.routes)
            multi += n > 1
            assert ents[i, :n].tolist() == rs.routes and sc[i, :n].tolist() == rs.route_s
            assert (ents[i, n:] == -1).all() and np.isneginf(sc[i, n:]).all()
        assert multi > 5
        assert (scanned > 0).all()
        if probes == (0, 0):
            assert (scanned == world.bank.geom["n_ent"]).all()
    with pytest.raises(skv.SkvError):
        eng.route_batch(eng.params(), q, k=9)


# ----------------------------------------------------------------------------- shards
def test_shard_roundtrip_and_corruption(world: World, tokens: list[dict[str, Any]], tmp_path: Path) -> None:
    eng = skv.Engine.from_bank(world.bank)
    eng.set_preset("fast", 2, 3, 0.99, 0.991)
    eng.tombstone(5)
    path = tmp_path / "bank.skv"
    eng.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bank.skv"]
    sh = skv.Engine.open(path, verify=True, nthreads=2)
    assert sh.is_shard and sh.info["version"] == 3 and sh.info["verified"] == 1 and sh.info["n_dead"] == 1
    assert sh.presets()["fast"]["nprobe2"] == 3 and sh.is_dead(5)
    assert sh.geom == eng.geom
    sh.verify(nthreads=2)
    assert sh.prefault() > 0 and sh.resident() > 0
    for preset in ("fast", "exact"):
        p = eng.params(preset, tau_e=0.45, tau=0.15)
        s1, s2 = eng.session(), sh.session()
        for t in tokens:
            a = eng.step(s1, p, t["q_ent"], t["q_rel"], t["q_mid"])
            b = sh.step(s2, p, t["q_ent"], t["q_rel"], t["q_mid"])
            assert np.array_equal(a.delta, b.delta) and np.array_equal(a.rows, b.rows) and np.array_equal(a.weights, b.weights)
    sh.close()
    raw = bytearray(path.read_bytes())
    cases = {
        "payload": (lambda b: b.__setitem__(len(b) - 100, b[len(b) - 100] ^ 0x40), skv.ECHECKSUM, True),
        "header": (lambda b: b.__setitem__(300, b[300] ^ 1), skv.ECHECKSUM, False),
        "magic_v1": (lambda b: b.__setitem__(slice(0, 8), b"SKV30Gv1"), skv.EVERSION, False),
    }
    for name, (mut, code, needs_verify) in cases.items():
        b = bytearray(raw)
        mut(b)
        bad = tmp_path / f"{name}.skv"
        bad.write_bytes(bytes(b))
        if needs_verify:
            skv.Engine.open(bad).close()  # header fine: opens without verify
        with pytest.raises(skv.SkvError) as ei:
            skv.Engine.open(bad, verify=True)
        assert ei.value.code == code, name
    trunc = tmp_path / "trunc.skv"
    trunc.write_bytes(bytes(raw[: len(raw) - 4096]))
    with pytest.raises(skv.SkvError) as ei:
        skv.Engine.open(trunc)
    assert ei.value.code == skv.EFORMAT
    with pytest.raises(skv.SkvError) as ei:
        skv.Engine.open(tmp_path / "missing.skv")
    assert ei.value.code == skv.EIO
    with pytest.raises(skv.SkvError) as ei:
        eng.verify()
    assert ei.value.code == skv.ESTATE  # RAM engine: nothing to verify


# ----------------------------------------------------------------------------- tombstones / append
def test_tombstones_match_reference(world: World, tokens: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(world.bank)
    ref = Reference(world.bank.geom, world.bank.arrays)
    rng = np.random.default_rng(9)
    nf = world.bank.geom["n_facts"]
    dead = rng.choice(nf, nf // 6, replace=False)
    for f in dead.tolist():
        eng.tombstone(f)
        ref.dead.add(f)
    assert eng.counts()["n_dead"] == len(dead) and all(eng.is_dead(f) for f in dead.tolist())
    cov = run_compare(eng, ref, tokens, eng.params(tau_e=0.45, tau=0.15), 2)
    assert cov["fired"] > 10
    for f in dead.tolist():
        eng.restore(f)
    assert eng.counts()["n_dead"] == 0
    with pytest.raises(skv.SkvError) as ei:
        eng.tombstone(nf + 5)
    assert ei.value.code == skv.ERANGE
    # build-time tombstones (caller ids) persist through the bitmap
    w2 = make_world(seed=21, dead=[0, 3, 7])
    e2 = skv.Engine.from_bank(w2.bank)
    assert e2.counts()["n_dead"] == 3 and all(e2.is_dead(int(w2.maps.fact_row[f])) for f in (0, 3, 7))


def test_append(world: World) -> None:
    eng = skv.Engine.from_bank(world.bank)
    g = eng.geom
    rng = np.random.default_rng(4)
    with pytest.raises(skv.SkvError) as ei:
        eng.append_entity(unit(rng.standard_normal(g["d_gate"])))
    assert ei.value.code == skv.ESTATE
    eng.reserve_append(4, 2)
    with pytest.raises(skv.SkvError):
        eng.reserve_append(4, 2)
    key = unit(rng.standard_normal(g["d_gate"]))
    e_new = eng.append_entity(key)
    assert e_new == g["n_ent"]
    kf = unit(rng.standard_normal((g["n_layers"], g["kpf"], g["d"])))
    vf = (0.05 * rng.standard_normal((g["n_layers"], g["vpf"], g["d"]))).astype(np.float32)
    f_new = eng.append_fact(e_new, 1, kf, vf)
    assert f_new == g["n_facts"] and eng.fact_info(f_new) == (e_new, 1)
    c = eng.counts()
    assert c["n_facts"] == g["n_facts"] + 1 and c["n_ent"] == g["n_ent"] + 1
    s = eng.session()
    q_rel = unit(world.rp[1])
    out = eng.step(s, eng.params(tau_e=0.5, tau=0.2), key, q_rel, kf[:, 0])
    assert s.route()[0] == e_new
    assert all(f_new * g["kpf"] in out.rows[li, : out.n_fired[li]].tolist() for li in range(g["n_layers"]))
    eng.tombstone(f_new)
    out2 = eng.step(s, eng.params(tau_e=0.5, tau=0.2), key, q_rel, kf[:, 0])
    assert out2.n_fired.sum() == 0
    with pytest.raises(skv.SkvError) as ei:
        eng.save("/nonexistent-dir/x.skv")
    assert ei.value.code == skv.ESTATE
    for _ in range(3):
        eng.append_fact(e_new, 0, kf, vf)
    with pytest.raises(skv.SkvError) as ei:
        eng.append_fact(e_new, 0, kf, vf)
    assert ei.value.code == skv.EFULL
    with pytest.raises(ValueError):
        eng.append_fact(e_new, 0, kf[:1], vf)


# ----------------------------------------------------------------------------- presets
def test_calibration(world: World, tmp_path: Path) -> None:
    eng = skv.Engine.from_bank(world.bank)
    assert eng.presets()["fast"] == {"nprobe1": 0, "nprobe2": 0, "target": 0.0, "recall": -1.0}
    rng = np.random.default_rng(8)
    n = 400
    q = unit(world.ek[rng.integers(0, world.bank.geom["n_ent"], n)] + 0.6 * rng.standard_normal((n, 256)) / 16)
    p = eng.params(tau_e=0.4)
    cal = skv.calibrate_presets(eng, q, p, nthreads=4)
    pr = cal["presets"]
    assert pr["fast"]["cost"] <= pr["balanced"]["cost"] <= pr["strict"]["cost"]
    for name, t in (("fast", 0.99), ("balanced", 0.993), ("strict", 0.995)):
        assert pr[name]["recall"] >= t
        got = eng.get_preset(name)
        assert (got["nprobe1"], got["nprobe2"]) == (pr[name]["nprobe1"], pr[name]["nprobe2"])
        pp = eng.params(name, tau_e=0.4)
        ents, _, _ = eng.route_batch(pp, q, k=1)
        exact, _, _ = eng.route_batch(eng.params("exact", tau_e=0.4), q, k=1)
        assert skv.routing_recall(exact, ents)[0] == pytest.approx(pr[name]["recall"])
    assert eng.get_preset("exact") == {"nprobe1": 0, "nprobe2": 0, "target": 1.0, "recall": 1.0}
    with pytest.raises(skv.SkvError):
        eng.set_preset("exact", 1, 1, 1.0, 1.0)
    with pytest.raises(skv.SkvError):
        eng.set_preset("fast", 0, 0, float("nan"), 0.5)
    eng.save(tmp_path / "cal.skv")
    with skv.Engine.open(tmp_path / "cal.skv") as sh:
        assert sh.presets() == eng.presets()


# ----------------------------------------------------------------------------- packing / misc
def test_packing_matches_reference() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((50, 256)).astype(np.float32)
    x[3] = 0.0
    x[4, :64] = 0.0
    for got, exp in zip(skv.quant_c6_keys(x, 2), quant_c6_keys_ref(x), strict=True):
        assert np.array_equal(got, exp)
    for got, exp in zip(skv.quant_c6_vals(x, 2), quant_c6_vals_ref(x), strict=True):
        assert np.array_equal(got, exp)
    bad = x.copy()
    bad[1, 5] = np.nan
    with pytest.raises(skv.SkvError):
        skv.quant_c6_keys(bad)


def test_sic_mad_matches_reference() -> None:
    rng = np.random.default_rng(12)
    d, m, nq = 256, 40, 6
    kx = unit(rng.standard_normal((m, d)))
    kc, kh, ku, _ = skv.quant_c6_keys(kx)
    vx = (0.1 * rng.standard_normal((m, d))).astype(np.float32)
    vc, vh, vnz = skv.quant_c6_vals(vx)
    q = unit(kx[rng.integers(0, m, nq)] + 0.3 * rng.standard_normal((nq, d)) / 16)
    kind = np.zeros(m, np.uint8)
    kind[::5] = 1
    idx = np.arange(m, dtype=np.int64)
    got = skv.sic_mad(
        q, kind, idx, kcodes=kc, khs=kh, ku=ku, frow=kx, vkind=0, vcodes=vc, vhs=vh, vnz=vnz, tau=0.05, kappa=1.0, n_steps=3
    )
    exp = sic_mad_ref(q, None, kind, idx, kc, kh, ku, kx, 0, vc, vh, vnz, None, 0.05, 1.0, 3)
    rows, wts, s1, delta = got
    assert np.array_equal(rows, exp[0]) and (rows[:, 0] >= 0).any()
    live = rows >= 0
    assert np.array_equal(wts[live], exp[1][live])
    assert np.array_equal(s1, exp[2]) and np.array_equal(delta, exp[3])


def test_errors(world: World, tokens: list[dict[str, Any]]) -> None:
    eng = skv.Engine.from_bank(world.bank)
    s = eng.session()
    t = tokens[0]
    p = eng.params()
    with pytest.raises(ValueError):
        eng.step(s, p, t["q_ent"][:10], t["q_rel"], t["q_mid"])
    bad = t["q_mid"].copy()
    bad[0, 0] = np.inf
    with pytest.raises(skv.SkvError) as ei:
        eng.step(s, p, t["q_ent"], t["q_rel"], bad)
    assert ei.value.code == skv.EINVAL
    with pytest.raises(skv.SkvError):
        eng.step(s, p.replace(k=0), t["q_ent"], t["q_rel"], t["q_mid"])
    with pytest.raises(skv.SkvError):
        eng.step(s, p.replace(tau=float("nan")), t["q_ent"], t["q_rel"], t["q_mid"])
    with pytest.raises(skv.SkvError) as ei:
        eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"], layer0=world.n_layers)
    assert ei.value.code in (skv.EINVAL, skv.ERANGE)
    with pytest.raises(ValueError):
        eng.step(s, p, t["q_ent"], t["q_rel"], t["q_mid"], out=np.empty((1, 3), np.float32))
    assert s.tokens == 0  # failed steps leave the session unchanged
    with pytest.raises(skv.SkvError):
        eng.fact_info(-1)
    with pytest.raises(ValueError):
        make_world(E=10, F=10, d=200)
    with pytest.raises(ValueError):
        skv.build_bank(
            world.ek[:5], np.zeros(4, np.int64), np.zeros(4, np.int64), world.rp, world.keys[:, :4], world.vals[:, :4]
        )  # entities 1..4 own no fact


def test_library_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert VARIANTS[-1] == "scalar"
    monkeypatch.setenv("SKV_ENGINE_VARIANT", "bogus")
    with pytest.raises(ValueError):
        _lib.default_variant()
    monkeypatch.setenv("SKV_ENGINE_VARIANT", "scalar")
    assert _lib.default_variant() == "scalar"
    for v in VARIANTS:
        lib = _lib.load(v)
        assert lib.skv_simd_path() == _lib.SIMD_PATH[v]
        assert skv.version(v) == "2.0.0" and "shard=v3" in skv.build_info(v)
    assert skv.xxh64(b"abc") == 0x44BC2CF5AD770999
    assert skv.xxh64(b"") == 0xEF46DB3751D8E999


def test_torch_zero_copy(world: World, tokens: list[dict[str, Any]]) -> None:
    torch = pytest.importorskip("torch")
    from skv_engine import torch_bridge as tb

    eng = skv.Engine.from_bank(world.bank)
    p = eng.params(tau_e=0.45, tau=0.15)
    s1, s2 = eng.session(), eng.session()
    out = torch.zeros(world.n_layers, eng.geom["d"], dtype=torch.float32)
    ptr = out.data_ptr()
    for t in tokens[:20]:
        te = None if t["q_ent"] is None else torch.from_numpy(t["q_ent"])
        tr = None if t["q_rel"] is None else torch.from_numpy(t["q_rel"])
        delta, _ = tb.step(eng, s1, p, te, tr, torch.from_numpy(t["q_mid"]), out=out)
        ref = eng.step(s2, p, t["q_ent"], t["q_rel"], t["q_mid"]).delta
        assert delta.data_ptr() == ptr and np.array_equal(delta.numpy(), ref)
    d2, _ = tb.step(eng, eng.session(), p, None, None, torch.from_numpy(tokens[0]["q_mid"]))
    assert d2.dtype == torch.float32
    with pytest.raises(TypeError):
        tb.step(eng, s1, p, None, None, torch.zeros(world.n_layers, eng.geom["d"], dtype=torch.float64))
    with pytest.raises(ValueError):
        tb.step(eng, s1, p, None, None, torch.zeros(eng.geom["d"], world.n_layers).t())
