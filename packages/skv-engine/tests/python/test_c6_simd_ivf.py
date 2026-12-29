"""Tests for fused c6 SIMD kernels (scalar / AVX2 / AVX-512) and 2-level mmap C6IVFIndex."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import skv_engine as skv
from skv_engine import _lib as L


def _unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


@pytest.mark.parametrize("d", [128, 3584, 4096])
def test_fused_c6_dot_parity(d: int) -> None:
    rng = np.random.default_rng(100 + d)
    n = 256
    x = _unit_rows(rng.standard_normal((n, d)).astype(np.float32))
    q = _unit_rows(rng.standard_normal((1, d)).astype(np.float32))[0]
    codes, hs, u, _ = skv.quant_c6_keys(x, nthreads=4)
    batch1 = skv.c6_dot_batch(codes, hs, u, q, nthreads=1)
    batch4 = skv.c6_dot_batch(codes, hs, u, q, nthreads=4)
    np.testing.assert_array_equal(batch1, batch4)

    max_a2 = 0.0
    max_a5 = 0.0
    for i in range(n):
        s_sc = skv.c6_dot(codes[i], hs[i], float(u[i]), q, isa="scalar")
        s_a2 = skv.c6_dot(codes[i], hs[i], float(u[i]), q, isa="avx2")
        s_a5 = skv.c6_dot(codes[i], hs[i], float(u[i]), q, isa="avx512")
        s_au = skv.c6_dot(codes[i], hs[i], float(u[i]), q, isa="auto")
        max_a2 = max(max_a2, abs(s_a2 - s_sc))
        max_a5 = max(max_a5, abs(s_a5 - s_sc))
        assert s_au == float(batch1[i])
    assert max_a2 <= 1e-5
    assert max_a5 <= 1e-5


def test_zero_abi_break() -> None:
    lib = L.load()
    assert skv.version() == "2.0.0"
    assert int(lib.skv_sizeof(9)) == 0
    assert skv.c6_dot_isa() in (0, 1, 2)


def test_c6_ivf_roundtrip_and_recall(tmp_path: Path) -> None:
    rng = np.random.default_rng(34)
    d = 256
    n_coarse = 4
    fpc = 4
    n_fine = n_coarse * fpc
    per_fine = 32
    n_keys = n_fine * per_fine

    c1 = _unit_rows(rng.standard_normal((n_coarse, d)).astype(np.float32))
    c2_list = []
    keys_list = []
    for c in range(n_coarse):
        for _ in range(fpc):
            fc = _unit_rows((c1[c : c + 1] + 0.05 * rng.standard_normal((1, d))).astype(np.float32))[0]
            c2_list.append(fc)
            pts = _unit_rows((fc[None, :] + 0.02 * rng.standard_normal((per_fine, d))).astype(np.float32))
            keys_list.append(pts)
    c2 = np.stack(c2_list)
    keys = np.concatenate(keys_list, axis=0)
    ids = np.arange(5000, 5000 + n_keys, dtype=np.int64)[::-1].copy()

    c1_off = np.arange(0, n_fine + 1, fpc, dtype=np.int64)
    c2_off = np.arange(0, n_keys + 1, per_fine, dtype=np.int64)

    c1p = skv.c6_pack_rows(c1, nthreads=2)
    c2p = skv.c6_pack_rows(c2, nthreads=2)
    kp = skv.c6_pack_rows(keys, nthreads=4)
    asgn, _ = skv.c6_assign(keys, c2p, nthreads=4)
    expected = np.repeat(np.arange(n_fine, dtype=np.int32), per_fine)
    assert np.array_equal(asgn, expected)

    p_flat = tmp_path / "flat.ivf"
    p_ivf2 = tmp_path / "ivf2.ivf"
    p_stream = tmp_path / "stream.ivf"

    skv.C6IVFIndex.save(p_flat, kp, d=d, key_ids=ids)
    skv.C6IVFIndex.save(
        p_ivf2,
        kp,
        d=d,
        n_coarse=n_coarse,
        n_fine=n_fine,
        default_nprobe1=2,
        default_nprobe2=4,
        c1_packed=c1p,
        c1_off=c1_off,
        c2_packed=c2p,
        c2_off=c2_off,
        key_ids=ids,
    )
    w = skv.C6IVFWriter(
        p_stream,
        n_keys=n_keys,
        d=d,
        n_coarse=n_coarse,
        n_fine=n_fine,
        default_nprobe1=2,
        default_nprobe2=4,
        c1_packed=c1p,
        c1_off=c1_off,
        c2_packed=c2p,
        c2_off=c2_off,
    )
    w.write_slots(0, kp[:128], ids[:128])
    w.write_slots(128, kp[128:], ids[128:])
    w.finish(nthreads=2)

    with (
        skv.C6IVFIndex.open(p_flat, verify=True) as idx_f,
        skv.C6IVFIndex.open(p_ivf2, verify=True) as idx_2,
        skv.C6IVFIndex.open(p_stream, verify=True) as idx_s,
    ):
        assert idx_f.info["n_coarse"] == 0
        assert idx_2.info["n_coarse"] == n_coarse
        assert idx_2.info["n_fine"] == n_fine
        assert idx_s.info["file_bytes"] == idx_2.info["file_bytes"]
        idx_2.verify(nthreads=2)
        assert idx_2.resident(3) >= 0
        idx_2.evict(2)

        queries = keys[rng.choice(n_keys, 24, replace=False)]
        ns, bids, bsc, bstats = idx_2.bench(queries, k=8, n_warm=4, nthreads=4)
        assert ns.shape == (24,) and (ns >= 0).all()
        assert all(s["used_exact"] == 0 for s in bstats)

        hits1 = 0
        for qi, q in enumerate(queries):
            r_ex = idx_f.query(q, k=8, nthreads=1)
            r_1 = idx_2.query(q, k=8, nthreads=1)
            r_4 = idx_2.query(q, k=8, nthreads=4)
            r_s = idx_s.query(q, k=8, nthreads=2)
            r_force_ex = idx_2.query(q, k=8, nprobe1=0, nprobe2=0, nthreads=4)
            np.testing.assert_array_equal(r_1.ids, r_4.ids)
            np.testing.assert_array_equal(r_1.scores, r_4.scores)
            np.testing.assert_array_equal(r_1.ids, r_s.ids)
            np.testing.assert_array_equal(r_1.ids, bids[qi])
            np.testing.assert_array_equal(r_ex.ids, r_force_ex.ids)
            hits1 += int(r_1.ids[0] == r_ex.ids[0])
        assert hits1 == len(queries)

    # Corrupt a header byte and verify SKV_ECHECKSUM rejection
    raw = bytearray(p_ivf2.read_bytes())
    raw[20] ^= 0xFF
    p_ivf2.write_bytes(bytes(raw))
    with pytest.raises(skv.SkvError) as exc_info:
        skv.C6IVFIndex.open(p_ivf2, verify=True)
    assert exc_info.value.code == skv.ECHECKSUM
