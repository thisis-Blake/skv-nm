"""Fused c6 SIMD dot products and zero-copy mmap 2-level coarse-centroid IVF index."""

from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _lib as L
from .engine import _check

F32 = npt.NDArray[np.float32]
I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]
U8 = npt.NDArray[np.uint8]
U16 = npt.NDArray[np.uint16]

IVF_EXACT_THRESHOLD = 50_000


def c6_dot_isa(variant: str | None = None) -> int:
    """Active ISA for skv_c6_dot: 2 = AVX-512F, 1 = AVX2+FMA, 0 = scalar."""
    return int(L.load(variant).skv_c6_dot_isa())


def c6_dot(
    codes: U8,
    hs: U16,
    u: float,
    q: F32,
    *,
    isa: str = "auto",
    variant: str | None = None,
) -> float:
    """Single-row fused c6 float32 dot product (isa: 'auto', 'avx512', 'avx2', 'scalar')."""
    lib = L.load(variant)
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    h = np.ascontiguousarray(hs, dtype=np.uint16)
    qf = np.ascontiguousarray(q, dtype=np.float32)
    d = int(qf.size)
    if c.size != d // 2 or h.size != d // 64:
        raise ValueError(f"inconsistent c6 row shapes for d={d}: codes={c.shape}, hs={h.shape}")
    fn_map = {
        "auto": lib.skv_c6_dot,
        "avx512": lib.skv_c6_dot_avx512,
        "avx2": lib.skv_c6_dot_avx2,
        "scalar": lib.skv_c6_dot_scalar,
    }
    if isa not in fn_map:
        raise ValueError(f"unknown isa={isa!r}")
    return float(fn_map[isa](c.ctypes.data, h.ctypes.data, float(u), qf.ctypes.data, d))


def c6_dot_batch(
    codes: U8,
    hs: U16,
    u: F32,
    q: F32,
    *,
    nthreads: int = 1,
    variant: str | None = None,
) -> F32:
    """Batch fused c6 SIMD dot products over N contiguous c6 rows against query q."""
    lib = L.load(variant)
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    h = np.ascontiguousarray(hs, dtype=np.uint16)
    uf = np.ascontiguousarray(u, dtype=np.float32)
    qf = np.ascontiguousarray(q, dtype=np.float32)
    n = int(c.shape[0])
    d = int(qf.size)
    if c.shape != (n, d // 2) or h.shape != (n, d // 64) or uf.shape != (n,):
        raise ValueError(f"inconsistent batch shapes: codes={c.shape}, hs={h.shape}, u={uf.shape}, d={d}")
    out = np.empty(n, dtype=np.float32)
    rc = lib.skv_c6_dot_batch(c.ctypes.data, h.ctypes.data, uf.ctypes.data, n, d, qf.ctypes.data, out.ctypes.data, nthreads)
    _check(lib, rc, "c6_dot_batch")
    return out


def c6_row_stride(d: int, variant: str | None = None) -> int:
    """64-byte-aligned packed c6 row byte stride for dimension d."""
    return int(L.load(variant).skv_c6_row_stride(int(d)))


def c6_pack_rows(x: Any, *, nthreads: int = 1, variant: str | None = None) -> U8:
    """Pack float32 rows (m, d) directly into 64B-aligned packed c6 rows (m, stride)."""
    lib = L.load(variant)
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if xf.ndim != 2:
        raise ValueError(f"expected 2D array, got {xf.shape}")
    m, d = int(xf.shape[0]), int(xf.shape[1])
    stride = int(lib.skv_c6_row_stride(d))
    if stride <= 0:
        raise ValueError(f"invalid dimension d={d}")
    packed = np.empty((m, stride), dtype=np.uint8)
    rc = lib.skv_c6_pack_rows(xf.ctypes.data, m, d, packed.ctypes.data, int(nthreads))
    _check(lib, rc, "c6_pack_rows")
    return packed


def c6_assign(
    x: Any,
    cent_packed: U8,
    *,
    nthreads: int = 1,
    variant: str | None = None,
) -> tuple[I32, F32]:
    """Assign float32 rows (m, d) to nearest packed c6 centroid using fused SIMD."""
    lib = L.load(variant)
    xf = np.ascontiguousarray(x, dtype=np.float32)
    cp = np.ascontiguousarray(cent_packed, dtype=np.uint8)
    m, d = int(xf.shape[0]), int(xf.shape[1])
    n_cent = int(cp.shape[0])
    stride = int(lib.skv_c6_row_stride(d))
    if cp.ndim != 2 or cp.shape[1] != stride:
        raise ValueError(f"cent_packed shape {cp.shape} does not match stride {stride} for d={d}")
    out_idx = np.empty(m, dtype=np.int32)
    out_sc = np.empty(m, dtype=np.float32)
    rc = lib.skv_c6_assign(
        xf.ctypes.data, m, d, cp.ctypes.data, n_cent, int(nthreads), out_idx.ctypes.data, out_sc.ctypes.data
    )
    _check(lib, rc, "c6_assign")
    return out_idx, out_sc


def _struct_dict(s: ct.Structure) -> dict[str, int]:
    return {str(f[0]): int(getattr(s, str(f[0]))) for f in s._fields_}


class C6IVFWriter:
    """Streaming out-of-core writer for 0-, 1-, or 2-level SKVIVF01 mmap shards."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        n_keys: int,
        d: int,
        n_coarse: int = 0,
        n_fine: int = 0,
        default_nprobe1: int = 0,
        default_nprobe2: int = 0,
        c1_packed: U8 | None = None,
        c1_off: I64 | None = None,
        c2_packed: U8 | None = None,
        c2_off: I64 | None = None,
        variant: str | None = None,
    ) -> None:
        self._lib = L.load(variant)
        self._ptr: int | None = None
        c1p = None if c1_packed is None else np.ascontiguousarray(c1_packed, dtype=np.uint8)
        c1o = None if c1_off is None else np.ascontiguousarray(c1_off, dtype=np.int64)
        c2p = None if c2_packed is None else np.ascontiguousarray(c2_packed, dtype=np.uint8)
        c2o = None if c2_off is None else np.ascontiguousarray(c2_off, dtype=np.int64)
        err = ct.c_int(0)
        ptr = self._lib.skv_c6_ivf_writer_open(
            os.fsencode(path),
            int(n_keys),
            int(d),
            int(n_coarse),
            int(n_fine),
            int(default_nprobe1),
            int(default_nprobe2),
            0 if c1p is None else c1p.ctypes.data,
            0 if c1o is None else c1o.ctypes.data,
            0 if c2p is None else c2p.ctypes.data,
            0 if c2o is None else c2o.ctypes.data,
            ct.byref(err),
        )
        if not ptr:
            _check(self._lib, err.value, "c6_ivf_writer_open")
        self._ptr = int(ptr)
        self._stride = int(self._lib.skv_c6_row_stride(int(d)))

    def write_slots(self, slot_start: int, packed_rows: U8, key_ids: I64 | None = None) -> None:
        if not self._ptr:
            raise RuntimeError("writer already closed")
        pr = np.ascontiguousarray(packed_rows, dtype=np.uint8)
        if pr.ndim != 2 or pr.shape[1] != self._stride:
            raise ValueError(f"packed_rows shape {pr.shape} does not match stride {self._stride}")
        count = int(pr.shape[0])
        ids = None if key_ids is None else np.ascontiguousarray(key_ids, dtype=np.int64)
        if ids is not None and ids.size != count:
            raise ValueError(f"key_ids size {ids.size} != count {count}")
        rc = self._lib.skv_c6_ivf_writer_write_slots(
            self._ptr, int(slot_start), count, pr.ctypes.data, 0 if ids is None else ids.ctypes.data
        )
        _check(self._lib, rc, "c6_ivf_writer_write_slots")

    def finish(self, nthreads: int = 4) -> None:
        if not self._ptr:
            return
        ptr = self._ptr
        self._ptr = None
        rc = self._lib.skv_c6_ivf_writer_finish(ptr, int(nthreads))
        _check(self._lib, rc, "c6_ivf_writer_finish")

    def abort(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.skv_c6_ivf_writer_abort(ptr)

    def __del__(self) -> None:
        self.abort()


@dataclass
class C6IVFQueryResult:
    ids: I64
    scores: F32
    stats: dict[str, int]


class C6IVFIndex:
    """Zero-copy mmap 2-level coarse-centroid c6 IVF index."""

    def __init__(self, ptr: int, lib: ct.CDLL, info: dict[str, int]) -> None:
        self._ptr: int | None = ptr
        self._lib = lib
        self.info = info

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        verify: bool = False,
        willneed: bool = False,
        kv_random: bool = True,
        populate: bool = False,
        nthreads: int = 1,
        variant: str | None = None,
    ) -> C6IVFIndex:
        lib = L.load(variant)
        opts = L.OpenOpts(int(willneed), int(kv_random), int(populate), int(verify), int(nthreads))
        info = L.C6IvfInfo()
        err = ct.c_int(0)
        ptr = lib.skv_c6_ivf_open(os.fsencode(path), ct.byref(opts), ct.byref(info), ct.byref(err))
        if not ptr:
            _check(lib, err.value, f"c6_ivf_open({Path(path).name})")
        return cls(int(ptr), lib, _struct_dict(info))

    @classmethod
    def save(
        cls,
        path: str | os.PathLike[str],
        packed_keys: U8,
        *,
        d: int,
        n_coarse: int = 0,
        n_fine: int = 0,
        default_nprobe1: int = 0,
        default_nprobe2: int = 0,
        c1_packed: U8 | None = None,
        c1_off: I64 | None = None,
        c2_packed: U8 | None = None,
        c2_off: I64 | None = None,
        key_ids: I64 | None = None,
        variant: str | None = None,
    ) -> None:
        lib = L.load(variant)
        pk = np.ascontiguousarray(packed_keys, dtype=np.uint8)
        n_keys = int(pk.shape[0])
        c1p = None if c1_packed is None else np.ascontiguousarray(c1_packed, dtype=np.uint8)
        c1o = None if c1_off is None else np.ascontiguousarray(c1_off, dtype=np.int64)
        c2p = None if c2_packed is None else np.ascontiguousarray(c2_packed, dtype=np.uint8)
        c2o = None if c2_off is None else np.ascontiguousarray(c2_off, dtype=np.int64)
        ids = None if key_ids is None else np.ascontiguousarray(key_ids, dtype=np.int64)
        rc = lib.skv_c6_ivf_save(
            os.fsencode(path),
            n_keys,
            int(d),
            int(n_coarse),
            int(n_fine),
            int(default_nprobe1),
            int(default_nprobe2),
            0 if c1p is None else c1p.ctypes.data,
            0 if c1o is None else c1o.ctypes.data,
            0 if c2p is None else c2p.ctypes.data,
            0 if c2o is None else c2o.ctypes.data,
            pk.ctypes.data,
            0 if ids is None else ids.ctypes.data,
        )
        _check(lib, rc, "c6_ivf_save")

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = None
            self._lib.skv_c6_ivf_free(ptr)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> C6IVFIndex:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _handle(self) -> int:
        if not self._ptr:
            raise RuntimeError("C6IVFIndex is closed")
        return self._ptr

    def verify(self, nthreads: int = 1) -> None:
        rc = self._lib.skv_c6_ivf_verify(self._handle(), int(nthreads))
        _check(self._lib, rc, "c6_ivf_verify")

    def resident(self, which: int = 3) -> int:
        r = int(self._lib.skv_c6_ivf_resident(self._handle(), int(which)))
        if r < 0:
            _check(self._lib, r, "c6_ivf_resident")
        return r

    def evict(self, which: int = 3, mode: int = 0) -> None:
        rc = self._lib.skv_c6_ivf_evict(self._handle(), int(which), int(mode))
        _check(self._lib, rc, "c6_ivf_evict")

    def query(
        self,
        q: Any,
        *,
        k: int = 8,
        nprobe1: int = -1,
        nprobe2: int = -1,
        nthreads: int = 1,
    ) -> C6IVFQueryResult:
        qf = np.ascontiguousarray(q, dtype=np.float32).ravel()
        if qf.size != self.info["d"]:
            raise ValueError(f"query length {qf.size} != d={self.info['d']}")
        out_ids = np.empty(int(k), dtype=np.int64)
        out_sc = np.empty(int(k), dtype=np.float32)
        st = L.C6IvfStats()
        rc = self._lib.skv_c6_ivf_query(
            self._handle(),
            qf.ctypes.data,
            int(k),
            int(nprobe1),
            int(nprobe2),
            int(nthreads),
            out_ids.ctypes.data,
            out_sc.ctypes.data,
            ct.byref(st),
        )
        _check(self._lib, rc, "c6_ivf_query")
        return C6IVFQueryResult(ids=out_ids, scores=out_sc, stats=_struct_dict(st))

    def bench(
        self,
        queries: Any,
        *,
        k: int = 8,
        nprobe1: int = -1,
        nprobe2: int = -1,
        flush_bytes: int = 0,
        n_warm: int = 10,
        nthreads: int = 1,
    ) -> tuple[I64, I64, F32, list[dict[str, int]]]:
        qf = np.ascontiguousarray(queries, dtype=np.float32)
        if qf.ndim != 2 or qf.shape[1] != self.info["d"]:
            raise ValueError(f"queries shape {qf.shape} != (nq, {self.info['d']})")
        nq = int(qf.shape[0])
        ns_out = np.empty(nq, dtype=np.int64)
        out_ids = np.empty((nq, int(k)), dtype=np.int64)
        out_sc = np.empty((nq, int(k)), dtype=np.float32)
        stats_arr = (L.C6IvfStats * nq)()
        rc = self._lib.skv_c6_ivf_bench(
            self._handle(),
            qf.ctypes.data,
            nq,
            int(k),
            int(nprobe1),
            int(nprobe2),
            int(flush_bytes),
            int(n_warm),
            int(nthreads),
            ns_out.ctypes.data,
            out_ids.ctypes.data,
            out_sc.ctypes.data,
            ct.cast(stats_arr, ct.c_void_p),
        )
        _check(self._lib, rc, "c6_ivf_bench")
        stats_list = [_struct_dict(stats_arr[i]) for i in range(nq)]
        return ns_out, out_ids, out_sc, stats_list
