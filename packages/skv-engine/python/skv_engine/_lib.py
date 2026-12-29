"""Finding, building and loading the skv-engine shared library (ctypes, no other dependency).

Variants: ``vnni`` (AVX-512 VNNI), ``avx2`` (AVX2 + FMA + F16C), ``scalar`` (portable C),
``native`` (``-march=native``, on-demand builds only). The best variant this CPU supports is chosen
from ``/proc/cpuinfo`` unless ``SKV_ENGINE_VARIANT`` names one. Every variant returns bit-identical
results; they differ only in speed.

Lookup order for a variant: ``SKV_ENGINE_LIB`` (explicit path), the libraries compiled into the
installed package (``skv_engine/_lib``), then an on-demand build of the bundled C sources into
``SKV_ENGINE_BUILD_DIR`` (default ``$XDG_CACHE_HOME/skv-engine``), named by a hash of the sources
and flags.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent

VARIANTS = ("vnni", "avx2", "scalar", "native")
SIMD_PATH = {"vnni": 2, "avx2": 1, "scalar": 0}
CFLAGS: dict[str, list[str]] = {
    "vnni": ["-O3", "-march=x86-64-v4", "-mavx512vnni"],
    "avx2": ["-O3", "-march=x86-64-v3"],
    "scalar": ["-O3", "-march=x86-64", "-DSKV_FORCE_SCALAR"],
    "native": ["-O3", "-march=native"],
}
COMMON = ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-ffp-contract=off", "-fopenmp", "-fPIC"]
LINK = ["-shared", "-lm", "-lpthread"]

P = ct.c_void_p
i32, i64, f32, f64 = ct.c_int32, ct.c_int64, ct.c_float, ct.c_double


# ----------------------------------------------------------------------------- C structs
class Geom(ct.Structure):
    _fields_ = [
        ("d", i32),
        ("d_gate", i32),
        ("d_rel", i32),
        ("n_layers", i32),
        ("n_arena", i32),
        ("kpf", i32),
        ("vpf", i32),
        ("ent_fmt", i32),
        ("n_facts", i64),
        ("n_ent", i64),
        ("n_rel", i32),
        ("n_coarse", i32),
        ("n_fine", i32),
        ("w_rank", i32),
        ("has_wdiag", i32),
        ("view_shift", i64),
        ("n_dec", i32),
        ("has_rel_veto", i32),
    ]


ARRAY_FIELDS = (
    "ent_codes ent_hs ent_u ent_l1 ent_fact_off c1_codes c1_scale c1_l1 c1_off c2_codes c2_scale "
    "c2_l1 c2_off rel_codes rel_scale rel_l1 rel_gram w_diag w_u fact_rel fact_ent key_codes "
    "key_hs key_u key_l1 val_codes val_hs val_nz val_rank val_base dead dec_codes dec_scale dec_l1 "
    "rel_veto"
).split()


class Arrays(ct.Structure):
    _fields_ = [(n, P) for n in ARRAY_FIELDS]


class Params(ct.Structure):
    _fields_ = [
        ("mode", i32),
        ("k", i32),
        ("tau", f32),
        ("tau_e", f32),
        ("route", i32),
        ("route_latest", i32),
        ("tau_c1", f32),
        ("nprobe1", i32),
        ("nprobe2", i32),
        ("rel_mode", i32),
        ("tau_r", f32),
        ("tau_ood", f32),
        ("rel_margin", f32),
        ("res_max", f32),
        ("res_m", i32),
        ("gated", i32),
        ("accumulate", i32),
        ("ent_margin", f32),
        ("veto_flags", i32),
        ("dec_margin", f32),
    ]


STAT_NAMES = (
    "ent_scanned ent_rescored lists1 lists2 cent_scored c1_gated c1_best ent_new_open n_open "
    "route_ent route_score rel_open rel_rescored rel_best rel_s1 rel_s2 rel_resid rel_veto n_cand "
    "rows_scanned rows_rescored n_fired ns_stage1 ns_stage2 ns_stage3 ent_top1 ent_top2 ent_s1 ent_s2 "
    "ent_margin ent_veto ent_carried dec_best dec_s dec_margin"
).split()
STAT_DOUBLE = {
    "c1_best",
    "route_score",
    "rel_s1",
    "rel_s2",
    "rel_resid",
    "ent_s1",
    "ent_s2",
    "ent_margin",
    "dec_s",
    "dec_margin",
}


class Stats(ct.Structure):
    _fields_ = [(n, f64 if n in STAT_DOUBLE else i64) for n in STAT_NAMES]


class OpenOpts(ct.Structure):
    _fields_ = [
        ("willneed", i32),
        ("kv_random", i32),
        ("populate", i32),
        ("verify", i32),
        ("nthreads", i32),
    ]


class Info(ct.Structure):
    _fields_ = [
        ("file_bytes", i64),
        ("gate_bytes", i64),
        ("kv_bytes", i64),
        ("open_ns", i64),
        ("gate_off", i64),
        ("kv_off", i64),
        ("version", i64),
        ("verified", i64),
        ("verify_ns", i64),
        ("n_dead", i64),
    ]


class Preset(ct.Structure):
    _fields_ = [("nprobe1", i32), ("nprobe2", i32), ("target", f32), ("recall", f32)]


class CompactOpts(ct.Structure):
    _fields_ = [("verify_src", i32), ("verify_dst", i32), ("compare_rows", i32), ("nthreads", i32)]


COMPACT_INFO_NAMES = (
    "src_facts src_ent dst_facts dst_ent removed_facts removed_ent src_bytes dst_bytes rows_compared "
    "row_mismatches ns_total ns_plan ns_copy ns_hash ns_sync ns_verify"
).split()


class CompactInfo(ct.Structure):
    _fields_ = [(n, i64) for n in COMPACT_INFO_NAMES]


class C6IvfInfo(ct.Structure):
    _fields_ = [
        ("n_keys", i64),
        ("d", i32),
        ("n_coarse", i32),
        ("n_fine", i32),
        ("default_nprobe1", i32),
        ("default_nprobe2", i32),
        ("row_stride", i64),
        ("file_bytes", i64),
        ("meta_bytes", i64),
        ("keys_bytes", i64),
        ("open_ns", i64),
        ("verify_ns", i64),
        ("verified", i32),
        ("isa", i32),
    ]


class C6IvfStats(ct.Structure):
    _fields_ = [
        ("coarse_scored", i64),
        ("fine_scored", i64),
        ("keys_scored", i64),
        ("ns_coarse", i64),
        ("ns_fine", i64),
        ("ns_scan", i64),
        ("ns_total", i64),
        ("used_exact", i32),
    ]


_STRUCTS = (Geom, Arrays, Params, Stats, OpenOpts, Info, Preset, CompactOpts, CompactInfo)

_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "skv_version": (ct.c_char_p, []),
    "skv_build_info": (ct.c_char_p, []),
    "skv_simd_path": (ct.c_int, []),
    "skv_strerror": (ct.c_char_p, [ct.c_int]),
    "skv_sizeof": (ct.c_size_t, [ct.c_int]),
    "skv_xxh64": (ct.c_uint64, [P, ct.c_size_t, ct.c_uint64]),
    "skv_h2f": (f32, [ct.c_uint16]),
    "skv_f2h": (ct.c_uint16, [f32]),
    "skv_quant_c6_keys": (ct.c_int, [P, i64, i32, P, P, P, P, ct.c_int]),
    "skv_quant_c6_vals": (ct.c_int, [P, i64, i32, P, P, P, ct.c_int]),
    "skv_quant_u4": (ct.c_int, [P, i64, i32, P, P, P, ct.c_int]),
    "skv_quantize_query": (ct.c_int, [P, i32, P, P, P]),
    "skv_u4_gram": (ct.c_int, [P, P, i32, i32, P]),
    "skv_c6_exact": (f64, [P, P, f32, P, i32]),
    "skv_u4_exact": (f64, [P, f32, P, i32]),
    "skv_bf16_exact": (f64, [P, P, i32]),
    "skv_c6_approx": (ct.c_int, [P, P, f32, f32, P, i32, P, P]),
    "skv_new": (P, [ct.POINTER(Geom), ct.POINTER(Arrays), ct.POINTER(ct.c_int)]),
    "skv_free": (None, [P]),
    "skv_geometry": (ct.c_int, [P, ct.POINTER(Geom)]),
    "skv_view_fact": (i64, [P, i32, i64]),
    "skv_counts": (ct.c_int, [P, P, P, P]),
    "skv_fact_info": (ct.c_int, [P, i64, P, P]),
    "skv_tombstone_fact": (ct.c_int, [P, i64]),
    "skv_restore_fact": (ct.c_int, [P, i64]),
    "skv_is_dead": (ct.c_int, [P, i64]),
    "skv_reserve_append": (ct.c_int, [P, i64, i64]),
    "skv_append_entity": (i64, [P, P]),
    "skv_append_fact": (i64, [P, i64, i32, P, P]),
    "skv_set_preset": (ct.c_int, [P, i32, ct.POINTER(Preset)]),
    "skv_get_preset": (ct.c_int, [P, i32, ct.POINTER(Preset)]),
    "skv_params_use_preset": (ct.c_int, [P, i32, ct.POINTER(Params)]),
    "skv_params_init": (None, [ct.POINTER(Params)]),
    "skv_whiten": (ct.c_int, [P, P, P]),
    "skv_relation_check": (ct.c_int, [P, P, ct.POINTER(Params), P, ct.POINTER(Stats)]),
    "skv_entity_live": (i64, [P, i64]),
    "skv_session_begin_turn": (ct.c_int, [P, i32]),
    "skv_session_get_top_entities": (i32, [P, P, i32]),
    "skv_session_top_entities": (i32, [P, P, P, i32, P]),
    "skv_session_allow": (ct.c_int, [P, P, i64, i32]),
    "skv_session_allow_bitmap": (ct.c_int, [P, P, i64, i32]),
    "skv_session_allowed": (i64, [P, P, i64]),
    "skv_session_rebind": (ct.c_int, [P, P, P, i64]),
    "skv_compact": (ct.c_int, [P, ct.c_char_p, ct.POINTER(CompactOpts), ct.POINTER(CompactInfo), P, P]),
    "skv_compact_shard": (ct.c_int, [ct.c_char_p, ct.c_char_p]),
    "skv_compact_shard_ex": (
        ct.c_int,
        [ct.c_char_p, ct.c_char_p, ct.POINTER(CompactOpts), ct.POINTER(CompactInfo), P, P],
    ),
    "skv_live_new": (P, [P, i32, ct.POINTER(ct.c_int)]),
    "skv_live_free": (None, [P]),
    "skv_live_slot": (i32, [P]),
    "skv_live_unslot": (None, [P, i32]),
    "skv_live_acquire": (P, [P, i32, P]),
    "skv_live_release": (None, [P, i32]),
    "skv_live_swap": (ct.c_int, [P, P, P]),
    "skv_live_gen": (i64, [P]),
    "skv_save": (ct.c_int, [P, ct.c_char_p]),
    "skv_open": (P, [ct.c_char_p, ct.POINTER(OpenOpts), ct.POINTER(Info), ct.POINTER(ct.c_int)]),
    "skv_verify": (ct.c_int, [P, ct.c_int]),
    "skv_is_shard": (ct.c_int, [P]),
    "skv_prefault": (i64, [P, i32, ct.c_int]),
    "skv_evict": (ct.c_int, [P, i32, i32]),
    "skv_resident": (i64, [P, i32]),
    "skv_session_new": (P, [P]),
    "skv_session_free": (None, [P]),
    "skv_session_reset": (None, [P]),
    "skv_session_reset_turn": (None, [P]),
    "skv_session_set_top_k_entities": (ct.c_int, [P, i32]),
    "skv_session_get_top_k_entities": (i32, [P]),
    "skv_session_route": (i64, [P, P]),
    "skv_session_routes": (i32, [P, P, P, i32]),
    "skv_session_open": (i64, [P, P, i64]),
    "skv_session_turn": (i64, [P]),
    "skv_session_tokens": (i64, [P]),
    "skv_step": (
        ct.c_int,
        [P, P, ct.POINTER(Params), P, P, P, i32, i32, P, P, P, P, P, ct.c_int],
    ),
    "skv_route_batch": (ct.c_int, [P, ct.POINTER(Params), i64, P, i32, P, P, P, ct.c_int]),
    "skv_bench_tokens": (
        ct.c_int,
        [P, ct.POINTER(Params), i64, P, P, P, i32, i32, P, P, i64, i32, i32, ct.c_int] + [P] * 6,
    ),
    "skv_sic_mad": (
        ct.c_int,
        [i64, i32, i32] + [P] * 8 + [i32] + [P] * 4 + [f64, f64, i32, ct.c_int] + [P] * 4,
    ),
    "skv_c6_dot_scalar": (f32, [P, P, f32, P, i32]),
    "skv_c6_dot_avx2": (f32, [P, P, f32, P, i32]),
    "skv_c6_dot_avx512": (f32, [P, P, f32, P, i32]),
    "skv_c6_dot": (f32, [P, P, f32, P, i32]),
    "skv_c6_dot_isa": (ct.c_int, []),
    "skv_c6_dot_batch": (ct.c_int, [P, P, P, i64, i32, P, P, ct.c_int]),
    "skv_c6_row_stride": (i64, [i32]),
    "skv_c6_pack_rows": (ct.c_int, [P, i64, i32, P, ct.c_int]),
    "skv_c6_assign": (ct.c_int, [P, i64, i32, P, i32, ct.c_int, P, P]),
    "skv_c6_ivf_save": (
        ct.c_int,
        [ct.c_char_p, i64, i32, i32, i32, i32, i32, P, P, P, P, P, P],
    ),
    "skv_c6_ivf_writer_open": (
        P,
        [ct.c_char_p, i64, i32, i32, i32, i32, i32, P, P, P, P, ct.POINTER(ct.c_int)],
    ),
    "skv_c6_ivf_writer_write_slots": (ct.c_int, [P, i64, i64, P, P]),
    "skv_c6_ivf_writer_finish": (ct.c_int, [P, ct.c_int]),
    "skv_c6_ivf_writer_abort": (None, [P]),
    "skv_c6_ivf_open": (P, [ct.c_char_p, ct.POINTER(OpenOpts), ct.POINTER(C6IvfInfo), ct.POINTER(ct.c_int)]),
    "skv_c6_ivf_free": (None, [P]),
    "skv_c6_ivf_get_info": (ct.c_int, [P, ct.POINTER(C6IvfInfo)]),
    "skv_c6_ivf_verify": (ct.c_int, [P, ct.c_int]),
    "skv_c6_ivf_resident": (i64, [P, i32]),
    "skv_c6_ivf_evict": (ct.c_int, [P, i32, i32]),
    "skv_c6_ivf_query": (
        ct.c_int,
        [P, P, i32, i32, i32, ct.c_int, P, P, ct.POINTER(C6IvfStats)],
    ),
    "skv_c6_ivf_bench": (
        ct.c_int,
        [P, P, i64, i32, i32, i32, i64, i32, ct.c_int, P, P, P, P],
    ),
}


# ----------------------------------------------------------------------------- variants
def cpu_flags() -> set[str]:
    """CPU feature flags from /proc/cpuinfo (empty set if unavailable)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def supported_variants() -> list[str]:
    """Portable variants this CPU can run, fastest first."""
    fl = cpu_flags()
    out = []
    if {"avx512_vnni", "avx512bw", "avx512vl", "avx512f"} <= fl:
        out.append("vnni")
    if {"avx2", "fma", "f16c"} <= fl:
        out.append("avx2")
    out.append("scalar")
    return out


def default_variant() -> str:
    v = os.environ.get("SKV_ENGINE_VARIANT", "").strip()
    if v:
        if v not in VARIANTS:
            raise ValueError(f"SKV_ENGINE_VARIANT={v!r}: expected one of {VARIANTS}")
        return v
    return supported_variants()[0]


def source_dir() -> Path | None:
    """Directory holding skv_engine.c, skv_shard_format.h and skv_engine.h (installed copy in
    ``_csrc``, or the source tree ``packages/skv-engine/{src,include}``)."""
    inst = _HERE / "_csrc"
    if (inst / "skv_engine.c").is_file():
        return inst
    tree = _HERE.parents[1]
    if (tree / "src" / "skv_engine.c").is_file() and (tree / "include" / "skv_engine.h").is_file():
        return tree
    return None


def _sources(root: Path) -> tuple[Path, list[Path]]:
    """(the .c file, include dirs) for an installed _csrc dir or the source tree."""
    if (root / "src" / "skv_engine.c").is_file():
        return root / "src" / "skv_engine.c", [root / "include", root / "src"]
    return root / "skv_engine.c", [root]


def build_dir() -> Path:
    env = os.environ.get("SKV_ENGINE_BUILD_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "skv-engine"


def build(variant: str, out_dir: Path | None = None, cc: str | None = None) -> Path:
    """Compiles one variant from the bundled sources (content-hashed file name, atomic rename)."""
    if variant not in CFLAGS:
        raise ValueError(f"unknown variant {variant!r}")
    root = source_dir()
    if root is None:
        raise FileNotFoundError("skv-engine C sources not found (neither installed nor in a source tree)")
    src, incs = _sources(root)
    hdrs = sorted(p for d in incs for p in d.glob("*.h"))
    cc = cc or os.environ.get("CC", "gcc")
    flags = CFLAGS[variant] + COMMON
    h = hashlib.sha256()
    for p in [src, *hdrs]:
        h.update(p.read_bytes())
    h.update(" ".join([cc, *flags, *LINK]).encode())
    out = Path(out_dir or build_dir())
    out.mkdir(parents=True, exist_ok=True)
    lib = out / f"libskv_engine_{variant}_{h.hexdigest()[:12]}.so"
    if not lib.exists():
        tmp = out / f".{lib.name}.tmp{os.getpid()}"
        cmd = [cc, *flags, *[f"-I{d}" for d in incs], str(src), "-o", str(tmp), *LINK]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"building skv-engine ({variant}) failed:\n{' '.join(cmd)}\n{r.stderr}")
        os.replace(tmp, lib)
    return lib


def find_library(variant: str) -> Path:
    env = os.environ.get("SKV_ENGINE_LIB")
    if env:
        return Path(env)
    inst = _HERE / "_lib" / f"libskv_engine_{variant}.so"
    if inst.is_file():
        return inst
    return build(variant)


_LOCK = threading.Lock()
_LIBS: dict[str, ct.CDLL] = {}


def load(variant: str | None = None) -> ct.CDLL:
    """The ctypes handle of a variant (cached). Checks the ABI (struct sizes) and SIMD path."""
    v = variant or default_variant()
    with _LOCK:
        if v in _LIBS:
            return _LIBS[v]
        if v in ("vnni", "avx2") and v not in supported_variants():
            raise RuntimeError(f"this CPU cannot run the {v} variant (supported: {supported_variants()})")
        path = find_library(v)
        lib = ct.CDLL(str(path))
        for name, (res, args) in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.restype = res
            fn.argtypes = args
        for i, st in enumerate(_STRUCTS):
            got = int(lib.skv_sizeof(i))
            if got != ct.sizeof(st):
                raise RuntimeError(f"ABI mismatch: {st.__name__} is {got} bytes in C, {ct.sizeof(st)} in Python")
        if v in SIMD_PATH and int(lib.skv_simd_path()) != SIMD_PATH[v]:
            raise RuntimeError(f"{path} reports SIMD path {lib.skv_simd_path()}, expected {SIMD_PATH[v]} ({v})")
        lib._skv_variant = v  # type: ignore[attr-defined]
        lib._skv_path = str(path)  # type: ignore[attr-defined]
        _LIBS[v] = lib
        return lib
