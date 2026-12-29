"""Pure-Python + optional C99 skv-engine reader and verifier for `.skv` shards (v2 & v3)."""

from __future__ import annotations

import hashlib
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SKV_SHARD_MAGIC = b"SKVENGv2"
SKV_SHARD_MAGIC_V1 = b"SKV30Gv1"
SKV_SHARD_HDR_BYTES = 4096
SKV_SHARD_NSEC = 31
SKV_SHARD_NGEO = 18
SKV_SHARD_NEXT_SLOTS = 8
SKV_N_PRESETS = 4
SKV_SHARD_HASH_SEED = 0x534B5645  # "SKVE"

_PRIME64_1 = 0x9E3779B185EBCA87
_PRIME64_2 = 0xC2B2AE3D27D4EB4F
_PRIME64_3 = 0x165667B19E3779F9
_PRIME64_4 = 0x85EBCA77C2B2AE63
_PRIME64_5 = 0x27D4EB2F165667C5
_MASK64 = 0xFFFFFFFFFFFFFFFF

# Exact little-endian header layout matching packages/skv-engine/src/skv_shard_format.h
_HDR_PREFIX_FMT = "<8sIIIIq18q31q31q31Q"
_PRESET_FMT = "<iiff"
_HDR_TAIL_FMT = "<q32sQII8q8q8q8Q"
_CHECK_FIELD_OFFSET = (
    struct.calcsize(_HDR_PREFIX_FMT)
    + SKV_N_PRESETS * struct.calcsize(_PRESET_FMT)
    + struct.calcsize("<q32s")
)


def _rotl64(x: int, r: int) -> int:
    return ((x << r) & _MASK64) | (x >> (64 - r))


def _xxh64_round(acc: int, lane: int) -> int:
    acc = (acc + (lane * _PRIME64_2)) & _MASK64
    acc = _rotl64(acc, 31)
    return (acc * _PRIME64_1) & _MASK64


def _xxh64_merge_round(acc: int, val: int) -> int:
    val = _xxh64_round(0, val)
    acc ^= val
    return ((acc * _PRIME64_1) + _PRIME64_4) & _MASK64


def xxh64(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Reference pure-Python XXH64 matching skv-engine's internal xxh64 implementation."""
    buf = memoryview(data)
    length = len(buf)
    pos = 0

    if length >= 32:
        v1 = (seed + _PRIME64_1 + _PRIME64_2) & _MASK64
        v2 = (seed + _PRIME64_2) & _MASK64
        v3 = seed & _MASK64
        v4 = (seed - _PRIME64_1) & _MASK64
        limit = length - 32
        while pos <= limit:
            l1, l2, l3, l4 = struct.unpack_from("<4Q", buf, pos)
            v1 = _xxh64_round(v1, l1)
            v2 = _xxh64_round(v2, l2)
            v3 = _xxh64_round(v3, l3)
            v4 = _xxh64_round(v4, l4)
            pos += 32
        h64 = (
            _rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)
        ) & _MASK64
        h64 = _xxh64_merge_round(h64, v1)
        h64 = _xxh64_merge_round(h64, v2)
        h64 = _xxh64_merge_round(h64, v3)
        h64 = _xxh64_merge_round(h64, v4)
    else:
        h64 = (seed + _PRIME64_5) & _MASK64

    h64 = (h64 + length) & _MASK64

    while pos + 8 <= length:
        (k1,) = struct.unpack_from("<Q", buf, pos)
        k1 = _xxh64_round(0, k1)
        h64 ^= k1
        h64 = ((_rotl64(h64, 27) * _PRIME64_1) + _PRIME64_4) & _MASK64
        pos += 8

    if pos + 4 <= length:
        (k1,) = struct.unpack_from("<I", buf, pos)
        h64 ^= (k1 * _PRIME64_1) & _MASK64
        h64 = ((_rotl64(h64, 23) * _PRIME64_2) + _PRIME64_3) & _MASK64
        pos += 4

    while pos < length:
        h64 ^= (buf[pos] * _PRIME64_5) & _MASK64
        h64 = (_rotl64(h64, 11) * _PRIME64_1) & _MASK64
        pos += 1

    h64 ^= h64 >> 33
    h64 = (h64 * _PRIME64_2) & _MASK64
    h64 ^= h64 >> 29
    h64 = (h64 * _PRIME64_3) & _MASK64
    h64 ^= h64 >> 32
    return h64


@dataclass(frozen=True)
class ShardMetadata:
    """Verified structural and size telemetry parsed from an `.skv` shard."""

    path: str
    format_version: int
    writer: str
    file_bytes: int
    disk_mb: float
    disk_mib: float
    d: int
    d_gate: int
    d_rel: int
    n_layers: int
    kpf: int
    vpf: int
    n_facts: int
    n_ent: int
    n_rel: int
    n_dead: int
    n_live_facts: int
    nz_rows: int
    n_dec: int
    has_rel_veto: bool
    kb_per_fact: float | None
    header_checksum_ok: bool
    engine_checksum_verified: bool
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _verify_with_c99_engine(
    path: Path,
    expected_facts: int,
    expected_ent: int,
    expected_dead: int,
) -> bool:
    """Run full section-by-section XXH64 verification via packages/skv-engine if importable."""
    # Allow importing from sibling packages/skv-engine/python in repo checkout if not installed.
    resolved = Path(__file__).resolve()
    for idx in (2, 3):
        if idx < len(resolved.parents):
            pkg_py = resolved.parents[idx] / "packages" / "skv-engine" / "python"
            if pkg_py.is_dir() and str(pkg_py) not in sys.path:
                sys.path.insert(0, str(pkg_py))
                break

    import skv_engine  # type: ignore[import-not-found]

    with skv_engine.Engine.open(path, verify=True) as eng:
        counts = eng.counts() if callable(eng.counts) else eng.counts
        info = eng.info() if callable(eng.info) else eng.info
        verified = info["verified"] if isinstance(info, dict) else getattr(info, "verified", False)
        if not verified:
            raise ValueError(f"skv-engine did not confirm verification for {path}")
        c_facts = int(counts["facts"] if "facts" in counts else counts["n_facts"])
        c_ent = int(counts["entities"] if "entities" in counts else counts["n_ent"])
        c_dead = int(counts["dead"] if "dead" in counts else counts["n_dead"])
        if c_facts != expected_facts or c_ent != expected_ent or c_dead != expected_dead:
            raise ValueError(
                f"skv-engine counts mismatch for {path}: C99={counts} "
                f"vs header=({expected_facts}, {expected_ent}, {expected_dead})"
            )
    return True


def inspect_shard(
    shard_path: str | Path,
    *,
    verify_engine: bool = False,
    compute_sha256: bool = False,
) -> ShardMetadata:
    """Parse and validate a v2/v3 `.skv` shard header (plus optional C99 section verification)."""
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"SKV shard not found: {path}")

    actual_size = path.stat().st_size
    if actual_size < SKV_SHARD_HDR_BYTES:
        raise ValueError(
            f"SKV shard too small ({actual_size} bytes < {SKV_SHARD_HDR_BYTES}): {path}"
        )

    with path.open("rb") as f:
        raw_hdr = f.read(SKV_SHARD_HDR_BYTES)

    prefix_size = struct.calcsize(_HDR_PREFIX_FMT)
    prefix = struct.unpack_from(_HDR_PREFIX_FMT, raw_hdr, 0)
    magic = prefix[0]
    if magic == SKV_SHARD_MAGIC_V1:
        raise ValueError(f"Legacy SKV v1 shard ({magic!r}) is unsupported; expected v2/v3: {path}")
    if magic != SKV_SHARD_MAGIC:
        raise ValueError(
            f"Invalid SKV shard magic {magic!r} (expected {SKV_SHARD_MAGIC!r}): {path}"
        )

    version = int(prefix[1])
    header_bytes = int(prefix[2])
    n_sections = int(prefix[3])
    file_bytes = int(prefix[5])

    if version not in (2, 3):
        raise ValueError(f"Unsupported SKV shard format version {version}: {path}")
    if header_bytes != SKV_SHARD_HDR_BYTES:
        raise ValueError(f"Unexpected header_bytes={header_bytes} in {path}")
    if n_sections != SKV_SHARD_NSEC:
        raise ValueError(f"Unexpected n_sections={n_sections} in {path}")
    if file_bytes != actual_size:
        raise ValueError(
            f"SKV shard truncated or size mismatch: header file_bytes={file_bytes} "
            f"!= actual stat size={actual_size} ({path})"
        )

    geo = prefix[6 : 6 + SKV_SHARD_NGEO]
    sec_off = prefix[6 + SKV_SHARD_NGEO : 6 + SKV_SHARD_NGEO + SKV_SHARD_NSEC]
    sec_len = prefix[
        6 + SKV_SHARD_NGEO + SKV_SHARD_NSEC : 6 + SKV_SHARD_NGEO + 2 * SKV_SHARD_NSEC
    ]

    for idx, (off, length) in enumerate(zip(sec_off, sec_len, strict=True)):
        if off < 0 or length < 0 or off + length > file_bytes:
            raise ValueError(
                f"Section {idx} out of bounds (off={off}, len={length}, file_bytes={file_bytes})"
            )

    tail_offset = prefix_size + SKV_N_PRESETS * struct.calcsize(_PRESET_FMT)
    tail = struct.unpack_from(_HDR_TAIL_FMT, raw_hdr, tail_offset)
    n_dead = int(tail[0])
    writer = tail[1].split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
    stored_check = int(tail[2])
    n_ext = int(tail[3])
    ext_geo = tail[5 : 5 + SKV_SHARD_NEXT_SLOTS]

    # Verify XXH64 header checksum with `check` zeroed.
    hdr_zeroed = bytearray(raw_hdr)
    hdr_zeroed[_CHECK_FIELD_OFFSET : _CHECK_FIELD_OFFSET + 8] = b"\x00" * 8
    computed_check = xxh64(hdr_zeroed, seed=SKV_SHARD_HASH_SEED)
    header_checksum_ok = computed_check == stored_check
    if not header_checksum_ok:
        raise ValueError(
            f"SKV shard header XXH64 checksum mismatch in {path}: "
            f"stored=0x{stored_check:016x} != computed=0x{computed_check:016x}"
        )

    d = int(geo[0])
    d_gate = int(geo[1])
    d_rel = int(geo[2])
    n_layers = int(geo[3])
    kpf = int(geo[5])
    vpf = int(geo[6])
    n_facts = int(geo[8])
    n_ent = int(geo[9])
    n_rel = int(geo[10])
    nz_rows = int(geo[16])
    n_live_facts = max(0, n_facts - n_dead)
    n_dec = int(ext_geo[0]) if version >= 3 and n_ext > 0 else 0
    has_rel_veto = bool(ext_geo[1]) if version >= 3 and n_ext > 0 else False

    engine_verified = False
    if verify_engine:
        engine_verified = _verify_with_c99_engine(
            path,
            expected_facts=n_facts,
            expected_ent=n_ent,
            expected_dead=n_dead,
        )

    kb_per_fact = (file_bytes / 1000.0) / n_facts if n_facts > 0 else None
    sha256_hex = _compute_file_sha256(path) if compute_sha256 else None

    return ShardMetadata(
        path=str(path),
        format_version=version,
        writer=writer,
        file_bytes=file_bytes,
        disk_mb=file_bytes / 1_000_000.0,
        disk_mib=file_bytes / float(1 << 20),
        d=d,
        d_gate=d_gate,
        d_rel=d_rel,
        n_layers=n_layers,
        kpf=kpf,
        vpf=vpf,
        n_facts=n_facts,
        n_ent=n_ent,
        n_rel=n_rel,
        n_dead=n_dead,
        n_live_facts=n_live_facts,
        nz_rows=nz_rows,
        n_dec=n_dec,
        has_rel_veto=has_rel_veto,
        kb_per_fact=kb_per_fact,
        header_checksum_ok=header_checksum_ok,
        engine_checksum_verified=engine_verified,
        sha256=sha256_hex,
    )
