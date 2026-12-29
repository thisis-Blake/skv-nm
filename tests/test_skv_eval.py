"""Unit and end-to-end contract tests for `python -m skv_eval` (Gap #6)."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from skv_eval import (
    PROFILES,
    SCHEMA_VERSION,
    detect_trace_format,
    evaluate_batch,
    evaluate_scorecard,
    format_table1_markdown,
    inspect_shard,
    load_trace,
    main,
    wilson_ci,
    xxh64,
)
from skv_eval.shard import (
    _CHECK_FIELD_OFFSET,
    _HDR_PREFIX_FMT,
    _HDR_TAIL_FMT,
    _PRESET_FMT,
    SKV_N_PRESETS,
    SKV_SHARD_HASH_SEED,
    SKV_SHARD_HDR_BYTES,
    SKV_SHARD_MAGIC,
    SKV_SHARD_MAGIC_V1,
    SKV_SHARD_NGEO,
    SKV_SHARD_NSEC,
)

# Optional path to saved Wave 32 run artifacts (passed via env var so tests stay portable).
_RUNS_ENV = os.environ.get("SKV_EVAL_RUNS_ROOT")
RUNS_ROOT = Path(_RUNS_ENV) if _RUNS_ENV else Path("__nonexistent_runs_root__")
SHARD_32E2_S1 = (
    RUNS_ROOT / "qwen7b-unified-stack-32e2-4090-2026-12-28/stage0/shards/bank2k_s1.skv"
)
SHARD_32E2_S2 = (
    RUNS_ROOT / "qwen7b-unified-stack-32e2-4090-2026-12-28/stage0/shards/bank2k_s2.skv"
)
TRACE_32E2 = RUNS_ROOT / "qwen7b-unified-stack-32e2-4090-2026-12-28/evals/unified32e2.json"
PREDS_32E2 = RUNS_ROOT / "qwen7b-unified-stack-32e2-4090-2026-12-28/evals/unified32e2_preds.jsonl"

SHARD_32O_MIN3B = (
    RUNS_ROOT / "edge8gb-3model-skv-32o-3070-2026-12-28/shards/main/min3b/facts_1020.skv"
)
TRACE_32O_MIN3B = RUNS_ROOT / "edge8gb-3model-skv-32o-3070-2026-12-28/evals/main/facts_min3b.json"
SHARD_32O_CODE_MIN3B = (
    RUNS_ROOT / "edge8gb-3model-skv-32o-3070-2026-12-28/shards/main/min3b/code_api_100.skv"
)
TRACE_32O_CODE_MIN3B = (
    RUNS_ROOT / "edge8gb-3model-skv-32o-3070-2026-12-28/evals/main/code_min3b.json"
)


def _make_synthetic_shard(
    path: Path,
    *,
    version: int = 3,
    n_facts: int = 100,
    n_ent: int = 80,
    n_dead: int = 5,
    n_dec: int = 12,
    has_rel_veto: int = 1,
    d: int = 2048,
    file_bytes: int = 8192,
    magic: bytes = SKV_SHARD_MAGIC,
    corrupt_checksum: bool = False,
) -> Path:
    """Build a minimal valid v2/v3 `.skv` file with authentic XXH64 header checksum."""
    hdr = bytearray(SKV_SHARD_HDR_BYTES)
    geo = [0] * SKV_SHARD_NGEO
    geo[0] = d
    geo[1] = d * 4
    geo[2] = d
    geo[3] = 4  # n_layers
    geo[5] = 4  # kpf
    geo[6] = 1  # vpf
    geo[8] = n_facts
    geo[9] = n_ent
    geo[10] = 12  # n_rel
    geo[16] = n_facts * 4  # nz_rows

    sec_off = [SKV_SHARD_HDR_BYTES] * SKV_SHARD_NSEC
    sec_len = [0] * SKV_SHARD_NSEC
    sec_hash = [0] * SKV_SHARD_NSEC

    struct.pack_into(
        _HDR_PREFIX_FMT,
        hdr,
        0,
        magic,
        version,
        SKV_SHARD_HDR_BYTES,
        SKV_SHARD_NSEC,
        0,
        file_bytes,
        *geo,
        *sec_off,
        *sec_len,
        *sec_hash,
    )
    pos = struct.calcsize(_HDR_PREFIX_FMT)
    for _ in range(SKV_N_PRESETS):
        struct.pack_into(_PRESET_FMT, hdr, pos, 0, 0, 0.0, -1.0)
        pos += struct.calcsize(_PRESET_FMT)

    ext_geo = [n_dec if version >= 3 else 0, has_rel_veto if version >= 3 else 0, 0, 0, 0, 0, 0, 0]
    ext_zeros = [0] * 8
    writer_bytes = b"skv-engine 2.0.0".ljust(32, b"\x00")
    struct.pack_into(
        _HDR_TAIL_FMT,
        hdr,
        pos,
        n_dead,
        writer_bytes,
        0,
        4 if version >= 3 else 0,
        0,
        *ext_geo,
        *ext_zeros,
        *ext_zeros,
        *ext_zeros,
    )
    chk = xxh64(hdr, seed=SKV_SHARD_HASH_SEED)
    if corrupt_checksum:
        chk ^= 0x1
    struct.pack_into("<Q", hdr, _CHECK_FIELD_OFFSET, chk)

    body = bytes(max(0, file_bytes - SKV_SHARD_HDR_BYTES))
    path.write_bytes(bytes(hdr) + body)
    return path


def _canonical_trace_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "skv-eval-trace/1.0",
        "label": "demo-run",
        "model": "Synthetic-7B",
        "seed": "s1",
        "n_facts": 100,
        "provenance": {"commit": "deadbeef", "dirty": False},
        "axes": {
            "axis1_em": {"ok": 96, "n": 100, "days_1_10_em": 0.95},
            "axis2_locality": {
                "ok": 99,
                "n": 100,
                "same_entity_rate": 0.98,
                "neighbour_rate": 1.0,
            },
            "axis3_u1_u2": {
                "guard": "E4",
                "u1_rate": 0.16,
                "u1_stock_rate": 0.16,
                "u1_fired": 0,
                "u1_n": 150,
                "u2_rate": 0.14,
                "u2_stock_rate": 0.14,
                "u2_fired": 0,
                "u2_n": 150,
            },
            "axis4_ood": {
                "overall_locality": 0.98,
                "seen_suite_locality": 1.0,
                "seen_suite_n": 120,
                "far_locality": 1.0,
                "near_locality": 1.0,
                "blind_ldo_locality": 0.95,
                "blind_ldo_leaks": 4,
                "blind_ldo_n": 80,
            },
            "axis5_chat_kl": {"kl_mean": 0.0, "n_convos": 160, "n_tokens": 40000, "fired_steps": 0},
            "axis6_system": {
                "decode_overhead_x": 1.08,
                "tok_per_s": 50.0,
                "shard_disk_mb": 0.008192,
                "extra_vram_mb": 0.0,
                "uninstall_max_diff": 0.0,
                "base_drift_zero": True,
                "base_fingerprint": "a" * 64,
            },
        },
    }
    base.update(overrides)
    return base


# ------------------------------------------------------------------ 1. Pure-Python XXH64 & Wilson
def test_xxh64_reference_vectors() -> None:
    """Pure-Python XXH64 must match official xxHash64 reference vectors."""
    assert xxh64(b"", seed=0) == 0xEF46DB3751D8E999
    assert xxh64(b"a", seed=0) == 0xD24EC4F1A98C6E5B
    assert xxh64(b"hello", seed=0) == 0x26C7827D889F6DA3
    long_msg = bytes(range(64))
    assert xxh64(long_msg, seed=0) == xxh64(bytearray(long_msg), seed=0)
    assert xxh64(long_msg, seed=SKV_SHARD_HASH_SEED) != xxh64(long_msg, seed=0)


def test_wilson_ci_bounds_and_validation() -> None:
    assert wilson_ci(0, 0) is None
    lo, hi = wilson_ci(50, 100) or (0.0, 0.0)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    lo1, hi1 = wilson_ci(100, 100) or (0.0, 0.0)
    assert 0.95 < lo1 < 1.0 and math.isclose(hi1, 1.0)
    with pytest.raises(ValueError, match="Invalid binomial"):
        wilson_ci(101, 100)


# ------------------------------------------------------------------ 2. Shard inspection contracts
def test_inspect_shard_v3_valid(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "ok_v3.skv", version=3, n_facts=100, n_dead=5)
    meta = inspect_shard(shard, compute_sha256=True)
    assert meta.format_version == 3
    assert meta.writer == "skv-engine 2.0.0"
    assert meta.n_facts == 100
    assert meta.n_dead == 5
    assert meta.n_live_facts == 95
    assert meta.n_dec == 12
    assert meta.has_rel_veto is True
    assert meta.header_checksum_ok is True
    assert meta.sha256 is not None and len(meta.sha256) == 64


def test_inspect_shard_v2_valid(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "ok_v2.skv", version=2, n_facts=50, n_dead=0)
    meta = inspect_shard(shard)
    assert meta.format_version == 2
    assert meta.n_dec == 0
    assert meta.has_rel_veto is False
    assert meta.n_live_facts == 50


def test_inspect_shard_rejects_corrupt_checksum(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "bad_chk.skv", corrupt_checksum=True)
    with pytest.raises(ValueError, match="checksum mismatch"):
        inspect_shard(shard)


def test_inspect_shard_rejects_v1_magic(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "v1.skv", magic=SKV_SHARD_MAGIC_V1)
    with pytest.raises(ValueError, match="Legacy SKV v1"):
        inspect_shard(shard)


def test_inspect_shard_rejects_bad_magic(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "junk.skv", magic=b"NOT_SKV!")
    with pytest.raises(ValueError, match="Invalid SKV shard magic"):
        inspect_shard(shard)


def test_inspect_shard_rejects_truncated_file(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "trunc.skv", file_bytes=8192)
    shard.write_bytes(shard.read_bytes()[:6000])
    with pytest.raises(ValueError, match="size mismatch"):
        inspect_shard(shard)


def test_inspect_shard_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inspect_shard(tmp_path / "missing.skv")


# ------------------------------------------------------------------ 3. Adapter & scoring contracts
def test_detect_trace_format_all_variants() -> None:
    assert detect_trace_format({"schema_version": "skv-eval-trace/1.0", "axes": {}}) == "canonical"
    assert detect_trace_format({"unified_config": {}, "results": {}}) == "32e2"
    assert detect_trace_format({"em_full": {}, "locality_mem": {}, "u1": {}}) == "32o_facts"
    assert detect_trace_format({"skv_api": {}, "skv_loc": {}, "rag_api": {}}) == "32o_code"
    with pytest.raises(ValueError, match="Unrecognized eval trace"):
        detect_trace_format({"foo": "bar"})


def test_canonical_trace_pass_all_6_axes(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "bank.skv", n_facts=100, file_bytes=8192)
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(_canonical_trace_dict()), encoding="utf-8")

    sc = evaluate_scorecard(trace_path=trace_path, shard_path=shard, profile="flagship")
    assert sc.schema_version == SCHEMA_VERSION
    assert sc.verdict == "PASS"
    assert sc.n_axes_evaluated == 6
    assert sc.n_axes_passed == 6
    assert sc.n_axes_failed == 0
    assert sc.axes["axis1_em"]["em"] == pytest.approx(0.96)
    assert sc.axes["axis3_u1_u2"]["u1_delta_pp"] == pytest.approx(0.0)
    assert sc.axes["axis3_u1_u2"]["u2_delta_pp"] == pytest.approx(0.0)
    assert sc.warnings == []


def test_canonical_trace_raw_records_aggregation(tmp_path: Path) -> None:
    raw = _canonical_trace_dict()
    raw["axes"]["axis1_em"] = {"records": [{"ok": True}] * 9 + [{"ok": False}]}
    trace_path = tmp_path / "trace_recs.json"
    trace_path.write_text(json.dumps(raw), encoding="utf-8")

    sc = evaluate_scorecard(trace_path=trace_path, profile="flagship")
    assert sc.axes["axis1_em"]["ok"] == 9
    assert sc.axes["axis1_em"]["n"] == 10
    assert sc.axes["axis1_em"]["em"] == pytest.approx(0.9)
    assert sc.checks["axis1_em"]["status"] == "pass"


def test_partial_verdict_when_axis_not_evaluated(tmp_path: Path) -> None:
    raw = _canonical_trace_dict()
    raw["axes"]["axis4_ood"] = {}
    trace_path = tmp_path / "partial.json"
    trace_path.write_text(json.dumps(raw), encoding="utf-8")

    sc = evaluate_scorecard(trace_path=trace_path, profile="flagship")
    assert sc.verdict == "PARTIAL"
    assert sc.n_axes_evaluated == 5
    assert sc.n_axes_passed == 5
    assert sc.checks["axis4_ood"]["status"] == "not_evaluated"


@pytest.mark.parametrize(
    ("mutator", "expected_axis"),
    [
        (lambda a: a["axis1_em"].update({"ok": 70, "n": 100}), "axis1_em"),
        (lambda a: a["axis2_locality"].update({"ok": 80, "n": 100}), "axis2_locality"),
        (lambda a: a["axis3_u1_u2"].update({"u1_rate": 0.40}), "axis3_u1_u2"),
        (lambda a: a["axis4_ood"].update({"blind_ldo_locality": 0.60}), "axis4_ood"),
        (lambda a: a["axis5_chat_kl"].update({"kl_mean": 0.01}), "axis5_chat_kl"),
        (lambda a: a["axis6_system"].update({"decode_overhead_x": 1.50}), "axis6_system"),
        (lambda a: a["axis6_system"].update({"uninstall_max_diff": 1e-4}), "axis6_system"),
        (lambda a: a["axis6_system"].update({"base_drift_zero": False}), "axis6_system"),
    ],
)
def test_individual_axis_failures_trigger_fail(
    tmp_path: Path, mutator: Any, expected_axis: str
) -> None:
    raw = _canonical_trace_dict()
    mutator(raw["axes"])
    trace_path = tmp_path / "fail.json"
    trace_path.write_text(json.dumps(raw), encoding="utf-8")

    sc = evaluate_scorecard(trace_path=trace_path, profile="flagship")
    assert sc.verdict == "FAIL"
    assert sc.checks[expected_axis]["status"] == "fail"
    assert len(sc.checks[expected_axis]["reasons"]) >= 1


def test_shard_vs_trace_mismatch_emits_warnings(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "diff.skv", n_facts=250, file_bytes=16384)
    raw = _canonical_trace_dict(n_facts=100)
    raw["axes"]["axis6_system"]["shard_disk_mb"] = 123.4
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(raw), encoding="utf-8")

    sc = evaluate_scorecard(trace_path=trace_path, shard_path=shard, profile="flagship")
    assert any("disk MB mismatch" in w for w in sc.warnings)
    assert any("Fact count mismatch" in w for w in sc.warnings)
    # Actual shard file size wins over stale trace number.
    assert sc.axes["axis6_system"]["shard_disk_mb"] == pytest.approx(16384 / 1_000_000.0)


def test_unknown_profile_rejected(tmp_path: Path) -> None:
    trace_path = tmp_path / "t.json"
    trace_path.write_text(json.dumps(_canonical_trace_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown profile"):
        evaluate_scorecard(trace_path=trace_path, profile="nonexistent")
    assert set(PROFILES.keys()) == {"flagship", "edge8gb", "strict"}


def test_preds_mismatch_detected_on_32e2_synthetic(tmp_path: Path) -> None:
    trace_obj = {
        "unified_config": {"use_lex_guard": True},
        "base_drift_zero": True,
        "base_fingerprint": "b" * 64,
        "uninstall_max_diff": 0.0,
        "git": {"commit": "abc", "dirty": False, "branch": "test"},
        "results": {
            "s1": {
                "axis1_em": {"em": 1.0, "ok": 2, "n": 2, "days_1_10_em": 1.0},
                "axis2_locality": {
                    "locality": 1.0,
                    "ok": 2,
                    "n": 2,
                    "se_rate": 1.0,
                    "nb_rate": 1.0,
                },
                "axis3_u1_u2": {
                    "u1_rate": 0.1,
                    "u1_stock_rate": 0.1,
                    "u1_delta_pp": 0.0,
                    "u1_fired_steps": 0,
                    "u1_n": 10,
                    "u2_rate": 0.1,
                    "u2_stock_rate": 0.1,
                    "u2_delta_pp": 0.0,
                    "u2_fired_steps": 0,
                    "u2_n": 10,
                },
                "axis4_ood": {
                    "overall_locality": 1.0,
                    "ood_30b": {"locality": 1.0, "n": 1, "by_kind_loc": {"far": 1.0, "near": 1.0}},
                    "blind_near": {"locality": 1.0, "leaks": 0, "n": 1},
                },
                "axis9_chat_coding": {"chat_kl_mean": 0.0, "chat_n": 10, "chat_tokens": 100},
                "axis10_speed_footprint": {
                    "decode_ratio_vs_stock": 1.05,
                    "shard_disk_mb": 10.0,
                    "extra_vram_alloc_mb": 0.0,
                },
            }
        },
    }
    trace_p = tmp_path / "u32e2.json"
    trace_p.write_text(json.dumps(trace_obj), encoding="utf-8")
    preds_p = tmp_path / "preds.jsonl"
    # Deliberately contradict ok=2/2 with ok=1/2 in jsonl.
    preds_p.write_text(
        "\n".join(
            [
                json.dumps({"seed": "s1", "axis": 1, "ok": True}),
                json.dumps({"seed": "s1", "axis": 1, "ok": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tr = load_trace(trace_p, seed="s1", preds_path=preds_p)
    assert tr.preds_verified is False
    assert any("preds mismatch on axis1_em" in w for w in tr.warnings)


# ----------------------------------------------------------------- 4. CLI, Batch & Markdown Table-1
def test_cli_single_and_fail_on_error_exit_codes(tmp_path: Path) -> None:
    shard = _make_synthetic_shard(tmp_path / "s.skv", n_facts=100, file_bytes=8192)
    good = _canonical_trace_dict()
    bad = _canonical_trace_dict()
    bad["axes"]["axis1_em"]["ok"] = 50
    good_p = tmp_path / "good.json"
    bad_p = tmp_path / "bad.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    bad_p.write_text(json.dumps(bad), encoding="utf-8")

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    rc_ok = main(
        [
            "--shard",
            str(shard),
            "--trace",
            str(good_p),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--fail-on-error",
        ]
    )
    assert rc_ok == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["verdict"] == "PASS"
    md = out_md.read_text(encoding="utf-8")
    assert "| Run / Model |" in md
    assert "`demo-run`" in md
    assert "**PASS** (6/6)" in md

    rc_fail = main(["--trace", str(bad_p), "--fail-on-error"])
    assert rc_fail == 2


def test_cli_batch_mode_generates_multi_row_table(tmp_path: Path) -> None:
    t1 = tmp_path / "t1.json"
    t2 = tmp_path / "t2.json"
    t1.write_text(json.dumps(_canonical_trace_dict(label="run-a")), encoding="utf-8")
    t2.write_text(json.dumps(_canonical_trace_dict(label="run-b")), encoding="utf-8")
    batch_p = tmp_path / "batch.json"
    batch_p.write_text(
        json.dumps({"entries": [{"trace": str(t1)}, {"trace": str(t2)}]}),
        encoding="utf-8",
    )
    cards = evaluate_batch(batch_p)
    assert len(cards) == 2
    md = format_table1_markdown(cards)
    assert "`run-a`" in md and "`run-b`" in md
    assert len(md.strip().splitlines()) == 4


def test_python_module_entrypoint_subprocess(tmp_path: Path) -> None:
    trace_p = tmp_path / "sub.json"
    trace_p.write_text(json.dumps(_canonical_trace_dict(label="sub-smoke")), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "skv_eval", "--trace", str(trace_p)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "`sub-smoke`" in proc.stdout


# ------------------------------------------------------------------ 5. Live E2E on 32e2 & 32o
@pytest.mark.skipif(
    not (SHARD_32E2_S1.is_file() and TRACE_32E2.is_file() and PREDS_32E2.is_file()),
    reason="32e2 saved artifacts not present on this machine",
)
def test_e2e_32e2_s1_and_s2_saved_artifacts() -> None:
    sc1 = evaluate_scorecard(
        trace_path=TRACE_32E2,
        shard_path=SHARD_32E2_S1,
        preds_path=PREDS_32E2,
        seed="s1",
        profile="flagship",
    )
    assert sc1.verdict == "PASS"
    assert sc1.n_axes_evaluated == 6 and sc1.n_axes_passed == 6
    assert sc1.preds_verified is True
    assert sc1.shard is not None and sc1.shard["format_version"] == 3
    assert sc1.shard["header_checksum_ok"] is True
    assert sc1.shard["n_facts"] == 2010
    assert sc1.axes["axis1_em"]["ok"] == 3840
    assert sc1.axes["axis2_locality"]["ok"] == 298
    assert sc1.axes["axis4_ood"]["seen_suite_locality"] == pytest.approx(1.0)
    assert sc1.axes["axis4_ood"]["blind_ldo_locality"] == pytest.approx(0.975)
    assert sc1.axes["axis5_chat_kl"]["kl_mean"] == 0.0
    assert sc1.axes["axis6_system"]["uninstall_max_diff"] == 0.0

    sc2 = evaluate_scorecard(
        trace_path=TRACE_32E2,
        shard_path=SHARD_32E2_S2,
        preds_path=PREDS_32E2,
        seed="s2",
        profile="flagship",
        verify_shard=True,
    )
    assert sc2.verdict == "PASS"
    assert sc2.preds_verified is True
    assert sc2.shard is not None and sc2.shard["engine_checksum_verified"] is True
    assert sc2.axes["axis1_em"]["ok"] == 3824


@pytest.mark.skipif(
    not (SHARD_32O_MIN3B.is_file() and TRACE_32O_MIN3B.is_file()),
    reason="32o saved artifacts not present on this machine",
)
def test_e2e_32o_facts_and_code_saved_artifacts() -> None:
    sc_facts = evaluate_scorecard(
        trace_path=TRACE_32O_MIN3B,
        shard_path=SHARD_32O_MIN3B,
        profile="edge8gb",
    )
    # 32o facts evaluates 5/6 axes (OOD is N/E), so honest verdict is PARTIAL (5/5 evaluated pass).
    assert sc_facts.verdict == "PARTIAL"
    assert sc_facts.n_axes_evaluated == 5 and sc_facts.n_axes_passed == 5
    assert sc_facts.checks["axis4_ood"]["status"] == "not_evaluated"
    assert sc_facts.shard is not None and sc_facts.shard["format_version"] == 2
    assert sc_facts.shard["n_facts"] == 1020
    assert sc_facts.axes["axis1_em"]["ok"] == 1870
    assert sc_facts.axes["axis2_locality"]["locality"] == pytest.approx(1.0)
    assert sc_facts.axes["axis3_u1_u2"]["u1_delta_pp"] == pytest.approx(0.0)
    assert sc_facts.axes["axis5_chat_kl"]["kl_mean"] == 0.0
    assert sc_facts.axes["axis6_system"]["uninstall_max_diff"] == 0.0

    sc_code = evaluate_scorecard(
        trace_path=TRACE_32O_CODE_MIN3B,
        shard_path=SHARD_32O_CODE_MIN3B,
        profile="edge8gb",
    )
    assert sc_code.verdict == "PARTIAL"
    assert sc_code.n_axes_evaluated == 4 and sc_code.n_axes_passed == 4
    assert sc_code.axes["axis1_em"]["ok"] == 161
    assert sc_code.axes["axis2_locality"]["ok"] == 93
