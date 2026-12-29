"""Consolidated 6-axis SKV evaluation CLI (`python -m skv_eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .adapters import load_trace
from .metrics import PROFILES, Scorecard, evaluate_axes
from .report import format_scorecard_json, format_table1_markdown
from .shard import inspect_shard


def evaluate_scorecard(
    *,
    trace_path: str | Path,
    shard_path: str | Path | None = None,
    fmt: str = "auto",
    seed: str | None = None,
    label: str | None = None,
    preds_path: str | Path | None = None,
    profile: str = "flagship",
    verify_shard: bool = False,
    compute_shard_sha256: bool = False,
) -> Scorecard:
    """Evaluate a `.skv` shard + saved eval trace across all 6 standard SKV axes."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose from {sorted(PROFILES.keys())}")

    shard_meta: dict[str, Any] | None = None
    if shard_path is not None:
        meta = inspect_shard(
            shard_path,
            verify_engine=verify_shard,
            compute_sha256=compute_shard_sha256,
        )
        shard_meta = meta.to_dict()

    trace = load_trace(
        trace_path,
        fmt=fmt,
        seed=seed,
        label=label,
        preds_path=preds_path,
    )
    return evaluate_axes(trace, PROFILES[profile], shard_meta=shard_meta)


def evaluate_batch(
    batch_spec_path: str | Path,
    *,
    default_profile: str = "flagship",
    verify_shard: bool = False,
    compute_shard_sha256: bool = False,
) -> list[Scorecard]:
    """Evaluate a JSON list of entries into a multi-row Table-1 comparison."""
    spec_path = Path(batch_spec_path)
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    entries = raw["entries"] if isinstance(raw, dict) and "entries" in raw else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Batch spec must contain a non-empty list of entries: {spec_path}")

    scorecards: list[Scorecard] = []
    for item in entries:
        if not isinstance(item, dict) or "trace" not in item:
            raise ValueError(f"Each batch entry must be an object with 'trace': {item!r}")
        sc = evaluate_scorecard(
            trace_path=item["trace"],
            shard_path=item.get("shard"),
            fmt=str(item.get("format", "auto")),
            seed=item.get("seed"),
            label=item.get("label"),
            preds_path=item.get("preds"),
            profile=str(item.get("profile", default_profile)),
            verify_shard=bool(item.get("verify_shard", verify_shard)),
            compute_shard_sha256=bool(item.get("compute_shard_sha256", compute_shard_sha256)),
        )
        scorecards.append(sc)
    return scorecards


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m skv_eval",
        description=(
            "Consolidated 6-axis SKV evaluation harness: inspects any .skv shard (v2/v3) + "
            "saved eval trace across EM, Seen Locality, U1/U2 Unknown-Lookalike, "
            "Unseen-Relation OOD (Near/Far + Blind LDO), Chat KL, and Decode/MB/Uninstall 0.0."
        ),
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path, help="Path to a saved eval trace JSON.")
    mode.add_argument(
        "--batch",
        type=Path,
        help="Path to a JSON batch manifest listing multiple {label, shard, trace, ...} entries.",
    )
    p.add_argument("--shard", type=Path, default=None, help="Path to the evaluated .skv shard.")
    p.add_argument(
        "--preds",
        type=Path,
        default=None,
        help="Optional raw per-example predictions JSONL (independently cross-checked).",
    )
    p.add_argument(
        "--format",
        default="auto",
        choices=("auto", "canonical", "32e2", "32o_facts", "32o_code"),
        help="Input trace schema (default: auto).",
    )
    p.add_argument("--seed", default=None, help="Seed selector for multi-seed traces (e.g. s1).")
    p.add_argument("--label", default=None, help="Override run label in scorecard & Table-1 row.")
    p.add_argument(
        "--profile",
        default="flagship",
        choices=tuple(sorted(PROFILES.keys())),
        help="Mechanical threshold profile (default: flagship).",
    )
    p.add_argument(
        "--verify-shard",
        action="store_true",
        help="Run full C99 skv-engine section-by-section XXH64 verification on the .skv shard.",
    )
    p.add_argument(
        "--shard-sha256",
        action="store_true",
        help="Compute full file SHA-256 of the .skv shard.",
    )
    p.add_argument("--out-json", type=Path, default=None, help="Write canonical JSON scorecard.")
    p.add_argument("--out-md", type=Path, default=None, help="Write Markdown Table-1 output.")
    p.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with code 2 if any evaluated scorecard verdict is FAIL.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.batch is not None:
        scorecards = evaluate_batch(
            args.batch,
            default_profile=args.profile,
            verify_shard=args.verify_shard,
            compute_shard_sha256=args.shard_sha256,
        )
        json_text = (
            json.dumps(
                {
                    "schema_version": "skv-eval-batch/1.0",
                    "n_entries": len(scorecards),
                    "scorecards": [sc.to_dict() for sc in scorecards],
                },
                indent=2,
            )
            + "\n"
        )
    else:
        sc = evaluate_scorecard(
            trace_path=args.trace,
            shard_path=args.shard,
            fmt=args.format,
            seed=args.seed,
            label=args.label,
            preds_path=args.preds,
            profile=args.profile,
            verify_shard=args.verify_shard,
            compute_shard_sha256=args.shard_sha256,
        )
        scorecards = [sc]
        json_text = format_scorecard_json(sc)

    md_text = format_table1_markdown(scorecards)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    sys.stdout.write(md_text)

    if args.fail_on_error and any(sc.verdict == "FAIL" for sc in scorecards):
        return 2
    return 0
