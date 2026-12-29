"""Canonical JSON and publication-ready Markdown Table-1 formatters for skv-eval."""

from __future__ import annotations

import json
from typing import Any

from .metrics import Scorecard

TABLE1_HEADER = (
    "| Run / Model | Facts | Axis 1: EM | Axis 2: Seen Loc | "
    "Axis 3: U1 / U2 (Δ vs Stock) | Axis 4: OOD (Near/Far · Blind LDO) | "
    "Axis 5: Chat KL | Axis 6: Decode × / MB / Uninst | Verdict |"
)
TABLE1_SEP = "|---|---:|---:|---:|---|---|---:|---|:---:|"


def _pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def _format_axis3(a3: dict[str, Any]) -> str:
    u1_d = a3.get("u1_delta_pp")
    u2_d = a3.get("u2_delta_pp")
    u1_r = a3.get("u1_rate")
    u2_r = a3.get("u2_rate")
    if u1_d is None and u2_d is None:
        return "N/E"
    parts: list[str] = []
    if u1_d is not None:
        rate_s = f"{u1_r * 100:.1f}% " if u1_r is not None else ""
        parts.append(f"U1 {rate_s}({u1_d:+.2f} pp)")
    if u2_d is not None:
        rate_s = f"{u2_r * 100:.1f}% " if u2_r is not None else ""
        parts.append(f"U2 {rate_s}({u2_d:+.2f} pp)")
    else:
        parts.append("U2 N/E")
    return " · ".join(parts)


def _format_axis4(a4: dict[str, Any]) -> str:
    seen = a4.get("seen_suite_locality")
    far = a4.get("far_locality")
    near = a4.get("near_locality")
    blind = a4.get("blind_ldo_locality")
    overall = a4.get("overall_locality")
    if seen is None and blind is None and overall is None:
        return "N/E"
    parts: list[str] = []
    if near is not None and far is not None:
        parts.append(f"Near {_pct(near, 1)} / Far {_pct(far, 1)}")
    elif seen is not None:
        parts.append(f"Suite {_pct(seen, 1)}")
    if blind is not None:
        parts.append(f"Blind {_pct(blind, 1)}")
    if not parts and overall is not None:
        parts.append(f"All {_pct(overall, 1)}")
    return " · ".join(parts)


def _format_axis5(a5: dict[str, Any]) -> str:
    kl = a5.get("kl_mean")
    if kl is None:
        return "N/E"
    if kl == 0.0:
        return "0.000000"
    if abs(kl) < 1e-4:
        return f"{kl:.2e}"
    return f"{kl:.6f}"


def _format_axis6(a6: dict[str, Any]) -> str:
    dec = a6.get("decode_overhead_x")
    mb = a6.get("shard_disk_mb")
    uninst = a6.get("uninstall_max_diff")
    dec_s = f"{dec:.3f}×" if dec is not None else "—"
    mb_s = f"{mb:.1f} MB" if mb is not None else "—"
    uninst_s = f"{uninst:.1f}" if uninst is not None else "—"
    return f"{dec_s} / {mb_s} / {uninst_s}"


def format_table1_row(scorecard: Scorecard) -> str:
    """Format a single Markdown Table-1 row from a canonical Scorecard."""
    a1 = scorecard.axes["axis1_em"]
    a2 = scorecard.axes["axis2_locality"]
    a3 = scorecard.axes["axis3_u1_u2"]
    a4 = scorecard.axes["axis4_ood"]
    a5 = scorecard.axes["axis5_chat_kl"]
    a6 = scorecard.axes["axis6_system"]

    facts_s = f"{scorecard.n_facts:,}" if scorecard.n_facts is not None else "—"
    verdict_s = f"**{scorecard.verdict}** ({scorecard.n_axes_passed}/{scorecard.n_axes_evaluated})"
    return (
        f"| `{scorecard.label}` ({scorecard.model}) "
        f"| {facts_s} "
        f"| {_pct(a1.get('em'))} "
        f"| {_pct(a2.get('locality'))} "
        f"| {_format_axis3(a3)} "
        f"| {_format_axis4(a4)} "
        f"| {_format_axis5(a5)} "
        f"| {_format_axis6(a6)} "
        f"| {verdict_s} |"
    )


def format_table1_markdown(scorecards: list[Scorecard]) -> str:
    """Format one or more Scorecards as a complete Markdown Table-1 block."""
    lines = [TABLE1_HEADER, TABLE1_SEP]
    lines.extend(format_table1_row(sc) for sc in scorecards)
    return "\n".join(lines) + "\n"


def format_scorecard_json(scorecard: Scorecard) -> str:
    """Deterministic canonical JSON serialization of a Scorecard."""
    return json.dumps(scorecard.to_dict(), indent=2, sort_keys=False) + "\n"
