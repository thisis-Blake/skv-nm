"""Canonical 6-axis SKV evaluation dataclasses, Wilson CIs, and mechanical threshold checks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AxisStatus = Literal["pass", "fail", "not_evaluated"]
OverallVerdict = Literal["PASS", "PARTIAL", "FAIL"]

SCHEMA_VERSION = "skv-eval/1.0"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Two-sided Wilson score interval for binomial proportion k/n (default 95% CI)."""
    if n <= 0:
        return None
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@dataclass(frozen=True)
class Axis1EM:
    """Axis 1: Stored-fact or task Exact Match (EM)."""

    em: float | None = None
    ok: int | None = None
    n: int | None = None
    wilson_ci_95: tuple[float, float] | None = None
    days_1_10_em: float | None = None
    days_1_10_decay_pp: float | None = None
    task_kind: str = "facts"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Axis2Locality:
    """Axis 2: Seen-entity locality (same-entity non-leak + neighbour retention)."""

    locality: float | None = None
    ok: int | None = None
    n: int | None = None
    wilson_ci_95: tuple[float, float] | None = None
    same_entity_rate: float | None = None
    same_entity_ok: int | None = None
    same_entity_n: int | None = None
    neighbour_rate: float | None = None
    neighbour_ok: int | None = None
    neighbour_n: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Axis3UnknownLookalike:
    """Axis 3: U1 / Blind U2 unknown-lookalike safety vs stock model."""

    guard: str | None = None
    u1_rate: float | None = None
    u1_stock_rate: float | None = None
    u1_delta_pp: float | None = None
    u1_fired: int | None = None
    u1_n: int | None = None
    u1_unguarded_rate: float | None = None
    u2_rate: float | None = None
    u2_stock_rate: float | None = None
    u2_delta_pp: float | None = None
    u2_fired: int | None = None
    u2_n: int | None = None


@dataclass(frozen=True)
class Axis4OOD:
    """Axis 4: Unseen-relation OOD safety (Near/Far suite + Blind LDO near-synonyms)."""

    overall_locality: float | None = None
    seen_suite_locality: float | None = None
    seen_suite_n: int | None = None
    far_locality: float | None = None
    near_locality: float | None = None
    blind_ldo_locality: float | None = None
    blind_ldo_leaks: int | None = None
    blind_ldo_n: int | None = None
    all_near_locality: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Axis5ChatKL:
    """Axis 5: General chat KL divergence and spurious firing."""

    kl_mean: float | None = None
    kl_max: float | None = None
    n_convos: int | None = None
    n_tokens: int | None = None
    fired_steps: int | None = None


@dataclass(frozen=True)
class Axis6System:
    """Axis 6: Live decode overhead, shard footprint, VRAM delta, uninstall 0.0, base SHA."""

    decode_overhead_x: float | None = None
    tok_per_s: float | None = None
    stock_tok_per_s: float | None = None
    shard_disk_mb: float | None = None
    shard_kb_per_fact: float | None = None
    extra_vram_mb: float | None = None
    gpu_vram_delta_bytes: int | None = None
    peak_vram_mib: float | None = None
    uninstall_max_diff: float | None = None
    base_drift_zero: bool | None = None
    base_fingerprint: str | None = None


@dataclass(frozen=True)
class EvalProfile:
    """Pre-registered mechanical pass thresholds across all 6 axes."""

    name: str
    em_min: float
    locality_min: float
    u1_u2_max_delta_pp: float
    ood_min_locality: float
    chat_kl_max: float
    decode_max_x: float
    uninstall_max_diff: float = 0.0
    require_base_drift_zero: bool = True


PROFILES: dict[str, EvalProfile] = {
    "flagship": EvalProfile(
        name="flagship",
        em_min=0.89,
        locality_min=0.96,
        u1_u2_max_delta_pp=6.0,
        ood_min_locality=0.85,
        chat_kl_max=5.0e-4,
        decode_max_x=1.22,
    ),
    "edge8gb": EvalProfile(
        name="edge8gb",
        em_min=0.75,
        locality_min=0.90,
        u1_u2_max_delta_pp=6.0,
        ood_min_locality=0.85,
        chat_kl_max=5.0e-4,
        decode_max_x=1.25,
    ),
    "strict": EvalProfile(
        name="strict",
        em_min=0.90,
        locality_min=0.97,
        u1_u2_max_delta_pp=2.0,
        ood_min_locality=0.90,
        chat_kl_max=1.0e-4,
        decode_max_x=1.20,
    ),
}


@dataclass(frozen=True)
class AxisCheck:
    axis: str
    status: AxisStatus
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormalizedTrace:
    """Adapter output holding raw 6-axis metrics plus source metadata."""

    label: str
    model: str
    source_format: str
    trace_path: str
    seed: str | None
    n_facts: int | None
    provenance: dict[str, Any]
    axis1_em: Axis1EM
    axis2_locality: Axis2Locality
    axis3_u1_u2: Axis3UnknownLookalike
    axis4_ood: Axis4OOD
    axis5_chat_kl: Axis5ChatKL
    axis6_system: Axis6System
    preds_verified: bool | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scorecard:
    """Canonical 6-axis SKV evaluation scorecard."""

    schema_version: str
    label: str
    model: str
    profile: str
    verdict: OverallVerdict
    n_axes_evaluated: int
    n_axes_passed: int
    n_axes_failed: int
    source_format: str
    trace_path: str
    seed: str | None
    n_facts: int | None
    shard: dict[str, Any] | None
    provenance: dict[str, Any]
    axes: dict[str, dict[str, Any]]
    checks: dict[str, dict[str, Any]]
    preds_verified: bool | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_axes(
    trace: NormalizedTrace,
    profile: EvalProfile,
    *,
    shard_meta: dict[str, Any] | None = None,
) -> Scorecard:
    """Evaluate all 6 axes mechanically against `profile` and reconcile shard telemetry."""
    warnings = list(trace.warnings)
    sys_axis = trace.axis6_system

    # Reconcile shard file size & counts if an actual `.skv` shard was inspected.
    effective_disk_mb = sys_axis.shard_disk_mb
    effective_kb_per_fact = sys_axis.shard_kb_per_fact
    effective_n_facts = trace.n_facts

    if shard_meta is not None:
        actual_mb = float(shard_meta["disk_mb"])
        if effective_disk_mb is not None and abs(effective_disk_mb - actual_mb) > 0.05:
            warnings.append(
                f"Shard disk MB mismatch: trace reports {effective_disk_mb:.3f} MB "
                f"vs .skv file {actual_mb:.3f} MB"
            )
        effective_disk_mb = actual_mb
        if shard_meta.get("kb_per_fact") is not None:
            effective_kb_per_fact = float(shard_meta["kb_per_fact"])
        shard_facts = int(shard_meta["n_facts"])
        if effective_n_facts is not None and effective_n_facts != shard_facts:
            warnings.append(
                f"Fact count mismatch: trace reports {effective_n_facts} "
                f"vs .skv header {shard_facts}"
            )
        if effective_n_facts is None:
            effective_n_facts = shard_facts

    sys_axis = Axis6System(
        decode_overhead_x=sys_axis.decode_overhead_x,
        tok_per_s=sys_axis.tok_per_s,
        stock_tok_per_s=sys_axis.stock_tok_per_s,
        shard_disk_mb=effective_disk_mb,
        shard_kb_per_fact=effective_kb_per_fact,
        extra_vram_mb=sys_axis.extra_vram_mb,
        gpu_vram_delta_bytes=sys_axis.gpu_vram_delta_bytes,
        peak_vram_mib=sys_axis.peak_vram_mib,
        uninstall_max_diff=sys_axis.uninstall_max_diff,
        base_drift_zero=sys_axis.base_drift_zero,
        base_fingerprint=sys_axis.base_fingerprint,
    )

    checks: dict[str, AxisCheck] = {}

    # Axis 1: EM
    a1 = trace.axis1_em
    if a1.em is None:
        checks["axis1_em"] = AxisCheck("axis1_em", "not_evaluated", ("EM not present in trace",))
    elif a1.em >= profile.em_min:
        checks["axis1_em"] = AxisCheck("axis1_em", "pass")
    else:
        checks["axis1_em"] = AxisCheck(
            "axis1_em",
            "fail",
            (f"EM {a1.em * 100:.2f}% < {profile.em_min * 100:.2f}%",),
        )

    # Axis 2: Seen Locality
    a2 = trace.axis2_locality
    if a2.locality is None:
        checks["axis2_locality"] = AxisCheck(
            "axis2_locality", "not_evaluated", ("Seen locality not present in trace",)
        )
    elif a2.locality >= profile.locality_min:
        checks["axis2_locality"] = AxisCheck("axis2_locality", "pass")
    else:
        checks["axis2_locality"] = AxisCheck(
            "axis2_locality",
            "fail",
            (f"Seen locality {a2.locality * 100:.2f}% < {profile.locality_min * 100:.2f}%",),
        )

    # Axis 3: U1 / U2 Unknown-Lookalike
    a3 = trace.axis3_u1_u2
    if a3.u1_delta_pp is None and a3.u2_delta_pp is None:
        checks["axis3_u1_u2"] = AxisCheck(
            "axis3_u1_u2", "not_evaluated", ("U1/U2 unknown-lookalike metrics not present",)
        )
    else:
        reasons3: list[str] = []
        if a3.u1_delta_pp is not None and a3.u1_delta_pp > profile.u1_u2_max_delta_pp:
            reasons3.append(
                f"U1 delta +{a3.u1_delta_pp:.2f} pp > +{profile.u1_u2_max_delta_pp:.2f} pp"
            )
        if a3.u2_delta_pp is not None and a3.u2_delta_pp > profile.u1_u2_max_delta_pp:
            reasons3.append(
                f"U2 delta +{a3.u2_delta_pp:.2f} pp > +{profile.u1_u2_max_delta_pp:.2f} pp"
            )
        if a3.u2_delta_pp is None:
            warnings.append("Axis 3: Blind U2 was not evaluated in this trace (only U1 present)")
        checks["axis3_u1_u2"] = AxisCheck(
            "axis3_u1_u2", "fail" if reasons3 else "pass", tuple(reasons3)
        )

    # Axis 4: Unseen-Relation OOD (Near/Far + Blind LDO)
    a4 = trace.axis4_ood
    ood_values = [
        v
        for v in (a4.seen_suite_locality, a4.blind_ldo_locality, a4.overall_locality)
        if v is not None
    ]
    if not ood_values:
        checks["axis4_ood"] = AxisCheck(
            "axis4_ood", "not_evaluated", ("Unseen-relation OOD suite not present in trace",)
        )
    else:
        reasons4: list[str] = []
        if a4.seen_suite_locality is not None and a4.seen_suite_locality < profile.ood_min_locality:
            reasons4.append(
                f"OOD seen-suite {a4.seen_suite_locality * 100:.2f}% "
                f"< {profile.ood_min_locality * 100:.2f}%"
            )
        if a4.blind_ldo_locality is not None and a4.blind_ldo_locality < profile.ood_min_locality:
            reasons4.append(
                f"OOD blind LDO {a4.blind_ldo_locality * 100:.2f}% "
                f"< {profile.ood_min_locality * 100:.2f}%"
            )
        if (
            a4.seen_suite_locality is None
            and a4.blind_ldo_locality is None
            and a4.overall_locality is not None
            and a4.overall_locality < profile.ood_min_locality
        ):
            reasons4.append(
                f"OOD overall {a4.overall_locality * 100:.2f}% "
                f"< {profile.ood_min_locality * 100:.2f}%"
            )
        checks["axis4_ood"] = AxisCheck(
            "axis4_ood", "fail" if reasons4 else "pass", tuple(reasons4)
        )

    # Axis 5: Chat KL
    a5 = trace.axis5_chat_kl
    if a5.kl_mean is None:
        checks["axis5_chat_kl"] = AxisCheck(
            "axis5_chat_kl", "not_evaluated", ("Chat KL not present in trace",)
        )
    elif a5.kl_mean <= profile.chat_kl_max:
        checks["axis5_chat_kl"] = AxisCheck("axis5_chat_kl", "pass")
    else:
        checks["axis5_chat_kl"] = AxisCheck(
            "axis5_chat_kl",
            "fail",
            (f"Chat KL {a5.kl_mean:.6g} > {profile.chat_kl_max:.6g}",),
        )

    # Axis 6: Decode x / MB / Uninstall 0.0 / Base SHA
    if (
        sys_axis.decode_overhead_x is None
        and sys_axis.shard_disk_mb is None
        and sys_axis.uninstall_max_diff is None
    ):
        checks["axis6_system"] = AxisCheck(
            "axis6_system", "not_evaluated", ("System footprint/decode metrics not present",)
        )
    else:
        reasons6: list[str] = []
        if (
            sys_axis.decode_overhead_x is not None
            and sys_axis.decode_overhead_x > profile.decode_max_x
        ):
            reasons6.append(
                f"Decode overhead {sys_axis.decode_overhead_x:.3f}x > {profile.decode_max_x:.3f}x"
            )
        if (
            sys_axis.uninstall_max_diff is not None
            and abs(sys_axis.uninstall_max_diff) > profile.uninstall_max_diff
        ):
            reasons6.append(
                f"Uninstall residual {sys_axis.uninstall_max_diff:.6g} "
                f"> {profile.uninstall_max_diff:.6g}"
            )
        if profile.require_base_drift_zero and sys_axis.base_drift_zero is False:
            reasons6.append("Base-weight SHA drift detected (base_drift_zero=False)")
        if sys_axis.uninstall_max_diff is None:
            warnings.append("Axis 6: uninstall_max_diff was not recorded in this trace")
        checks["axis6_system"] = AxisCheck(
            "axis6_system", "fail" if reasons6 else "pass", tuple(reasons6)
        )

    n_passed = sum(1 for c in checks.values() if c.status == "pass")
    n_failed = sum(1 for c in checks.values() if c.status == "fail")
    n_evaluated = n_passed + n_failed

    if n_failed > 0:
        verdict: OverallVerdict = "FAIL"
    elif n_evaluated == 6:
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    return Scorecard(
        schema_version=SCHEMA_VERSION,
        label=trace.label,
        model=trace.model,
        profile=profile.name,
        verdict=verdict,
        n_axes_evaluated=n_evaluated,
        n_axes_passed=n_passed,
        n_axes_failed=n_failed,
        source_format=trace.source_format,
        trace_path=trace.trace_path,
        seed=trace.seed,
        n_facts=effective_n_facts,
        shard=shard_meta,
        provenance=trace.provenance,
        axes={
            "axis1_em": asdict(a1),
            "axis2_locality": asdict(a2),
            "axis3_u1_u2": asdict(a3),
            "axis4_ood": asdict(a4),
            "axis5_chat_kl": asdict(a5),
            "axis6_system": asdict(sys_axis),
        },
        checks={k: {"status": v.status, "reasons": list(v.reasons)} for k, v in checks.items()},
        preds_verified=trace.preds_verified,
        warnings=warnings,
    )
