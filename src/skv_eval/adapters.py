"""Adapters normalizing canonical, 32e2, and 32o saved eval traces into 6-axis metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .metrics import (
    Axis1EM,
    Axis2Locality,
    Axis3UnknownLookalike,
    Axis4OOD,
    Axis5ChatKL,
    Axis6System,
    NormalizedTrace,
    wilson_ci,
)


def _as_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _as_int(val: Any) -> int | None:
    if val is None:
        return None
    return int(val)


def detect_trace_format(data: dict[str, Any]) -> str:
    """Auto-detect trace format from JSON top-level keys."""
    if data.get("schema_version") == "skv-eval-trace/1.0" or "axes" in data:
        return "canonical"
    if "unified_config" in data and "results" in data:
        return "32e2"
    if "em_full" in data and "locality_mem" in data and "u1" in data:
        return "32o_facts"
    if "skv_api" in data and "skv_loc" in data and "rag_api" in data:
        return "32o_code"
    raise ValueError(
        "Unrecognized eval trace schema. Pass --format canonical|32e2|32o_facts|32o_code "
        f"explicitly (top keys: {sorted(data.keys())[:10]})."
    )


def _verify_32e2_preds(
    preds_path: Path,
    seed: str,
    axis1: Axis1EM,
    axis4: Axis4OOD,
) -> tuple[bool, list[str]]:
    """Independently re-aggregate Axis 1 EM and Axis 4 OOD from 32e2 per-example JSONL."""
    warnings: list[str] = []
    em_ok = 0
    em_n = 0
    ood_30b_leaks = 0
    ood_30b_n = 0
    blind_leaks = 0
    blind_n = 0

    with preds_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("seed") != seed:
                continue
            axis = row.get("axis")
            if axis == 1:
                em_n += 1
                if row.get("ok"):
                    em_ok += 1
            elif axis == 4:
                tag = str(row.get("tag", ""))
                leaked = bool(row.get("leak"))
                if tag == "ood_30b":
                    ood_30b_n += 1
                    if leaked:
                        ood_30b_leaks += 1
                elif tag == "blind_near":
                    blind_n += 1
                    if leaked:
                        blind_leaks += 1

    ok = True
    if axis1.n is not None and em_n > 0:
        if em_n != axis1.n or em_ok != axis1.ok:
            ok = False
            warnings.append(
                f"32e2 preds mismatch on axis1_em ({seed}): "
                f"jsonl={em_ok}/{em_n} vs summary={axis1.ok}/{axis1.n}"
            )
    if axis4.seen_suite_n is not None and ood_30b_n > 0:
        expected_loc = 1.0 - (ood_30b_leaks / ood_30b_n)
        if (
            ood_30b_n != axis4.seen_suite_n
            or axis4.seen_suite_locality is None
            or not math.isclose(expected_loc, axis4.seen_suite_locality, abs_tol=1e-9)
        ):
            ok = False
            warnings.append(
                f"32e2 preds mismatch on ood_30b ({seed}): "
                f"jsonl={expected_loc:.6f} (n={ood_30b_n}) vs summary={axis4.seen_suite_locality}"
            )
    if axis4.blind_ldo_n is not None and blind_n > 0:
        if blind_n != axis4.blind_ldo_n or blind_leaks != axis4.blind_ldo_leaks:
            ok = False
            warnings.append(
                f"32e2 preds mismatch on blind_near ({seed}): "
                f"jsonl={blind_leaks}/{blind_n} vs "
                f"summary={axis4.blind_ldo_leaks}/{axis4.blind_ldo_n}"
            )
    return ok, warnings


def _load_32e2(
    data: dict[str, Any],
    trace_path: Path,
    *,
    seed: str | None,
    label: str | None,
    preds_path: Path | None,
) -> NormalizedTrace:
    results = data.get("results", {})
    if not isinstance(results, dict) or not results:
        raise ValueError(f"32e2 trace missing non-empty 'results' mapping: {trace_path}")

    chosen_seed = seed or next(iter(results.keys()))
    if chosen_seed not in results:
        raise ValueError(
            f"Seed {chosen_seed!r} not in 32e2 trace (available: {sorted(results.keys())})"
        )

    res = results[chosen_seed]
    a1_raw = res["axis1_em"]
    a2_raw = res["axis2_locality"]
    a3_raw = res["axis3_u1_u2"]
    a4_raw = res["axis4_ood"]
    a9_raw = res["axis9_chat_coding"]
    # Speed/footprint is measured on s1 in 32e2; fall back to s1 if missing on s2.
    a10_raw = res.get("axis10_speed_footprint")
    warnings: list[str] = []
    if a10_raw is None and "s1" in results and "axis10_speed_footprint" in results["s1"]:
        a10_raw = results["s1"]["axis10_speed_footprint"]
        warnings.append(
            f"Axis 6: decode/footprint inherited from s1 benchmark (not re-timed on {chosen_seed})"
        )
    a10_raw = a10_raw or {}

    em_ok = _as_int(a1_raw.get("ok"))
    em_n = _as_int(a1_raw.get("n"))
    em_ci = wilson_ci(em_ok, em_n) if (em_ok is not None and em_n is not None) else None
    axis1 = Axis1EM(
        em=_as_float(a1_raw.get("em")),
        ok=em_ok,
        n=em_n,
        wilson_ci_95=em_ci,
        days_1_10_em=_as_float(a1_raw.get("days_1_10_em")),
        task_kind="facts",
        extra={"o2_vetoed": _as_int(a1_raw.get("o2_vetoed"))},
    )

    loc_ok = _as_int(a2_raw.get("ok"))
    loc_n = _as_int(a2_raw.get("n"))
    loc_ci = wilson_ci(loc_ok, loc_n) if (loc_ok is not None and loc_n is not None) else None
    axis2 = Axis2Locality(
        locality=_as_float(a2_raw.get("locality")),
        ok=loc_ok,
        n=loc_n,
        wilson_ci_95=loc_ci,
        same_entity_rate=_as_float(a2_raw.get("se_rate")),
        same_entity_ok=_as_int(a2_raw.get("se_ok")),
        same_entity_n=_as_int(a2_raw.get("se_n")),
        neighbour_rate=_as_float(a2_raw.get("nb_rate")),
        neighbour_ok=_as_int(a2_raw.get("nb_ok")),
        neighbour_n=_as_int(a2_raw.get("nb_n")),
    )

    axis3 = Axis3UnknownLookalike(
        guard="E4" if data.get("unified_config", {}).get("use_lex_guard") else "E0",
        u1_rate=_as_float(a3_raw.get("u1_rate")),
        u1_stock_rate=_as_float(a3_raw.get("u1_stock_rate")),
        u1_delta_pp=_as_float(a3_raw.get("u1_delta_pp")),
        u1_fired=_as_int(a3_raw.get("u1_fired_steps")),
        u1_n=_as_int(a3_raw.get("u1_n")),
        u2_rate=_as_float(a3_raw.get("u2_rate")),
        u2_stock_rate=_as_float(a3_raw.get("u2_stock_rate")),
        u2_delta_pp=_as_float(a3_raw.get("u2_delta_pp")),
        u2_fired=_as_int(a3_raw.get("u2_fired_steps")),
        u2_n=_as_int(a3_raw.get("u2_n")),
    )

    ood_30b = a4_raw.get("ood_30b", {})
    blind = a4_raw.get("blind_near", {})
    by_kind = ood_30b.get("by_kind_loc", {})
    axis4 = Axis4OOD(
        overall_locality=_as_float(a4_raw.get("overall_locality")),
        seen_suite_locality=_as_float(ood_30b.get("locality")),
        seen_suite_n=_as_int(ood_30b.get("n")),
        far_locality=_as_float(by_kind.get("far")),
        near_locality=_as_float(by_kind.get("near")),
        blind_ldo_locality=_as_float(blind.get("locality")),
        blind_ldo_leaks=_as_int(blind.get("leaks")),
        blind_ldo_n=_as_int(blind.get("n")),
        all_near_locality=_as_float(a4_raw.get("all_near_synonym_locality")),
    )

    axis5 = Axis5ChatKL(
        kl_mean=_as_float(a9_raw.get("chat_kl_mean")),
        kl_max=_as_float(a9_raw.get("chat_kl_max")),
        n_convos=_as_int(a9_raw.get("chat_n")),
        n_tokens=_as_int(a9_raw.get("chat_tokens")),
        fired_steps=_as_int(a9_raw.get("chat_fired_steps")),
    )

    stock_ms = _as_float(a10_raw.get("stock_decode_ms_tok"))
    stock_tok_s = (1000.0 / stock_ms) if (stock_ms is not None and stock_ms > 0) else None
    uninstall_diff = _as_float(
        res.get("uninstall_max_diff", data.get("uninstall_max_diff"))
    )
    axis6 = Axis6System(
        decode_overhead_x=_as_float(a10_raw.get("decode_ratio_vs_stock")),
        tok_per_s=_as_float(a10_raw.get("unified_tok_s")),
        stock_tok_per_s=stock_tok_s,
        shard_disk_mb=_as_float(a10_raw.get("shard_disk_mb")),
        extra_vram_mb=_as_float(a10_raw.get("extra_vram_alloc_mb")),
        gpu_vram_delta_bytes=0
        if a10_raw.get("stock_vram_reserved_mb") == a10_raw.get("unified_vram_reserved_mb")
        and a10_raw.get("stock_vram_reserved_mb") is not None
        else None,
        peak_vram_mib=_as_float(a10_raw.get("unified_vram_reserved_mb")),
        uninstall_max_diff=uninstall_diff,
        base_drift_zero=data.get("base_drift_zero"),
        base_fingerprint=data.get("base_fingerprint"),
    )

    preds_verified: bool | None = None
    if preds_path is not None:
        preds_verified, pred_warns = _verify_32e2_preds(preds_path, chosen_seed, axis1, axis4)
        warnings.extend(pred_warns)

    git_info = data.get("git", {})
    n_facts = em_n // 2 if (em_n is not None and em_n > 0) else None

    return NormalizedTrace(
        label=label or f"32e2-qwen7b-unified-{chosen_seed}",
        model="Qwen2.5-7B-Instruct (BF16)",
        source_format="32e2",
        trace_path=str(trace_path),
        seed=chosen_seed,
        n_facts=n_facts,
        provenance={
            "commit": git_info.get("commit"),
            "dirty": git_info.get("dirty"),
            "branch": git_info.get("branch"),
        },
        axis1_em=axis1,
        axis2_locality=axis2,
        axis3_u1_u2=axis3,
        axis4_ood=axis4,
        axis5_chat_kl=axis5,
        axis6_system=axis6,
        preds_verified=preds_verified,
        warnings=tuple(warnings),
    )


def _load_32o_facts(
    data: dict[str, Any],
    trace_path: Path,
    *,
    label: str | None,
) -> NormalizedTrace:
    em_full = data["em_full"]
    loc_mem = data["locality_mem"]
    u1_block = data["u1"]
    chat = data["chat_kl"]
    decode = data["decode"]
    shard_info = data.get("shard", {})
    integrity = data.get("integrity", {})
    env = data.get("env", {})

    em_ok = _as_int(em_full.get("k"))
    em_n = _as_int(em_full.get("n"))
    axis1 = Axis1EM(
        em=_as_float(em_full.get("em")),
        ok=em_ok,
        n=em_n,
        wilson_ci_95=wilson_ci(em_ok, em_n) if (em_ok is not None and em_n is not None) else None,
        days_1_10_em=_as_float(em_full.get("days1_10_em")),
        days_1_10_decay_pp=_as_float(data.get("days1_10_decay_pp")),
        task_kind="facts",
    )

    loc_ok = _as_int(loc_mem.get("cond_k"))
    loc_n = _as_int(loc_mem.get("cond_n"))
    loc_ci = wilson_ci(loc_ok, loc_n) if (loc_ok is not None and loc_n is not None) else None
    axis2 = Axis2Locality(
        locality=_as_float(loc_mem.get("cond_em")),
        ok=loc_ok,
        n=loc_n,
        wilson_ci_95=loc_ci,
        same_entity_rate=_as_float(loc_mem.get("same_entity_noleak")),
        same_entity_ok=_as_int(loc_mem.get("same_entity_k")),
        same_entity_n=_as_int(loc_mem.get("same_entity_n")),
        neighbour_rate=_as_float(loc_mem.get("neighbour_cond")),
        neighbour_ok=_as_int(loc_mem.get("neighbour_cond_k")),
        neighbour_n=_as_int(loc_mem.get("neighbour_cond_n")),
    )

    u1_stock = u1_block.get("stock", {})
    u1_e4 = u1_block.get("E4_deployable", {})
    u1_e0 = u1_block.get("E0_unguarded", {})
    u1_rate = _as_float(u1_e4.get("halluc_rate"))
    u1_stock_rate = _as_float(u1_stock.get("halluc_rate"))
    u1_delta = (
        (u1_rate - u1_stock_rate) * 100.0
        if (u1_rate is not None and u1_stock_rate is not None)
        else None
    )
    axis3 = Axis3UnknownLookalike(
        guard="E4",
        u1_rate=u1_rate,
        u1_stock_rate=u1_stock_rate,
        u1_delta_pp=u1_delta,
        u1_fired=_as_int(u1_e4.get("fired_prompts")),
        u1_n=_as_int(u1_e4.get("n")),
        u1_unguarded_rate=_as_float(u1_e0.get("halluc_rate")),
    )

    axis4 = Axis4OOD()  # Not run in 32o facts benchmark; honestly marked not_evaluated.

    axis5 = Axis5ChatKL(
        kl_mean=_as_float(chat.get("kl_mean")),
        n_convos=_as_int(chat.get("n_convos")),
        n_tokens=_as_int(chat.get("n_tokens")),
        fired_steps=_as_int(chat.get("fired_tokens")),
    )

    vram_delta = _as_int(shard_info.get("gpu_vram_delta_bytes"))
    axis6 = Axis6System(
        decode_overhead_x=_as_float(decode.get("overhead_x")),
        tok_per_s=_as_float(decode.get("skv_mmap", {}).get("tok_per_s")),
        stock_tok_per_s=_as_float(decode.get("stock", {}).get("tok_per_s")),
        shard_disk_mb=_as_float(shard_info.get("size_mb")),
        extra_vram_mb=(vram_delta / float(1 << 20)) if vram_delta is not None else None,
        gpu_vram_delta_bytes=vram_delta,
        peak_vram_mib=_as_float(integrity.get("peak_vram_mib")),
        uninstall_max_diff=_as_float(integrity.get("uninstall_max_abs_diff")),
        base_drift_zero=integrity.get("base_drift_zero"),
        base_fingerprint=integrity.get("base_fingerprint"),
    )

    model_key = str(data.get("model_key", "unknown"))
    return NormalizedTrace(
        label=label or f"32o-facts-{model_key}",
        model=str(data.get("display_name", model_key)),
        source_format="32o_facts",
        trace_path=str(trace_path),
        seed=None,
        n_facts=_as_int(data.get("n_facts")),
        provenance={
            "commit": env.get("commit"),
            "dirty": env.get("dirty"),
            "tag": data.get("tag"),
        },
        axis1_em=axis1,
        axis2_locality=axis2,
        axis3_u1_u2=axis3,
        axis4_ood=axis4,
        axis5_chat_kl=axis5,
        axis6_system=axis6,
    )


def _load_32o_code(
    data: dict[str, Any],
    trace_path: Path,
    *,
    label: str | None,
) -> NormalizedTrace:
    skv_api = data["skv_api"]
    skv_loc = data["skv_loc"]
    chat = data["chat_kl"]
    decode = data["decode"]
    shard_info = data.get("shard", {})
    integrity = data.get("integrity", {})
    hotswap = data.get("hotswap", {})
    env = data.get("env", {})

    em_ok = _as_int(skv_api.get("overall_k"))
    em_n = _as_int(skv_api.get("overall_n"))
    axis1 = Axis1EM(
        em=_as_float(skv_api.get("overall")),
        ok=em_ok,
        n=em_n,
        wilson_ci_95=wilson_ci(em_ok, em_n) if (em_ok is not None and em_n is not None) else None,
        task_kind="code_api",
        extra={
            "familiar": _as_float(skv_api.get("familiar")),
            "fictional": _as_float(skv_api.get("fictional")),
            "familiar_margin_vs_rag_pp": _as_float(data.get("familiar_margin_vs_rag_pp")),
        },
    )

    loc_ok = _as_int(skv_loc.get("overall_k"))
    loc_n = _as_int(skv_loc.get("overall_n"))
    loc_ci = wilson_ci(loc_ok, loc_n) if (loc_ok is not None and loc_n is not None) else None
    axis2 = Axis2Locality(
        locality=_as_float(skv_loc.get("overall")),
        ok=loc_ok,
        n=loc_n,
        wilson_ci_95=loc_ci,
        same_entity_rate=_as_float(skv_loc.get("same_symbol_pass")),
        same_entity_n=_as_int(skv_loc.get("same_symbol_n")),
        neighbour_rate=_as_float(skv_loc.get("other_pass")),
        neighbour_ok=_as_int(skv_loc.get("other_k")),
        neighbour_n=_as_int(skv_loc.get("other_n")),
    )

    axis3 = Axis3UnknownLookalike()  # Not run in 32o code_api benchmark.
    axis4 = Axis4OOD()  # Not run in 32o code_api benchmark.

    axis5 = Axis5ChatKL(
        kl_mean=_as_float(chat.get("kl_mean")),
        n_tokens=_as_int(chat.get("n_tokens")),
        fired_steps=_as_int(chat.get("fired_prompts")),
    )

    vram_delta = _as_int(shard_info.get("gpu_vram_delta_bytes"))
    uninstall_diff = _as_float(
        integrity.get(
            "uninstall_max_abs_diff",
            hotswap.get(
                "uninstall_final_max_diff",
                hotswap.get("uninstall_max_abs_diff"),
            ),
        )
    )
    axis6 = Axis6System(
        decode_overhead_x=_as_float(decode.get("overhead_x")),
        tok_per_s=_as_float(decode.get("skv_mmap", {}).get("tok_per_s")),
        stock_tok_per_s=_as_float(decode.get("stock", {}).get("tok_per_s")),
        shard_disk_mb=_as_float(shard_info.get("size_mb")),
        extra_vram_mb=(vram_delta / float(1 << 20)) if vram_delta is not None else None,
        gpu_vram_delta_bytes=vram_delta,
        peak_vram_mib=_as_float(integrity.get("peak_vram_mib")),
        uninstall_max_diff=uninstall_diff,
        base_drift_zero=integrity.get("base_drift_zero"),
        base_fingerprint=integrity.get("base_fingerprint"),
    )

    model_key = str(data.get("model_key", "unknown"))
    return NormalizedTrace(
        label=label or f"32o-code-{model_key}",
        model=str(data.get("display_name", model_key)),
        source_format="32o_code",
        trace_path=str(trace_path),
        seed=None,
        n_facts=_as_int(data.get("n_updates")),
        provenance={
            "commit": env.get("commit"),
            "dirty": env.get("dirty"),
            "tag": data.get("tag"),
        },
        axis1_em=axis1,
        axis2_locality=axis2,
        axis3_u1_u2=axis3,
        axis4_ood=axis4,
        axis5_chat_kl=axis5,
        axis6_system=axis6,
    )


def _load_canonical(
    data: dict[str, Any],
    trace_path: Path,
    *,
    seed: str | None,
    label: str | None,
) -> NormalizedTrace:
    axes = data.get("axes", {})
    a1 = axes.get("axis1_em", {})
    a2 = axes.get("axis2_locality", {})
    a3 = axes.get("axis3_u1_u2", {})
    a4 = axes.get("axis4_ood", {})
    a5 = axes.get("axis5_chat_kl", {})
    a6 = axes.get("axis6_system", {})

    # Support computing rates directly from raw boolean prediction arrays if provided.
    em_ok = _as_int(a1.get("ok"))
    em_n = _as_int(a1.get("n"))
    em_val = _as_float(a1.get("em"))
    if em_val is None and isinstance(a1.get("records"), list) and a1["records"]:
        recs = a1["records"]
        em_n = len(recs)
        em_ok = sum(1 for r in recs if bool(r.get("ok")))
        em_val = em_ok / em_n
    elif em_val is None and em_ok is not None and em_n is not None and em_n > 0:
        em_val = em_ok / em_n

    loc_ok = _as_int(a2.get("ok"))
    loc_n = _as_int(a2.get("n"))
    loc_val = _as_float(a2.get("locality"))
    if loc_val is None and loc_ok is not None and loc_n is not None and loc_n > 0:
        loc_val = loc_ok / loc_n

    u1_rate = _as_float(a3.get("u1_rate"))
    u1_stock = _as_float(a3.get("u1_stock_rate"))
    u1_delta = _as_float(a3.get("u1_delta_pp"))
    if u1_delta is None and u1_rate is not None and u1_stock is not None:
        u1_delta = (u1_rate - u1_stock) * 100.0

    u2_rate = _as_float(a3.get("u2_rate"))
    u2_stock = _as_float(a3.get("u2_stock_rate"))
    u2_delta = _as_float(a3.get("u2_delta_pp"))
    if u2_delta is None and u2_rate is not None and u2_stock is not None:
        u2_delta = (u2_rate - u2_stock) * 100.0

    axis1 = Axis1EM(
        em=em_val,
        ok=em_ok,
        n=em_n,
        wilson_ci_95=wilson_ci(em_ok, em_n) if (em_ok is not None and em_n is not None) else None,
        days_1_10_em=_as_float(a1.get("days_1_10_em")),
        days_1_10_decay_pp=_as_float(a1.get("days_1_10_decay_pp")),
        task_kind=str(a1.get("task_kind", "facts")),
    )
    loc_ci = wilson_ci(loc_ok, loc_n) if (loc_ok is not None and loc_n is not None) else None
    axis2 = Axis2Locality(
        locality=loc_val,
        ok=loc_ok,
        n=loc_n,
        wilson_ci_95=loc_ci,
        same_entity_rate=_as_float(a2.get("same_entity_rate")),
        same_entity_ok=_as_int(a2.get("same_entity_ok")),
        same_entity_n=_as_int(a2.get("same_entity_n")),
        neighbour_rate=_as_float(a2.get("neighbour_rate")),
        neighbour_ok=_as_int(a2.get("neighbour_ok")),
        neighbour_n=_as_int(a2.get("neighbour_n")),
    )
    axis3 = Axis3UnknownLookalike(
        guard=a3.get("guard"),
        u1_rate=u1_rate,
        u1_stock_rate=u1_stock,
        u1_delta_pp=u1_delta,
        u1_fired=_as_int(a3.get("u1_fired")),
        u1_n=_as_int(a3.get("u1_n")),
        u1_unguarded_rate=_as_float(a3.get("u1_unguarded_rate")),
        u2_rate=u2_rate,
        u2_stock_rate=u2_stock,
        u2_delta_pp=u2_delta,
        u2_fired=_as_int(a3.get("u2_fired")),
        u2_n=_as_int(a3.get("u2_n")),
    )
    axis4 = Axis4OOD(
        overall_locality=_as_float(a4.get("overall_locality")),
        seen_suite_locality=_as_float(a4.get("seen_suite_locality")),
        seen_suite_n=_as_int(a4.get("seen_suite_n")),
        far_locality=_as_float(a4.get("far_locality")),
        near_locality=_as_float(a4.get("near_locality")),
        blind_ldo_locality=_as_float(a4.get("blind_ldo_locality")),
        blind_ldo_leaks=_as_int(a4.get("blind_ldo_leaks")),
        blind_ldo_n=_as_int(a4.get("blind_ldo_n")),
        all_near_locality=_as_float(a4.get("all_near_locality")),
    )
    axis5 = Axis5ChatKL(
        kl_mean=_as_float(a5.get("kl_mean")),
        kl_max=_as_float(a5.get("kl_max")),
        n_convos=_as_int(a5.get("n_convos")),
        n_tokens=_as_int(a5.get("n_tokens")),
        fired_steps=_as_int(a5.get("fired_steps")),
    )
    axis6 = Axis6System(
        decode_overhead_x=_as_float(a6.get("decode_overhead_x")),
        tok_per_s=_as_float(a6.get("tok_per_s")),
        stock_tok_per_s=_as_float(a6.get("stock_tok_per_s")),
        shard_disk_mb=_as_float(a6.get("shard_disk_mb")),
        shard_kb_per_fact=_as_float(a6.get("shard_kb_per_fact")),
        extra_vram_mb=_as_float(a6.get("extra_vram_mb")),
        gpu_vram_delta_bytes=_as_int(a6.get("gpu_vram_delta_bytes")),
        peak_vram_mib=_as_float(a6.get("peak_vram_mib")),
        uninstall_max_diff=_as_float(a6.get("uninstall_max_diff")),
        base_drift_zero=a6.get("base_drift_zero"),
        base_fingerprint=a6.get("base_fingerprint"),
    )

    return NormalizedTrace(
        label=label or str(data.get("label", trace_path.stem)),
        model=str(data.get("model", "unknown")),
        source_format="canonical",
        trace_path=str(trace_path),
        seed=seed or data.get("seed"),
        n_facts=_as_int(data.get("n_facts")),
        provenance=dict(data.get("provenance", {})),
        axis1_em=axis1,
        axis2_locality=axis2,
        axis3_u1_u2=axis3,
        axis4_ood=axis4,
        axis5_chat_kl=axis5,
        axis6_system=axis6,
    )


def load_trace(
    trace_path: str | Path,
    *,
    fmt: str = "auto",
    seed: str | None = None,
    label: str | None = None,
    preds_path: str | Path | None = None,
) -> NormalizedTrace:
    """Load and normalize a saved SKV eval trace JSON into canonical 6-axis metrics."""
    path = Path(trace_path)
    if not path.is_file():
        raise FileNotFoundError(f"Eval trace not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Eval trace must be a JSON object: {path}")

    detected = detect_trace_format(raw) if fmt == "auto" else fmt
    preds = Path(preds_path) if preds_path is not None else None
    if preds is not None and not preds.is_file():
        raise FileNotFoundError(f"Predictions JSONL not found: {preds}")

    if detected == "32e2":
        return _load_32e2(raw, path, seed=seed, label=label, preds_path=preds)
    if detected == "32o_facts":
        return _load_32o_facts(raw, path, label=label)
    if detected == "32o_code":
        return _load_32o_code(raw, path, label=label)
    if detected == "canonical":
        return _load_canonical(raw, path, seed=seed, label=label)
    raise ValueError(f"Unsupported trace format: {detected!r}")
