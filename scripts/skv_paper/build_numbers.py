#!/usr/bin/env python3
# ruff: noqa: E501
"""Extract verified scalar metrics and LaTeX tables directly from raw confirmatory JSON artifacts.

Every single numerical value cited in paper/main.tex and paper/generated/tab_*.tex is extracted
deterministically from the locked confirmatory JSON artifacts under ``--runs-root``, pinned by
source-file SHA-256 in ``paper/generated/manifest.json``, and emitted as ``\\mvaldef`` macros in
``paper/generated/numbers.tex``.

CPU-only, offline, zero hand-typed overrides.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEFAULT_RUNS_ROOT = Path(os.environ.get("SKV_RUNS_ROOT", "./runs"))
HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "generated"

# Canonical map of source keys -> relative paths under DEFAULT_RUNS_ROOT.
SOURCES: dict[str, str] = {
    "s1_5k": "qwen7b-5000facts-multiturn-31c-4090-2026-12-27/evals/main.json",
    "s1_10k": "qwen7b-10k-live-skv-32b-4090-2026-12-28/evals/part1.json",
    "s1_10k_p2": "qwen7b-10k-live-skv-32b-4090-2026-12-28/evals/part2.json",
    "s2_10k_v": "10k-s2-speed-33d-4090-2026-12-28/analysis/verdict33d.json",
    "s2_10k_p1": "10k-s2-speed-33d-4090-2026-12-28/evals/part1_speed.json",
    "s2_10k_p2": "10k-s2-speed-33d-4090-2026-12-28/evals/part2_s2.json",
    "s2_10k_diag": "10k-s2-speed-33d-4090-2026-12-28/analysis/diag_27d_matched_se_locality.json",
    "fi_32a": "qwen7b-train-deploy-u1fix-32a-4090-2026-12-28/evals/main.json",
    "s2_2k_31d": "qwen7b-2000facts-s2-calib-31d-4090-2026-12-27/evals/main.json",
    "unified_qwen": "qwen7b-unified-stack-32e2-4090-2026-12-28/analysis/verdict32e2.json",
    "unified_min": "ministral8b-unified-stack-32j2-3090-2026-12-28/analysis/verdict32j2.json",
    "scale_s1": "skv-model-scaling-law-32d-4090-2026-12-28/analysis/verdict.json",
    "scale_s2": "scaling-law-s2-33i-3070-2026-12-28/analysis/verdict33i.json",
    "scale_s2_min3b": "scaling-law-s2-33i-3070-2026-12-28/evals/min3b.json",
    "pub_min_calib": "public-benchmarks-ministral8b-33f-3090-2026-12-28/stage0/calib33f.json",
    "edge_32o_min3b": "edge8gb-3model-skv-32o-3070-2026-12-28/evals/main/facts_min3b.json",
    "edge_32o_code": "edge8gb-3model-skv-32o-3070-2026-12-28/evals/main/code_min3b.json",
    "edge_100d_v": "ministral3b-100day-33k-3070-2026-12-28/summary/verdict_33k.json",
    "edge_100d_s": "ministral3b-100day-33k-3070-2026-12-28/evals/main/stream_33k.json",
    "edge_100d_ns": "ministral3b-100day-33k-3070-2026-12-28/evals/main/namespaces_33k.json",
    "olmoe_50d": "olmoe-50day-stream-32m-3070-2026-12-28/summary/summary32m.json",
    "olmoe_2hop_safe": "olmoe-safe-2hop-stack-32o2-3070-2026-12-28/summary/verdict32o2.json",
    "olmoe_2hop_dyn": "olmoe-dynamic-2hop-3hop-32n-3070-2026-12-28/summary/verdict32n.json",
    "qwen_2hop_s1": "qwen7b-gatedirect-2hop-32e-4090-2026-12-28/evals/eval_s1.json",
    "qwen_2hop_s2": "qwen7b-gatedirect-2hop-32e-4090-2026-12-28/evals/eval_s2.json",
    "diary_28g": "personal-assistant-memory-28g-4090-2026-12-27/analysis/results.json",
    "rti_30e": "retrieve-then-inject-30e-4090-2026-12-27/analysis/analysis.json",
    "override_32j_v": "realworld-prior-override-32j-3090-2026-12-28/summary/verdict32j.json",
    "override_32j_q": "realworld-prior-override-32j-3090-2026-12-28/evals/eval_qwen.json",
    "override_32j_m": "realworld-prior-override-32j-3090-2026-12-28/evals/eval_ministral.json",
    "code_32g": "code-api-exec500-32g-3090-2026-12-28/summary/verdict32g.json",
    "router_33p": "hybrid-router-v2-33p-cpu-2026-12-28/analysis/verdict_33p.json",
    "cf_qwen_v": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/verdict33a.json",
    "cf_qwen_skv": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_skv.json",
    "cf_qwen_rag": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_rag.json",
    "cf_qwen_ae": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_alphaedit.json",
    "cf_qwen_memit": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_memit.json",
    "cf_qwen_grace": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_grace.json",
    "cf_qwen_lora": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/cf_lora.json",
    "zsre_qwen_skv": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_skv.json",
    "zsre_qwen_rag": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_rag.json",
    "zsre_qwen_ae": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_alphaedit.json",
    "zsre_qwen_memit": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_memit.json",
    "zsre_qwen_grace": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_grace.json",
    "zsre_qwen_lora": "public-cf-zsre-33a-4090-2026-12-28/confirmatory/zsre_lora.json",
    "cf_mv_v": "skv-paraphrase-mquake-34c-4090-2026-12-29/summary/verdict34c.json",
    "cf_mv_a": "skv-paraphrase-mquake-34c-4090-2026-12-29/confirmatory/partA_cf2000.json",
    "cf_mv_b1": "skv-paraphrase-mquake-34c-4090-2026-12-29/confirmatory/partB1_skv_direct.json",
    "cf_mv_b2": "skv-paraphrase-mquake-34c-4090-2026-12-29/confirmatory/partB2_skv_iterative.json",
    "pub_min_v": "public-benchmarks-ministral8b-33f-3090-2026-12-28/analysis/verdict33f.json",
    "cf_min_skv": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/cf_skv.json",
    "cf_min_rag": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/cf_rag.json",
    "cf_min_ae": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/cf_alphaedit.json",
    "cf_min_memit": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/cf_memit.json",
    "cf_min_grace": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/cf_grace.json",
    "zsre_min_skv": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/zsre_skv.json",
    "zsre_min_rag": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/zsre_rag.json",
    "zsre_min_ae": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/zsre_alphaedit.json",
    "zsre_min_memit": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/zsre_memit.json",
    "zsre_min_grace": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/zsre_grace.json",
    "mq_min": "public-benchmarks-ministral8b-33f-3090-2026-12-28/confirmatory/mquake_part2.json",
    "mq_qwen_v": "public-mquake-33b-4090-2026-12-28/summary/verdict33b.json",
    "mq_qwen_iter": "public-mquake-33b-4090-2026-12-28/confirmatory/skv_iterative.json",
    "mq_qwen_dir": "public-mquake-33b-4090-2026-12-28/confirmatory/skv_direct.json",
    "mq_qwen_rag": "public-mquake-33b-4090-2026-12-28/confirmatory/rag.json",
    "mq_qwen_ae": "public-mquake-33b-4090-2026-12-28/confirmatory/alphaedit.json",
    "mq_qwen_memit": "public-mquake-33b-4090-2026-12-28/confirmatory/memit.json",
    "mq_qwen_stock": "public-mquake-33b-4090-2026-12-28/confirmatory/stock.json",
    "llamacpp_cuda": "llamacpp-7b-gpu-skv-33g-3090-2026-12-28/confirmatory/results_33g.json",
    "engine_2m": "skv-engine-v2-32p-cpu-2026-12-28/confirm/bench_s3232/M2000000_t16.json",
    "engine_10m": "skv-engine-simd-10m-34k-2026-12-29/scale_34k.json",
    "engine_simd_par": "skv-engine-simd-10m-34k-2026-12-29/parity_simd.json",
    "code_33h_v": "code-api-v4-go-33h-3090-2026-12-28/summary/verdict33h.json",
    "code_33h_t1_q": "code-api-v4-go-33h-3090-2026-12-28/evals/t1_exec_qwen.json",
    "code_33h_t1_m": "code-api-v4-go-33h-3090-2026-12-28/evals/t1_exec_ministral.json",
    "code_33h_t2_q": "code-api-v4-go-33h-3090-2026-12-28/evals/t2_scale500_qwen.json",
    "code_33h_t2_m": "code-api-v4-go-33h-3090-2026-12-28/evals/t2_scale500_ministral.json",
    "qwen4_35b_res": "skv-qwen4-35b-moe-35b-4090-2026-12-29/confirmatory/results_35b.json",
    "qwen4_35b_v": "skv-qwen4-35b-moe-35b-4090-2026-12-29/verdict35b.json",
    "xfam_34g_v": "cross-family-skv-bridge-34g-3070-2026-12-29/verdict34g.json",
    "xfam_34g_s0": "cross-family-skv-bridge-34g-3070-2026-12-29/stage0/stage0_diag_34g.json",
    "shannon_qwen": "skv-vq-sub4bit-32v2-cpu-2026-12-28/confirm/qwen_32a_fi_s1.json",
    "shannon_olmoe": "skv-vq-sub4bit-32v2-cpu-2026-12-28/confirm/olmoe_30j_a_s1.json",
    "transfer_v": "cross-model-skv-transfer-33j-3070-2026-12-28/summary/verdict_main.json",
    "transfer_x1": "cross-model-skv-transfer-33j-3070-2026-12-28/summary/exploratory_x1.json",
    "tr_m_bf16": "cross-model-skv-transfer-33j-3070-2026-12-28/evals/main/target_min3b_inst_bf16.json",
    "tr_m_nf4": "cross-model-skv-transfer-33j-3070-2026-12-28/evals/main/target_min3b_inst_nf4.json",
    "tr_m_reas": "cross-model-skv-transfer-33j-3070-2026-12-28/evals/main/target_min3b_reas_nf4.json",
    "tr_q_bf16": "cross-model-skv-transfer-33j-3070-2026-12-28/evals/main/target_qwen3b_bf16.json",
    "tr_q_nf4": "cross-model-skv-transfer-33j-3070-2026-12-28/evals/main/target_qwen3b_nf4.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sources(runs_root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    data: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for key, rel in SOURCES.items():
        path = runs_root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing required raw JSON artifact: {path}")
        hashes[key] = sha256_file(path)
        data[key] = json.loads(path.read_text(encoding="utf-8"))
    return data, hashes


def resolve_ptr(obj: Any, ptr: list[str | int]) -> float:
    cur = obj
    for step in ptr:
        cur = cur[step]
    return float(cur)


def format_display(
    val: float,
    decimals: int = 2,
    pct: bool = False,
    signed: bool = False,
    comma: bool = False,
    sci: bool = False,
) -> str:
    if sci:
        if val == 0.0:
            return "0"
        mant, exp = f"{val:.{decimals}e}".split("e")
        return rf"\ensuremath{{{mant}\times 10^{{{int(exp)}}}}}"
    if decimals == 0:
        iv = int(round(val))
        s = f"{iv:,}".replace(",", "{,}") if comma else str(iv)
        if signed and iv > 0:
            s = "+" + s
        elif signed and iv == 0:
            s = "+0"
    else:
        fmt = f"{{:{'+' if signed else ''}{',' if comma else ''}.{decimals}f}}"
        s = fmt.format(val)
        if comma:
            s = s.replace(",", "{,}")
        if s == f"-{0:.{decimals}f}":
            s = f"{'+' if signed else ''}{0:.{decimals}f}"
    if pct:
        s += r"\%"
    return s


class MetricRegistry:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.metrics: dict[str, dict[str, Any]] = {}

    def add(
        self,
        key: str,
        src: str,
        ptr: list[str | int],
        *,
        scale: float = 1.0,
        decimals: int = 2,
        pct: bool = False,
        signed: bool = False,
        comma: bool = False,
        sci: bool = False,
    ) -> float:
        raw = resolve_ptr(self.data[src], ptr)
        scaled = raw * scale
        self._store(
            key,
            raw=raw,
            scaled=scaled,
            decimals=decimals,
            pct=pct,
            signed=signed,
            comma=comma,
            sci=sci,
            provenance={"kind": "direct", "source": src, "pointer": ptr, "scale": scale},
        )
        return scaled

    def add_derived(
        self,
        key: str,
        val: float,
        provenance: dict[str, Any],
        *,
        decimals: int = 2,
        pct: bool = False,
        signed: bool = False,
        comma: bool = False,
        sci: bool = False,
    ) -> float:
        self._store(
            key,
            raw=val,
            scaled=val,
            decimals=decimals,
            pct=pct,
            signed=signed,
            comma=comma,
            sci=sci,
            provenance=provenance,
        )
        return val

    def _store(
        self,
        key: str,
        *,
        raw: float,
        scaled: float,
        decimals: int,
        pct: bool,
        signed: bool,
        comma: bool,
        sci: bool,
        provenance: dict[str, Any],
    ) -> None:
        if key in self.metrics:
            raise ValueError(f"Duplicate metric key: {key}")
        display = format_display(
            scaled,
            decimals=decimals,
            pct=pct,
            signed=signed,
            comma=comma,
            sci=sci,
        )
        self.metrics[key] = {
            "raw": raw,
            "scaled": scaled,
            "decimals": decimals,
            "pct": pct,
            "signed": signed,
            "comma": comma,
            "sci": sci,
            "display": display,
            "provenance": provenance,
        }


def extract_all(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    reg = MetricRegistry(data)

    # =========================================================================
    # 1. Unified 10-axis production stack (Qwen2.5-7B & Ministral-3-8B)
    # =========================================================================
    uq_s1_em = reg.add("uq_s1_em", "unified_qwen", ["axes", "axis1_em", "values", "s1"], scale=100, pct=True)
    uq_s2_em = reg.add("uq_s2_em", "unified_qwen", ["axes", "axis1_em", "values", "s2"], scale=100, pct=True)
    reg.add_derived(
        "uq_mean_em",
        0.5 * (uq_s1_em + uq_s2_em),
        {"kind": "mean", "inputs": ["uq_s1_em", "uq_s2_em"]},
        pct=True,
    )
    reg.add("uq_loc", "unified_qwen", ["axes", "axis2_locality", "values", "s1"], scale=100, pct=True)
    reg.add("uq_u1_delta", "unified_qwen", ["axes", "axis3_u1_u2", "values", "s1", "u1_delta_pp"], signed=True)
    reg.add("uq_u2_delta", "unified_qwen", ["axes", "axis3_u1_u2", "values", "s1", "u2_delta_pp"], signed=True)
    reg.add("uq_ood_std", "unified_qwen", ["axes", "axis4_ood", "values", "s1", "ood_30b"], scale=100, decimals=1, pct=True)
    reg.add("uq_ood_blind", "unified_qwen", ["axes", "axis4_ood", "values", "s1", "blind_near"], scale=100, decimals=1, pct=True)
    reg.add("uq_t2_s1", "unified_qwen", ["axes", "axis5_multiturn", "values", "s1", "t2_em"], scale=100, decimals=1, pct=True)
    reg.add("uq_t2_s2", "unified_qwen", ["axes", "axis5_multiturn", "values", "s2", "t2_em"], scale=100, decimals=1, pct=True)
    reg.add("uq_t3_nb", "unified_qwen", ["axes", "axis5_multiturn", "values", "s1", "t3_nonbleed"], scale=100, decimals=1, pct=True)
    reg.add("uq_pron_s1", "unified_qwen", ["axes", "axis6_pronoun_c", "values", "s1"], scale=100, decimals=1, pct=True)
    reg.add("uq_pron_s2", "unified_qwen", ["axes", "axis6_pronoun_c", "values", "s2"], scale=100, decimals=1, pct=True)
    reg.add("uq_2ent", "unified_qwen", ["axes", "axis7_multientity_b", "values", "s1", "test_b_both"], scale=100, decimals=1, pct=True)
    reg.add("uq_upd_s1", "unified_qwen", ["axes", "axis8_lifecycle", "values", "s1", "upd_em"], scale=100, decimals=1, pct=True)
    reg.add("uq_upd_s2", "unified_qwen", ["axes", "axis8_lifecycle", "values", "s2", "upd_em"], scale=100, decimals=1, pct=True)
    reg.add("uq_bleed", "unified_qwen", ["axes", "axis8_lifecycle", "values", "s1", "stale_bleed"], scale=100, decimals=1, pct=True)
    reg.add("uq_forget", "unified_qwen", ["axes", "axis8_lifecycle", "values", "s1", "forget_residual"], scale=100, decimals=1, pct=True)
    reg.add("uq_kl", "unified_qwen", ["axes", "axis9_chat_coding", "values", "s1", "chat_kl_mean"], decimals=6)
    reg.add("uq_code_pass", "unified_qwen", ["axes", "axis9_chat_coding", "values", "s1", "coding_passed"], decimals=0)
    reg.add("uq_code_stock", "unified_qwen", ["axes", "axis9_chat_coding", "values", "s1", "coding_stock_passed"], decimals=0)
    reg.add("uq_disk_mb", "unified_qwen", ["axes", "axis10_speed_footprint", "values", "disk_mb"], decimals=1)
    reg.add("uq_vram_mb", "unified_qwen", ["axes", "axis10_speed_footprint", "values", "extra_vram_mb"], decimals=2)
    reg.add("uq_decode_x", "unified_qwen", ["axes", "axis10_speed_footprint", "values", "decode_ratio"], decimals=3)
    reg.add("uq_prefill_ms", "unified_qwen", ["axes", "axis10_speed_footprint", "values", "triggered_prefill_ms"], decimals=1)
    reg.add("uq_axes_pass", "unified_qwen", ["n_axes_passed"], decimals=0)
    reg.add("uq_axes_tot", "unified_qwen", ["n_axes_total"], decimals=0)

    # Ministral-3-8B unified stack
    reg.add("um_em", "unified_min", ["axes", "axis1_em", "values", "s1"], scale=100, pct=True)
    reg.add("um_loc", "unified_min", ["axes", "axis2_locality", "values", "s1"], scale=100, pct=True)
    reg.add("um_u1_delta", "unified_min", ["axes", "axis3_u1_u2", "values", "s1", "u1_delta_pp"], signed=True)
    reg.add("um_ood_std", "unified_min", ["axes", "axis4_ood", "values", "s1", "ood_30b"], scale=100, decimals=1, pct=True)
    reg.add("um_ood_blind", "unified_min", ["axes", "axis4_ood", "values", "s1", "blind_near"], scale=100, decimals=2, pct=True)
    reg.add("um_t2", "unified_min", ["axes", "axis5_multiturn", "values", "s1", "t2_em"], scale=100, decimals=1, pct=True)
    reg.add("um_t3_nb", "unified_min", ["axes", "axis5_multiturn", "values", "s1", "t3_nonbleed"], scale=100, decimals=1, pct=True)
    reg.add("um_pron", "unified_min", ["axes", "axis6_pronoun_c", "values", "s1"], scale=100, decimals=1, pct=True)
    reg.add("um_2ent", "unified_min", ["axes", "axis7_multientity_b", "values", "s1", "test_b_both"], scale=100, decimals=1, pct=True)
    reg.add("um_upd", "unified_min", ["axes", "axis8_lifecycle", "values", "s1", "upd_em"], scale=100, decimals=1, pct=True)
    reg.add("um_bleed", "unified_min", ["axes", "axis8_lifecycle", "values", "s1", "stale_bleed"], scale=100, decimals=1, pct=True)
    reg.add("um_forget", "unified_min", ["axes", "axis8_lifecycle", "values", "s1", "forget_residual"], scale=100, decimals=1, pct=True)
    reg.add("um_kl", "unified_min", ["axes", "axis9_chat_coding", "values", "s1", "chat_kl_mean"], decimals=6)
    reg.add("um_code_pass", "unified_min", ["axes", "axis9_chat_coding", "values", "s1", "coding_passed"], decimals=0)
    reg.add("um_disk_mb", "unified_min", ["axes", "axis10_speed_footprint", "values", "disk_mb"], decimals=1)
    reg.add("um_vram_mb", "unified_min", ["axes", "axis10_speed_footprint", "values", "extra_vram_mb"], decimals=2)
    reg.add("um_decode_x", "unified_min", ["axes", "axis10_speed_footprint", "values", "decode_ratio"], decimals=3)
    reg.add("um_prefill_ms", "unified_min", ["axes", "axis10_speed_footprint", "values", "triggered_prefill_ms"], decimals=1)
    reg.add("um_axes_pass", "unified_min", ["n_axes_passed"], decimals=0)
    reg.add("um_axes_tot", "unified_min", ["n_axes_total"], decimals=0)

    # Fact-isolated training jump (Qwen2.5-7B 2,010 facts)
    fi_base = reg.add("fi_pre_em", "s2_2k_31d", ["configs", "s2_cap2000_c6", "eval", "em"], scale=100, pct=True)
    fi_s1 = reg.add("fi_s1_em", "fi_32a", ["configs", "s1_cap2000_E0_c6", "eval", "em"], scale=100, pct=True)
    fi_s2 = reg.add("fi_s2_em", "fi_32a", ["configs", "s2_cap2000_E0_c6", "eval", "em"], scale=100, pct=True)
    reg.add_derived("fi_gain_s1", fi_s1 - fi_base, {"kind": "diff", "a": "fi_s1_em", "b": "fi_pre_em"}, signed=True)
    reg.add_derived("fi_gain_s2", fi_s2 - fi_base, {"kind": "diff", "a": "fi_s2_em", "b": "fi_pre_em"}, signed=True)

    # =========================================================================
    # 2. Multi-seed 10,020-fact zero-retrain scaling & 1M-key speed
    # =========================================================================
    for n_str, ck_s1, src_s1 in [
        ("300", "cap300_c6", "s1_5k"),
        ("1020", "cap1000_c6", "s1_5k"),
        ("3000", "cap3000_c6", "s1_5k"),
        ("5010", "cap5010_E0", "s1_10k"),
        ("7500", "cap7500_E0", "s1_10k"),
        ("10020", "cap10020_E0", "s1_10k"),
    ]:
        reg.add(f"s1_em_{n_str}", src_s1, ["configs", ck_s1, "eval", "em"], scale=100, pct=True)
        reg.add(f"s1_anc_{n_str}", src_s1, ["configs", ck_s1, "anchor10", "em"], scale=100, pct=True)
        reg.add(f"s1_loc_{n_str}", src_s1, ["configs", ck_s1, "entity_locality"], scale=100, pct=True)
        reg.add(f"s1_mb_{n_str}", src_s1, ["configs", ck_s1, "c6_total_MB"], decimals=1, comma=True)

    for n_str, ck_s2 in [
        ("300", "cap300_E0"),
        ("1020", "cap1020_E0"),
        ("3000", "cap3000_E0"),
        ("5010", "cap5010_E0"),
        ("7500", "cap7500_E0"),
        ("10020", "cap10020_E0"),
    ]:
        reg.add(f"s2_em_{n_str}", "s2_10k_p2", ["configs", ck_s2, "eval", "em"], scale=100, pct=True)
        reg.add(f"s2_anc_{n_str}", "s2_10k_p2", ["configs", ck_s2, "anchor10", "em"], scale=100, pct=True)
        reg.add(f"s2_loc_{n_str}", "s2_10k_p2", ["configs", ck_s2, "entity_locality"], scale=100, pct=True)
        reg.add(f"s2_mb_{n_str}", "s2_10k_p2", ["configs", ck_s2, "c6_total_MB"], decimals=1, comma=True)

    reg.add("s2_loc_matched", "s2_10k_diag", ["combined_300_locality"], scale=100, pct=True)
    reg.add("s2_10k_kl", "s2_10k_p2", ["configs", "cap10020_E0", "chat", "kl_mean"], decimals=6)
    reg.add("u1_e0_halluc", "s2_10k_p2", ["configs", "cap10020_E0", "unans", "u1", "halluc_rate"], scale=100, decimals=1, pct=True)
    reg.add("u2_e0_halluc", "s2_10k_p2", ["configs", "cap10020_E0", "unans", "u2", "halluc_rate"], scale=100, decimals=1, pct=True)
    s1_10k_gb = resolve_ptr(data["s1_10k"], ["configs", "cap10020_E0", "c6_total_MB"]) / 1000.0
    s2_10k_gb = resolve_ptr(data["s2_10k_p2"], ["configs", "cap10020_E0", "c6_total_MB"]) / 1000.0
    reg.add_derived("s1_10k_gb", s1_10k_gb, {"kind": "scale", "src": "s1_mb_10020", "div": 1000.0}, decimals=2)
    reg.add_derived("s2_10k_gb", s2_10k_gb, {"kind": "scale", "src": "s2_mb_10020", "div": 1000.0}, decimals=2)
    s1_anc_diff = resolve_ptr(data["s1_10k"], ["configs", "cap10020_E0", "anchor10", "em"]) * 100.0 - resolve_ptr(
        data["s1_5k"], ["configs", "cap300_c6", "anchor10", "em"]
    ) * 100.0
    s2_anc_diff_5k_10k = resolve_ptr(data["s2_10k_p2"], ["configs", "cap5010_E0", "anchor10", "em"]) * 100.0 - resolve_ptr(
        data["s2_10k_p2"], ["configs", "cap10020_E0", "anchor10", "em"]
    ) * 100.0
    reg.add_derived("s1_anc_drift", s1_anc_diff, {"kind": "diff", "a": "s1_anc_10020", "b": "s1_anc_300"}, signed=True)
    reg.add_derived("s2_anc_decay", s2_anc_diff_5k_10k, {"kind": "diff", "a": "s2_anc_5010", "b": "s2_anc_10020"}, signed=True)

    # 1M-key speed (pre-opt vs optimized)
    reg.add("speed_1m_old_x", "s1_10k_p2", ["bench", "summary", "skv_1m_fast", "ratio_median"], decimals=3)
    reg.add("speed_1m_new_x", "s2_10k_p1", ["bench", "summary", "skv_1m_fast", "ratio_median"], decimals=3)
    reg.add("speed_1m_chat_x", "s2_10k_p1", ["bench", "summary", "skv_1m_fast", "chat_ratio_median"], decimals=3)
    reg.add("speed_1m_toks", "s2_10k_p1", ["bench", "summary", "skv_1m_fast", "tok_per_s"], decimals=1)
    reg.add("speed_1m_em", "s2_10k_p1", ["stress_1m", "presets", "fast", "eval_em"], scale=100, pct=True)
    reg.add("speed_1m_loc", "s2_10k_p1", ["stress_1m", "presets", "fast", "locality"], scale=100, pct=True)
    reg.add("speed_1m_parity_tok", "s2_10k_p1", ["parity_1m", "exact_tok_rate"], scale=100, pct=True)

    # =========================================================================
    # 3. Cross-architecture scaling (6 dense models s1 + 5 edge models s2 + 8 GB edge)
    # =========================================================================
    for mk in ["qwen05b", "qwen15b", "qwen3b", "qwen7b", "min3b", "min8b"]:
        reg.add(f"sc1_{mk}_em", "scale_s1", ["models", mk, "em_600_E0_c6"], scale=100, pct=True)
        reg.add(f"sc1_{mk}_loc", "scale_s1", ["models", mk, "loc_E0"], scale=100, pct=True)
        reg.add(f"sc1_{mk}_kb", "scale_s1", ["models", mk, "kb_per_fact_c6"], decimals=1)
        reg.add(f"sc1_{mk}_dec", "scale_s1", ["models", mk, "decode_x_E0"], decimals=3)
    for mk in ["qwen05b", "qwen15b", "qwen3b", "min3b", "olmoe"]:
        reg.add(f"sc2_{mk}_em", "scale_s2", ["models", mk, "em_600_E0_c6"], scale=100, pct=True)
        reg.add(f"sc2_{mk}_loc", "scale_s2", ["models", mk, "loc_E4"], scale=100, pct=True)
        reg.add(f"sc2_{mk}_kb", "scale_s2", ["models", mk, "kb_per_fact_c6"], decimals=1)
        reg.add(f"sc2_{mk}_vram", "scale_s2", ["models", mk, "overall_peak_vram_mib"], decimals=0, comma=True)
    reg.add("sc2_storage_slope", "scale_s2", ["storage_law", "bytes_per_fact_per_d"], decimals=1)
    reg.add("sc2_storage_r2", "scale_s2", ["storage_law", "r2"], decimals=4)
    min3b_rk = resolve_ptr(data["scale_s2_min3b"], ["configs", "cap600_E0_c6", "eval", "k"])
    min3b_rf = resolve_ptr(data["scale_s2_min3b"], ["configs", "cap600_E0_c6", "routing", "n_fired"])
    reg.add_derived(
        "sc2_min3b_routed_em",
        100.0 * min3b_rk / min3b_rf,
        {"kind": "ratio", "source": "scale_s2_min3b", "ptr": "configs.cap600_E0_c6"},
        decimals=1,
        pct=True,
    )

    # 8 GB consumer edge 1,020-fact + Code-API (Ministral-3-3B NF4)
    reg.add("edge_min3b_1k_em", "edge_32o_min3b", ["em_full", "em"], scale=100, pct=True)
    reg.add("edge_min3b_1k_loc", "edge_32o_min3b", ["locality_mem", "cond_em"], scale=100, pct=True)
    reg.add("edge_min3b_1k_dec", "edge_32o_min3b", ["decode", "overhead_x"], decimals=3)
    reg.add("edge_min3b_code_em", "edge_32o_code", ["skv_api", "overall"], scale=100, decimals=1, pct=True)
    reg.add("edge_min3b_rag_delta", "edge_32o_code", ["familiar_margin_vs_rag_pp"], decimals=1, signed=True)

    # 100-day / 3,000-fact edge stream & 3-namespace hot-swap
    reg.add("d100_em", "edge_100d_s", ["day_final", "overall_em", "em"], scale=100, pct=True)
    reg.add("d100_anc_d10", "edge_100d_s", ["checkpoints", "day10", "anchors", "em"], scale=100, pct=True)
    reg.add("d100_anc_d100", "edge_100d_s", ["checkpoints", "day100", "anchors", "em"], scale=100, pct=True)
    reg.add("d100_upd_em", "edge_100d_s", ["day_final", "updates", "em"], scale=100, pct=True)
    reg.add("d100_bleed", "edge_100d_s", ["day_final", "updates", "stale_bleed"], scale=100, pct=True)
    reg.add("d100_forget", "edge_100d_s", ["day_final", "forgets", "residual"], scale=100, pct=True)
    reg.add("d100_reclaimed_mb", "edge_100d_s", ["lifecycle", "total_reclaimed_mb"], decimals=2)
    reg.add("d100_shard_mb", "edge_100d_s", ["day_final", "shard", "size_mb"], decimals=2)
    reg.add("d100_loc", "edge_100d_s", ["day_final", "locality_mem", "cond_em"], scale=100, pct=True)
    reg.add("d100_kl", "edge_100d_s", ["day_final", "chat_kl", "kl_mean"], decimals=6)
    reg.add("d100_toks", "edge_100d_s", ["day_final", "decode", "skv_v2_mmap", "tok_per_s"], decimals=1)
    reg.add("d100_dec_x", "edge_100d_s", ["day_final", "decode", "overhead_x"], decimals=3)
    reg.add("d100_vram_mib", "edge_100d_v", ["peak_vram_mib"], decimals=0, comma=True)
    reg.add("d100_gates_pass", "edge_100d_v", ["gates_passed"], decimals=0)
    reg.add("d100_gates_tot", "edge_100d_v", ["gates_total"], decimals=0)
    reg.add("ns_swap_p50", "edge_100d_ns", ["hotswap_30", "e2e_swap_p50_ms"], decimals=3)
    reg.add("ns_swap_p99", "edge_100d_ns", ["hotswap_30", "e2e_swap_p99_ms"], decimals=3)
    reg.add("ns_pers_acc", "edge_100d_ns", ["isolation_matrix", "personal", "colliding", "personal_match_rate"], scale=100, decimals=1, pct=True)
    reg.add("ns_work_acc", "edge_100d_ns", ["isolation_matrix", "work", "colliding", "work_match_rate"], scale=100, decimals=1, pct=True)
    reg.add("ns_code_acc", "edge_100d_ns", ["isolation_matrix", "code", "code_api", "overall"], scale=100, decimals=1, pct=True)
    reg.add("ns_max_leak", "edge_100d_ns", ["cross_namespace_leak", "max_colliding_cross_leak"], scale=100, decimals=1, pct=True)

    # OLMoE 50-day stream
    reg.add("olmoe50_em_s1", "olmoe_50d", ["seeds", "s1", "active_em_d50"], scale=100, decimals=1, pct=True)
    reg.add("olmoe50_em_s2", "olmoe_50d", ["seeds", "s2", "active_em_d50"], scale=100, decimals=1, pct=True)
    reg.add("olmoe50_bleed", "olmoe_50d", ["seeds", "s1", "stale_bleed_d50"], scale=100, decimals=1, pct=True)
    reg.add("olmoe50_forget", "olmoe_50d", ["seeds", "s1", "fg_residual_d50"], scale=100, decimals=1, pct=True)

    # =========================================================================
    # 4. Public Model-Editing Benchmarks (CounterFact, zsRE, MQuAKE)
    # =========================================================================
    for tag, src in [
        ("skv1", "cf_qwen_skv"),
        ("rag", "cf_qwen_rag"),
        ("ae", "cf_qwen_ae"),
        ("lora", "cf_qwen_lora"),
        ("grace", "cf_qwen_grace"),
        ("memit", "cf_qwen_memit"),
    ]:
        reg.add(f"cfq_{tag}_eff", src, ["by_n", "2000", "eval", "eff_em"], scale=100, pct=True)
        reg.add(f"cfq_{tag}_para", src, ["by_n", "2000", "eval", "para_em"], scale=100, pct=True)
        reg.add(f"cfq_{tag}_pprob", src, ["by_n", "2000", "eval", "para_prob"], scale=100, pct=True)
        reg.add(f"cfq_{tag}_spec", src, ["by_n", "2000", "eval", "spec_stock_cond"], scale=100, pct=True)
        reg.add(f"cfq_{tag}_kl", src, ["by_n", "2000", "integrity", "chat", "kl_mean"], decimals=4)
        reg.add(f"cfq_{tag}_code", src, ["by_n", "2000", "integrity", "coding", "passed"], decimals=0)
        reg.add(f"cfq_{tag}_sahs", src, ["by_n", "2000", "eval", "sahs_em", "sahs"], decimals=2)
        reg.add(f"cfq_{tag}_mb", src, ["by_n", "2000", "storage_mb"], decimals=1)
        reg.add(f"cfq_{tag}_write_s", src, ["by_n", "2000", "write_secs"], decimals=1, comma=True)
        ret100 = resolve_ptr(data[src], ["by_n", "100", "eval", "eff_em"]) * 100.0
        ret2k = resolve_ptr(data[src], ["by_n", "2000", "eval", "retention_first100", "eff_em"]) * 100.0
        reg.add_derived(
            f"cfq_{tag}_forget",
            ret100 - ret2k,
            {"kind": "diff", "source": src, "a": "by_n.100.eff_em", "b": "by_n.2000.retention_first100.eff_em"},
            decimals=2,
        )

    # Multi-view Qwen2.5-7B CounterFact N=2,000
    reg.add("cfq_mv_eff", "cf_mv_a", ["n2000", "eval", "eff_em"], scale=100, pct=True)
    reg.add("cfq_mv_eff_prob", "cf_mv_a", ["n2000", "eval", "eff_prob"], scale=100, pct=True)
    reg.add("cfq_mv_para", "cf_mv_a", ["n2000", "eval", "para_em"], scale=100, pct=True)
    reg.add("cfq_mv_para_ci_lo", "cf_mv_a", ["n2000", "eval", "para_em_ci", 0], scale=100, decimals=1, pct=True)
    reg.add("cfq_mv_para_ci_hi", "cf_mv_a", ["n2000", "eval", "para_em_ci", 1], scale=100, decimals=1, pct=True)
    reg.add("cfm_ae_dev200_eff", "pub_min_calib", ["methods", "alphaedit", "grid", 1, "eff_em"], scale=100, decimals=1, pct=True)
    reg.add("cfm_ae_dev_lam", "pub_min_calib", ["methods", "alphaedit", "locked", "lam"], decimals=0)
    reg.add("cfq_mv_pprob", "cf_mv_a", ["n2000", "eval", "para_prob"], scale=100, pct=True)
    reg.add("cfq_mv_spec", "cf_mv_a", ["n2000", "eval", "spec_stock_cond"], scale=100, pct=True)
    reg.add("cfq_mv_nobld", "cf_mv_a", ["n2000", "eval", "spec_no_bleed"], scale=100, pct=True)
    reg.add("cfq_mv_kl", "cf_mv_a", ["n2000", "integrity", "chat", "kl_mean"], decimals=6)
    reg.add("cfq_mv_code", "cf_mv_a", ["n2000", "integrity", "coding", "passed"], decimals=0)
    reg.add("cfq_mv_sahs", "cf_mv_a", ["n2000", "eval", "sahs_em", "sahs"], decimals=2)
    reg.add("cfq_mv_sahs_prob", "cf_mv_a", ["n2000", "eval", "sahs_prob", "sahs"], decimals=2)
    reg.add("cfq_mv_mb", "cf_mv_a", ["storage_audit", "mb_34c"], decimals=1)
    reg.add("cfq_mv_ratio", "cf_mv_a", ["storage_audit", "ratio_vs_33a"], decimals=2)
    reg.add("cfq_mv_toks", "cf_mv_a", ["n2000", "integrity", "decode_speed", "tok_per_s"], decimals=2)
    reg.add("cfq_mv_gain_para", "cf_mv_v", ["paired_bootstrap", "partA_cf_para_em_vs_33a", "diff_pp"], signed=True)
    reg.add("cfq_mv_gain_lo", "cf_mv_v", ["paired_bootstrap", "partA_cf_para_em_vs_33a", "ci95_lo_pp"], signed=True)
    reg.add("cfq_mv_gain_hi", "cf_mv_v", ["paired_bootstrap", "partA_cf_para_em_vs_33a", "ci95_hi_pp"], signed=True)
    mv_r100 = resolve_ptr(data["cf_mv_a"], ["n100", "eval", "eff_em"]) * 100.0
    mv_r2k = resolve_ptr(data["cf_mv_a"], ["n2000", "eval", "retention_first100", "eff_em"]) * 100.0
    reg.add_derived("cfq_mv_forget", mv_r100 - mv_r2k, {"kind": "diff", "source": "cf_mv_a"}, decimals=2)

    # Ministral-3-8B CounterFact N=2,000
    for tag, src in [
        ("skv", "cf_min_skv"),
        ("rag", "cf_min_rag"),
        ("ae", "cf_min_ae"),
        ("grace", "cf_min_grace"),
        ("memit", "cf_min_memit"),
    ]:
        reg.add(f"cfm_{tag}_eff", src, ["by_n", "2000", "eval", "eff_em"], scale=100, pct=True)
        reg.add(f"cfm_{tag}_para", src, ["by_n", "2000", "eval", "para_em"], scale=100, pct=True)
        reg.add(f"cfm_{tag}_spec", src, ["by_n", "2000", "eval", "spec_stock_cond"], scale=100, pct=True)
        reg.add(f"cfm_{tag}_kl", src, ["by_n", "2000", "integrity", "chat", "kl_mean"], decimals=4)
        reg.add(f"cfm_{tag}_code", src, ["by_n", "2000", "integrity", "coding", "passed"], decimals=0)
        reg.add(f"cfm_{tag}_sahs", src, ["by_n", "2000", "eval", "sahs_em", "sahs"], decimals=2)
        ret100 = resolve_ptr(data[src], ["by_n", "100", "eval", "eff_em"]) * 100.0
        ret2k = resolve_ptr(data[src], ["by_n", "2000", "eval", "retention_first100", "eff_em"]) * 100.0
        reg.add_derived(
            f"cfm_{tag}_forget",
            ret100 - ret2k,
            {"kind": "diff", "source": src, "a": "by_n.100.eff_em", "b": "by_n.2000.retention_first100.eff_em"},
            decimals=2,
        )

    # zsRE N=1,000 (Qwen-7B & Ministral-8B)
    for fam, pairs in [
        ("zsq", [("skv", "zsre_qwen_skv"), ("rag", "zsre_qwen_rag"), ("ae", "zsre_qwen_ae"), ("grace", "zsre_qwen_grace"), ("lora", "zsre_qwen_lora"), ("memit", "zsre_qwen_memit")]),
        ("zsm", [("skv", "zsre_min_skv"), ("rag", "zsre_min_rag"), ("ae", "zsre_min_ae"), ("grace", "zsre_min_grace"), ("memit", "zsre_min_memit")]),
    ]:
        for tag, src in pairs:
            reg.add(f"{fam}_{tag}_edit", src, ["by_n", "1000", "eval", "edit_em"], scale=100, decimals=1, pct=True)
            reg.add(f"{fam}_{tag}_para", src, ["by_n", "1000", "eval", "para_em"], scale=100, decimals=1, pct=True)
            reg.add(f"{fam}_{tag}_loc", src, ["by_n", "1000", "eval", "loc_vs_stock_em"], scale=100, decimals=1, pct=True)

    # MQuAKE-CF-3k-v2 B=500 (Qwen-7B & Ministral-8B) — zero hand-typed cells!
    reg.add("mqq_iter_sh", "mq_qwen_iter", ["b500_sh", "em"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_ov", "mq_qwen_iter", ["b500", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_2h", "mq_qwen_iter", ["b500", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_3h", "mq_qwen_iter", ["b500", "hop3"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_4h", "mq_qwen_iter", ["b500", "hop4"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_loc", "mq_qwen_iter", ["locality_200", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter_kl", "mq_qwen_iter", ["chat_kl_160", "kl_mean"], decimals=4)
    reg.add("mqq_iter_tok", "mq_qwen_iter", ["b500_mean_uniq_prompt_tokens"], decimals=1)
    reg.add("mqq_iter_rip", "mq_qwen_iter", ["ripple_50", "flip_rate"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter2_ov", "cf_mv_b2", ["b500", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter2_rip", "cf_mv_b2", ["ripple_50", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_iter2_rip_h1p", "cf_mv_b2", ["ripple_50", "by_type", "hop1_to_parametric", "acc"], scale=100, decimals=1, pct=True)

    reg.add("mqq_rag_ov", "mq_qwen_rag", ["b500_mello", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_rag_2h", "mq_qwen_rag", ["b500_mello", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_rag_3h", "mq_qwen_rag", ["b500_mello", "hop3"], scale=100, decimals=1, pct=True)
    reg.add("mqq_rag_4h", "mq_qwen_rag", ["b500_mello", "hop4"], scale=100, decimals=1, pct=True)
    reg.add("mqq_rag_loc", "mq_qwen_rag", ["locality_200", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_rag_kl", "mq_qwen_rag", ["chat_kl_160", "kl_mean"], decimals=4)
    reg.add("mqq_rag_tok", "mq_qwen_rag", ["b500_mello_mean_uniq_prompt_tokens"], decimals=1)
    reg.add("mqq_rag_rip", "mq_qwen_rag", ["ripple_50", "flip_rate"], scale=100, decimals=1, pct=True)

    reg.add("mqq_ae_ov", "mq_qwen_ae", ["b500_cot", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_2h", "mq_qwen_ae", ["b500_cot", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_3h", "mq_qwen_ae", ["b500_cot", "hop3"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_4h", "mq_qwen_ae", ["b500_cot", "hop4"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_loc", "mq_qwen_ae", ["locality_cot", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_kl", "mq_qwen_ae", ["chat_kl_160", "kl_mean"], decimals=4)
    reg.add("mqq_ae_tok", "mq_qwen_ae", ["b500_cot_mean_uniq_prompt_tokens"], decimals=1)
    reg.add("mqq_ae_rip", "mq_qwen_ae", ["ripple_50_cot", "flip_rate"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_dir_ov", "mq_qwen_ae", ["b500_direct", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_dir_2h", "mq_qwen_ae", ["b500_direct", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_dir_loc", "mq_qwen_ae", ["locality_direct", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_ae_dir_rip", "mq_qwen_ae", ["ripple_50_direct", "flip_rate"], scale=100, decimals=1, pct=True)

    reg.add("mqq_memit_ov", "mq_qwen_memit", ["b500_cot", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_2h", "mq_qwen_memit", ["b500_cot", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_3h", "mq_qwen_memit", ["b500_cot", "hop3"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_4h", "mq_qwen_memit", ["b500_cot", "hop4"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_loc", "mq_qwen_memit", ["locality_cot", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_kl", "mq_qwen_memit", ["chat_kl_160", "kl_mean"], decimals=4)
    reg.add("mqq_memit_dir_ov", "mq_qwen_memit", ["b500_direct", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_dir_2h", "mq_qwen_memit", ["b500_direct", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_memit_dir_loc", "mq_qwen_memit", ["locality_direct", "overall"], scale=100, decimals=1, pct=True)

    reg.add("mqq_dir_tok", "mq_qwen_stock", ["mean_direct_prompt_tokens"], decimals=1)
    reg.add("mqq_dir1_ov", "mq_qwen_dir", ["b500", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir1_2h", "mq_qwen_dir", ["b500", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir1_both", "mq_qwen_dir", ["b500", "hop2_breakdown", "both_hops", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir1_h1", "mq_qwen_dir", ["b500", "hop2_breakdown", "hop1_only", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir1_loc", "mq_qwen_dir", ["locality_200", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir1_kl", "mq_qwen_dir", ["chat_kl_160", "kl_mean"], decimals=4)
    reg.add("mqq_dir1_rip", "mq_qwen_dir", ["ripple_50", "flip_rate"], scale=100, decimals=1, pct=True)

    reg.add("mqq_dir2_ov", "cf_mv_b1", ["b500", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_2h", "cf_mv_b1", ["b500", "hop2"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_both", "cf_mv_b1", ["b500", "hop2_breakdown", "both_hops", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_h1", "cf_mv_b1", ["b500", "hop2_breakdown", "hop1_only", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_h2", "cf_mv_b1", ["b500", "hop2_breakdown", "hop2_only", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_loc", "cf_mv_b1", ["locality_200", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_rip", "cf_mv_b1", ["ripple_50", "overall"], scale=100, decimals=1, pct=True)
    reg.add("mqq_dir2_rip_h1p", "cf_mv_b1", ["ripple_50", "by_type", "hop1_to_parametric", "acc"], scale=100, decimals=1, pct=True)
    h1_mult = resolve_ptr(data["cf_mv_b1"], ["b500", "hop2_breakdown", "hop1_only", "acc"]) / resolve_ptr(
        data["mq_qwen_dir"], ["b500", "hop2_breakdown", "hop1_only", "acc"]
    )
    reg.add_derived("mqq_dir2_h1_x", h1_mult, {"kind": "ratio", "a": "mqq_dir2_h1", "b": "mqq_dir1_h1"}, decimals=0)

    # MQuAKE bootstrap CIs
    reg.add("mqq_ci_rag_diff", "mq_qwen_v", ["bootstrap", "skv_iter_vs_rag_mello_b500", "diff"], scale=100, decimals=1, signed=True)
    reg.add("mqq_ci_rag_lo", "mq_qwen_v", ["bootstrap", "skv_iter_vs_rag_mello_b500", "ci_lo"], scale=100, decimals=1, signed=True)
    reg.add("mqq_ci_rag_hi", "mq_qwen_v", ["bootstrap", "skv_iter_vs_rag_mello_b500", "ci_hi"], scale=100, decimals=1, signed=True)
    reg.add("mqq_ci_ae_diff", "mq_qwen_v", ["bootstrap", "skv_iter_vs_alphaedit_cot_b500", "diff"], scale=100, decimals=1, signed=True)
    tok_red_q = (1.0 - resolve_ptr(data["mq_qwen_iter"], ["b500_mean_uniq_prompt_tokens"]) / resolve_ptr(
        data["mq_qwen_rag"], ["b500_mello_mean_uniq_prompt_tokens"]
    )) * 100.0
    reg.add_derived("mqq_tok_red_pct", tok_red_q, {"kind": "ratio_red", "a": "mqq_iter_tok", "b": "mqq_rag_tok"}, decimals=1, pct=True)

    # Ministral-8B MQuAKE B=500
    reg.add("mqm_iter_ov", "pub_min_v", ["summary", "mquake_b500_skv_iter_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_iter_2h", "mq_min", ["methods", "skv_iterative", "b500", "by_hop", "2hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_iter_3h", "mq_min", ["methods", "skv_iterative", "b500", "by_hop", "3hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_iter_4h", "mq_min", ["methods", "skv_iterative", "b500", "by_hop", "4hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_ov", "pub_min_v", ["summary", "mquake_b500_rag_cot_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_2h", "mq_min", ["methods", "rag_cot", "b500", "by_hop", "2hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_3h", "mq_min", ["methods", "rag_cot", "b500", "by_hop", "3hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_4h", "mq_min", ["methods", "rag_cot", "b500", "by_hop", "4hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_ov", "pub_min_v", ["summary", "mquake_b500_ae_cot_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_2h", "mq_min", ["methods", "alphaedit_cot", "b500", "by_hop", "2hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_3h", "mq_min", ["methods", "alphaedit_cot", "b500", "by_hop", "3hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_4h", "mq_min", ["methods", "alphaedit_cot", "b500", "by_hop", "4hop", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_iter_loc", "pub_min_v", ["summary", "mquake_untouched_skv_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_loc", "mq_min", ["methods", "rag_cot", "untouched", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_loc", "mq_min", ["methods", "alphaedit_cot", "untouched", "acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_tok_red", "pub_min_v", ["summary", "mquake_tok_red_cached"], scale=100, decimals=1, pct=True)
    reg.add("mqm_iter_rip", "pub_min_v", ["summary", "ripple50_skv_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_rag_rip", "pub_min_v", ["summary", "ripple50_rag_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_ae_rip", "pub_min_v", ["summary", "ripple50_ae_acc"], scale=100, decimals=1, pct=True)
    reg.add("mqm_dir_ov", "pub_min_v", ["summary", "mquake_b500_skv_direct_acc"], scale=100, decimals=1, pct=True)
    mqm_rip_diff = (
        resolve_ptr(data["pub_min_v"], ["summary", "ripple50_skv_acc"])
        - resolve_ptr(data["pub_min_v"], ["summary", "ripple50_rag_acc"])
    ) * 100.0
    reg.add_derived("mqm_rip_vs_rag", mqm_rip_diff, {"kind": "diff", "a": "mqm_iter_rip", "b": "mqm_rag_rip"}, decimals=1, signed=True)

    # =========================================================================
    # 5. RAG vs SKV-NM Division of Labor (Diary, Real-World Overrides, Code-API, Router)
    # =========================================================================
    reg.add("diary_rag5", "diary_28g", ["configs", "rag5", "overall", "em"], scale=100, pct=True)
    reg.add("diary_skv", "diary_28g", ["configs", "mem-distill", "overall", "em"], scale=100, pct=True)
    reg.add("diary_rti", "rti_30e", ["configs", "I1", "overall", "em"], scale=100, pct=True)

    # Real-world prior overrides (32j)
    reg.add("ov_q_skv_all", "override_32j_v", ["families", "qwen", "skv_mean", "overall"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_skv_doma", "override_32j_v", ["families", "qwen", "skv_mean", "domain_a"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_skv_se", "override_32j_v", ["families", "qwen", "skv_mean", "same_entity"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_skv_nb", "override_32j_v", ["families", "qwen", "skv_mean", "neighbours"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_rag_doma", "override_32j_q", ["configs", "rag3", "domain_a", "em"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_rag_se", "override_32j_q", ["configs", "rag3", "same_entity", "acc"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_ragov_doma", "override_32j_q", ["configs", "rag3_override", "domain_a", "em"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_ragov_se", "override_32j_q", ["configs", "rag3_override", "same_entity", "acc"], scale=100, decimals=1, pct=True)
    reg.add("ov_q_ragov_nb", "override_32j_q", ["configs", "rag3_override", "neighbours", "acc"], scale=100, decimals=1, pct=True)

    reg.add("ov_m_skv_all", "override_32j_v", ["families", "ministral", "skv_mean", "overall"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_skv_doma", "override_32j_v", ["families", "ministral", "skv_mean", "domain_a"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_skv_se", "override_32j_v", ["families", "ministral", "skv_mean", "same_entity"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_rag_doma", "override_32j_m", ["configs", "rag3", "domain_a", "em"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_rag_se", "override_32j_m", ["configs", "rag3", "same_entity", "acc"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_ragov_doma", "override_32j_m", ["configs", "rag3_override", "domain_a", "em"], scale=100, decimals=1, pct=True)
    reg.add("ov_m_ragov_se", "override_32j_m", ["configs", "rag3_override", "same_entity", "acc"], scale=100, decimals=1, pct=True)

    # Executable Code-APIs (32g)
    for fam, key in [("q", "qwen"), ("m", "ministral")]:
        t1 = data["code_32g"]["track1"][key]
        for arm in ["skv", "rag3", "rag10", "oracle", "stock"]:
            num, den = t1[f"{arm}_pass"]
            reg.add_derived(
                f"code_exec_{fam}_{arm}",
                100.0 * float(num) / float(den),
                {"kind": "ratio", "source": "code_32g", "ptr": f"track1.{key}.{arm}_pass"},
                decimals=1,
                pct=True,
            )
    a500_n, a500_d = data["code_32g"]["track2"]["api500"]
    l500_n, l500_d = data["code_32g"]["track2"]["loc500"]
    reg.add_derived("code_500_em", 100.0 * float(a500_n) / float(a500_d), {"kind": "ratio", "source": "code_32g", "ptr": "track2.api500"}, decimals=1, pct=True)
    reg.add_derived("code_500_loc", 100.0 * float(l500_n) / float(l500_d), {"kind": "ratio", "source": "code_32g", "ptr": "track2.loc500"}, decimals=1, pct=True)

    # Code-API v4 O2-Code (33h) — Track 1 multi-line & Track 2 500-API scale
    for fam, key, t1s, t2s in [
        ("q", "qwen", "code_33h_t1_q", "code_33h_t2_q"),
        ("m", "ministral", "code_33h_t1_m", "code_33h_t2_m"),
    ]:
        reg.add(f"c33h_{fam}_t1_o2", "code_33h_v", [key, "metrics", "t1_exec_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_noo2", t1s, ["configs", "skv_c6_no_o2", "breaking", "pass"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_dense", "code_33h_v", [key, "metrics", "t1_dense_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_unt_o2", t1s, ["configs", "skv_c6", "untouched", "pass"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_unt_noo2", t1s, ["configs", "skv_c6_no_o2", "untouched", "pass"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_ss_o2", "code_33h_v", [key, "metrics", "t1_ss_leak_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t1_ss_noo2", t1s, ["configs", "skv_c6_no_o2", "untouched", "same_symbol_new_fail_rate"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_o2", "code_33h_v", [key, "metrics", "t2_api500_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_noo2", t2s, ["configs", "A_c6_no_o2", "api", "acc"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_real", t2s, ["configs", "A_c6", "api", "by_origin", "real", "acc"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_dense_real", t2s, ["configs", "dense_rag3", "api", "by_origin", "real", "acc"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_ora_real", t2s, ["configs", "oracle", "api", "by_origin", "real", "acc"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_loc_o2", "code_33h_v", [key, "metrics", "t2_loc_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_loc_noo2", t2s, ["configs", "A_c6_no_o2", "loc", "pass"], scale=100, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_ss_o2", "code_33h_v", [key, "metrics", "t2_ss_leak_pct"], scale=1.0, decimals=1, pct=True)
        reg.add(f"c33h_{fam}_t2_fgt", "code_33h_v", [key, "metrics", "t2_ret_drop_pp"], scale=1.0, decimals=1)
        reg.add(f"c33h_{fam}_t2_kl", "code_33h_v", [key, "metrics", "t2_chat_kl"], scale=1.0, decimals=6)
        reg.add(f"c33h_{fam}_t2_code", "code_33h_v", [key, "metrics", "t2_code_skv_k"], scale=1.0, decimals=0)
        t1_old = 100.0 * float(data["code_32g"]["track1"][key]["skv_pass"][0]) / float(data["code_32g"]["track1"][key]["skv_pass"][1])
        t1_new_noo2 = resolve_ptr(data[t1s], ["configs", "skv_c6_no_o2", "breaking", "pass"]) * 100.0
        reg.add_derived(f"c33h_{fam}_pull_drop", t1_old - t1_new_noo2, {"kind": "diff", "a": f"code_exec_{fam}_skv", "b": f"c33h_{fam}_t1_noo2"}, decimals=1)

    # Hybrid router v2 (33p) — NOTE: S2_facts_locality_95pct.val is ALREADY in percent!
    best_r = data["router_33p"]["best_router"]
    reg.add("rtr_macro", "router_33p", ["per_candidate", best_r, "macro_3domain_acc"], scale=100, decimals=1, pct=True)
    reg.add("rtr_facts_loc", "router_33p", ["per_candidate", best_r, "checks", "S2_facts_locality_95pct", "val"], scale=1.0, decimals=1, pct=True)

    # =========================================================================
    # 6. Native llama.cpp CUDA GGUF Deployment (F16 / Q8_0 / Q4_K_M)
    # =========================================================================
    for q in ["f16", "q8_0", "q4_k_m"]:
        reg.add(f"lc_{q}_em", "llamacpp_cuda", ["check2_quant_survival", q, "qa500", "em"], scale=100, pct=True)
        reg.add(f"lc_{q}_raw_em", "llamacpp_cuda", ["check2_raw_relgate_only", q, "qa500", "em"], scale=100, pct=True)
        reg.add(f"lc_{q}_raw_loc", "llamacpp_cuda", ["check2_raw_relgate_only", q, "loc150", "locality"], scale=100, pct=True)
        reg.add(f"lc_{q}_loc", "llamacpp_cuda", ["check2_quant_survival", q, "loc150", "locality"], scale=100, pct=True)
        reg.add(f"lc_{q}_u1", "llamacpp_cuda", ["check2_quant_survival", q, "u1_150", "extra_halluc_rate"], scale=100, decimals=2, signed=True)
        reg.add(f"lc_{q}_kl", "llamacpp_cuda", ["check2_quant_survival", q, "chat100_kl", "mean_kl"], decimals=6)
        reg.add(f"lc_{q}_stock_toks", "llamacpp_cuda", ["check3_gpu_speed", q, "unmodified_stock", "bare_all_toks_s"], decimals=2)
        reg.add(f"lc_{q}_skv_toks", "llamacpp_cuda", ["check3_gpu_speed", q, "patched_alternating", "skv_all_toks_s"], decimals=2)
        reg.add(f"lc_{q}_ovh_x", "llamacpp_cuda", ["check3_gpu_speed", q, "vs_unmodified_stock_all_overhead_x"], decimals=3)
        reg.add(f"lc_{q}_chat_pct", "llamacpp_cuda", ["check3_gpu_speed", q, "vs_unmodified_stock_chat_speed_ratio"], scale=100, decimals=1, pct=True)
        reg.add(f"lc_{q}_vram_d", "llamacpp_cuda", ["check3_gpu_speed", q, "patched_alternating", "vram_delta_mb"], decimals=1)
        reg.add(f"lc_{q}_hook_us", "llamacpp_cuda", ["check3_gpu_speed", q, "patched_alternating", "qa_decode_hook_us_per_tok"], decimals=1)
    reg.add("lc_q4_swap_2k_us", "llamacpp_cuda", ["check3_hotswap", "q4_k_m", "swap_to_bank2k_p50_ms"], scale=1000, decimals=1)
    reg.add("lc_q4_swap_code_us", "llamacpp_cuda", ["check3_hotswap", "q4_k_m", "swap_to_codeapi_p50_ms"], scale=1000, decimals=1)
    reg.add("lc_q8_swap_2k_us", "llamacpp_cuda", ["check3_hotswap", "q8_0", "swap_to_bank2k_p50_ms"], scale=1000, decimals=1)
    reg.add("lc_q8_swap_code_us", "llamacpp_cuda", ["check3_hotswap", "q8_0", "swap_to_codeapi_p50_ms"], scale=1000, decimals=1)

    # =========================================================================
    # 6b. 35B Sparse MoE (Qwen4-35B-A3B-UD-Q4_K_XL) + gguf-cassette Composition
    # =========================================================================
    reg.add("q4_pers_mb", "qwen4_35b_res", ["shards", "personal_facts_200", "bytes"], scale=1e-6, decimals=2)
    reg.add("q4_pers_spf", "qwen4_35b_res", ["shards", "personal_facts_200", "secs_per_fact"], decimals=2)
    reg.add("q4_gotcha_mb", "qwen4_35b_res", ["shards", "code_gotchas_60", "bytes"], scale=1e-6, decimals=2)
    reg.add("q4_gotcha_spf", "qwen4_35b_res", ["shards", "code_gotchas_60", "secs_per_fact"], decimals=2)
    reg.add("q4_parity_m", "qwen4_35b_res", ["check1_parity", "n_floats"], scale=1e-6, decimals=2)
    reg.add("q4_qa_e1", "qwen4_35b_res", ["check2_personal", "skv_qa200_eval1", "em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_e2", "qwen4_35b_res", ["check2_personal", "skv_qa200_eval2", "em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_coll1", "qwen4_35b_res", ["check2_personal", "skv_qa200_eval1", "colliding_em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_coll2", "qwen4_35b_res", ["check2_personal", "skv_qa200_eval2", "colliding_em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_upd1", "qwen4_35b_res", ["check2_personal", "skv_qa200_eval1", "updated_em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_orig_e1", "qwen4_35b_res", ["check2_personal_orig_tau015", "skv_qa200_eval1", "em"], scale=100, decimals=1, pct=True)
    reg.add("q4_qa_orig_e2", "qwen4_35b_res", ["check2_personal_orig_tau015", "skv_qa200_eval2", "em"], scale=100, decimals=1, pct=True)
    reg.add("q4_loc", "qwen4_35b_res", ["check2_personal", "locality100", "locality_rate"], scale=100, decimals=1, pct=True)
    reg.add("q4_gotcha_adh", "qwen4_35b_res", ["check3_gotchas", "skv_gotcha60", "adherence_rate"], scale=100, decimals=1, pct=True)
    reg.add("q4_gotcha_exact", "qwen4_35b_res", ["check3_gotchas", "skv_gotcha60", "exact_req_rate"], scale=100, decimals=1, pct=True)
    reg.add("q4_gotcha_unt", "qwen4_35b_res", ["check3_gotchas", "untouched40", "exact_rate"], scale=100, decimals=1, pct=True)
    reg.add("q4_kl", "qwen4_35b_res", ["check4_chat_u1", "chat64_kl", "mean_kl"], decimals=6)
    reg.add("q4_u1", "qwen4_35b_res", ["check4_chat_u1", "u1_100", "extra_halluc_pp"], decimals=2, signed=True)
    reg.add("q4_chat_toks", "qwen4_35b_res", ["check5_perf_hotswap", "skv_bench", "skv_chat_toks_s"], decimals=2)
    reg.add("q4_chat_pct", "qwen4_35b_res", ["check5_perf_hotswap", "skv_vs_unmodified_stock_chat_ratio"], scale=100, decimals=2, pct=True)
    reg.add("q4_stock_toks", "qwen4_35b_res", ["check5_perf_hotswap", "stock_bench", "bare_all_toks_s"], decimals=2)
    reg.add("q4_skv_toks", "qwen4_35b_res", ["check5_perf_hotswap", "skv_bench", "skv_all_toks_s"], decimals=2)
    reg.add("q4_ovh_x", "qwen4_35b_res", ["check5_perf_hotswap", "skv_vs_unmodified_stock_overall_overhead_x"], decimals=3)
    reg.add("q4_vram_att", "qwen4_35b_res", ["check5_perf_hotswap", "skv_bench", "vram_attach_delta_mb"], decimals=2)
    q4_v_pk = reg.add("q4_vram_pk", "qwen4_35b_res", ["check5_perf_hotswap", "skv_bench", "vram_delta_mb"], decimals=1)
    q4_v_st = reg.add("q4_vram_stock", "qwen4_35b_res", ["check5_perf_hotswap", "stock_bench", "vram_delta_mb"], decimals=1)
    reg.add_derived("q4_vram_net", q4_v_pk - q4_v_st, {"kind": "diff", "a": "q4_vram_pk", "b": "q4_vram_stock"}, decimals=1)
    reg.add("q4_swap_pers_us", "qwen4_35b_res", ["check5_perf_hotswap", "hotswap", "swap_to_personal_p50_ms"], scale=1000, decimals=1)
    reg.add("q4_swap_gotcha_us", "qwen4_35b_res", ["check5_perf_hotswap", "hotswap", "swap_to_gotcha_p50_ms"], scale=1000, decimals=1)
    reg.add("q4_swap_det_us", "qwen4_35b_res", ["check5_perf_hotswap", "hotswap", "swap_to_detach_p50_ms"], scale=1000, decimals=1)
    reg.add("q4_math_stock_tok", "qwen4_35b_res", ["check6_composition", "math90", "stock", "mean_tokens"], decimals=1)
    reg.add("q4_math_cass_tok", "qwen4_35b_res", ["check6_composition", "math90", "cassette_plus_skv", "mean_tokens"], decimals=1)
    reg.add("q4_math_ratio", "qwen4_35b_res", ["check6_composition", "math90", "cassette_plus_skv_tok_ratio"], decimals=3)
    reg.add("q4_math_stock_acc", "qwen4_35b_res", ["check6_composition", "math90", "stock", "accuracy"], scale=100, decimals=1, pct=True)
    reg.add("q4_math_cass_acc", "qwen4_35b_res", ["check6_composition", "math90", "cassette_plus_skv", "accuracy"], scale=100, decimals=1, pct=True)
    reg.add("q4_math_exact_n", "qwen4_35b_res", ["check6_composition", "math90", "cassette_skv_vs_cassette_exact_match"], decimals=0)
    reg.add("q4_comp_qa_em", "qwen4_35b_res", ["check6_composition", "personal_qa200", "cassette_plus_skv", "em"], scale=100, decimals=1, pct=True)
    reg.add("q4_comp_qa_coll", "qwen4_35b_res", ["check6_composition", "personal_qa200", "cassette_plus_skv", "colliding_em"], scale=100, decimals=1, pct=True)
    reg.add("q4_comp_qa_shift", "qwen4_35b_res", ["check6_composition", "personal_qa200", "em_shift_vs_skv_only_pp"], decimals=2, signed=True)
    reg.add("q4_comp_chat_toks", "qwen4_35b_res", ["check6_composition", "bench_cassette_skv", "skv_chat_toks_s"], decimals=2)
    reg.add("q4_comp_chat_pct", "qwen4_35b_res", ["check6_composition", "bench_cassette_skv", "chat_speed_ratio"], scale=100, decimals=2, pct=True)
    reg.add("q4_comp_all_toks", "qwen4_35b_res", ["check6_composition", "bench_cassette_skv", "skv_all_toks_s"], decimals=2)
    reg.add("q4_comp_ovh_x", "qwen4_35b_res", ["check6_composition", "bench_cassette_skv", "all_overhead_x"], decimals=3)
    reg.add("q4_comp_vram_pk", "qwen4_35b_res", ["check6_composition", "bench_cassette_skv", "vram_delta_mb"], decimals=1)
    reg.add("q4_pass_n", "qwen4_35b_v", ["passed"], decimals=0)
    reg.add("q4_pass_tot", "qwen4_35b_v", ["total"], decimals=0)

    # =========================================================================
    # 7. C99 skv-engine v2.0 (2M & 10M keys SIMD) + Direct 2-hop
    # =========================================================================
    reg.add("eng_2m_16t_ms", "engine_2m", ["points", "fast", "news", "p50"], decimals=4)
    reg.add("eng_2m_rec", "engine_2m", ["points", "fast", "route_recall_stream"], scale=100, pct=True)
    reg.add("eng_10m_8t_ms", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "probes", 0, "threads", "8T", "p50_ms"], decimals=3)
    reg.add("eng_10m_1t_ms", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "probes", 0, "threads", "1T", "p50_ms"], decimals=3)
    reg.add("eng_10m_ovh", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "probes", 0, "threads", "8T", "projected_qwen7b_slowdown"], decimals=3)
    reg.add("eng_10m_r1", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "probes", 0, "recall_vs_exact", "recall_at_1"], scale=100, decimals=1, pct=True)
    reg.add("eng_10m_gb", "engine_10m", ["qwen7b_clustered_scaling", "10M", "build", "file_bytes"], scale=1e-9, decimals=2)
    reg.add("eng_10m_open_rss", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "mem_after_open", "rss_open_delta_mb"], decimals=2)
    reg.add("eng_10m_meta_mib", "engine_10m", ["qwen7b_clustered_scaling", "10M", "eval", "info", "meta_bytes"], scale=1.0 / (1024.0 * 1024.0), decimals=1)
    reg.add("eng_1m_8t_ms", "engine_10m", ["qwen7b_clustered_scaling", "1M", "eval", "probes", 0, "threads", "8T", "p50_ms"], decimals=3)
    reg.add("eng_1m_1t_ms", "engine_10m", ["qwen7b_clustered_scaling", "1M", "eval", "probes", 0, "threads", "1T", "p50_ms"], decimals=3)
    reg.add("eng_1m_8t_ovh", "engine_10m", ["qwen7b_clustered_scaling", "1M", "eval", "probes", 0, "threads", "8T", "projected_qwen7b_slowdown"], decimals=3)
    reg.add("eng_1m_uncl_8t_ms", "engine_10m", ["qwen7b_unclustered_kmeans", "1M_2lvl_kmeans", "eval", "probes", 0, "threads", "8T", "p50_ms"], decimals=3)
    reg.add("eng_1m_uncl_ovh", "engine_10m", ["qwen7b_unclustered_kmeans", "1M_2lvl_kmeans", "eval", "probes", 0, "threads", "8T", "projected_qwen7b_slowdown"], decimals=3)
    reg.add("eng_1m_uncl_r1", "engine_10m", ["qwen7b_unclustered_kmeans", "1M_2lvl_kmeans", "eval", "probes", 0, "recall_vs_exact", "recall_at_1"], scale=100, decimals=1, pct=True)
    reg.add("eng_1m_real_ms", "engine_10m", ["bank1m_32b_v2_engine", "variants", "vnni", "8T", "p50_ms"], decimals=3)
    reg.add("eng_1m_real_ovh", "engine_10m", ["bank1m_32b_v2_engine", "variants", "vnni", "8T", "projected_qwen7b_slowdown"], decimals=3)
    reg.add("eng_par_d3584", "engine_simd_par", ["parity", "random_qwen7b_d3584", "max_diff_avx512_vs_scalar"], decimals=2, sci=True)
    reg.add("eng_par_real", "engine_simd_par", ["parity", "real_qwen7b_32b_span_keys", "max_diff_avx512_vs_exact_f64"], decimals=2, sci=True)
    par_nvec = (
        resolve_ptr(data["engine_simd_par"], ["parity", "random_qwen7b_d3584", "n_vectors"])
        + resolve_ptr(data["engine_simd_par"], ["parity", "random_ministral8b_d4096", "n_vectors"])
        + resolve_ptr(data["engine_simd_par"], ["parity", "real_qwen7b_32b_span_keys", "n_vectors"])
    )
    reg.add_derived("eng_par_nvec", par_nvec, {"kind": "sum", "source": "engine_simd_par"}, decimals=0, comma=True)
    reg.add("eng_avx512_gbs", "engine_simd_par", ["microbench", "d3584", "variants", "vnni", "8T", "gb_per_s"], decimals=1)
    avx_x = resolve_ptr(data["engine_simd_par"], ["microbench", "d3584", "variants", "scalar", "8T", "ns_per_dot"]) / resolve_ptr(
        data["engine_simd_par"], ["microbench", "d3584", "variants", "vnni", "8T", "ns_per_dot"]
    )
    reg.add_derived("eng_avx512_x", avx_x, {"kind": "ratio", "source": "engine_simd_par", "ptr": "d3584.8T"}, decimals=1)

    # Direct 2-hop Qwen-7B & Safe OLMoE
    q2h_s1 = resolve_ptr(data["qwen_2hop_s1"], ["configs", "g3l", "hop2", "cross", "em_rate"]) * 100.0
    q2h_s2 = resolve_ptr(data["qwen_2hop_s2"], ["configs", "g3l", "hop2", "cross", "em_rate"]) * 100.0
    reg.add_derived("q2h_mean_em", 0.5 * (q2h_s1 + q2h_s2), {"kind": "mean", "a": "qwen_2hop_s1", "b": "qwen_2hop_s2"}, pct=True)
    q2h_loc1 = resolve_ptr(data["qwen_2hop_s1"], ["configs", "g3l", "loc", "hit_rate"]) * 100.0
    q2h_loc2 = resolve_ptr(data["qwen_2hop_s2"], ["configs", "g3l", "loc", "hit_rate"]) * 100.0
    reg.add_derived("q2h_mean_loc", 0.5 * (q2h_loc1 + q2h_loc2), {"kind": "mean", "a": "qwen_2hop_s1", "b": "qwen_2hop_s2"}, pct=True)
    reg.add("o2h_safe_s1_em", "olmoe_2hop_safe", ["per_seed", "s1", "metrics", "hop2_arm_pct"], decimals=1, pct=True)
    reg.add("o2h_safe_s2_em", "olmoe_2hop_safe", ["per_seed", "s2", "metrics", "hop2_arm_pct"], decimals=1, pct=True)
    reg.add("o2h_dyn_h1", "olmoe_2hop_dyn", ["part1", "s1", "metrics", "em_A_post"], scale=100, decimals=1, pct=True)
    reg.add("o2h_dyn_h2", "olmoe_2hop_dyn", ["part1", "s1", "metrics", "em_B_post"], scale=100, decimals=1, pct=True)

    # =========================================================================
    # 8. Limitations & Negative Results (4-bit Shannon floor & Procrustes Transfer)
    # =========================================================================
    reg.add("rd_qwen_k_bpw", "shannon_qwen", ["rd_test", "K", "r_min_cos990_mp_debiased_mean"], decimals=2)
    reg.add("rd_qwen_v_bpw", "shannon_qwen", ["rd_test", "V", "r_min_cos990_mp_debiased_mean"], decimals=2)
    reg.add("rd_qwen_v_rel120", "shannon_qwen", ["rd_test", "V", "r_min_rel120_mp_debiased_mean"], decimals=2)
    reg.add("rd_olmoe_v_bpw", "shannon_olmoe", ["rd_test", "V", "r_min_cos990_mp_debiased_mean"], decimals=2)
    rk_ratio = resolve_ptr(data["shannon_qwen"], ["rd_test", "K", "r99_mean"]) / resolve_ptr(
        data["shannon_qwen"], ["rd_test", "K", "r99_random_same_shape_mean"]
    ) * 100.0
    rv_ratio = resolve_ptr(data["shannon_qwen"], ["rd_test", "V", "r99_mean"]) / resolve_ptr(
        data["shannon_qwen"], ["rd_test", "V", "r99_random_same_shape_mean"]
    ) * 100.0
    reg.add_derived("rd_qwen_k_rank_pct", rk_ratio, {"kind": "ratio", "source": "shannon_qwen", "ptr": "rd_test.K.r99"}, decimals=1, pct=True)
    reg.add_derived("rd_qwen_v_rank_pct", rv_ratio, {"kind": "ratio", "source": "shannon_qwen", "ptr": "rd_test.V.r99"}, decimals=1, pct=True)
    reg.add("rd_c6_bpw", "shannon_qwen", ["joint", "joint_c6_c6", "shard", "eff_bpw_250k"], decimals=2)

    # Cross-quant / Cross-checkpoint / Cross-arch transfer (33j) — including R@1 directly from eval JSONs!
    r1_ent_src = {
        "R1_min3b_nf4_to_bf16": ("tr_m_bf16", "procrustes"),
        "R1_min3b_bf16_to_nf4": ("tr_m_nf4", "procrustes"),
        "R1_qwen3b_bf16_to_nf4": ("tr_q_nf4", "shift"),
        "R1_qwen3b_nf4_to_bf16": ("tr_q_bf16", "raw"),
    }
    for k, tag in [
        ("R1_min3b_nf4_to_bf16", "tr_m_n2b"),
        ("R1_min3b_bf16_to_nf4", "tr_m_b2n"),
        ("R1_qwen3b_bf16_to_nf4", "tr_q_b2n"),
        ("R1_qwen3b_nf4_to_bf16", "tr_q_n2b"),
    ]:
        reg.add(f"{tag}_nat", "transfer_v", ["r1", k, "native_em"], scale=100, pct=True)
        reg.add(f"{tag}_best", "transfer_v", ["r1", k, "best_em"], scale=100, pct=True)
        reg.add(f"{tag}_ret", "transfer_v", ["r1", k, "retention"], scale=100, decimals=1, pct=True)
        tsrc, tarm = r1_ent_src[k]
        reg.add(f"{tag}_r1", tsrc, ["pairs", k, "arms", tarm, "retrieval", "ent_recall_at_1"], scale=100, decimals=1, pct=True)

    r2_ent_src = {
        "R2_min3b_inst_to_reas": ("tr_m_reas", "procrustes"),
        "R2_min3b_reas_to_inst": ("tr_m_nf4", "procrustes"),
    }
    for k, tag in [("R2_min3b_inst_to_reas", "tr_i2r"), ("R2_min3b_reas_to_inst", "tr_r2i")]:
        reg.add(f"{tag}_nat", "transfer_v", ["r2", k, "native_em"], scale=100, pct=True)
        reg.add(f"{tag}_raw", "transfer_v", ["r2", k, "raw_em"], scale=100, pct=True)
        reg.add(f"{tag}_best", "transfer_v", ["r2", k, "best_em"], scale=100, pct=True)
        reg.add(f"{tag}_ret", "transfer_v", ["r2", k, "retention"], scale=100, decimals=1, pct=True)
        reg.add(f"{tag}_x1_t50", "transfer_x1", [k, "proc_tau_e_050", "em"], scale=100, decimals=1, pct=True)
        tsrc, tarm = r2_ent_src[k]
        reg.add(f"{tag}_r1", tsrc, ["pairs", k, "arms", tarm, "retrieval", "ent_recall_at_1"], scale=100, decimals=1, pct=True)

    for k, tag in [("R3_qwen15b_to_qwen3b", "tr_q15_q3"), ("R3_qwen3b_to_min3b", "tr_q3_m3")]:
        reg.add(f"{tag}_nat", "transfer_v", ["r3", k, "native_em"], scale=100, pct=True)
        reg.add(f"{tag}_em", "transfer_v", ["r3", k, "ridge_em"], scale=100, pct=True)
        reg.add(f"{tag}_ret", "transfer_v", ["r3", k, "ridge_retention"], scale=100, decimals=1, pct=True)
        reg.add(f"{tag}_r1", "transfer_v", ["r3", k, "ridge_ent_r1"], scale=100, decimals=1, pct=True)
    reg.add("tr_q15_q3_r1_5k", "tr_q_nf4", ["scaling", "R3_qwen15b_to_qwen3b", "ridge", -1, "ent_recall_at_1"], scale=100, decimals=1, pct=True)

    # Cross-family nonlinear / canonical / distillation bridge follow-up (34g)
    reg.add("xf_r2_q2m_h", "xfam_34g_s0", ["failure_mode_3_curvature", "dec_default_L18_L14_h_out", "q2m_ridge", "r2"], decimals=3)
    reg.add("xf_r2_m2q_h", "xfam_34g_s0", ["failure_mode_3_curvature", "dec_default_L18_L14_h_out", "m2q_ridge", "r2"], decimals=3)
    xf_canon = (
        resolve_ptr(data["xfam_34g_s0"], ["failure_mode_3_curvature", "dec_default_L18_L14_h_out", "q2m_canonical512", "r2"])
        / resolve_ptr(data["xfam_34g_s0"], ["failure_mode_3_curvature", "dec_default_L18_L14_h_out", "q2m_ridge", "r2"])
        * 100.0
    )
    reg.add_derived("xf_canon_ret", xf_canon, {"kind": "ratio", "source": "xfam_34g_s0"}, decimals=1, pct=True)
    reg.add("xf_q2m_r1", "xfam_34g_v", ["directions", "q2m", "arms", "ArmA_opt_depth_whitened", "ent_r1"], scale=100, decimals=1, pct=True)
    reg.add("xf_q2m_canon_r1", "xfam_34g_v", ["directions", "q2m", "arms", "ArmB3_canonical512", "ent_r1"], scale=100, decimals=1, pct=True)
    reg.add("xf_m2q_r1", "xfam_34g_v", ["directions", "m2q", "arms", "ArmB2_mlp512", "ent_r1"], scale=100, decimals=1, pct=True)
    reg.add("xf_em", "xfam_34g_v", ["max_safe_em"], scale=100, decimals=2, pct=True)
    reg.add("xf_m2q_ft_base", "xfam_34g_v", ["directions", "m2q", "arms", "B1_33j_ridge", "first_tok_em"], scale=100, decimals=2, pct=True)
    reg.add("xf_m2q_ft_c2", "xfam_34g_v", ["directions", "m2q", "arms", "ArmC2_upper_distill", "first_tok_em"], scale=100, decimals=2, pct=True)
    reg.add("xf_loc", "xfam_34g_v", ["directions", "q2m", "arms", "ArmA_opt_depth_whitened", "locality_cond"], scale=100, decimals=1, pct=True)

    return reg.metrics


def build_tables() -> dict[str, str]:
    """Build clean booktabs LaTeX tables referencing only \\mval{...} macros with 0 overfull boxes."""
    tables: dict[str, str] = {}

    # Table 1: Unified Production Stack
    tables["tab_unified_stack.tex"] = r"""\begin{table}[t]
\centering
\caption{Unified evaluation of \textsc{SKV-NM} at $2{,}010$ zero-retrain facts under a single frozen configuration per model (2 seeds on Qwen2.5-7B-Instruct; 1 seed on Ministral-3-8B-Instruct). All checks run concurrently against one memory-mapped 4-bit shard.}
\label{tab:unified}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Evaluation Axis & Qwen2.5-7B (Seed 1 / Seed 2) & Ministral-3-8B (Seed 1) & Target Bar \\
\midrule
1. Unseen factual EM ($4{,}020$ Qs) & \mval{uq_s1_em} / \mval{uq_s2_em} & \mval{um_em} & $\ge 89\%$ / $\ge 86\%$ \\
2. Seen-entity locality ($300$ probes) & \mval{uq_loc} / \mval{uq_loc} & \mval{um_loc} & $\ge 96\%$ / $\ge 95\%$ \\
3. Look-alike delta (suffix / blind) & \mval{uq_u1_delta} / \mval{uq_u2_delta}\,pp ($0$ fires) & \mval{um_u1_delta}\,pp ($0$ fires) & $\le +6.0$\,pp \\
4. Out-of-scope reject (std / near-syn.) & \mval{uq_ood_std} / \mval{uq_ood_blind} & \mval{um_ood_std} / \mval{um_ood_blind} & $\ge 85\%$ \\
5. Multi-turn (Turn 2 / Turn 3 clean) & \mval{uq_t2_s1}, \mval{uq_t2_s2} / \mval{uq_t3_nb} & \mval{um_t2} / \mval{um_t3_nb} & $\ge 76\%$ / $74\%$ \\
6. Pronoun follow-ups & \mval{uq_pron_s1} / \mval{uq_pron_s2} & \mval{um_pron} & $\ge 55\%$ / $\ge 52\%$ \\
7. Two-entity prompts (both correct) & \mval{uq_2ent} ($0$ false split) & \mval{um_2ent} ($0$ false split) & $\ge 70\%$ / $\ge 68\%$ \\
8. Lifecycle (Update / Bleed / Forget) & \mval{uq_upd_s1}, \mval{uq_upd_s2} / \mval{uq_bleed} / \mval{uq_forget} & \mval{um_upd} / \mval{um_bleed} / \mval{um_forget} & $\ge 85\%$ / $\le 2\%$ \\
9. Chat KL ($160$) / Python coding ($40$) & \mval{uq_kl} / \mval{uq_code_pass}/\mval{uq_code_stock} & \mval{um_kl} / \mval{um_code_pass}/40 & $\le 5{\times}10^{-4}$ / $\le 1$ \\
10. Decode / Disk / Extra VRAM & \mval{uq_decode_x}$\times$ / \mval{uq_disk_mb}\,MB / \mval{uq_vram_mb}\,MB & \mval{um_decode_x}$\times$ / \mval{um_disk_mb}\,MB / \mval{um_vram_mb}\,MB & $\le 1.22\times$ / ${\sim}0$\,MB \\
\midrule
Target bars cleared & \textbf{\mval{uq_axes_pass}/\mval{uq_axes_tot}} & \mval{um_axes_pass}/\mval{um_axes_tot} & 10/10 \\
\bottomrule
\end{tabular}
\end{table}
"""

    # Table 2: Multi-Seed 10,020-Fact Scaling Curve
    tables["tab_scale_10k.tex"] = r"""\begin{table}[t]
\centering
\caption{Multi-seed zero-retrain scaling of \textsc{SKV-NM} on frozen Qwen2.5-7B-Instruct from $300$ to $10{,}020$ facts ($334$ independently written 4-bit slices, no cross-slice retraining). Seed~1 switches from joint to fact-isolated slice training at slice 168; Seed~2 uses fact-isolated training across all $334$ slices on a disjoint entity world.}
\label{tab:scale10k}
\scriptsize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{@{}rccccccc@{}}
\toprule
Facts (Slices) & Seed~1 EM & Seed~2 EM & S1 Anchor & S2 Anchor & S1 Loc & S2 Loc$^\dagger$ & S2 Disk (MB) \\
\midrule
$300$ ($10$) & \mval{s1_em_300} & \mval{s2_em_300} & \mval{s1_anc_300} & \mval{s2_anc_300} & \mval{s1_loc_300} & \mval{s2_loc_300} & \mval{s2_mb_300} \\
$1{,}020$ ($34$) & \mval{s1_em_1020} & \mval{s2_em_1020} & \mval{s1_anc_1020} & \mval{s2_anc_1020} & \mval{s1_loc_1020} & \mval{s2_loc_1020} & \mval{s2_mb_1020} \\
$3{,}000$ ($100$) & \mval{s1_em_3000} & \mval{s2_em_3000} & \mval{s1_anc_3000} & \mval{s2_anc_3000} & \mval{s1_loc_3000} & \mval{s2_loc_3000} & \mval{s2_mb_3000} \\
$5{,}010$ ($167$) & \mval{s1_em_5010} & \mval{s2_em_5010} & \mval{s1_anc_5010} & \mval{s2_anc_5010} & \mval{s1_loc_5010} & \mval{s2_loc_5010} & \mval{s2_mb_5010} \\
$7{,}500$ ($250$) & \mval{s1_em_7500} & \mval{s2_em_7500} & \mval{s1_anc_7500} & \mval{s2_anc_7500} & \mval{s1_loc_7500} & \mval{s2_loc_7500} & \mval{s2_mb_7500} \\
$10{,}020$ ($334$) & \textbf{\mval{s1_em_10020}} & \textbf{\mval{s2_em_10020}} & \mval{s1_anc_10020} & \mval{s2_anc_10020} & \mval{s1_loc_10020} & \mval{s2_loc_10020}$^\dagger$ & \mval{s2_mb_10020} \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright\scriptsize
$^\dagger$Seed~2 locality used $100\%$ held-out negative templates ($150/150$ neighbor pass, $135/150$ held-out same-entity pass); under Seed~1's matched template mix, the same $10{,}020$-fact Seed~2 bank reaches \mval{s2_loc_matched}. Chat KL stays at \mval{s2_10k_kl} at all checkpoints.
\end{table}
"""

    # Table 3: Cross-Architecture Scaling Law (0.49B -> 8.49B)
    tables["tab_arch_scaling.tex"] = r"""\begin{table}[t]
\centering
\caption{Cross-architecture scaling at $600$ zero-retrain facts (4-bit storage) across seven models spanning three families ($0.49\text{B}$ to $8.49\text{B}$). Seed~1 runs six dense models in BF16; Seed~2 replicates five edge-fitting models (including 4-bit NF4 base weights for 3B/MoE) on a disjoint entity world inside an 8\,GB GPU budget ($<\!4.75$\,GB VRAM).}
\label{tab:archscale}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Model & $d_{\text{model}}$ & Seed~1 EM & Seed~2 EM & Seed~1 / Seed~2 Loc & KB / Fact & Seed~2 VRAM \\
\midrule
Qwen2.5-0.5B-Inst & $896$ & \mval{sc1_qwen05b_em} & \mval{sc2_qwen05b_em} & \mval{sc1_qwen05b_loc} / \mval{sc2_qwen05b_loc} & \mval{sc1_qwen05b_kb} & \mval{sc2_qwen05b_vram}\,MiB \\
Qwen2.5-1.5B-Inst & $1{,}536$ & \mval{sc1_qwen15b_em} & \mval{sc2_qwen15b_em} & \mval{sc1_qwen15b_loc} / \mval{sc2_qwen15b_loc} & \mval{sc1_qwen15b_kb} & \mval{sc2_qwen15b_vram}\,MiB \\
Qwen2.5-3B-Inst & $2{,}048$ & \mval{sc1_qwen3b_em} & \mval{sc2_qwen3b_em}$^*$ & \mval{sc1_qwen3b_loc} / \mval{sc2_qwen3b_loc} & \mval{sc1_qwen3b_kb} & \mval{sc2_qwen3b_vram}\,MiB \\
Qwen2.5-7B-Inst & $3{,}584$ & \mval{sc1_qwen7b_em} & --- & \mval{sc1_qwen7b_loc} / --- & \mval{sc1_qwen7b_kb} & --- \\
Ministral-3-3B-Inst & $3{,}072$ & \mval{sc1_min3b_em} & \mval{sc2_min3b_em}$^*$ & \mval{sc1_min3b_loc} / \mval{sc2_min3b_loc} & \mval{sc1_min3b_kb} & \mval{sc2_min3b_vram}\,MiB \\
Ministral-3-8B-Inst & $4{,}096$ & \mval{sc1_min8b_em} & --- & \mval{sc1_min8b_loc} / --- & \mval{sc1_min8b_kb} & --- \\
OLMoE-1B-7B-Inst & $2{,}048$ & --- & \mval{sc2_olmoe_em}$^*$ & --- / \mval{sc2_olmoe_loc} & \mval{sc2_olmoe_kb} & \mval{sc2_olmoe_vram}\,MiB \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright\scriptsize
$^*$Base model quantized to NF4 on an 8\,GB GPU. Storage scales linearly as $\mval{sc2_storage_slope}\,\text{B}\cdot d_{\text{model}}$ per fact ($R^2 = \mval{sc2_storage_r2}$). Chat KL is $0.000000$ across all models and seeds.
\end{table}
"""

    # Table 4: Public Benchmarks Shootout (CounterFact N=2,000 & zsRE N=1,000)
    tables["tab_public_cf_zsre.tex"] = r"""\begin{table}[t]
\centering
\caption{Public model-editing comparison on CounterFact ($N{=}2{,}000$ sequential edits) and zsRE ($N{=}1{,}000$ sequential edits) using identical splits across frozen Qwen2.5-7B-Instruct (Q-7B) and Ministral-3-8B-Instruct (M-8B). SAHS is the Safety-Adjusted Harmonic Score defined in Eq.~\eqref{eq:sahs}.}
\label{tab:public_cf_zsre}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}llccccccccc@{}}
\toprule
& & \multicolumn{6}{c}{CounterFact ($N{=}2{,}000$ Sequential)} & \multicolumn{3}{c}{zsRE ($N{=}1{,}000$)} \\
\cmidrule(lr){3-8}\cmidrule(lr){9-11}
Mod. & Method & Eff & Para & Spec & Fgt & KL & SAHS & Edit & Para & Loc \\
\midrule
Q-7B & \textbf{\textsc{SKV-NM} (Multi-View)} & \textbf{\mval{cfq_mv_eff}} & \textbf{\mval{cfq_mv_para}} & \mval{cfq_mv_spec} & \textbf{\mval{cfq_mv_forget}} & \textbf{\mval{cfq_mv_kl}} & \textbf{\mval{cfq_mv_sahs}} & --- & --- & --- \\
Q-7B & \textsc{SKV-NM} (1-View) & \mval{cfq_skv1_eff} & \mval{cfq_skv1_para} & \mval{cfq_skv1_spec} & \mval{cfq_skv1_forget} & \mval{cfq_skv1_kl} & \mval{cfq_skv1_sahs} & \mval{zsq_skv_edit} & \mval{zsq_skv_para} & \textbf{\mval{zsq_skv_loc}} \\
Q-7B & RAG (BM25+\texttt{bge-m3}) & \mval{cfq_rag_eff} & \mval{cfq_rag_para} & \mval{cfq_rag_spec} & \mval{cfq_rag_forget} & \mval{cfq_rag_kl} & \mval{cfq_rag_sahs} & \textbf{\mval{zsq_rag_edit}} & \textbf{\mval{zsq_rag_para}} & \mval{zsq_rag_loc} \\
Q-7B & AlphaEdit (ICLR '25) & \mval{cfq_ae_eff} & \mval{cfq_ae_para} & \mval{cfq_ae_spec} & \mval{cfq_ae_forget} & \mval{cfq_ae_kl} & \mval{cfq_ae_sahs} & \mval{zsq_ae_edit} & \mval{zsq_ae_para} & \mval{zsq_ae_loc} \\
Q-7B & Seq.\ LoRA ($r{=}16$) & \mval{cfq_lora_eff} & \mval{cfq_lora_para} & \mval{cfq_lora_spec} & \mval{cfq_lora_forget} & \mval{cfq_lora_kl} & \mval{cfq_lora_sahs} & \mval{zsq_lora_edit} & \mval{zsq_lora_para} & \mval{zsq_lora_loc} \\
Q-7B & GRACE (NeurIPS '23) & \mval{cfq_grace_eff} & \mval{cfq_grace_para} & \textbf{\mval{cfq_grace_spec}} & \mval{cfq_grace_forget} & \mval{cfq_grace_kl} & \mval{cfq_grace_sahs} & \mval{zsq_grace_edit} & \mval{zsq_grace_para} & \mval{zsq_grace_loc} \\
Q-7B & MEMIT (ICLR '23) & \mval{cfq_memit_eff} & \mval{cfq_memit_para} & \mval{cfq_memit_spec} & \mval{cfq_memit_forget} & \mval{cfq_memit_kl} & \mval{cfq_memit_sahs} & \mval{zsq_memit_edit} & \mval{zsq_memit_para} & \mval{zsq_memit_loc} \\
\midrule
M-8B & \textbf{\textsc{SKV-NM} (1-View)} & \textbf{\mval{cfm_skv_eff}} & \textbf{\mval{cfm_skv_para}} & \mval{cfm_skv_spec} & \textbf{\mval{cfm_skv_forget}} & \textbf{\mval{cfm_skv_kl}} & \textbf{\mval{cfm_skv_sahs}} & \textbf{\mval{zsm_skv_edit}} & \textbf{\mval{zsm_skv_para}} & \textbf{\mval{zsm_skv_loc}} \\
M-8B & RAG (BM25+\texttt{bge-m3}) & \mval{cfm_rag_eff} & \mval{cfm_rag_para} & \mval{cfm_rag_spec} & \mval{cfm_rag_forget} & \mval{cfm_rag_kl} & \mval{cfm_rag_sahs} & \mval{zsm_rag_edit} & \mval{zsm_rag_para} & \mval{zsm_rag_loc} \\
M-8B & GRACE (NeurIPS '23) & \mval{cfm_grace_eff} & \mval{cfm_grace_para} & \textbf{\mval{cfm_grace_spec}} & \mval{cfm_grace_forget} & \mval{cfm_grace_kl} & \mval{cfm_grace_sahs} & \mval{zsm_grace_edit} & \mval{zsm_grace_para} & \mval{zsm_grace_loc} \\
M-8B & AlphaEdit (ICLR '25) & \mval{cfm_ae_eff} & \mval{cfm_ae_para} & \mval{cfm_ae_spec} & \mval{cfm_ae_forget} & \mval{cfm_ae_kl} & \mval{cfm_ae_sahs} & \mval{zsm_ae_edit} & \mval{zsm_ae_para} & \mval{zsm_ae_loc} \\
M-8B & MEMIT (ICLR '23) & \mval{cfm_memit_eff} & \mval{cfm_memit_para} & \mval{cfm_memit_spec} & \mval{cfm_memit_forget} & \mval{cfm_memit_kl} & \mval{cfm_memit_sahs} & \mval{zsm_memit_edit} & \mval{zsm_memit_para} & \mval{zsm_memit_loc} \\
\bottomrule
\end{tabular}
\end{table}
"""

    # Table 5: Public MQuAKE-CF-3k-v2 B=500 Multi-Hop & Ripple
    tables["tab_public_mquake.tex"] = r"""\begin{table}[t]
\centering
\caption{Multi-hop editing on MQuAKE-CF-3k-v2 at batch size $B{=}500$ ($600$ unique edits on Qwen2.5-7B [Q-7B]; $628$ on Ministral-3-8B [M-8B]) plus $50$ live single-hop Dynamic Ripple rewires without multi-hop retraining.}
\label{tab:public_mquake}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Mod. & Method (Mode) & All & 2-Hop & 3h / 4h & Loc & Ripple & KL & Prompt Tok \\
\midrule
Q-7B & \textbf{\textsc{SKV-NM} Iter.} & \textbf{\mval{mqq_iter_ov}} & \textbf{\mval{mqq_iter_2h}} & \mval{mqq_iter_3h}/\mval{mqq_iter_4h} & \textbf{\mval{mqq_iter_loc}} & \mval{mqq_iter_rip}$^\dagger$ & \textbf{\mval{mqq_iter_kl}} & \mval{mqq_iter_tok} ($0$ doc) \\
Q-7B & RAG-MeLLo (Top-5) & \mval{mqq_rag_ov} & \mval{mqq_rag_2h} & \mval{mqq_rag_3h}/\mval{mqq_rag_4h} & \mval{mqq_rag_loc} & \mval{mqq_rag_rip} & \mval{mqq_rag_kl} & \mval{mqq_rag_tok} \\
Q-7B & AlphaEdit + CoT & \mval{mqq_ae_ov} & \mval{mqq_ae_2h} & \mval{mqq_ae_3h}/\mval{mqq_ae_4h} & \mval{mqq_ae_loc} & \mval{mqq_ae_rip} & \mval{mqq_ae_kl} & \mval{mqq_ae_tok} \\
Q-7B & MEMIT + CoT & \mval{mqq_memit_ov} & \mval{mqq_memit_2h} & \mval{mqq_memit_3h}/\mval{mqq_memit_4h} & \mval{mqq_memit_loc} & --- & \mval{mqq_memit_kl} & \mval{mqq_ae_tok} \\
\addlinespace[2pt]
Q-7B & \textbf{\textsc{SKV-NM} Dir.\ (Bridge)} & \textbf{\mval{mqq_dir2_ov}} & \textbf{\mval{mqq_dir2_2h}} & --- & \mval{mqq_dir2_loc} & \textbf{\mval{mqq_dir2_rip}} & \textbf{\mval{mqq_dir1_kl}} & \mval{mqq_dir_tok} \\
Q-7B & \textsc{SKV-NM} Dir.\ (Mem) & \mval{mqq_dir1_ov} & \mval{mqq_dir1_2h} & --- & \textbf{\mval{mqq_dir1_loc}} & \mval{mqq_dir1_rip} & \textbf{\mval{mqq_dir1_kl}} & \mval{mqq_dir_tok} \\
Q-7B & AlphaEdit (No-CoT) & \mval{mqq_ae_dir_ov} & \mval{mqq_ae_dir_2h} & --- & \mval{mqq_ae_dir_loc} & \mval{mqq_ae_dir_rip} & \mval{mqq_ae_kl} & \mval{mqq_dir_tok} \\
Q-7B & MEMIT (No-CoT) & \mval{mqq_memit_dir_ov} & \mval{mqq_memit_dir_2h} & --- & \mval{mqq_memit_dir_loc} & --- & \mval{mqq_memit_kl} & \mval{mqq_dir_tok} \\
\midrule
M-8B & \textbf{\textsc{SKV-NM} Iter.} & \mval{mqm_iter_ov} & \mval{mqm_iter_2h} & \mval{mqm_iter_3h}/\mval{mqm_iter_4h} & \textbf{\mval{mqm_iter_loc}} & \textbf{\mval{mqm_iter_rip}} & \textbf{\mval{cfm_skv_kl}} & $-$\mval{mqm_tok_red} \\
M-8B & RAG + CoT (MeLLo) & \textbf{\mval{mqm_rag_ov}} & \mval{mqm_rag_2h} & \mval{mqm_rag_3h}/\mval{mqm_rag_4h} & \mval{mqm_rag_loc} & \mval{mqm_rag_rip} & \mval{cfm_rag_kl} & baseline \\
M-8B & AlphaEdit + CoT & \mval{mqm_ae_ov} & \mval{mqm_ae_2h} & \mval{mqm_ae_3h}/\mval{mqm_ae_4h} & \mval{mqm_ae_loc} & \mval{mqm_ae_rip} & \mval{cfm_ae_kl} & --- \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright\scriptsize
$^\dagger$With compact 2-shot structured decomposition on the same frozen shard, Qwen-7B Dynamic Ripple reaches \mval{mqq_iter2_rip} (overall \mval{mqq_iter2_ov}). M-8B single-stage No-CoT \textsc{SKV-NM} (without two-stage latent bridge) scores \mval{mqm_dir_ov}.
\end{table}
"""

    # Table 6: RAG vs SKV-NM Division of Labor
    tables["tab_rag_division.tex"] = r"""\begin{table}[t]
\centering
\caption{Division of labor between in-context RAG and external \textsc{SKV-NM} ($0$ prompt tokens) across unstructured personal notes, real-world prior overrides ($250$ facts), and breaking Code-APIs ($120$ runtime \texttt{pytest} tasks plus $500$-API scale with code-aspect scope verification).}
\label{tab:rag_division}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{@{}llccc>{\raggedright\arraybackslash}p{0.31\textwidth}@{}}
\toprule
Domain & Mod. & \textsc{SKV-NM} & Std.\ RAG & Alt.\ / Oracle RAG & Winner \& Safety Trade-off \\
\midrule
Personal diary & Q-7B & \mval{diary_skv} & \textbf{\mval{diary_rag5}} & \mval{diary_rti} (RtI) & \textbf{RAG} (unstructured prose) \\
Prior override & Q-7B & \mval{ov_q_skv_doma} & \mval{ov_q_rag_doma} & \mval{ov_q_ragov_doma} & \textbf{\textsc{SKV-NM}} (untouched: \mval{ov_q_skv_se} vs.\ \mval{ov_q_ragov_se}) \\
Prior override & M-8B & \mval{ov_m_skv_doma} & \mval{ov_m_rag_doma} & \mval{ov_m_ragov_doma} & \textbf{\textsc{SKV-NM}} (untouched: \mval{ov_m_skv_se} vs.\ \mval{ov_m_ragov_se}) \\
Exec.\ Code-API & Q-7B & \textbf{\mval{code_exec_q_skv}} & \mval{code_exec_q_rag3} & \mval{code_exec_q_oracle} (Oracle) & \textbf{\textsc{SKV-NM}} ($0$ tok; +verif.: \mval{c33h_q_t1_ss_o2} leak) \\
Exec.\ Code-API & M-8B & \textbf{\mval{code_exec_m_skv}} & \mval{code_exec_m_rag3} & \mval{code_exec_m_oracle} (Oracle) & \textbf{\textsc{SKV-NM}} (+verif.: \mval{c33h_m_t1_ss_o2} leak) \\
500-API (+verif.) & Q-7B & \mval{c33h_q_t2_o2} & \mval{c33h_q_t2_dense_real}$^*$ & \mval{c33h_q_t2_ora_real}$^*$ & \mval{c33h_q_t2_loc_o2} loc ($0$ other-sym., \mval{c33h_q_t2_fgt}\,pp forget) \\
500-API (+verif.) & M-8B & \textbf{\mval{c33h_m_t2_o2}} & \mval{c33h_m_t2_dense_real}$^*$ & \mval{c33h_m_t2_ora_real}$^*$ & \mval{c33h_m_t2_loc_o2} loc (\mval{c33h_m_t2_ss_o2} same-sym., \mval{c33h_m_t2_real} real) \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright\scriptsize
$^*$500-API RAG/Oracle columns show familiar real-prior accuracy (Dense \texttt{bge-m3} RAG-3 and Oracle-RAG vs.\ \textsc{SKV-NM} real-prior \mval{c33h_q_t2_real} Q-7B / \mval{c33h_m_t2_real} M-8B). Multi-line rows report full-answer key lookup; see Section~\ref{sec:rag} for the API-line-only ablation.
\end{table}
"""

    # Table 7: Native llama.cpp CUDA GGUF Deployment
    tables["tab_llamacpp_cuda.tex"] = r"""\begin{table}[t]
\centering
\caption{Native CUDA \texttt{llama.cpp} + \texttt{skv-engine} deployment on RTX~3090 (\texttt{-ngl 99}) loading a single BF16-trained $2{,}010$-fact 4-bit shard (\mval{uq_disk_mb}\,MB \texttt{mmap}, no retraining) onto F16, Q8\_0, and Q4\_K\_M GGUFs.}
\label{tab:llamacpp}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Metric & F16 GGUF & Q8\_0 GGUF & Q4\_K\_M GGUF \\
\midrule
Detached parity vs.\ stock ($15.21\text{M}$ f32) & bit-identical & bit-identical & bit-identical \\
Zero-retrain QA EM ($500$ Qs, +verif.\ / raw) & \mval{lc_f16_em} / \mval{lc_f16_raw_em} & \mval{lc_q8_0_em} / \mval{lc_q8_0_raw_em} & \textbf{\mval{lc_q4_k_m_em}} / \mval{lc_q4_k_m_raw_em} \\
Seen-entity locality ($150$, +verif.\ / raw) & \mval{lc_f16_loc} / \mval{lc_f16_raw_loc} & \mval{lc_q8_0_loc} / \mval{lc_q8_0_raw_loc} & \mval{lc_q4_k_m_loc} / \mval{lc_q4_k_m_raw_loc} \\
Look-alike extra halluc.\ ($150$) & \mval{lc_f16_u1}\,pp ($0$ fires) & \mval{lc_q8_0_u1}\,pp ($0$ fires) & \mval{lc_q4_k_m_u1}\,pp ($0$ fires) \\
General Chat KL ($100$, $5{,}390$ tok) & \mval{lc_f16_kl} ($0$\,B host) & \mval{lc_q8_0_kl} ($0$\,B host) & \mval{lc_q4_k_m_kl} ($0$\,B host) \\
Stock / \textsc{SKV-NM} overall (tok/s, ratio) & \mval{lc_f16_stock_toks}/\mval{lc_f16_skv_toks} (\mval{lc_f16_ovh_x}$\times$) & \mval{lc_q8_0_stock_toks}/\mval{lc_q8_0_skv_toks} (\mval{lc_q8_0_ovh_x}$\times$) & \mval{lc_q4_k_m_stock_toks}/\mval{lc_q4_k_m_skv_toks} (\mval{lc_q4_k_m_ovh_x}$\times$) \\
Chat decode vs.\ stock CUDA & \mval{lc_f16_chat_pct} & \mval{lc_q8_0_chat_pct} & \mval{lc_q4_k_m_chat_pct} \\
Extra GPU VRAM (attach / peak meta) & $+0.0$ / $+$\mval{lc_f16_vram_d}\,MB & $+0.0$ / $+$\mval{lc_q8_0_vram_d}\,MB & $+0.0$ / $+$\mval{lc_q4_k_m_vram_d}\,MB \\
Live hot-swap p50 (2K / Code, $0$ bleed) & --- & \mval{lc_q8_swap_2k_us} / \mval{lc_q8_swap_code_us}\,$\mu$s & \mval{lc_q4_swap_2k_us} / \mval{lc_q4_swap_code_us}\,$\mu$s \\
\bottomrule
\end{tabular}
\end{table}
"""

    # Table 8: Continual Lifecycle & C99 Engine Latency
    tables["tab_lifecycle_engine.tex"] = r"""\begin{table}[t]
\centering
\caption{Long-horizon continual lifecycle across 50-day (OLMoE-1B-7B NF4) and 100-day / $3{,}000$-active-fact (Ministral-3-3B NF4, 8\,GB GPU) streams, plus standalone C99 \texttt{skv-engine} 4-bit lookup latency from $1\text{M}$ to $10\text{M}$ keys (retrieval only, no LLM in the loop).}
\label{tab:lifecycle}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.25\textwidth}cccc@{}}
\toprule
Stream / Engine Benchmark & Active Size & Retention / Accuracy & Safety / Bleed & Footprint / Latency \\
\midrule
OLMoE-1B-7B NF4 (50d, 2 seeds) & $1{,}500$ facts & \mval{olmoe50_em_s1} / \mval{olmoe50_em_s2} EM & \mval{olmoe50_bleed} / \mval{olmoe50_forget} & $2\times$ compact ($0.0\,\Delta$) \\
Ministral-3-3B NF4 (100d edge) & $3{,}000$ facts & \mval{d100_em} (\mval{d100_anc_d10}$\to$\mval{d100_anc_d100}) & \mval{d100_bleed} / \mval{d100_forget} & \mval{d100_shard_mb}\,MB / \mval{d100_vram_mib}\,MiB \\
3-Namespace swap ($40$ colliding) & $2{,}100$ facts & \mval{ns_pers_acc}/\mval{ns_work_acc}/\mval{ns_code_acc} & \mval{ns_max_leak} cross-leak & \mval{ns_swap_p50}\,ms p50 (\mval{ns_swap_p99} p99) \\
PyTorch live async (Qwen-7B) & $1\text{M}$ keys & \mval{speed_1m_em} (\mval{speed_1m_parity_tok} par.) & \mval{speed_1m_loc} / $0.0$ KL & \mval{speed_1m_new_x}$\times$ (\mval{speed_1m_toks}\,tok/s) \\
C99 AVX-512 real / k-means (8T) & $1\text{M}$ keys & \mval{eng_1m_uncl_r1} Recall@1 & $0$ ASan/UBSan & \mval{eng_1m_8t_ms}--\mval{eng_1m_real_ms}\,ms ($\le$\mval{eng_1m_real_ovh}$\times$) \\
C99 \texttt{skv-engine} v2.0 (16T) & $2\text{M}$ keys & \mval{eng_2m_rec} recall & $0$ ASan/TSan & \mval{eng_2m_16t_ms}\,ms / tok \\
C99 AVX-512 4-bit IVF (8T) & $10\text{M}$ keys & \mval{eng_10m_r1} Recall@1 & $0$ ASan/UBSan & \mval{eng_10m_8t_ms}\,ms (\mval{eng_10m_gb}\,GB, \mval{eng_10m_ovh}$\times$) \\
\bottomrule
\end{tabular}
\end{table}
"""

    # Table 9: 35B Sparse MoE (Qwen4-35B-A3B-UD-Q4_K_XL) + Orthogonal gguf-cassette Composition
    tables["tab_qwen4_35b_moe.tex"] = r"""\begin{table}[t]
\centering
\caption{Native CUDA \texttt{llama.cpp} scaling of \textsc{SKV-NM} to a quantized 35B 256-expert hybrid MoE (\texttt{Qwen4-35B-A3B-UD-Q4\_K\_XL}, single RTX~4090) and simultaneous composition with an overlapping 16-expert reasoning cassette (\texttt{gguf-cassette}).}
\label{tab:qwen4_moe}
\scriptsize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
\multicolumn{5}{@{}l}{\textbf{Part A: Standalone \textsc{SKV-NM} on Frozen 35B Sparse MoE}} \\
\midrule
Metric & Stock 35B & \textsc{SKV-NM} (4-bit \texttt{mmap}) & Safety / Parity & Runtime Footprint \\
\midrule
Detached parity (\mval{q4_parity_m}M f32) & baseline & bit-identical & attach \& detach & $+$\mval{q4_vram_att}\,MB attach VRAM \\
Personal QA ($200$, Split A / B) & $0.0\%$ & \textbf{\mval{q4_qa_e1}} / \textbf{\mval{q4_qa_e2}}$^\dagger$ & \mval{q4_loc} locality ($0$ fires) & \mval{q4_pers_mb}\,MB (\mval{q4_pers_spf}\,s/fact) \\
Code-gotcha ($60$, $0$ ctx) & $0.0\%$ & \textbf{\mval{q4_gotcha_adh}} (\mval{q4_gotcha_exact} exact) & \mval{q4_gotcha_unt} untouched & \mval{q4_gotcha_mb}\,MB (\mval{q4_gotcha_spf}\,s/fact) \\
Chat KL ($64$) / Look-alikes & $0.0$ / base & \textbf{\mval{q4_kl}} / \mval{q4_u1}\,pp & $0$ fires, $0$\,B host & Chat \mval{q4_chat_toks}\,tok/s (\mval{q4_chat_pct}) \\
50/50 dec.\ \& swap ($10\times$) & \mval{q4_stock_toks} & \mval{q4_skv_toks}\,tok/s (\mval{q4_ovh_x}$\times$) & $0/10$ bleed, $20/20$ exact & \mval{q4_swap_pers_us}/\mval{q4_swap_gotcha_us}\,$\mu$s; $+$\mval{q4_vram_pk}\,MB$^\ddagger$ \\
\midrule
\multicolumn{5}{@{}l}{\textbf{Part B: Simultaneous $2{\times}2$ Composition With \texttt{gguf-cassette} (Overlapping $L_{24\text{--}31}$)}} \\
\midrule
Arm (Same Running GGUF) & Math Acc ($90$) & Math Length (vs.\ Stock) & Exact Match vs.\ Ref & Personal QA ($200$) \\
\midrule
1. Stock 35B MoE & \mval{q4_math_stock_acc} & \mval{q4_math_stock_tok} ($1.000\times$) & baseline & $0.0\%$ \\
2. \textsc{SKV-NM} Only & \mval{q4_math_stock_acc} & \mval{q4_math_stock_tok} ($1.000\times$) & \mval{q4_math_exact_n}/90 vs.\ Stock & \mval{q4_qa_e1} (coll.\ \mval{q4_qa_coll1}) \\
3. \texttt{gguf-cassette} Only & \mval{q4_math_cass_acc} & \mval{q4_math_cass_tok} (\mval{q4_math_ratio}$\times$) & baseline & $0.0\%$ \\
4. \textbf{\texttt{gguf-cassette}+\textsc{SKV-NM}} & \textbf{\mval{q4_math_cass_acc}} & \textbf{\mval{q4_math_cass_tok} (\mval{q4_math_ratio}$\times$)} & \textbf{\mval{q4_math_exact_n}/90 vs.\ Cass.} & \textbf{\mval{q4_comp_qa_em}} (\mval{q4_comp_qa_shift}\,pp) \\
\bottomrule
\end{tabular}
\par\vspace{2pt}\raggedright\scriptsize
$^\dagger$Train-only 4-fold cross-validation threshold $\tau_{\mathrm{rel}}{=}0.0$ (same shard, no retraining; initial in-sample threshold scored \mval{q4_qa_orig_e1}/\mval{q4_qa_orig_e2}).
$^\ddagger$Attaching the shard adds $+$\mval{q4_vram_att}\,MB; CUDA-graph caching across active chunked callback passes grew peak runtime VRAM by $+$\mval{q4_vram_pk}\,MB ($+$\mval{q4_vram_net}\,MB net above stock's $+$\mval{q4_vram_stock}\,MB growth) standalone and $+$\mval{q4_comp_vram_pk}\,MB (\mval{q4_comp_ovh_x}$\times$ 50/50; chat \mval{q4_comp_chat_pct}) under 100\%-firing QA composition.
\end{table}
"""

    # Table 10: Cross-Quant / Cross-Checkpoint / Cross-Architecture Zero-Retrain Transfer
    tables["tab_transfer_limits.tex"] = r"""\begin{table}[t]
\centering
\caption{Zero-retrain shard transfer across quantization formats (Regime~1), fine-tuned checkpoints (Regime~2), and model sizes/families (Regime~3) using $1{,}000$ unlabeled prose tokens ($600$ facts, $1{,}200$ unseen queries). Linear alignment works across quantization on wide models and preserves entity routing across checkpoints, but fails to carry value vectors across nonlinear upper-layer shifts.}
\label{tab:transfer}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Regime & Source $\to$ Target Pair & Native EM & Best Linear EM & Retention & Entity Recall@1 & Gate $\tau_e{=}0.50$ \\
\midrule
Cross-Quant & Ministral-3B NF4 $\to$ BF16 & \mval{tr_m_n2b_nat} & \textbf{\mval{tr_m_n2b_best}} & \textbf{\mval{tr_m_n2b_ret}} & \mval{tr_m_n2b_r1} & --- \\
Cross-Quant & Ministral-3B BF16 $\to$ NF4 & \mval{tr_m_b2n_nat} & \mval{tr_m_b2n_best} & \mval{tr_m_b2n_ret} & \mval{tr_m_b2n_r1} & --- \\
Cross-Quant & Qwen2.5-3B BF16 $\to$ NF4 & \mval{tr_q_b2n_nat} & \mval{tr_q_b2n_best} & \mval{tr_q_b2n_ret} & \mval{tr_q_b2n_r1} & --- \\
Cross-Quant & Qwen2.5-3B NF4 $\to$ BF16 & \mval{tr_q_n2b_nat} & \mval{tr_q_n2b_best} & \mval{tr_q_n2b_ret} & \mval{tr_q_n2b_r1} & --- \\
\midrule
Cross-Ckpt & Min-3B Instruct $\to$ Reasoning & \mval{tr_i2r_nat} & \mval{tr_i2r_best} & \mval{tr_i2r_ret} & \mval{tr_i2r_r1} & \mval{tr_i2r_x1_t50} \\
Cross-Ckpt & Min-3B Reasoning $\to$ Instruct & \mval{tr_r2i_nat} & \mval{tr_r2i_best} & \mval{tr_r2i_ret} & \mval{tr_r2i_r1} & \mval{tr_r2i_x1_t50} \\
\midrule
Cross-Size & Qwen2.5-1.5B $\to$ Qwen2.5-3B & \mval{tr_q15_q3_nat} & \mval{tr_q15_q3_em} & \mval{tr_q15_q3_ret} & \mval{tr_q15_q3_r1} & --- \\
Cross-Family & Qwen2.5-3B $\to$ Ministral-3B & \mval{tr_q3_m3_nat} & \mval{tr_q3_m3_em} & \mval{tr_q3_m3_ret} & \mval{tr_q3_m3_r1} & --- \\
\bottomrule
\end{tabular}
\end{table}
"""
    return tables


def write_outputs(
    metrics: dict[str, dict[str, Any]],
    hashes: dict[str, str],
    tables: dict[str, str],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by paper/build_numbers.py from locked confirmatory JSON artifacts.",
        "% Do not edit by hand; verified within 1e-9 by tests/test_skv_paper_build.py.",
        r"\makeatletter",
        r"\newcommand{\mvaldef}[2]{\@namedef{mval@#1}{#2}}",
        r"\newcommand{\mval}[1]{\@ifundefined{mval@#1}{\textbf{[MISSING:#1]}}{\@nameuse{mval@#1}}}",
        r"\makeatother",
        "",
    ]
    for key in sorted(metrics):
        lines.append(rf"\mvaldef{{{key}}}{{{metrics[key]['display']}}}")
    (out_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "generator": "paper/build_numbers.py",
        "metric_count": len(metrics),
        "sources": {k: {"relpath": SOURCES[k], "sha256": hashes[k]} for k in sorted(SOURCES)},
        "metrics": metrics,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for fname, content in sorted(tables.items()):
        (out_dir / fname).write_text(content, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    data, hashes = load_sources(args.runs_root)
    metrics = extract_all(data)
    tables = build_tables()
    write_outputs(metrics, hashes, tables, args.out)
    print(f"Generated {len(metrics)} verified macros and {len(tables)} tables in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
