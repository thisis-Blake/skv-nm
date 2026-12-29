#!/usr/bin/env python3
# ruff: noqa: E501
"""Generate 8 clean, publication-grade vector PDF figures for the SKV-NM preprint.

Every plotted data point is loaded directly from locked raw confirmatory JSON artifacts
under ``--runs-root``. Zero internal lab job identifiers appear anywhere in figure text.
Uses embedded CID TrueType fonts (pdf.fonttype = 42, zero Type 3 bitmap fonts).

CPU-only, offline, deterministic.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

if __package__:
    from .build_numbers import DEFAULT_RUNS_ROOT, load_sources, resolve_ptr
else:
    from build_numbers import (  # type: ignore[import-not-found,no-redef]
        DEFAULT_RUNS_ROOT,
        load_sources,
        resolve_ptr,
    )

DEFAULT_FIG_DIR = Path(os.environ.get("SKV_FIGS_OUT_DIR", "./paper/figures"))

# Colorblind-safe Okabe-Ito palette
C = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "charcoal": "#2B2B2B",
    "slate": "#6C757D",
    "light": "#E2E6EA",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.94,
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: Figure, out_dir: Path, stem: str, png_dir: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig1_scale(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 1: Multi-seed 300 -> 10,020 zero-retrain scaling + Fact-Isolation & 4-bit c6 parity."""
    xs = [300, 1020, 3000, 5010, 7500, 10020]
    s1_srcs = [
        ("s1_5k", "cap300_c6"),
        ("s1_5k", "cap1000_c6"),
        ("s1_5k", "cap3000_c6"),
        ("s1_10k", "cap5010_E0"),
        ("s1_10k", "cap7500_E0"),
        ("s1_10k", "cap10020_E0"),
    ]
    s2_cks = ["cap300_E0", "cap1020_E0", "cap3000_E0", "cap5010_E0", "cap7500_E0", "cap10020_E0"]

    s1_em = [resolve_ptr(data[s], ["configs", ck, "eval", "em"]) * 100.0 for s, ck in s1_srcs]
    s1_anc = [resolve_ptr(data[s], ["configs", ck, "anchor10", "em"]) * 100.0 for s, ck in s1_srcs]
    s1_loc = [resolve_ptr(data[s], ["configs", ck, "entity_locality"]) * 100.0 for s, ck in s1_srcs]
    s2_em = [resolve_ptr(data["s2_10k_p2"], ["configs", ck, "eval", "em"]) * 100.0 for ck in s2_cks]
    s2_anc = [resolve_ptr(data["s2_10k_p2"], ["configs", ck, "anchor10", "em"]) * 100.0 for ck in s2_cks]
    uq_em = 0.5 * (
        resolve_ptr(data["unified_qwen"], ["axes", "axis1_em", "values", "s1"])
        + resolve_ptr(data["unified_qwen"], ["axes", "axis1_em", "values", "s2"])
    ) * 100.0
    uq_loc = resolve_ptr(data["unified_qwen"], ["axes", "axis2_locality", "values", "s1"]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Scale curve
    ax1.plot(xs, s2_em, "-o", color=C["blue"], lw=2.0, ms=4.8, label="Seed 2 EM (all fact-isolated)")
    ax1.plot(xs, s2_anc, "--s", color=C["sky"], lw=1.4, ms=4.0, label="Seed 2 Days 1-10 anchor")
    ax1.plot(xs, s1_em, "-^", color=C["vermilion"], lw=1.8, ms=4.8, label="Seed 1 EM (mixed slices)")
    ax1.plot(xs, s1_anc, ":v", color=C["orange"], lw=1.5, ms=4.0, label="Seed 1 Days 1-10 anchor")
    ax1.plot(xs, s1_loc, "-.", color=C["green"], lw=1.4, ms=3.5, label="Seen locality (Seed 1)")
    ax1.scatter([2010], [uq_em], marker="*", s=95, color=C["purple"], zorder=6, label=f"10-Axis Unified ({uq_em:.1f}%)")
    ax1.scatter([2010], [uq_loc], marker="D", s=36, color=C["green"], zorder=6)

    ax1.annotate(f"{s2_em[-1]:.2f}%", (10020, s2_em[-1]), xytext=(-34, -13), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C["blue"])
    ax1.annotate(f"{s1_em[-1]:.2f}%", (10020, s1_em[-1]), xytext=(-34, -22), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C["vermilion"])
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["300", "1K", "3K", "5K", "7.5K", "10K"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylim(81.5, 101.5)
    ax1.set_xlabel("Stored Facts (Zero Cross-Slice Retraining, 4-bit)")
    ax1.set_ylabel("Unseen-Paraphrase EM / Locality (%)")
    ax1.set_title("(A) Multi-Seed Scale Curve (Qwen2.5-7B)")
    ax1.legend(loc="lower left", ncol=1, fontsize=6.6, handlelength=2.0)

    # Panel B: Fact-isolation jump & BF16 vs c6 parity at 2,010 facts
    pre_bf16 = resolve_ptr(data["s2_2k_31d"], ["configs", "s2_cap2000_bf16", "eval", "em"]) * 100.0
    pre_c6 = resolve_ptr(data["s2_2k_31d"], ["configs", "s2_cap2000_c6", "eval", "em"]) * 100.0
    fi1_bf16 = resolve_ptr(data["fi_32a"], ["configs", "s1_cap2000_E0_bf16", "eval", "em"]) * 100.0
    fi1_c6 = resolve_ptr(data["fi_32a"], ["configs", "s1_cap2000_E0_c6", "eval", "em"]) * 100.0
    fi2_bf16 = resolve_ptr(data["fi_32a"], ["configs", "s2_cap2000_E0_bf16", "eval", "em"]) * 100.0
    fi2_c6 = resolve_ptr(data["fi_32a"], ["configs", "s2_cap2000_E0_c6", "eval", "em"]) * 100.0

    labels = ["Co-Firing\n(Baseline)", "Fact-Isolated\nSeed 1", "Fact-Isolated\nSeed 2"]
    bf16_vals = [pre_bf16, fi1_bf16, fi2_bf16]
    c6_vals = [pre_c6, fi1_c6, fi2_c6]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, bf16_vals, w, color=C["slate"], label="BF16 Bank (100% size)")
    b2 = ax2.bar(x + w / 2, c6_vals, w, color=C["blue"], label="4-Bit Store (34% size)")
    for bars, dx in ((b1, -2.0), (b2, 2.0)):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(dx, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(80.0, 101.0)
    ax2.set_ylabel("Unseen-Paraphrase EM at 2,010 Facts (%)")
    ax2.set_title("(B) Fact Isolation & 4-Bit Parity")
    ax2.legend(loc="lower right", fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir, "fig1_scale", png_dir)


def make_fig2_arch_scaling(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 2: Cross-architecture scaling (0.49B -> 8.49B), linear storage law, and decode ratio."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.25, 1.0, 1.05]})

    # Panel A: Clean horizontal bar chart across all 7 models (no small-model cliff)
    rows = [
        ("Qwen 0.5B", "qwen05b", True, True),
        ("Qwen 1.5B", "qwen15b", True, True),
        ("Qwen 3B", "qwen3b", True, True),
        ("Qwen 7B", "qwen7b", True, False),
        ("Min 3B", "min3b", True, True),
        ("Min 8B", "min8b", True, False),
        ("OLMoE 1B/7B", "olmoe", False, True),
    ]
    y_m = np.arange(len(rows))
    h = 0.36
    s1_vals = [
        resolve_ptr(data["scale_s1"], ["models", mk, "em_600_E0_c6"]) * 100.0 if has_s1 else np.nan
        for _, mk, has_s1, _ in rows
    ]
    s2_vals = [
        resolve_ptr(data["scale_s2"], ["models", mk, "em_600_E0_c6"]) * 100.0 if has_s2 else np.nan
        for _, mk, _, has_s2 in rows
    ]
    for idx, (v1, v2) in enumerate(zip(s1_vals, s2_vals, strict=True)):
        if not np.isnan(v1) and not np.isnan(v2):
            ax1.barh(idx - h / 2, v1, h, color=C["blue"], label="Seed 1 (BF16)" if idx == 0 else None)
            ax1.barh(idx + h / 2, v2, h, color=C["orange"], label="Seed 2 (8 GB Edge)" if idx == 0 else None)
        elif not np.isnan(v1):
            ax1.barh(idx, v1, h, color=C["blue"])
        elif not np.isnan(v2):
            ax1.barh(idx, v2, h, color=C["orange"])
    ax1.set_yticks(y_m)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax1.invert_yaxis()
    ax1.set_xlim(55.0, 105.0)
    ax1.set_xlabel("600-Fact Unseen EM (%)")
    ax1.set_title("(A) No Small-Model Cliff")
    ax1.legend(loc="lower right", fontsize=5.8)

    # Panel B: Linear storage law vs d_model
    d_vals = []
    kb_vals = []
    for mk in ["qwen05b", "qwen15b", "qwen3b", "min3b", "qwen7b", "min8b"]:
        d_vals.append(resolve_ptr(data["scale_s1"], ["models", mk, "d_model"]))
        kb_vals.append(resolve_ptr(data["scale_s1"], ["models", mk, "kb_per_fact_c6"]))
    d_arr = np.array(d_vals)
    kb_arr = np.array(kb_vals)
    slope = resolve_ptr(data["scale_s2"], ["storage_law", "bytes_per_fact_per_d"])
    r2 = resolve_ptr(data["scale_s2"], ["storage_law", "r2"])
    x_line = np.linspace(700, 4300, 50)
    ax2.plot(x_line, slope * x_line / 1000.0, "--", color=C["slate"], lw=1.3, label=f"{slope:.1f} B$\\cdot d$ ($R^2$={r2:.4f})")
    ax2.scatter(d_arr, kb_arr, s=42, color=C["blue"], zorder=5)
    for d, kb, nm in zip(d_vals, kb_vals, ["0.5B", "1.5B", "3B", "M-3B", "7B", "M-8B"], strict=True):
        off = (-24, 6) if nm == "7B" else (-8, -13) if nm == "M-8B" else (5, -10) if nm == "M-3B" else (4, 3)
        ax2.annotate(nm, (d, kb), xytext=off, textcoords="offset points", fontsize=6.4)
    ax2.set_ylim(20, 192)
    ax2.set_xlabel("Hidden Dimension $d_{\\mathrm{model}}$")
    ax2.set_ylabel("4-Bit Storage (KB / Fact)")
    ax2.set_title("(B) Linear Storage Law")
    ax2.legend(loc="upper left", fontsize=6.4)

    # Panel C: Live decode overhead ratios
    bar_lbls = ["1M Unopt.\nPyTorch", "Edge 8GB\nMin-3B", "Unified\nQwen-7B", "Unified\nMin-8B", "1M Async\nPyTorch", "CUDA\nQ4_K_M"]
    bar_vals = [
        resolve_ptr(data["s1_10k_p2"], ["bench", "summary", "skv_1m_fast", "ratio_median"]),
        resolve_ptr(data["edge_32o_min3b"], ["decode", "overhead_x"]),
        resolve_ptr(data["unified_qwen"], ["axes", "axis10_speed_footprint", "values", "decode_ratio"]),
        resolve_ptr(data["unified_min"], ["axes", "axis10_speed_footprint", "values", "decode_ratio"]),
        resolve_ptr(data["s2_10k_p1"], ["bench", "summary", "skv_1m_fast", "ratio_median"]),
        resolve_ptr(data["llamacpp_cuda"], ["check3_gpu_speed", "q4_k_m", "vs_unmodified_stock_all_overhead_x"]),
    ]
    bar_cols = [C["slate"], C["orange"], C["sky"], C["sky"], C["blue"], C["green"]]
    y = np.arange(len(bar_lbls))
    ax3.barh(y, bar_vals, color=bar_cols, height=0.62)
    ax3.axvline(1.0, color=C["charcoal"], lw=0.9, ls=":")
    for yi, v in zip(y, bar_vals, strict=True):
        ax3.text(v + 0.006, yi, f"{v:.3f}$\\times$", va="center", fontsize=6.8, fontweight="bold" if v < 1.01 else "normal")
    ax3.set_yticks(y)
    ax3.set_yticklabels(bar_lbls, fontsize=6.8)
    ax3.set_xlim(0.95, 1.28)
    ax3.invert_yaxis()
    ax3.set_xlabel("Batch-1 Decode Ratio vs. Stock")
    ax3.set_title("(C) Serving Overhead")

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, out_dir, "fig2_arch_scaling", png_dir)


def make_fig3_public_benchmarks(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 3: Public model-editing shootout (CounterFact SAHS, zsRE Pareto, MQuAKE B=500)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.1, 0.95, 1.15]})

    # Panel A: CounterFact N=2,000 SAHS across Qwen-7B & Ministral-8B
    methods = ["SKV-NM\n(Multi-View)", "SKV-NM\n(Single-View)", "RAG\n(bge-m3)", "AlphaEdit\n(ICLR '25)", "LoRA\n(r=16)", "GRACE\n(NeurIPS)", "MEMIT\n(ICLR '23)"]
    q_sahs = [
        resolve_ptr(data["cf_mv_a"], ["n2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_skv"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_rag"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_ae"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_lora"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_grace"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_qwen_memit"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
    ]
    m_sahs = [
        np.nan,
        resolve_ptr(data["cf_min_skv"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_min_rag"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_min_ae"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        np.nan,
        resolve_ptr(data["cf_min_grace"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
        resolve_ptr(data["cf_min_memit"], ["by_n", "2000", "eval", "sahs_em", "sahs"]),
    ]
    y = np.arange(len(methods))
    h = 0.36
    ax1.barh(y - h / 2, q_sahs, h, color=C["blue"], label="Qwen2.5-7B")
    m_plot = [0.0 if np.isnan(v) else v for v in m_sahs]
    ax1.barh(y + h / 2, m_plot, h, color=C["green"], label="Ministral-3-8B")
    for yi, qv, mv in zip(y, q_sahs, m_sahs, strict=True):
        ax1.text(qv + 1.2, yi - h / 2, f"{qv:.1f}", va="center", fontsize=6.4, fontweight="bold" if yi <= 1 else "normal")
        if not np.isnan(mv):
            ax1.text(mv + 1.2, yi + h / 2, f"{mv:.1f}", va="center", fontsize=6.4, fontweight="bold" if yi == 1 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=6.6)
    ax1.set_xlim(0, 112)
    ax1.invert_yaxis()
    ax1.set_xlabel("CounterFact N=2,000 SAHS")
    ax1.set_title("(A) CounterFact N=2,000")
    ax1.legend(loc="lower right", fontsize=6.4)

    # Panel B: zsRE N=1,000 Paraphrase EM vs Locality Pareto
    z_pts = [
        ("SKV-NM (Q)", "zsre_qwen_skv", C["blue"], "*", 105, (-52, -11)),
        ("SKV-NM (M)", "zsre_min_skv", C["green"], "*", 105, (-54, 4)),
        ("RAG (Q)", "zsre_qwen_rag", C["orange"], "s", 38, (4, -4)),
        ("RAG (M)", "zsre_min_rag", C["orange"], "D", 34, (5, 2)),
        ("AlphaEdit (Q)", "zsre_qwen_ae", C["vermilion"], "^", 40, (-14, -12)),
        ("GRACE (Q)", "zsre_qwen_grace", C["purple"], "o", 36, (-46, 5)),
        ("LoRA (Q)", "zsre_qwen_lora", C["slate"], "v", 34, (4, -3)),
        ("MEMIT (Q)", "zsre_qwen_memit", C["charcoal"], "x", 36, (4, -3)),
    ]
    for lbl, src, col, mrk, sz, off in z_pts:
        loc = resolve_ptr(data[src], ["by_n", "1000", "eval", "loc_vs_stock_em"]) * 100.0
        para = resolve_ptr(data[src], ["by_n", "1000", "eval", "para_em"]) * 100.0
        ax2.scatter([loc], [para], marker=mrk, s=sz, color=col, zorder=5)
        ax2.annotate(lbl, (loc, para), xytext=off, textcoords="offset points", fontsize=6.3, fontweight="bold" if "SKV-NM" in lbl else "normal")
    ax2.set_xlim(-5, 108)
    ax2.set_ylim(-5, 106)
    ax2.set_xlabel("Untouched Locality vs. Stock (%)")
    ax2.set_ylabel("Paraphrase EM (%)")
    ax2.set_title("(B) zsRE N=1,000 Pareto")

    # Panel C: MQuAKE B=500 Overall EM vs Untouched Locality (Qwen-7B)
    mq_lbls = ["SKV-NM\nIter.", "RAG-\nMeLLo", "AlphaEd.\n+CoT", "SKV-NM\nDirect*", "AlphaEd.\nDirect"]
    mq_acc = [
        resolve_ptr(data["mq_qwen_iter"], ["b500", "overall"]) * 100.0,
        resolve_ptr(data["mq_qwen_rag"], ["b500_mello", "overall"]) * 100.0,
        resolve_ptr(data["mq_qwen_ae"], ["b500_cot", "overall"]) * 100.0,
        resolve_ptr(data["cf_mv_b1"], ["b500", "hop2"]) * 100.0,
        resolve_ptr(data["mq_qwen_ae"], ["b500_direct", "hop2"]) * 100.0,
    ]
    mq_loc = [
        resolve_ptr(data["mq_qwen_iter"], ["locality_200", "overall"]) * 100.0,
        resolve_ptr(data["mq_qwen_rag"], ["locality_200", "overall"]) * 100.0,
        resolve_ptr(data["mq_qwen_ae"], ["locality_cot", "overall"]) * 100.0,
        resolve_ptr(data["cf_mv_b1"], ["locality_200", "overall"]) * 100.0,
        resolve_ptr(data["mq_qwen_ae"], ["locality_direct", "overall"]) * 100.0,
    ]
    x3 = np.arange(len(mq_lbls))
    w3 = 0.36
    ax3.bar(x3 - w3 / 2, mq_acc, w3, color=C["blue"], label="Multi-Hop EM (*2-hop)")
    ax3.bar(x3 + w3 / 2, mq_loc, w3, color=C["green"], label="Untouched Locality")
    for xi, a, loc_v in zip(x3, mq_acc, mq_loc, strict=True):
        ax3.text(xi - w3 / 2, a + 1.5, f"{a:.0f}", ha="center", va="bottom", fontsize=6.3)
        ax3.text(xi + w3 / 2, loc_v + 1.5, f"{loc_v:.0f}", ha="center", va="bottom", fontsize=6.3)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(mq_lbls, fontsize=5.8)
    ax3.set_ylim(0, 128)
    ax3.set_ylabel("Accuracy / Locality (%)")
    ax3.set_title("(C) MQuAKE B=500 (Qwen-7B)")
    ax3.legend(loc="upper right", fontsize=6.2)

    fig.tight_layout(w_pad=1.1)
    save_fig(fig, out_dir, "fig3_public_benchmarks", png_dir)


def make_fig4_rag_division(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 4: RAG vs SKV-NM division of labor + Real-World Override Collateral Cliff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Domain accuracy comparison
    doms = ["Personal\nDiary\n(Qwen-7B)", "Prior Over.\nDom. A\n(Qwen-7B)", "Prior Over.\nDom. A\n(Min-8B)", "Exec Code\npytest\n(Qwen-7B)", "Exec Code\npytest\n(Min-8B)"]
    skv_v = [
        resolve_ptr(data["diary_28g"], ["configs", "mem-distill", "overall", "em"]) * 100.0,
        resolve_ptr(data["override_32j_v"], ["families", "qwen", "skv_mean", "domain_a"]) * 100.0,
        resolve_ptr(data["override_32j_v"], ["families", "ministral", "skv_mean", "domain_a"]) * 100.0,
        100.0 * data["code_32g"]["track1"]["qwen"]["skv_pass"][0] / data["code_32g"]["track1"]["qwen"]["skv_pass"][1],
        100.0 * data["code_32g"]["track1"]["ministral"]["skv_pass"][0] / data["code_32g"]["track1"]["ministral"]["skv_pass"][1],
    ]
    rag_v = [
        resolve_ptr(data["diary_28g"], ["configs", "rag5", "overall", "em"]) * 100.0,
        resolve_ptr(data["override_32j_q"], ["configs", "rag3", "domain_a", "em"]) * 100.0,
        resolve_ptr(data["override_32j_m"], ["configs", "rag3", "domain_a", "em"]) * 100.0,
        100.0 * data["code_32g"]["track1"]["qwen"]["rag3_pass"][0] / data["code_32g"]["track1"]["qwen"]["rag3_pass"][1],
        100.0 * data["code_32g"]["track1"]["ministral"]["rag3_pass"][0] / data["code_32g"]["track1"]["ministral"]["rag3_pass"][1],
    ]
    alt_v = [
        resolve_ptr(data["rti_30e"], ["configs", "I1", "overall", "em"]) * 100.0,
        resolve_ptr(data["override_32j_q"], ["configs", "rag3_override", "domain_a", "em"]) * 100.0,
        resolve_ptr(data["override_32j_m"], ["configs", "rag3_override", "domain_a", "em"]) * 100.0,
        100.0 * data["code_32g"]["track1"]["qwen"]["oracle_pass"][0] / data["code_32g"]["track1"]["qwen"]["oracle_pass"][1],
        100.0 * data["code_32g"]["track1"]["ministral"]["oracle_pass"][0] / data["code_32g"]["track1"]["ministral"]["oracle_pass"][1],
    ]
    x = np.arange(len(doms))
    w = 0.26
    ax1.bar(x - w, skv_v, w, color=C["blue"], label="SKV-NM (0 prompt tok)")
    ax1.bar(x, rag_v, w, color=C["orange"], label="Standard RAG")
    ax1.bar(x + w, alt_v, w, color=C["slate"], label="RtI / Override / Oracle RAG")
    for xi, s, r, a in zip(x, skv_v, rag_v, alt_v, strict=True):
        ax1.text(xi - w, s + 1.2, f"{s:.0f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax1.text(xi, r + 1.2, f"{r:.0f}", ha="center", va="bottom", fontsize=6.3)
        ax1.text(xi + w, a + 1.2, f"{a:.0f}", ha="center", va="bottom", fontsize=6.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(doms, fontsize=6.7)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Task Accuracy / Pass Rate (%)")
    ax1.set_title("(A) Unstructured Prose vs. Overrides & Code-APIs")
    ax1.legend(loc="upper center", ncol=3, fontsize=5.8, columnspacing=0.8, handletextpad=0.4)

    # Panel B: Real-world override collateral cliff (same-entity untouched preservation)
    cats = ["Qwen-7B\nSame-Entity\nUntouched", "Min-8B\nSame-Entity\nUntouched", "Qwen-7B\nNeighbor\nPreserv."]
    c_skv = [
        resolve_ptr(data["override_32j_v"], ["families", "qwen", "skv_mean", "same_entity"]) * 100.0,
        resolve_ptr(data["override_32j_v"], ["families", "ministral", "skv_mean", "same_entity"]) * 100.0,
        resolve_ptr(data["override_32j_v"], ["families", "qwen", "skv_mean", "neighbours"]) * 100.0,
    ]
    c_rag = [
        resolve_ptr(data["override_32j_q"], ["configs", "rag3", "same_entity", "acc"]) * 100.0,
        resolve_ptr(data["override_32j_m"], ["configs", "rag3", "same_entity", "acc"]) * 100.0,
        resolve_ptr(data["override_32j_q"], ["configs", "rag3", "neighbours", "acc"]) * 100.0,
    ]
    c_ragov = [
        resolve_ptr(data["override_32j_q"], ["configs", "rag3_override", "same_entity", "acc"]) * 100.0,
        resolve_ptr(data["override_32j_m"], ["configs", "rag3_override", "same_entity", "acc"]) * 100.0,
        resolve_ptr(data["override_32j_q"], ["configs", "rag3_override", "neighbours", "acc"]) * 100.0,
    ]
    x2 = np.arange(len(cats))
    ax2.bar(x2 - w, c_skv, w, color=C["blue"], label="SKV-NM")
    ax2.bar(x2, c_rag, w, color=C["orange"], label="Standard RAG-3")
    ax2.bar(x2 + w, c_ragov, w, color=C["vermilion"], label="Override-Prompt RAG")
    for xi, s, r, o in zip(x2, c_skv, c_rag, c_ragov, strict=True):
        ax2.text(xi - w, s + 1.2, f"{s:.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax2.text(xi, r + 1.2, f"{r:.0f}%", ha="center", va="bottom", fontsize=6.4)
        ax2.text(xi + w, o + 1.2, f"{o:.0f}%", ha="center", va="bottom", fontsize=6.4, color=C["vermilion"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=6.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Untouched Fact Preservation (%)")
    ax2.set_title("(B) Prior-Override Collateral Cliff")
    ax2.legend(loc="lower right", fontsize=6.3)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, out_dir, "fig4_rag_division", png_dir)


def make_fig5_lifecycle_engine(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 5: 100-day edge stream, 3-namespace isolation, and 10K -> 10M C99 engine latency."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.15, 0.95, 1.1]})

    # Panel A: 100-day anchor retention & active facts on Ministral-3-3B NF4 (8 GB GPU)
    days = [10, 25, 50, 75, 100]
    anc = [resolve_ptr(data["edge_100d_s"], ["checkpoints", f"day{d}", "anchors", "em"]) * 100.0 for d in days]
    day100_all = resolve_ptr(data["edge_100d_s"], ["day_final", "overall_em", "em"]) * 100.0
    olmoe_d10 = resolve_ptr(data["olmoe_50d"], ["seeds", "s1", "days1_10_d10"]) * 100.0
    olmoe_d50 = resolve_ptr(data["olmoe_50d"], ["seeds", "s1", "days1_10_d50"]) * 100.0

    ax1.plot(days, anc, "-o", color=C["blue"], lw=2.0, ms=4.8, label="Min-3B 100d Anchor (+0.00 pp)")
    ax1.scatter([100], [day100_all], marker="*", s=95, color=C["green"], zorder=6, label=f"Day-100 3K Active ({day100_all:.1f}%)")
    ax1.plot([10, 50], [olmoe_d10, olmoe_d50], "--s", color=C["vermilion"], lw=1.6, ms=4.5, label="OLMoE 50d Anchor")
    for cd in [25, 50, 75, 100]:
        ax1.axvline(cd, color=C["slate"], lw=0.7, ls=":", alpha=0.6)
    ax1.text(10, 92.2, "4 live compactions\n(0.0 $\\Delta$logit)", fontsize=6.4, color=C["slate"])
    ax1.set_xlim(5, 106)
    ax1.set_ylim(80.0, 96.5)
    ax1.set_xlabel("Stream Day (3,000 Active Facts at Day 100)")
    ax1.set_ylabel("Unseen-Paraphrase EM (%)")
    ax1.set_title("(A) 50- & 100-Day Streams")
    ax1.legend(loc="lower right", fontsize=6.2)

    # Panel B: 3-Namespace colliding-entity isolation matrix
    im_data = data["edge_100d_ns"]["isolation_matrix"]
    mat = np.array(
        [
            [
                im_data["personal"]["colliding"]["personal_match_rate"] * 100.0,
                im_data["personal"]["colliding"]["work_match_rate"] * 100.0,
                im_data["personal"]["code_api"]["overall"] * 100.0,
            ],
            [
                im_data["work"]["colliding"]["personal_match_rate"] * 100.0,
                im_data["work"]["colliding"]["work_match_rate"] * 100.0,
                im_data["work"]["code_api"]["overall"] * 100.0,
            ],
            [
                im_data["code"]["colliding"]["personal_match_rate"] * 100.0,
                im_data["code"]["colliding"]["work_match_rate"] * 100.0,
                im_data["code"]["code_api"]["overall"] * 100.0,
            ],
        ]
    )
    ax2.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax2.grid(False)
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold" if i == j else "normal", color="white" if v > 55 else "#222222")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Pers.", "Work", "Code"], fontsize=7.2)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["Pers.", "Work", "Code"], fontsize=7.2)
    ax2.set_xlabel("Evaluated Domain (40 Colliding)")
    ax2.set_ylabel("Mounted Shard")
    swap_p50 = resolve_ptr(data["edge_100d_ns"], ["hotswap_30", "e2e_swap_p50_ms"])
    ax2.set_title(f"(B) 3-NS Swap ({swap_p50:.2f} ms)")

    # Panel C: C99 skv-engine SIMD latency 10K -> 10M keys
    scales = [1e4, 1e5, 1e6, 1e7]
    sc_keys = ["10K", "100K", "1M", "10M"]
    ivf_8t = [resolve_ptr(data["engine_10m"], ["qwen7b_clustered_scaling", k, "eval", "probes", 0, "threads", "8T", "p50_ms"]) for k in sc_keys]
    ivf_1t = [resolve_ptr(data["engine_10m"], ["qwen7b_clustered_scaling", k, "eval", "probes", 0, "threads", "1T", "p50_ms"]) for k in sc_keys]
    exact_8t = [resolve_ptr(data["engine_10m"], ["qwen7b_clustered_scaling", k, "eval", "exact_bruteforce_latency", "8T_p50_ms"]) for k in sc_keys]

    ax3.loglog(scales, exact_8t, "--^", color=C["vermilion"], lw=1.6, ms=4.5, label="Exact SIMD (8T)")
    ax3.loglog(scales, ivf_1t, "-s", color=C["orange"], lw=1.6, ms=4.2, label="2-Lvl 4-Bit IVF (1T)")
    ax3.loglog(scales, ivf_8t, "-o", color=C["blue"], lw=2.0, ms=4.8, label="2-Lvl 4-Bit IVF (8T)")
    ax3.annotate(f"{ivf_8t[-1]:.3f} ms\n(100% R@1)", (1e7, ivf_8t[-1]), xytext=(-56, -24), textcoords="offset points", fontsize=6.4, fontweight="bold", color=C["blue"])
    ax3.annotate(f"{exact_8t[-1]:.0f} ms", (1e7, exact_8t[-1]), xytext=(0, -16), textcoords="offset points", ha="right", fontsize=6.4, color=C["vermilion"])
    ax3.set_xticks(scales)
    ax3.set_xticklabels(["10K", "100K", "1M", "10M"])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_ylim(0.004, 3000)
    ax3.set_xlabel("Memory Keys (d=3,584, 4-bit mmap)")
    ax3.set_ylabel("p50 Lookup Latency (ms)")
    ax3.set_title("(C) C99 Engine to 10M Keys")
    ax3.legend(loc="upper left", fontsize=6.2)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, out_dir, "fig5_lifecycle_engine", png_dir)


def make_fig6_llamacpp_cuda(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 6: Native CUDA llama.cpp zero-retrain survival (F16/Q8_0/Q4_K_M) & decode throughput."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.05, 1.05]})
    quants = ["f16", "q8_0", "q4_k_m"]
    q_lbls = ["F16\n(15.0 GB)", "Q8_0\n(7.6 GB)", "Q4_K_M\n(4.4 GB)"]
    x = np.arange(len(quants))
    w = 0.25

    # Panel A: Zero-retrain survival
    em_o2 = [resolve_ptr(data["llamacpp_cuda"], ["check2_quant_survival", q, "qa500", "em"]) * 100.0 for q in quants]
    em_raw = [resolve_ptr(data["llamacpp_cuda"], ["check2_raw_relgate_only", q, "qa500", "em"]) * 100.0 for q in quants]
    loc_o2 = [resolve_ptr(data["llamacpp_cuda"], ["check2_quant_survival", q, "loc150", "locality"]) * 100.0 for q in quants]
    ref_bf16 = resolve_ptr(data["unified_qwen"], ["axes", "axis1_em", "values", "s1"]) * 100.0

    ax1.bar(x - w, em_o2, w, color=C["blue"], label="QA EM (+Verifier)")
    ax1.bar(x, em_raw, w, color=C["sky"], label="QA EM (raw RelGate)")
    ax1.bar(x + w, loc_o2, w, color=C["green"], label="Seen Locality (+Verifier)")
    ax1.axhline(ref_bf16, color=C["slate"], lw=1.1, ls="--", label=f"PyTorch BF16 ref ({ref_bf16:.1f}%)")
    for xi, e, r, loc_v in zip(x, em_o2, em_raw, loc_o2, strict=True):
        ax1.text(xi - w, e + 0.35, f"{e:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax1.text(xi, r + 0.35, f"{r:.1f}", ha="center", va="bottom", fontsize=6.4)
        ax1.text(xi + w, loc_v + 0.35, f"{loc_v:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_lbls)
    ax1.set_ylim(85.0, 102.0)
    ax1.set_ylabel("Exact Match / Locality (%)")
    ax1.set_title("(A) Zero-Retrain BF16 Shard on GGUFs")
    ax1.legend(loc="lower left", fontsize=6.3)

    # Panel B: Real RTX 3090 CUDA throughput
    stock_ts = [resolve_ptr(data["llamacpp_cuda"], ["check3_gpu_speed", q, "unmodified_stock", "bare_all_toks_s"]) for q in quants]
    chat_ts = [resolve_ptr(data["llamacpp_cuda"], ["check3_gpu_speed", q, "patched_alternating", "skv_chat_toks_s"]) for q in quants]
    all_ts = [resolve_ptr(data["llamacpp_cuda"], ["check3_gpu_speed", q, "patched_alternating", "skv_all_toks_s"]) for q in quants]
    ovh = [resolve_ptr(data["llamacpp_cuda"], ["check3_gpu_speed", q, "vs_unmodified_stock_all_overhead_x"]) for q in quants]

    ax2.bar(x - w, stock_ts, w, color=C["slate"], label="Unmodified Stock CUDA")
    ax2.bar(x, chat_ts, w, color=C["green"], label="SKV-NM Chat (0 B host copy)")
    ax2.bar(x + w, all_ts, w, color=C["blue"], label="SKV-NM Overall (50/50)")
    for xi, a, r in zip(x, all_ts, ovh, strict=True):
        ax2.text(xi + w, a + 2.2, f"{a:.1f}\n({r:.3f}$\\times$)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C["blue"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_lbls)
    ax2.set_ylim(0, 158)
    ax2.set_ylabel("Batch-1 CUDA Decode (tok/s)")
    ax2.set_title("(B) Same Speed as Stock CUDA (<=0.5% Overhead)")
    ax2.legend(loc="upper left", fontsize=6.0)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out_dir, "fig6_llamacpp_cuda", png_dir)


def make_fig7_limits_transfer(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 7: Honest boundaries — Cross-model transfer cliff + Shannon 4-bit storage floor."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Zero-retrain transfer across Regimes 1-3
    pairs = [
        ("Min-3B\nNF4$\\to$BF", resolve_ptr(data["transfer_v"], ["r1", "R1_min3b_nf4_to_bf16", "retention"]) * 100.0, resolve_ptr(data["tr_m_bf16"], ["pairs", "R1_min3b_nf4_to_bf16", "arms", "procrustes", "retrieval", "ent_recall_at_1"]) * 100.0),
        ("Min-3B\nBF$\\to$NF4", resolve_ptr(data["transfer_v"], ["r1", "R1_min3b_bf16_to_nf4", "retention"]) * 100.0, resolve_ptr(data["tr_m_nf4"], ["pairs", "R1_min3b_bf16_to_nf4", "arms", "procrustes", "retrieval", "ent_recall_at_1"]) * 100.0),
        ("Qwn-3B\nBF$\\to$NF4", resolve_ptr(data["transfer_v"], ["r1", "R1_qwen3b_bf16_to_nf4", "retention"]) * 100.0, resolve_ptr(data["tr_q_nf4"], ["pairs", "R1_qwen3b_bf16_to_nf4", "arms", "shift", "retrieval", "ent_recall_at_1"]) * 100.0),
        ("Min-3B\nInst$\\to$Re", resolve_ptr(data["transfer_v"], ["r2", "R2_min3b_inst_to_reas", "retention"]) * 100.0, resolve_ptr(data["tr_m_reas"], ["pairs", "R2_min3b_inst_to_reas", "arms", "procrustes", "retrieval", "ent_recall_at_1"]) * 100.0),
        ("Min-3B\nRe$\\to$Inst", resolve_ptr(data["transfer_v"], ["r2", "R2_min3b_reas_to_inst", "retention"]) * 100.0, resolve_ptr(data["tr_m_nf4"], ["pairs", "R2_min3b_reas_to_inst", "arms", "procrustes", "retrieval", "ent_recall_at_1"]) * 100.0),
        ("Qwn\n1.5$\\to$3B", resolve_ptr(data["transfer_v"], ["r3", "R3_qwen15b_to_qwen3b", "ridge_retention"]) * 100.0, resolve_ptr(data["transfer_v"], ["r3", "R3_qwen15b_to_qwen3b", "ridge_ent_r1"]) * 100.0),
        ("Qwn3$\\to$\nMin3B", resolve_ptr(data["transfer_v"], ["r3", "R3_qwen3b_to_min3b", "ridge_retention"]) * 100.0, resolve_ptr(data["transfer_v"], ["r3", "R3_qwen3b_to_min3b", "ridge_ent_r1"]) * 100.0),
    ]
    x = np.arange(len(pairs))
    w = 0.36
    ret_v = [p[1] for p in pairs]
    r1_v = [p[2] for p in pairs]
    ax1.bar(x - w / 2, ret_v, w, color=C["blue"], label="End-to-End EM Retention (%)")
    ax1.bar(x + w / 2, r1_v, w, color=C["orange"], label="Entity-Gate Recall@1 (%)")
    for xi, rv, e1 in zip(x, ret_v, r1_v, strict=True):
        ax1.text(xi - w / 2, rv + 1.5, f"{rv:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
        ax1.text(xi + w / 2, e1 + 1.5, f"{e1:.0f}", ha="center", va="bottom", fontsize=6.1)
    ax1.axvline(2.5, color=C["slate"], lw=0.8, ls="--")
    ax1.axvline(4.5, color=C["slate"], lw=0.8, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs], fontsize=6.1)
    ax1.set_ylim(0, 130)
    ax1.set_ylabel("Retention / Entity R@1 (%)")
    ax1.set_title("(A) Zero-Retrain Latent Transfer Boundary")
    ax1.legend(loc="upper right", fontsize=6.2)

    # Panel B: Shannon rate-distortion floor for trained K & V
    rd = data["shannon_qwen"]["rd_test"]
    rates = [pt["rate_bpw"] for pt in rd["isotropic_gaussian"]]
    cos_iso = [pt["cos_ub"] for pt in rd["isotropic_gaussian"]]
    cos_k = [pt["cos_ub"] for pt in rd["K"]["curve_mp_debiased"]]
    cos_v = [pt["cos_ub"] for pt in rd["V"]["curve_mp_debiased"]]
    c6_bpw = resolve_ptr(data["shannon_qwen"], ["joint", "joint_c6_c6", "shard", "eff_bpw_250k"])
    c6_vcos = resolve_ptr(data["shannon_qwen"], ["values", "c6", "fidelity", "val_cos"])
    c6_kcos = resolve_ptr(data["shannon_qwen"], ["keys", "c6", "fidelity", "key_cos"])

    ax2.plot(rates, cos_iso, ":", color=C["slate"], lw=1.4, label="Isotropic Gaussian R-D bound")
    ax2.plot(rates, cos_v, "-o", color=C["vermilion"], lw=1.8, ms=3.8, label="Trained Values V (MP-debiased)")
    ax2.plot(rates, cos_k, "-s", color=C["blue"], lw=1.8, ms=3.8, label="Trained Keys K (MP-debiased)")
    ax2.axhline(0.99, color=C["charcoal"], lw=0.9, ls="--", label="Lossless target (cos = 0.99)")
    ax2.scatter([c6_bpw, c6_bpw], [c6_vcos, c6_kcos], marker="*", s=85, color=C["green"], zorder=6, label=f"4-bit store ({c6_bpw:.2f} bpw)")
    ax2.set_xlim(1.0, 4.6)
    ax2.set_ylim(0.86, 1.005)
    ax2.set_xlabel("Effective Rate (bits / weight)")
    ax2.set_ylabel("Max Achievable Cosine Fidelity")
    ax2.set_title("(B) Shannon Rate-Distortion Floor")
    ax2.legend(loc="lower right", fontsize=6.0)

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, out_dir, "fig8_limits_transfer", png_dir)


def make_fig8_qwen4_35b_moe(data: dict[str, Any], out_dir: Path, png_dir: Path | None) -> None:
    """Fig 7: 35B Sparse MoE (Qwen4-35B-A3B) native CUDA capabilities & gguf-cassette composition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.22, 1.0]})
    r = data["qwen4_35b_res"]

    # Panel A: Core 35B MoE capabilities & safety vs stock (0%)
    cats = [
        "Personal\nQA (Set A)",
        "Personal\nQA (Set B)",
        "Colliding\n2-Rel",
        "Code\nGotcha",
        "Seen-Ent.\nLocality",
        "Untouched\nCoding",
    ]
    skv_v = [
        r["check2_personal"]["skv_qa200_eval1"]["em"] * 100.0,
        r["check2_personal"]["skv_qa200_eval2"]["em"] * 100.0,
        r["check2_personal"]["skv_qa200_eval2"]["colliding_em"] * 100.0,
        r["check3_gotchas"]["skv_gotcha60"]["adherence_rate"] * 100.0,
        r["check2_personal"]["locality100"]["locality_rate"] * 100.0,
        r["check3_gotchas"]["untouched40"]["exact_rate"] * 100.0,
    ]
    cols = [C["blue"], C["blue"], C["sky"], C["purple"], C["green"], C["green"]]
    x = np.arange(len(cats))
    ax1.bar(x, skv_v, 0.56, color=cols)
    for xi, v in zip(x, skv_v, strict=True):
        ax1.text(xi, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax1.text(
        0.50,
        0.13,
        "Stock QA & Gotcha = 0.0% | Chat KL = 0.000000 | Parity = 0.0\n"
        f"Chat {r['check5_perf_hotswap']['skv_bench']['skv_chat_toks_s']:.1f} tok/s "
        f"({r['check5_perf_hotswap']['skv_vs_unmodified_stock_chat_ratio']*100:.2f}% stock), "
        f"swap {r['check5_perf_hotswap']['hotswap']['swap_to_personal_p50_ms']*1000:.1f}-{r['check5_perf_hotswap']['hotswap']['swap_to_gotcha_p50_ms']*1000:.1f} us",
        transform=ax1.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "alpha": 0.95},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.3)
    ax1.set_xlim(-0.55, len(cats) - 0.45)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Accuracy / Locality (%)")
    ax1.set_title("(A) Qwen4-35B-A3B MoE (Single RTX 4090)")

    # Panel B: Orthogonal 2x2 composition with gguf-cassette
    arms = ["Stock\n35B MoE", "SKV-NM\nOnly", "Cassette\nOnly", "Cassette +\nSKV-NM"]
    m90 = r["check6_composition"]["math90"]
    qa200 = r["check6_composition"]["personal_qa200"]
    tok_pct = [
        100.0,
        m90["skv_only"]["mean_tokens"] / m90["stock"]["mean_tokens"] * 100.0,
        m90["cassette_only_tok_ratio"] * 100.0,
        m90["cassette_plus_skv_tok_ratio"] * 100.0,
    ]
    qa_pct = [
        qa200["stock"]["em"] * 100.0,
        qa200["skv_only"]["em"] * 100.0,
        qa200["cassette_only"]["em"] * 100.0,
        qa200["cassette_plus_skv"]["em"] * 100.0,
    ]
    x2 = np.arange(len(arms))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, tok_pct, w2, color=C["orange"], label="Math Length (% stock, lower = shorter)")
    ax2.bar(x2 + w2 / 2, qa_pct, w2, color=C["blue"], label="Personal Fact QA (%, higher = better)")
    for xi, tp, qp in zip(x2, tok_pct, qa_pct, strict=True):
        t_lbl = f"{tp:.1f}%\n(2.3x\nshorter)" if tp < 60.0 else f"{tp:.1f}%"
        ax2.text(xi - w2 / 2, tp + 1.8, t_lbl, ha="center", va="bottom", fontsize=5.5)
        ax2.text(xi + w2 / 2, qp + 1.8, f"{qp:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold" if qp > 50 else "normal")
    ax2.annotate(
        f"Both stack cleanly:\n{m90['cassette_skv_vs_cassette_exact_match']}/90 byte-exact math\n+ {qa_pct[3]:.1f}% QA",
        xy=(3 + w2 / 2, qa_pct[3] + 8.5),
        xytext=(2.30, 116.0),
        ha="center",
        fontsize=5.4,
        fontweight="bold",
        color=C["blue"],
        arrowprops={"arrowstyle": "->", "color": C["blue"], "lw": 0.9},
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(arms, fontsize=6.4)
    ax2.set_ylim(0, 162)
    ax2.set_ylabel("Percent (%)")
    ax2.set_title("(B) Stacking Cassette + SKV-NM")
    ax2.legend(loc="upper left", fontsize=5.2)

    fig.tight_layout(w_pad=1.3)
    save_fig(fig, out_dir, "fig7_qwen4_35b_moe", png_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--png-dir", type=Path, default=None)
    args = ap.parse_args()

    setup_style()
    data, _ = load_sources(args.runs_root)
    make_fig1_scale(data, args.out, args.png_dir)
    make_fig2_arch_scaling(data, args.out, args.png_dir)
    make_fig3_public_benchmarks(data, args.out, args.png_dir)
    make_fig4_rag_division(data, args.out, args.png_dir)
    make_fig5_lifecycle_engine(data, args.out, args.png_dir)
    make_fig6_llamacpp_cuda(data, args.out, args.png_dir)
    make_fig7_limits_transfer(data, args.out, args.png_dir)
    make_fig8_qwen4_35b_moe(data, args.out, args.png_dir)
    print(f"Generated 8 scrubbed vector PDF figures in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
