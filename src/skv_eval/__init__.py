"""Consolidated 6-axis SKV evaluation harness (`python -m arch_lab.skv_eval`)."""

from .adapters import detect_trace_format, load_trace
from .cli import evaluate_batch, evaluate_scorecard, main
from .metrics import (
    PROFILES,
    SCHEMA_VERSION,
    Axis1EM,
    Axis2Locality,
    Axis3UnknownLookalike,
    Axis4OOD,
    Axis5ChatKL,
    Axis6System,
    EvalProfile,
    NormalizedTrace,
    Scorecard,
    evaluate_axes,
    wilson_ci,
)
from .report import format_scorecard_json, format_table1_markdown, format_table1_row
from .shard import ShardMetadata, inspect_shard, xxh64

__all__ = [
    "Axis1EM",
    "Axis2Locality",
    "Axis3UnknownLookalike",
    "Axis4OOD",
    "Axis5ChatKL",
    "Axis6System",
    "EvalProfile",
    "NormalizedTrace",
    "PROFILES",
    "SCHEMA_VERSION",
    "Scorecard",
    "ShardMetadata",
    "detect_trace_format",
    "evaluate_axes",
    "evaluate_batch",
    "evaluate_scorecard",
    "format_scorecard_json",
    "format_table1_markdown",
    "format_table1_row",
    "inspect_shard",
    "load_trace",
    "main",
    "wilson_ci",
    "xxh64",
]
