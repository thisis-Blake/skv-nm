"""Optional PyTorch helpers (CPU tensors only, zero-copy). Importing this module requires torch;
the rest of the package never imports it.

Tensors must be CPU, float32 and contiguous to be shared without a copy (anything else raises).
The returned delta shares memory with the engine output buffer (``torch.from_numpy``); pass
``out`` to have the engine write straight into an existing tensor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .engine import Engine, Params, Session, StepResult


def as_numpy(t: torch.Tensor | None, name: str) -> np.ndarray | None:
    """Zero-copy NumPy view of a CPU float32 contiguous tensor."""
    if t is None:
        return None
    if t.device.type != "cpu":
        raise ValueError(f"{name}: tensor on {t.device}; skv-engine reads CPU memory only")
    if t.dtype != torch.float32:
        raise TypeError(f"{name}: need torch.float32, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name}: tensor is not contiguous (call .contiguous() first)")
    return t.detach().numpy()


def step(
    engine: Engine,
    session: Session,
    params: Params,
    q_ent: torch.Tensor | None,
    q_rel: torch.Tensor | None,
    q_mid: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    **kw: Any,
) -> tuple[torch.Tensor, StepResult]:
    """One token with torch inputs; returns (delta tensor (nl, d), the full StepResult)."""
    qm = as_numpy(q_mid, "q_mid")
    assert qm is not None
    on = as_numpy(out, "out") if out is not None else None
    res = engine.step(session, params, as_numpy(q_ent, "q_ent"), as_numpy(q_rel, "q_rel"), qm, out=on, **kw)
    delta = out if out is not None else torch.from_numpy(res.delta)
    return delta, res
