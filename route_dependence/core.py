"""Route statistics and matrix-free block Jacobians; no model downloads or devices."""

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


def compare_maps(p: Tensor, q: Tensor, log_scale_p: float = 0., log_scale_q: float = 0.) -> dict[str, Any]:
    r"""Compute delta=min_c ||P-cQ||_F/||P||_F and log(||P||/||Q||).

    Inputs can be exact matrices or shared-probe sketches. Optional log scales
    avoid underflow in products of small attention probabilities. Zero P is
    undefined; Q=0 with P nonzero gives delta=1 and no fitted scale.
    """
    p, q = p.double().flatten(), q.double().flatten()
    if not torch.isfinite(p).all() or not torch.isfinite(q).all():
        raise ValueError("Nonfinite route map")
    pn, qn = p.norm().item(), q.norm().item()
    if pn == 0:
        return {"delta": None, "log_norm_ratio": None, "c_sign": None, "log_abs_c": None, "status": "zero_p"}
    if qn == 0:
        return {"delta": 1., "log_norm_ratio": None, "c_sign": None, "log_abs_c": None, "status": "zero_q"}
    pu, qu = p / pn, q / qn
    cos = torch.dot(pu, qu).clamp(-1., 1.)
    delta = (pu - cos * qu).norm().item()
    lr = math.log(pn) - math.log(qn) + log_scale_p - log_scale_q
    cv = cos.item()
    return {"delta": delta, "log_norm_ratio": lr, "c_sign": 0 if cv == 0 else (1 if cv > 0 else -1),
            "log_abs_c": None if cv == 0 else math.log(abs(cv)) + lr, "status": "ok"}


def content_route(m0: Tensor, m1: Tensor, b0: Tensor, b1: Tensor,
                  k: int, j: int, i: int, shared: bool = False) -> tuple[Tensor, float]:
    r"""Return a scaled P_j=A_ij^(l+1) A_jk^l, with A=sum_h beta_h M_h.

    m: [H,D,D] column-action content maps; beta: [H,N,N]. No LayerNorm,
    MLP, residual, biases or routing derivatives enter this measure.
    """
    a, b = b0[:, j, k], b1[:, i, j]
    if shared:
        a, b = a.mean().expand_as(a), b.mean().expand_as(b)
    sa, sb = a.max(), b.max()
    if sa <= 0 or sb <= 0:
        return torch.zeros_like(m0[0]), 0.
    a_map = torch.einsum("h,hde->de", a / sa, m0)
    b_map = torch.einsum("h,hde->de", b / sb, m1)
    return b_map @ a_map, math.log(sa.item()) + math.log(sb.item())


def log_rho(b0: Tensor, b1: Tensor, k: int, j: int, jp: int, i: int) -> list[list[float | None]]:
    r"""Cross-head log rho_gh=log(beta1_gij beta0_hjk / beta1_gij' beta0_hj'k).

    These are depth-square coefficient ratios, not single-layer triangle ratios.
    An underflowed/zero coefficient is reported missing, never epsilon-clipped.
    """
    out = []
    for g in range(b1.shape[0]):
        row = []
        for h in range(b0.shape[0]):
            values = [b1[g, i, j], b0[h, j, k], b1[g, i, jp], b0[h, jp, k]]
            row.append(None if any(v <= 0 for v in values) else
                       sum(sign * math.log(v.item()) for sign, v in zip((1, 1, -1, -1), values)))
        out.append(row)
    return out


def route_coherence(routes: Tensor) -> float | None:
    r"""Compute ||sum_j J_j||_F / sum_j ||J_j||_F from matrices or shared probes."""
    routes = routes.double().flatten(1)
    denom = routes.norm(dim=1).sum().item()
    return None if denom == 0 else routes.sum(0).norm().item() / denom


def jvp(f: Callable[[Tensor], Tensor], x: Tensor, v: Tensor) -> Tensor:
    """Evaluate a probe JVP using reverse-over-reverse autograd, no weight gradients."""
    return torch.autograd.functional.jvp(f, x, v, create_graph=False, strict=False)[1].detach()


def probe_routes(f0: Callable[[Tensor], Tensor], f1: Callable[[Tensor], Tensor],
                 x0: Tensor, x1: Tensor, k: int, i: int, probes: Tensor,
                 residual: bool = True, output_width: int | None = None) -> dict[str, Tensor]:
    r"""Sketch J_j=Df1[i]/Dx1[j] Df0[j]/Dx0[k] with the same input probes.

    State tensors are [N,S], probes [P,D] with D<=S; zero-pad nuisance-state
    tangents at the source. Intermediate tangents keep all S components. Only
    output mean coordinates are projected when output_width is provided.
    Endpoint non-skip remainders include local processing. Strict interior
    j are the attention-edge routes used in the primary comparison.
    """
    if not 0 <= k < i < len(x0) or probes.shape[1] > x0.shape[1]:
        raise ValueError("Invalid endpoint/probe dimensions")
    width = x1.shape[1] if output_width is None else output_width
    per_probe, non_skip, skip0, skip1, totals = [], [], [], [], []
    for probe in probes:
        v = torch.zeros_like(x0); v[k, :len(probe)] = probe
        first = jvp(f0, x0, v)
        raw = []
        for j in range(k, i + 1):
            mid = torch.zeros_like(x1); mid[j] = first[j]
            raw.append(jvp(f1, x1, mid)[i, :width])
        per_probe.append(torch.stack(raw))
        skip0.append(jvp(f1, x1, v)[i, :width] if residual else torch.zeros(width, device=x0.device, dtype=x0.dtype))
        skip1.append(first[i, :width] if residual else torch.zeros(width, device=x0.device, dtype=x0.dtype))
        parts = torch.stack(raw).clone()
        parts[0] -= skip0[-1]
        parts[-1] -= skip1[-1]
        non_skip.append(parts)
        totals.append(jvp(f1, x1, first)[i, :width])
    raw_all = torch.stack(per_probe, dim=1)  # [middle,P,output]
    return {"interior": raw_all[1:-1], "all": raw_all, "attention": torch.stack(non_skip, dim=1),
            "skip_first": torch.stack(skip0), "skip_second": torch.stack(skip1), "total": torch.stack(totals)}


def induction_scores(beta: Tensor, ids: Tensor) -> dict[str, Any]:
    r"""Descriptive previous-token and prefix-match attention on held-out text.

    Eligible sources satisfy j<i and token[j-1]=token[i]. This is a selection
    heuristic for candidate pairs, not causal evidence of an induction circuit.
    """
    h, n, _ = beta.shape
    prev = beta[:, torch.arange(1, n), torch.arange(n-1)].mean(-1)
    scores = torch.zeros(h, device=beta.device, dtype=beta.dtype)
    eligible = 0
    for i in range(2, n):
        sources = torch.arange(1, i, device=ids.device)
        sources = sources[ids[sources-1] == ids[i]]
        if len(sources):
            eligible += 1
            scores += beta[:, i, sources].sum(-1)
    return {"previous_token": prev.detach().cpu().tolist(),
            "prefix_match": (scores / eligible).detach().cpu().tolist() if eligible else [None]*h,
            "eligible_queries": eligible}
