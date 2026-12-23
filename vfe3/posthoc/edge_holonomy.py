r"""Triangle holonomy of edge-dependent content links on a trained checkpoint (hypothesis H8).

With ``content_link_edges`` every edge :math:`j \to i` of a layer carries the reference link
:math:`G_{ij} = g_iFE_{ij}`, :math:`F = e^{L}` (:mod:`vfe3.model.edge_links`). On a strict triangle
:math:`k < j < i` the holonomy closed by the inverse of its long edge is

.. math::
    \mathcal H_{ijk} = G_{ik}^{-1}G_{ij}G_{jk} = E_{ik}^{-1}E_{ij}\,g_j\,F\,E_{jk},

in which :math:`F^{-1}` and :math:`g_i` cancel exactly, and conjugation by :math:`E_{jk}` separates the edge
factors from the shared link,

.. math::
    E_{jk}\,\mathcal H_{ijk}\,E_{jk}^{-1} = Q_{ijk}F,\qquad Q_{ijk} = E_{jk}E_{ik}^{-1}E_{ij}\,g_j .

The edge loop :math:`Q_{ijk}` is a product of edge factors alone. In the pure-gauge mode
:math:`E_{ab} = g_b^{-1}` and :math:`Q_{ijk} = g_k^{-1}g_kg_j^{-1}g_j = I`, so every triangle has the holonomy
class of :math:`e^{L}`, the class of the shared-generator model (edge_latent_links, Proposition
``prop:edge_holonomy``). In the curved mode

.. math::
    Q_{ijk} = e^{c_{jk}A_jB_k^\top}e^{-c_{ik}A_iB_k^\top}e^{c_{ij}A_iB_j^\top}
            = I + A_i(B_j - B_k)^\top + A_jB_k^\top + O(\lVert B\rVert^2)

(:math:`c = 1` without ``content_link_edge_max_norm``), which is the first-order coefficient of that
proposition's Eq. ``holonomy_trace``. :math:`Q_{ijk} = I` is therefore sufficient for the triangle to lie in the
class of :math:`e^{L}`; it is not necessary. No statistic here inverts :math:`F`: for trained generators
:math:`e^{-L}` reaches norms near :math:`e^{123}` (supplement, ``supp:holonomy_numerics``), beyond float64.

Per sampled triangle, with :math:`D = Q_{ijk} - I` (:data:`STATISTICS`):

==================  ===============================================================================================
``edge_loop_defect``  :math:`\lVert D\rVert_F`, the Frobenius defect :math:`(2\Psi(Q))^{1/2}` of the edge loop. Zero
                      exactly on the pure-gauge control and on the shared-generator model. It reads edge factors
                      only and, as the manuscript's :math:`\Psi`, is invariant under a common reference change by a
                      multiple of an orthogonal matrix and not under a general one (``prop:lie_blind``).
``class_defect``      :math:`\lVert DF\rVert_F/\lVert F\rVert_F = \lVert Q F - F\rVert_F/\lVert F\rVert_F`: the
                      displacement of the class representative :math:`QF` from :math:`F`, which discounts edge
                      loops in directions the shared link does not transmit.
``trace_defect``      :math:`\operatorname{tr}(DF)/\lVert F\rVert_F = (\operatorname{tr}\mathcal H_{ijk} -
                      \operatorname{tr}e^{L})/\lVert F\rVert_F`, signed. A class function: zero on every holonomy in
                      the class of :math:`e^{L}`, and blind to unipotent departures.
``logdet_defect``     :math:`\log|\det Q| = \log|\det\mathcal H_{ijk}| - \operatorname{tr}L`, signed; in the curved
                      mode :math:`c_{jk}\operatorname{tr}(B_k^\top A_j) - c_{ik}\operatorname{tr}(B_k^\top A_i)
                      + c_{ij}\operatorname{tr}(B_j^\top A_i)`. A class function.
``edge_part_norm``    the mean of :math:`\lVert E_{ab} - I\rVert_F` over the three edges, the size of the links
                      the triangle is built from (nonzero on the control).
``exponent_norm``     the mean over the three edges of :math:`n_{ab} = \max(\lVert A_aB_b^\top\rVert_F,
                      \lVert B_b^\top A_a\rVert_F)`, the norm that ``content_link_edge_max_norm`` bounds. In the
                      curved mode it is taken before the cap, so it shows how far the factors reach past it; in
                      the pure-gauge mode it is that of the sender factors the forward used, which the context
                      has already capped.
==================  ===============================================================================================

Each layer row also carries ``capped_fraction``, the share of the sampled triangles' edges with
:math:`n_{ab} > \rho`, on which the cap acts (:math:`c_{ab} < 1`). It is reported for the curved mode under a cap
and is None otherwise: without a cap no edge is scaled, and the pure-gauge context keeps only capped factors, from
which the cap's action cannot be read.

Triangles are drawn with probability proportional to the head-mean two-step path weight
:math:`\bar\beta_{ij}\bar\beta_{jk}` among the strict triangles whose three edges are routed, so the summaries
are path-weighted, as the training-time routing diagnostic is. The factors are the ones the model's forward
built on the evaluation windows (:func:`capture_edge_links`), cast to float64, and every matrix function is
evaluated in float64. ``edge_sender_map`` is initialized at zero, so every statistic is exactly zero at step 0
and its value on a trained checkpoint is its growth over training.

:func:`evaluate_edge_holonomy` summarizes a model on a loader; :func:`run_checkpoint_edge_holonomy` loads a
trained checkpoint and its cached evaluation stream and writes the report.
"""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple, Union

import torch

from vfe3.model import edge_links
from vfe3.posthoc.head_routing import _shadow
from vfe3.posthoc.interventions import NotApplicable

STATISTICS: Tuple[str, ...] = ("edge_loop_defect", "class_defect", "trace_defect", "logdet_defect", "edge_part_norm",
                               "exponent_norm")
QUANTILES: Tuple[float, ...] = (0.1, 0.5, 0.9)
DEFAULT_TRIANGLES: int = 256               # sampled triangles per sequence and layer
DEFAULT_WINDOWS:   int = 64                # evenly spaced evaluation windows

DEFINITIONS: Dict[str, str] = {
    "edge_loop": "Q_ijk = E_jk E_ik^-1 E_ij g_j for k < j < i; the triangle holonomy G_ik^-1 G_ij G_jk is "
                 "conjugate by E_jk to Q_ijk e^L, and Q_ijk = I in the pure-gauge mode",
    "edge_loop_defect": "||Q_ijk - I||_F",
    "class_defect": "||(Q_ijk - I) e^L||_F / ||e^L||_F",
    "trace_defect": "tr((Q_ijk - I) e^L) / ||e^L||_F = (tr H_ijk - tr e^L) / ||e^L||_F, signed",
    "logdet_defect": "log|det Q_ijk| = log|det H_ijk| - tr L, signed",
    "edge_part_norm": "mean of ||E_ab - I||_F over the edges jk, ik, ij",
    "exponent_norm": "mean over the edges jk, ik, ij of n_ab = max(||A_a B_b^T||_F, ||B_b^T A_a||_F), the norm "
                     "content_link_edge_max_norm bounds; before the cap in the curved mode, and of the capped "
                     "sender factors the forward used in the pure-gauge mode",
    "capped_fraction": "share of the sampled triangles' edges with n_ab above the cap (c_ab < 1); null without a "
                       "cap and in the pure-gauge mode, whose context keeps only capped factors",
    "sampling": "strict triangles with all three edges routed, drawn in proportion to the head-mean path "
                "weight beta_ij beta_jk",
    "summary": "mean, root mean square and quantiles over the finite sampled values; max is the largest "
               "absolute value",
}


# ----------------------------------------------------------------------------------------------
# The edge factors of a triangle
# ----------------------------------------------------------------------------------------------

class TriangleFactors(NamedTuple):
    r"""The edge factors of ``T`` triangles :math:`(i, j, k)`, float64."""

    E_jk:      torch.Tensor            # (T, K, K) E_jk
    E_ik_inv:  torch.Tensor            # (T, K, K) E_ik^{-1}
    E_ij:      torch.Tensor            # (T, K, K) E_ij
    g_j:       torch.Tensor            # (T, K, K) g_j (the identity in the curved mode)
    part_norm: torch.Tensor            # (T,) mean of ||E_ab - I||_F over the edges jk, ik, ij
    exponent_norm: torch.Tensor        # (T,) mean of n_ab over those edges (curved: before the cap)
    capped:    torch.Tensor            # (T,) share of those edges the curved cap scales (zero otherwise)


def lowrank_exponential(
    A:    torch.Tensor,                # (..., K, r)
    B:    torch.Tensor,                # (..., K, r)
    sign: float = 1.0,
) -> torch.Tensor:                     # (..., K, K)
    r""":math:`\exp(\pm AB^\top) = I \pm A\,\varphi_1(\pm B^\top A)\,B^\top`, exact for every rank (``lem:lie_lowrank``)."""
    Bt = B.transpose(-1, -2)                                                 # (..., r, K)
    eye = torch.eye(A.shape[-2], dtype=A.dtype, device=A.device)
    return eye + sign * (A @ edge_links.phi1(sign * (Bt @ A)) @ Bt)


def _edge(
    mode:     str,
    A:        torch.Tensor,            # (N, K, r) receiver factors, or the shared (K, r) basis
    B:        torch.Tensor,            # (N, K, r) sender factors
    a:        torch.Tensor,            # (T,) receivers
    b:        torch.Tensor,            # (T,) senders
    max_norm: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r""":math:`E_{ab}` and its inverse in closed form ``(T, K, K)``, then :math:`n_{ab}` and the capped mark ``(T,)``.

    Curved: :math:`E_{ab} = \exp(c_{ab}A_aB_b^\top)` with the cap's scale :math:`c_{ab} = \min(1, \rho/n_{ab})`,
    :math:`n_{ab} = \max(\lVert A_aB_b^\top\rVert_F, \lVert B_b^\top A_a\rVert_F)`, of
    :func:`vfe3.model.edge_links.exponent_scale`; the edge is capped where :math:`n_{ab} > \rho`, the condition of
    that function, and :math:`n_{ab}` is returned before the cap. Pure gauge: :math:`E_{ab} = \exp(-AB_b^\top) =
    g_b^{-1}`, the cap already applied to the sender factors of the context, so no edge is marked.
    """
    Bb = B[b]                                                                # (T, K, r)
    Aa = A.expand(Bb.shape[0], *A.shape) if mode == "pure_gauge" else A[a]   # (T, K, r)
    inner = (Bb.transpose(-1, -2) @ Aa).square().sum(dim=(-2, -1))           # (T,) ||B_b^T A_a||_F^2
    outer = ((Aa.transpose(-1, -2) @ Aa) * (Bb.transpose(-1, -2) @ Bb)).sum(dim=(-2, -1)).clamp_min(0.0)   # ||A_a B_b^T||_F^2
    sq = torch.maximum(inner, outer)                                         # (T,) n_ab^2
    capped = torch.zeros_like(sq, dtype=torch.bool)
    if mode == "pure_gauge":
        return lowrank_exponential(Aa, Bb, -1.0), lowrank_exponential(Aa, Bb, 1.0), sq.sqrt(), capped
    if max_norm is not None:
        capped = sq > float(max_norm) * float(max_norm)
        Aa = edge_links.exponent_scale(sq, float(max_norm))[:, None, None] * Aa
    return lowrank_exponential(Aa, Bb, 1.0), lowrank_exponential(Aa, Bb, -1.0), sq.sqrt(), capped


def triangle_factors(
    mode: str,                         # "lowrank" or "pure_gauge"
    A:    torch.Tensor,                # (N, K, r) receiver factors (lowrank), or the shared (K, r) basis
    B:    torch.Tensor,                # (N, K, r) sender factors (pure gauge: already capped)
    i:    torch.Tensor,                # (T,) receivers
    j:    torch.Tensor,                # (T,) middle tokens
    k:    torch.Tensor,                # (T,) origins

    *,
    max_norm: Optional[float] = None,  # curved exponent cap rho (content_link_edge_max_norm)
) -> TriangleFactors:
    r"""The factors :math:`E_{jk}`, :math:`E_{ik}^{-1}`, :math:`E_{ij}` and :math:`g_j` of each triangle, in float64."""
    if mode not in ("lowrank", "pure_gauge"):
        raise ValueError(f"mode must be 'lowrank' or 'pure_gauge', got {mode!r}")
    A, B = A.to(torch.float64), B.to(torch.float64)
    E_jk, _, n_jk, c_jk = _edge(mode, A, B, j, k, max_norm)
    E_ik, E_ik_inv, n_ik, c_ik = _edge(mode, A, B, i, k, max_norm)
    E_ij, E_ij_inv, n_ij, c_ij = _edge(mode, A, B, i, j, max_norm)
    eye = torch.eye(B.shape[-2], dtype=torch.float64, device=B.device)
    g_j = E_ij_inv if mode == "pure_gauge" else eye.expand_as(E_ij)          # pure gauge: E_ij^{-1} = g_j
    part = sum(torch.linalg.matrix_norm(E - eye) for E in (E_jk, E_ik, E_ij)) / 3.0
    exponent = (n_jk + n_ik + n_ij) / 3.0                                    # (T,)
    capped = sum(c.to(torch.float64) for c in (c_jk, c_ik, c_ij)) / 3.0      # (T,)
    return TriangleFactors(E_jk, E_ik_inv, E_ij, g_j, part, exponent, capped)


def edge_loop(factors: TriangleFactors) -> torch.Tensor:                     # (T, K, K)
    r""":math:`Q_{ijk} = E_{jk}E_{ik}^{-1}E_{ij}\,g_j`."""
    return factors.E_jk @ factors.E_ik_inv @ factors.E_ij @ factors.g_j


def triangle_holonomy(
    factors: TriangleFactors,
    F:       torch.Tensor,             # (K, K) e^{L}
) -> torch.Tensor:                     # (T, K, K)
    r""":math:`\mathcal H_{ijk} = G_{ik}^{-1}G_{ij}G_{jk} = E_{ik}^{-1}E_{ij}\,g_j\,F\,E_{jk}`, with no inverse of :math:`F`."""
    return factors.E_ik_inv @ factors.E_ij @ factors.g_j @ F.to(torch.float64) @ factors.E_jk


def triangle_statistics(
    Q: torch.Tensor,                   # (T, K, K) edge loops
    F: torch.Tensor,                   # (K, K) e^{L}
) -> Dict[str, torch.Tensor]:          # (T,) each
    r"""The four defects of each edge loop (module docstring); ``edge_part_norm`` and ``exponent_norm`` come from the factors."""
    Q = Q.to(torch.float64)
    F = F.to(torch.float64)
    D = Q - torch.eye(Q.shape[-1], dtype=torch.float64, device=Q.device)     # (T, K, K)
    DF = D @ F
    norm = torch.linalg.matrix_norm(F)
    return {
        "edge_loop_defect": torch.linalg.matrix_norm(D),
        "class_defect": torch.linalg.matrix_norm(DF) / norm,
        "trace_defect": DF.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / norm,
        "logdet_defect": torch.linalg.slogdet(Q).logabsdet,
    }


# ----------------------------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------------------------

def sample_triangles(
    beta_bar:  torch.Tensor,           # (N, N) head-mean routing weights
    mask:      torch.Tensor,           # (N, N) bool, edge routed in some head
    n:         int,
    generator: torch.Generator,        # a CPU generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:   # (n,) each on the CPU, or empty
    r"""Strict triangles :math:`k < j < i` with probability proportional to :math:`\bar\beta_{ij}\bar\beta_{jk}`.

    Only triangles whose three edges :math:`ij`, :math:`jk` and :math:`ik` are routed are drawn (the model forms
    no link on an unrouted pair). Sampled with replacement in two steps, :math:`(i, j)` in proportion to
    :math:`\bar\beta_{ij}\sum_k\bar\beta_{jk}\mathbb 1_{ik}` and then :math:`k` in proportion to
    :math:`\bar\beta_{jk}\mathbb 1_{ik}`, so no :math:`N^3` tensor is formed. Returns three empty vectors when
    the sequence has no such triangle.
    """
    N = int(beta_bar.shape[-1])
    weights = beta_bar.detach().to("cpu", torch.float64)
    strict = torch.ones(N, N, dtype=torch.bool).tril(-1)
    edge = mask.detach().to("cpu") & strict & (weights > 0.0)                # (N, N) routed strict edges
    m = torch.where(edge, weights, torch.zeros((), dtype=torch.float64))
    routed = edge.to(torch.float64)
    pair = m * (m @ routed.T).T                                              # (i, j): m_ij sum_k m_jk 1_ik
    total = float(pair.sum())
    empty = torch.zeros(0, dtype=torch.long)
    if n <= 0 or not total > 0.0:
        return empty, empty, empty
    flat = torch.multinomial(pair.reshape(-1) / total, int(n), replacement=True, generator=generator)
    i, j = flat // N, flat % N
    onward = m[j] * routed[i]                                                # (n, N): m_jk 1_ik
    k = torch.multinomial(onward / onward.sum(dim=-1, keepdim=True), 1, generator=generator)[:, 0]
    return i, j, k


# ----------------------------------------------------------------------------------------------
# Capturing the links of a forward pass
# ----------------------------------------------------------------------------------------------

class LayerLinks(NamedTuple):
    r"""What one layer's forward built, detached and in float64; ``S`` sequences of ``N`` tokens."""

    mode:     str
    A:        torch.Tensor             # (S, N, K, r) receiver factors (lowrank), or the shared (K, r) basis
    B:        torch.Tensor             # (S, N, K, r) sender factors (pure gauge: capped)
    F:        torch.Tensor             # (K, K) e^{L}
    beta_bar: torch.Tensor             # (S, N, N) head-mean routing weights
    mask:     torch.Tensor             # (S, N, N) bool, routed in some head
    max_norm: Optional[float]          # exponent cap rho, or None


def edge_link_operators(model: torch.nn.Module) -> Tuple[Any, ...]:
    r"""The per-layer operators of ``model``, refused unless every layer carries its own edge links."""
    operators = tuple(getattr(model, "relational_operators_by_layer", None) or ())
    if not operators or any(op is None for op in operators):
        raise NotApplicable("the model has no relational operators on every layer")
    for op in operators:
        if getattr(op, "content_link_edges", "off") == "off":
            raise NotApplicable("content_link_edges='off': every link is the shared e^L, whose triangle holonomy "
                                "is conjugate to e^L on every triangle, so there is no edge loop to measure")
    if len({id(op) for op in operators}) != len(operators):
        raise NotApplicable("layers share their relational operators, so a captured edge context cannot be "
                            "assigned to one layer")
    return operators


@torch.no_grad()
def _layer_links(ctx: edge_links.EdgeContext, beta: torch.Tensor) -> LayerLinks:
    f64 = torch.float64
    N, K, r = ctx.B.shape[-3:]
    B = ctx.B.detach().to(f64).reshape(-1, N, K, r)                          # (S, N, K, r)
    A = ctx.A.detach().to(f64)
    if A.dim() > 2:
        A = A.reshape(-1, N, K, r)                                           # (S, N, K, r)
    S = B.shape[0]
    beta_bar = beta.detach().to(f64).mean(dim=-3).reshape(-1, N, N).expand(S, N, N)   # (S, N, N)
    mask = ctx.mask.detach().reshape(-1, N, N).expand(S, N, N)
    return LayerLinks(ctx.mode, A, B, ctx.F.detach().to(f64), beta_bar, mask, ctx.max_norm)


@contextmanager
def capture_edge_links(model: torch.nn.Module) -> Iterator[Dict[int, LayerLinks]]:
    r"""Record, per layer, the edge factors and routing weights of the forward passes run inside the block.

    Each layer's ``edge_context`` is shadowed by a wrapper that calls the original, stores a
    :class:`LayerLinks` under the layer index and returns the context unchanged, so the forward is the trained
    model's. A layer that builds its context more than once in a forward (a precision retry) keeps the last one.
    The shadows are removed on exit. Raises :class:`~vfe3.posthoc.interventions.NotApplicable` for a model
    without edge links.
    """
    operators = edge_link_operators(model)
    records: Dict[int, LayerLinks] = {}

    def wrapped(original: Callable[..., Any], layer: int) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            ctx = original(*args, **kwargs)
            beta = args[1] if len(args) > 1 else kwargs["beta"]
            records[layer] = _layer_links(ctx, beta)
            return ctx

        return call

    with ExitStack() as stack:
        for layer, op in enumerate(operators):
            stack.enter_context(_shadow(op, "edge_context", wrapped(op.edge_context, layer)))
        yield records


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------

def _summary(values: torch.Tensor) -> Dict[str, float]:
    r"""Mean, root mean square, quantiles and largest absolute value of the finite entries of ``values``."""
    finite = values[torch.isfinite(values)].to(torch.float64)
    names = [f"q{int(round(q * 100))}" for q in QUANTILES]
    if not finite.numel():
        return {key: float("nan") for key in ("mean", "rms", *names, "max")}
    quantiles = torch.quantile(finite, torch.tensor(QUANTILES, dtype=torch.float64))
    return {"mean": float(finite.mean()), "rms": float(finite.square().mean().sqrt()),
            **{name: float(q) for name, q in zip(names, quantiles)}, "max": float(finite.abs().max())}


def evaluate_edge_holonomy(
    model:  torch.nn.Module,
    loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],

    *,
    n_triangles: int = DEFAULT_TRIANGLES,
    seed:        int = 0,
    device:      Optional[torch.device] = None,
    log:         Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    r"""Summaries of the edge-loop statistics per layer over the batches of ``loader``.

    Every batch is scored by :func:`vfe3.train.evaluate` (the corpus protocol), and after it each layer's
    captured links give ``n_triangles`` sampled triangles per sequence. ``layers`` holds one row per layer with
    the counts, :math:`\lVert e^{L}\rVert_F`, :math:`\operatorname{tr}e^{L}`, ``capped_fraction`` (module
    docstring), and a summary of each of :data:`STATISTICS`. ``ce`` is the cross-entropy over the same batches.
    """
    from vfe3.cpu_linalg import batched_cpu_lu_guard
    from vfe3.train import evaluate as train_evaluate

    resolved = next(model.parameters()).device if device is None else device
    operators = edge_link_operators(model)
    n_layers = len(operators)
    generator = torch.Generator().manual_seed(int(seed))
    values: List[Dict[str, List[torch.Tensor]]] = [{name: [] for name in STATISTICS} for _ in range(n_layers)]
    sequences, without = [0] * n_layers, [0] * n_layers
    capped: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]         # per triangle, the share of capped edges
    cap_read = [False] * n_layers                                            # curved mode under a cap
    link: List[Dict[str, float]] = [{} for _ in range(n_layers)]
    nats, targets = 0.0, 0
    started = time.perf_counter()
    was_training = model.training
    model.eval()
    try:
        with capture_edge_links(model) as records:
            for batch in loader:
                records.clear()
                with (torch.random.fork_rng(devices=[resolved] if resolved.type == "cuda" else []),
                      batched_cpu_lu_guard()):
                    metrics = train_evaluate(model, [batch], device=resolved)
                scored = int(metrics["scored_targets"])
                targets += scored
                nats += float(metrics["ce"]) * scored if scored else 0.0
                if sorted(records) != list(range(n_layers)):
                    raise RuntimeError(f"edge contexts were captured for layers {sorted(records)} of {n_layers}")
                for layer in range(n_layers):
                    links = records[layer]
                    link[layer] = {"link_fro_norm": float(torch.linalg.matrix_norm(links.F)),
                                   "link_trace": float(links.F.diagonal().sum())}
                    cap_read[layer] = links.mode == "lowrank" and links.max_norm is not None
                    for s in range(links.B.shape[0]):
                        sequences[layer] += 1
                        i, j, k = sample_triangles(links.beta_bar[s], links.mask[s], n_triangles, generator)
                        if not i.numel():
                            without[layer] += 1
                            continue
                        where = links.B.device
                        factors = triangle_factors(
                            links.mode, links.A[s] if links.A.dim() > 2 else links.A, links.B[s],
                            i.to(where), j.to(where), k.to(where), max_norm=links.max_norm)
                        stats = triangle_statistics(edge_loop(factors), links.F)   # (T,) each
                        stats["edge_part_norm"] = factors.part_norm
                        stats["exponent_norm"] = factors.exponent_norm
                        for name in STATISTICS:
                            values[layer][name].append(stats[name].cpu())
                        capped[layer].append(factors.capped.cpu())
    finally:
        if was_training:
            model.train()

    rows: List[Dict[str, Any]] = []
    for layer in range(n_layers):
        columns = {name: (torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64))
                   for name, parts in values[layer].items()}
        finite = torch.stack([torch.isfinite(c) for c in columns.values()]).all(dim=0)   # (T,)
        fraction = float(torch.cat(capped[layer]).mean()) if cap_read[layer] and capped[layer] else None
        row: Dict[str, Any] = {"layer": layer, "n_sequences": sequences[layer],
                               "sequences_without_triangles": without[layer],
                               "n_triangles": int(finite.numel()), "n_nonfinite": int((~finite).sum()),
                               "capped_fraction": fraction,
                               **link[layer], **{name: _summary(columns[name]) for name in STATISTICS}}
        rows.append(row)
        if log is not None:
            loop, part = row["edge_loop_defect"], row["edge_part_norm"]
            trace, logdet, exponent = row["trace_defect"], row["logdet_defect"], row["exponent_norm"]
            log(f"[h8] layer {layer}: edge-loop defect q50 {loop['q50']:.4e} q90 {loop['q90']:.4e} "
                f"max {loop['max']:.4e} | class defect q50 {row['class_defect']['q50']:.4e} | "
                f"edge part q50 {part['q50']:.4e} | {row['n_triangles']} triangles")
            log(f"[h8] layer {layer}: trace defect rms {trace['rms']:.4e} max {trace['max']:.4e} | "
                f"logdet defect rms {logdet['rms']:.4e} max {logdet['max']:.4e} | "
                f"exponent norm q50 {exponent['q50']:.4e} q90 {exponent['q90']:.4e} | "
                f"capped edges {'n/a' if fraction is None else format(fraction, '.1%')} | "
                f"{row['n_nonfinite']} non-finite")
    first = operators[0]
    return {
        "mode": str(first.content_link_edges),
        "max_norm": getattr(first, "content_link_edge_max_norm", None),
        "rank": int(first.content_link_edge_rank),
        "latent": bool(getattr(first, "content_link_latent", False)),
        "n_layers": n_layers,
        "n_triangles_per_sequence": int(n_triangles),
        "seed": int(seed),
        "ce": nats / targets if targets else None,
        "scored_targets": targets,
        "layers": rows,
        "definitions": dict(DEFINITIONS),
        "device": str(resolved),
        "seconds": float(time.perf_counter() - started),
    }


def run_checkpoint_edge_holonomy(
    run_dir:     Union[str, Path],
    split:       str = "validation",
    max_seq_len: Optional[int] = None,
    eval_stride: Optional[int] = None,
    device:      str = "cpu",

    *,
    checkpoint:  Optional[str] = None,
    n_triangles: int = DEFAULT_TRIANGLES,
    seed:        int = 0,
    precision:   str = "run",
    batch_size:  Optional[int] = None,
    max_windows: Optional[int] = DEFAULT_WINDOWS,
    out_path:    Optional[Union[str, Path]] = None,
    save:        bool = True,
    allow_stream_mismatch: bool = False,
    drop_unknown_config_fields: bool = True,
    cache_dir:   Optional[Union[str, Path]] = None,
    log:         Callable[[str], None] = print,
) -> Dict[str, Any]:
    r"""Load a trained checkpoint and its cached evaluation stream, and measure its edge loops.

    Windows are the evaluation windows of the run's protocol (or ``max_seq_len``/``eval_stride``) without the
    padded final one, of which ``max_windows`` are taken evenly spaced when given. Writes the report as JSON to
    ``out_path`` (default ``run_dir/edge_holonomy_<split>.json``) when ``save``. Raises
    :class:`~vfe3.posthoc.interventions.NotApplicable` for a run without edge links.
    """
    from torch.utils.data import DataLoader, Subset

    from vfe3.checkpoint_average import _write_json
    from vfe3.frame_interventions import _resolve_checkpoint_name
    from vfe3.posthoc import evaluate as ev
    from vfe3.posthoc import streams as st
    from vfe3.protocol_rescore import check_protocol, protocol_context

    if split not in ("validation", "test"):
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    run_path = Path(run_dir)
    ckpt_name = _resolve_checkpoint_name(run_path, checkpoint)
    info = st.load_run_info(run_path, ckpt_name, drop_unknown_config_fields=drop_unknown_config_fields)
    if getattr(info.cfg, "content_link_edges", "off") == "off":             # before the checkpoint is loaded
        raise NotApplicable("content_link_edges='off': every link is the shared e^L, whose triangle holonomy is "
                            "conjugate to e^L on every triangle, so there is no edge loop to measure")
    trained_N, trained_s = int(info.seq_len), int(info.eval_stride)
    N = trained_N if max_seq_len is None else int(max_seq_len)
    s = trained_s if eval_stride is None else int(eval_stride)
    check_protocol(N, s)
    if N > trained_N and getattr(info.cfg, "pos_phi", "none") == "learned":
        raise ValueError(f"{run_path.name}: max_seq_len {N} exceeds the {trained_N} positions of its learned "
                         "positional frame table")

    started = time.perf_counter()
    resolved_device = ev.resolve_device(device)
    loaded = ev.load_model(run_path, ckpt_name, device=resolved_device, precision=precision,
                           drop_unknown_config_fields=drop_unknown_config_fields)
    try:
        bs = int(batch_size or info.cfg.batch_size)
        tokens, stream_record = st.resolve_stream(
            info, split, cache_dir=Path(cache_dir) if cache_dir is not None else None,
            allow_mismatch=allow_stream_mismatch)
        dataset = st.eval_windows(tokens, N, s)
        usable = len(dataset) - 1 if len(dataset) > 1 else len(dataset)     # the final window is padded
        indices = [int(index) for index in st.evenly_spaced(usable, max_windows)]
        loader = DataLoader(Subset(dataset, indices), batch_size=bs, shuffle=False, drop_last=False)
        log(f"[h8] {run_path.name}: {len(indices)} of {len(dataset)} windows, {n_triangles} triangles per "
            f"sequence and layer, batch {bs}, device {resolved_device}")
        report = evaluate_edge_holonomy(loaded.model, loader, n_triangles=n_triangles, seed=seed,
                                        device=resolved_device, log=log)
    finally:
        del loaded
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

    report.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_path),
        "run": run_path.name,
        "checkpoint": ckpt_name,
        "split": split,
        "precision": precision,
        "batch_size": bs,
        "embed_dim": int(info.cfg.embed_dim),
        "protocol": {"seq_len": N, "eval_stride": s, **protocol_context(N, s), "max_windows": max_windows,
                     "n_windows": len(dataset), "n_scored_windows": len(indices)},
        "trained_protocol": {"seq_len": trained_N, "eval_stride": trained_s},
        "stream": {key: stream_record.get(key) for key in (
            "dataset", "format", "status", "file_sha256", "content_sha256", "n_tokens",
            "tokenizer_provenance_status")},
        "dropped_config_fields": dict(info.dropped_config_fields),
        "seconds": float(time.perf_counter() - started),
    })
    if save:
        dest = Path(out_path) if out_path is not None else run_path / f"edge_holonomy_{split}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_json(dest, report)
        report["out_path"] = str(dest)
        log(f"[h8] wrote {dest}")
    return report
