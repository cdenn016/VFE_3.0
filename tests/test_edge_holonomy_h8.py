r"""Triangle holonomy of edge-dependent links (:mod:`vfe3.posthoc.edge_holonomy`) on tiny CPU inputs, in float64.

The pure functions are checked at K=4, rank 2 and five or six tokens against links formed independently with
``torch.linalg.matrix_exp`` and against the model's own dense oracle
:func:`vfe3.model.edge_links.edge_link_matrices`. The model tests use vocabulary 24, K=4, two heads of dimension
2, two layers and 8-token windows.
"""

from __future__ import annotations

from tests.profiles import test_config

import json
import warnings
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest
import torch
from torch.utils.data import DataLoader

from vfe3.config import VFE3Config
from vfe3.data.datasets import TokenWindows, cache_path
from vfe3.model import edge_links
from vfe3.model.model import VFEModel
from vfe3.posthoc import edge_holonomy as eh
from vfe3.posthoc.head_routing import _shadow
from vfe3.posthoc.interventions import NotApplicable
from vfe3.posthoc.streams import token_content_sha256

V = 24
N = 8
K = 4
R = 2
MODES = ("lowrank", "pure_gauge")


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------

def _factors(mode: str, *, n: int = 5, scale: float = 0.6, seed: int = 0) -> Tuple[torch.Tensor, ...]:
    r"""Random factors: ``A`` ``(n, K, R)`` (lowrank) or the shared ``(K, R)``, ``B`` ``(n, K, R)``, and ``F = e^L``."""
    g = torch.Generator().manual_seed(seed)
    B = scale * torch.randn(n, K, R, generator=g, dtype=torch.float64)
    shape = (n, K, R) if mode == "lowrank" else (K, R)
    A = scale * torch.randn(*shape, generator=g, dtype=torch.float64)
    F = torch.linalg.matrix_exp(0.5 * torch.randn(K, K, generator=g, dtype=torch.float64))
    return A, B, F


def _strict_triples(n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    triples = [(i, j, k) for i in range(n) for j in range(i) for k in range(j)]
    i, j, k = (torch.tensor(column) for column in zip(*triples))
    return i, j, k


def _brute_links(mode: str, A: torch.Tensor, B: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    r"""Every :math:`G_{ab} = g_aFE_{ab}` ``(n, n, K, K)`` by ``matrix_exp`` of the full K x K exponents."""
    n = B.shape[0]
    G = torch.empty(n, n, K, K, dtype=torch.float64)
    for a in range(n):
        for b in range(n):
            if mode == "lowrank":
                G[a, b] = F @ torch.linalg.matrix_exp(A[a] @ B[b].T)
            else:
                G[a, b] = (torch.linalg.matrix_exp(A @ B[a].T) @ F @ torch.linalg.matrix_exp(-(A @ B[b].T)))
    return G


def _loop(G: torch.Tensor, i: torch.Tensor, j: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    r""":math:`G_{ik}^{-1}G_{ij}G_{jk}` ``(T, K, K)`` by a linear solve."""
    return torch.linalg.solve(G[i, k], G[i, j] @ G[j, k])


def _cfg(**over: Any) -> VFE3Config:
    values: Dict[str, Any] = dict(vocab_size=V, embed_dim=K, n_heads=2, max_seq_len=N, eval_stride=4,
                                  n_layers=2, batch_size=2, attention_mode="projected_predictive",
                                  block_mlp_expansion=2, content_link_chart="exponential",
                                  content_link_edge_rank=R)
    values.update(over)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return test_config(**values)


def _model(cfg: VFE3Config, *, seed: int = 0, edge_scale: float = 0.5) -> VFEModel:
    r"""A tiny float64 model moved off its initialization; the edge maps are scaled by ``edge_scale``."""
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VFEModel(cfg).eval()
    with torch.no_grad():
        model.prior_bank.mu_embed.normal_(0.0, 1.0)
        model.prior_bank.sigma_log_embed.normal_(0.0, 1.0).mul_(0.5)
        model.prior_bank.phi_embed.normal_(0.0, 1.0).mul_(0.3)
        model.pos_phi_free.normal_(0.0, 1.0).mul_(0.3)
        for op in model.relational_operators_by_layer:
            for p in op.parameters():
                p.add_(0.3 * torch.randn_like(p))
            for p in op.edge_parameters():
                p.mul_(edge_scale)
    return model.to(torch.float64)


def _tokens(seed: int = 1) -> torch.Tensor:
    return torch.randint(0, V, (2, N), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def _logits(model: VFEModel, tokens: torch.Tensor) -> torch.Tensor:
    out = model(tokens)
    return out[0] if isinstance(out, tuple) else out


def _windows(n_tokens: int = 40, seed: int = 3) -> TokenWindows:
    stream = torch.randint(0, V, (n_tokens,), generator=torch.Generator().manual_seed(seed))
    return TokenWindows(stream, N, stride=4, pad_final=True)


def _causal_weights(n: int, seed: int = 0) -> torch.Tensor:
    logits = torch.randn(n, n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return torch.softmax(logits.masked_fill(~torch.ones(n, n, dtype=torch.bool).tril(), float("-inf")), dim=-1)


# ----------------------------------------------------------------------------------------------
# The triangle holonomy and the edge loop
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_the_triangle_holonomy_equals_the_brute_force_loop(mode: str) -> None:
    A, B, F = _factors(mode)
    i, j, k = _strict_triples(B.shape[0])
    factors = eh.triangle_factors(mode, A, B, i, j, k)
    H = eh.triangle_holonomy(factors, F)                                     # (T, K, K), no inverse of F
    assert H.shape == (i.numel(), K, K)
    assert torch.allclose(H, _loop(_brute_links(mode, A, B, F), i, j, k), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_the_holonomy_is_conjugate_to_the_edge_loop_times_the_shared_link(mode: str) -> None:
    A, B, F = _factors(mode, seed=1)
    i, j, k = _strict_triples(B.shape[0])
    factors = eh.triangle_factors(mode, A, B, i, j, k)
    H, Q = eh.triangle_holonomy(factors, F), eh.edge_loop(factors)
    # E_jk H E_jk^{-1} = Q F, written without an inverse.
    assert torch.allclose(factors.E_jk @ H, Q @ F @ factors.E_jk, rtol=1e-10, atol=1e-10)


def test_the_pure_gauge_edge_loop_is_the_identity() -> None:
    A, B, F = _factors("pure_gauge", scale=0.9, seed=2)
    i, j, k = _strict_triples(B.shape[0])
    factors = eh.triangle_factors("pure_gauge", A, B, i, j, k)
    Q = eh.edge_loop(factors)
    assert torch.allclose(Q, torch.eye(K, dtype=torch.float64).expand_as(Q), rtol=0, atol=1e-11)
    stats = eh.triangle_statistics(Q, F)
    for name in ("edge_loop_defect", "class_defect", "trace_defect", "logdet_defect"):
        assert float(stats[name].abs().max()) < 1e-10, name
    assert float(factors.part_norm.min()) > 0.1                              # the links themselves are not trivial


def test_the_curved_edge_loop_is_not_the_identity() -> None:
    A, B, F = _factors("lowrank", seed=3)
    i, j, k = _strict_triples(B.shape[0])
    stats = eh.triangle_statistics(eh.edge_loop(eh.triangle_factors("lowrank", A, B, i, j, k)), F)
    assert float(stats["edge_loop_defect"].min()) > 1e-2
    assert float(stats["class_defect"].min()) > 1e-3


def test_zero_sender_factors_give_the_shared_link_exactly() -> None:
    A, B, F = _factors("lowrank", seed=4)
    i, j, k = _strict_triples(B.shape[0])
    factors = eh.triangle_factors("lowrank", A, torch.zeros_like(B), i, j, k)
    assert torch.equal(eh.edge_loop(factors), torch.eye(K, dtype=torch.float64).expand(i.numel(), K, K))
    assert torch.equal(eh.triangle_holonomy(factors, F), F.expand(i.numel(), K, K))


def test_the_edge_loop_has_the_first_order_form_of_the_manuscript() -> None:
    r""":math:`Q_{ijk} - I = s[A_i(B_j - B_k)^\top + A_jB_k^\top] + O(s^2)` and Eq. (holonomy_trace) of the note."""
    A, B, F = _factors("lowrank", scale=0.4, seed=5)
    i, j, k = _strict_triples(B.shape[0])
    s = 1e-5
    Q = eh.edge_loop(eh.triangle_factors("lowrank", A, s * B, i, j, k))
    eye = torch.eye(K, dtype=torch.float64)
    linear = A[i] @ (B[j] - B[k]).transpose(-1, -2) + A[j] @ B[k].transpose(-1, -2)
    assert float(torch.linalg.matrix_norm(Q - eye - s * linear).max()) < 1e-7
    assert float(torch.linalg.matrix_norm(Q - eye).min()) > 1e-7             # the first order is resolved
    stats = eh.triangle_statistics(Q, F)
    trace = (torch.einsum("tka,kl,tla->t", B[j] - B[k], F, A[i]) + torch.einsum("tka,kl,tla->t", B[k], F, A[j]))
    assert torch.allclose(stats["trace_defect"] * torch.linalg.matrix_norm(F), s * trace, rtol=0, atol=1e-7)


def test_the_log_determinant_defect_is_the_trace_of_the_exponents() -> None:
    A, B, F = _factors("lowrank", seed=6)
    i, j, k = _strict_triples(B.shape[0])
    stats = eh.triangle_statistics(eh.edge_loop(eh.triangle_factors("lowrank", A, B, i, j, k)), F)
    trace = lambda a, b: torch.einsum("tka,tka->t", A[a], B[b])              # tr(B_b^T A_a)
    assert torch.allclose(stats["logdet_defect"], trace(j, k) - trace(i, k) + trace(i, j), rtol=0, atol=1e-10)


def test_the_frobenius_defect_sees_a_shear_that_the_class_functions_miss() -> None:
    _, _, F = _factors("lowrank", seed=7)
    eye = torch.eye(K, dtype=torch.float64)
    shear = eye.clone()
    shear[0, 1] = 1.0                                                        # unipotent, not the identity
    stats = eh.triangle_statistics(torch.stack([eye, shear]), F)
    norm = float(torch.linalg.matrix_norm(F))
    assert stats["edge_loop_defect"].tolist() == [0.0, 1.0]
    assert float(stats["logdet_defect"].abs().max()) < 1e-14
    assert stats["class_defect"][1].item() == pytest.approx(float(F[1].norm()) / norm, rel=1e-12)
    assert stats["trace_defect"][1].item() == pytest.approx(float(F[1, 0]) / norm, rel=1e-12)
    assert stats["class_defect"][0].item() == 0.0 and stats["trace_defect"][0].item() == 0.0


@pytest.mark.parametrize("mode", MODES)
def test_the_capped_links_are_those_of_the_models_dense_oracle(mode: str) -> None:
    cap = 0.8
    g = torch.Generator().manual_seed(8)
    n, H = 6, 2
    xi = torch.randn(1, n, K, generator=g, dtype=torch.float64)
    beta = _causal_weights(n, seed=8).expand(1, H, n, n).clone()
    T = torch.eye(K, dtype=torch.float64) + 0.3 * torch.randn(K, K, generator=g, dtype=torch.float64)
    Rinv = torch.linalg.inv(T)
    F = torch.linalg.matrix_exp(0.5 * torch.randn(K, K, generator=g, dtype=torch.float64))
    sender = 0.6 * torch.randn(K * R, K, generator=g, dtype=torch.float64)
    receiver = 0.6 * torch.randn(*((K * R, K) if mode == "lowrank" else (K, R)), generator=g, dtype=torch.float64)
    ctx = edge_links.build_edge_context(xi, beta, T, Rinv, F @ Rinv, F, mode, sender, receiver, max_norm=cap)
    free = edge_links.build_edge_context(xi, beta, T, Rinv, F @ Rinv, F, mode, sender, receiver)
    i, j, k = _strict_triples(n)
    oracle = _loop(edge_links.edge_link_matrices(ctx)[0], i, j, k)
    assert not torch.allclose(oracle, _loop(edge_links.edge_link_matrices(free)[0], i, j, k), atol=1e-3)   # cap active
    A = ctx.A[0] if mode == "lowrank" else ctx.A
    factors = eh.triangle_factors(mode, A, ctx.B[0], i, j, k, max_norm=ctx.max_norm)
    assert torch.allclose(eh.triangle_holonomy(factors, F), oracle, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_the_exponent_norm_is_the_norm_the_cap_bounds(mode: str) -> None:
    r""":math:`n_{ab} = \max(\lVert A_aB_b^\top\rVert_F, \lVert B_b^\top A_a\rVert_F)`, averaged over the three edges."""
    A, B, _ = _factors(mode, n=6, seed=12)
    i, j, k = _strict_triples(B.shape[0])

    def norm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:              # (T,) n_ab from the dense exponent
        Aa = A[a] if mode == "lowrank" else A.expand(a.numel(), K, R)
        Bt = B[b].transpose(-1, -2)
        return torch.maximum(torch.linalg.matrix_norm(Aa @ Bt), torch.linalg.matrix_norm(Bt @ Aa))

    edges = torch.stack([norm(j, k), norm(i, k), norm(i, j)])                # (3, T)
    free = eh.triangle_factors(mode, A, B, i, j, k)
    assert torch.allclose(free.exponent_norm, edges.mean(dim=0), rtol=1e-12, atol=1e-12)
    assert torch.equal(free.capped, torch.zeros_like(free.capped))           # no cap: no edge is scaled
    ordered = edges.flatten().sort().values
    cap = float(0.5 * (ordered[ordered.numel() // 2 - 1] + ordered[ordered.numel() // 2]))   # between two norms
    capped = eh.triangle_factors(mode, A, B, i, j, k, max_norm=cap)
    assert torch.allclose(capped.exponent_norm, edges.mean(dim=0), rtol=1e-12, atol=1e-12)   # the uncapped norm
    if mode == "lowrank":
        assert torch.allclose(capped.capped, (edges > cap).to(torch.float64).mean(dim=0), rtol=0, atol=1e-12)
        assert 0.0 < float(capped.capped.mean()) < 1.0
    else:                                                                    # pure gauge: the context caps its factors
        assert torch.equal(capped.capped, torch.zeros_like(capped.capped))


def test_an_unknown_mode_is_refused() -> None:
    A, B, _ = _factors("lowrank")
    i, j, k = _strict_triples(B.shape[0])
    with pytest.raises(ValueError, match="mode"):
        eh.triangle_factors("off", A, B, i, j, k)


# ----------------------------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------------------------

def test_sampled_triangles_are_strict_routed_and_path_weighted() -> None:
    n = 6
    weights = _causal_weights(n, seed=9)
    mask = weights > 0
    i, j, k = eh.sample_triangles(weights, mask, 100_000, torch.Generator().manual_seed(0))
    assert i.numel() == 100_000
    assert bool(((k < j) & (j < i)).all())
    expected = torch.zeros(n, n, n, dtype=torch.float64)
    for a in range(n):
        for b in range(a):
            for c in range(b):
                expected[a, b, c] = weights[a, b] * weights[b, c]
    expected /= expected.sum()
    observed = torch.zeros(n * n * n, dtype=torch.float64)
    observed.index_add_(0, (i * n + j) * n + k, torch.ones(i.numel(), dtype=torch.float64))
    assert float((observed / i.numel() - expected.reshape(-1)).abs().max()) < 0.01


def test_triangles_through_an_unrouted_edge_are_never_sampled() -> None:
    n = 6
    weights = _causal_weights(n, seed=10)
    mask = weights > 0
    mask[5, 0] = False                                                       # the long edge of (5, j, 0) is missing
    mask[4, 3] = False                                                       # a first edge
    i, j, k = eh.sample_triangles(weights, mask, 20_000, torch.Generator().manual_seed(1))
    assert not bool(((i == 5) & (k == 0)).any())
    assert not bool(((i == 4) & (j == 3)).any())
    assert bool((mask[i, j] & mask[j, k] & mask[i, k]).all())


def test_a_sequence_without_a_triangle_gives_no_sample() -> None:
    weights = _causal_weights(2, seed=11)                                    # two tokens: no strict triangle
    i, j, k = eh.sample_triangles(weights, weights > 0, 16, torch.Generator().manual_seed(0))
    assert i.numel() == j.numel() == k.numel() == 0


# ----------------------------------------------------------------------------------------------
# On the model
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_capture_records_every_layer_and_leaves_the_model_unchanged(mode: str) -> None:
    model = _model(_cfg(content_link_edges=mode))
    tokens = _tokens()
    reference = _logits(model, tokens)
    with eh.capture_edge_links(model) as records:
        same = _logits(model, tokens)
        assert sorted(records) == [0, 1]
        for links in records.values():
            assert links.mode == mode and links.max_norm is None
            assert links.B.shape == (2, N, K, R) and links.B.dtype == torch.float64
            assert links.A.shape == ((2, N, K, R) if mode == "lowrank" else (K, R))
            assert links.F.shape == (K, K)
            assert links.beta_bar.shape == (2, N, N) and links.mask.shape == (2, N, N)
            assert torch.allclose(links.beta_bar.sum(-1), torch.ones(2, N, dtype=torch.float64), atol=1e-10)
    assert torch.equal(same, reference)
    for op in model.relational_operators_by_layer:
        assert "edge_context" not in vars(op)
    assert torch.equal(_logits(model, tokens), reference)


@pytest.mark.parametrize("mode,cap", [("lowrank", None), ("lowrank", 0.5), ("pure_gauge", None), ("pure_gauge", 0.5)])
def test_the_captured_holonomy_is_that_of_the_models_own_links(mode: str, cap: Optional[float]) -> None:
    model = _model(_cfg(content_link_edges=mode, content_link_edge_max_norm=cap))
    contexts: Dict[int, edge_links.EdgeContext] = {}
    with ExitStack() as stack:
        for layer, op in enumerate(model.relational_operators_by_layer):
            def spy(*args: Any, _original: Any = op.edge_context, _layer: int = layer, **kwargs: Any) -> Any:
                contexts[_layer] = _original(*args, **kwargs)
                return contexts[_layer]
            stack.enter_context(_shadow(op, "edge_context", spy))
        with eh.capture_edge_links(model) as records:
            _logits(model, _tokens())
            links = dict(records)
    i, j, k = _strict_triples(N)
    for layer in (0, 1):
        dense = edge_links.edge_link_matrices(edge_links.cast_context(contexts[layer], torch.float64))   # (B, N, N, K, K)
        for b in range(2):
            A = links[layer].A[b] if mode == "lowrank" else links[layer].A
            factors = eh.triangle_factors(mode, A, links[layer].B[b], i, j, k, max_norm=links[layer].max_norm)
            H = eh.triangle_holonomy(factors, links[layer].F)
            assert torch.allclose(H, _loop(dense[b], i, j, k), rtol=1e-8, atol=1e-8)


def test_the_control_has_no_edge_loop_and_the_curved_model_has_one() -> None:
    loader = lambda: DataLoader(_windows(), batch_size=2, shuffle=False)
    control = eh.evaluate_edge_holonomy(_model(_cfg(content_link_edges="pure_gauge")), loader(), n_triangles=32)
    curved = eh.evaluate_edge_holonomy(_model(_cfg(content_link_edges="lowrank")), loader(), n_triangles=32)
    assert control["mode"] == "pure_gauge" and curved["mode"] == "lowrank"
    n_sequences = len(_windows())
    for report in (control, curved):
        assert [row["layer"] for row in report["layers"]] == [0, 1]
        assert report["scored_targets"] > 0 and report["ce"] > 0.0
        for row in report["layers"]:
            assert row["n_sequences"] == n_sequences
            assert row["n_triangles"] == 32 * n_sequences and row["n_nonfinite"] == 0
            assert set(eh.STATISTICS) <= set(row)
            for name in eh.STATISTICS:
                assert set(row[name]) == {"mean", "rms", "q10", "q50", "q90", "max"}
    for row in control["layers"]:
        assert row["edge_loop_defect"]["max"] < 1e-9
        assert row["class_defect"]["max"] < 1e-9
        assert row["edge_part_norm"]["q50"] > 1e-2
    for row in curved["layers"]:
        assert row["edge_loop_defect"]["q10"] > 1e-3
        assert row["class_defect"]["q50"] > 1e-4


def test_the_report_counts_the_edges_the_cap_scales() -> None:
    loader = lambda: DataLoader(_windows(), batch_size=2, shuffle=False)
    lines: list = []
    lowrank = lambda cap: _model(_cfg(content_link_edges="lowrank", content_link_edge_max_norm=cap))
    tight = eh.evaluate_edge_holonomy(lowrank(1e-3), loader(), n_triangles=16, log=lines.append)
    loose = eh.evaluate_edge_holonomy(lowrank(1e6), loader(), n_triangles=16)
    free = eh.evaluate_edge_holonomy(lowrank(None), loader(), n_triangles=16)
    control = eh.evaluate_edge_holonomy(
        _model(_cfg(content_link_edges="pure_gauge", content_link_edge_max_norm=1e-3)), loader(), n_triangles=16)
    for row in tight["layers"]:
        assert row["capped_fraction"] == 1.0                                 # every exponent exceeds 1e-3
        assert row["exponent_norm"]["q10"] > 1e-3                            # reported before the cap
    for row in loose["layers"]:
        assert row["capped_fraction"] == 0.0
    for report in (free, control):                                           # no cap, or factors capped in the context
        assert all(row["capped_fraction"] is None for row in report["layers"])
    for row in control["layers"]:
        assert row["exponent_norm"]["max"] <= 1e-3 * (1.0 + 1e-9)            # the capped factors the forward used
    for report in (tight, loose, free, control):
        assert {"exponent_norm", "capped_fraction"} <= set(report["definitions"])
    # Each layer logs a second line with the class functions, the exponent norm and the share of capped edges.
    for layer in (0, 1):
        second = [line for line in lines if line.startswith(f"[h8] layer {layer}: trace defect rms")]
        assert len(second) == 1, lines
        assert "logdet defect rms" in second[0] and "exponent norm q50" in second[0]
        assert "capped edges 100.0%" in second[0] and "0 non-finite" in second[0]


def test_the_evaluation_is_reproducible_under_its_seed() -> None:
    model = _model(_cfg(content_link_edges="lowrank"))
    run = lambda seed: eh.evaluate_edge_holonomy(model, DataLoader(_windows(), batch_size=2), n_triangles=16, seed=seed)
    first, again, other = run(0), run(0), run(1)
    assert first["layers"] == again["layers"]
    assert first["layers"] != other["layers"]


def test_a_curved_model_with_a_zero_sender_map_is_exactly_flat() -> None:
    model = _model(_cfg(content_link_edges="lowrank"))
    with torch.no_grad():
        for op in model.relational_operators_by_layer:
            op.edge_sender_map.zero_()                                       # its initialization: B = 0
    report = eh.evaluate_edge_holonomy(model, DataLoader(_windows(), batch_size=2), n_triangles=16)
    for row in report["layers"]:
        for name in ("edge_loop_defect", "class_defect", "logdet_defect", "edge_part_norm", "exponent_norm"):
            assert row[name]["max"] == 0.0, name


def test_models_without_edge_links_are_refused() -> None:
    for over in (dict(), dict(predictive_readout="minimal_agent")):
        model = _model(_cfg(**over))
        with pytest.raises(NotApplicable):
            with eh.capture_edge_links(model):
                pass
        with pytest.raises(NotApplicable):
            eh.evaluate_edge_holonomy(model, DataLoader(_windows(), batch_size=2))


# ----------------------------------------------------------------------------------------------
# A saved run
# ----------------------------------------------------------------------------------------------

def test_run_checkpoint_edge_holonomy_writes_its_report(tmp_path: Path) -> None:
    dataset = "wikitext-2"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    g = torch.Generator().manual_seed(42)
    val_tokens = torch.randint(0, V, (60,), dtype=torch.long, generator=g)
    test_tokens = torch.randint(0, V, (60,), dtype=torch.long, generator=g)
    torch.save(val_tokens, cache_path(dataset, "validation", suffix="pt", cache_dir=cache_dir))
    torch.save(test_tokens, cache_path(dataset, "test", suffix="pt", cache_dir=cache_dir))

    model = _model(_cfg(content_link_edges="lowrank", content_link_edge_max_norm=3.0))
    run_dir = tmp_path / "35.00_edges_lowrank_cap3_s6_d3"
    run_dir.mkdir()
    cfg_dict = asdict(model.cfg)
    torch.save({"config": cfg_dict, "model_state": model.state_dict()}, run_dir / "best_model.pt")
    (run_dir / "config.json").write_text(json.dumps({"dataset": dataset, **cfg_dict}), encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({
        "val_data_sha256": token_content_sha256(val_tokens), "val_data_n_tokens": int(val_tokens.numel()),
        "test_data_sha256": token_content_sha256(test_tokens), "test_data_n_tokens": int(test_tokens.numel()),
    }), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"best_step": 10}), encoding="utf-8")

    out = tmp_path / "out" / "report.json"
    report = eh.run_checkpoint_edge_holonomy(
        run_dir, "validation", N, 4, "cpu", n_triangles=8, max_windows=None, precision="fp32",
        cache_dir=cache_dir, out_path=out, log=lambda _: None)
    assert report["checkpoint"] == "best_model.pt"
    assert report["mode"] == "lowrank" and report["max_norm"] == 3.0 and report["rank"] == R
    assert report["stream"]["status"] == "verified"
    assert report["out_path"] == str(out)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [row["layer"] for row in saved["layers"]] == [0, 1]
    assert saved["protocol"]["n_scored_windows"] == saved["layers"][0]["n_sequences"]
    assert saved["protocol"]["n_scored_windows"] == saved["protocol"]["n_windows"] - 1   # the padded tail is left out
    assert saved["layers"][0]["edge_loop_defect"]["q50"] > 0.0
    assert saved["layers"][0]["exponent_norm"]["q50"] > 0.0
    assert 0.0 <= saved["layers"][0]["capped_fraction"] <= 1.0              # the run is capped at 3
