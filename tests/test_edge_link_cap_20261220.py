r"""The opt-in edge-exponent cap ``content_link_edge_max_norm`` (2026-12-20).

With radius :math:`\rho` the curved link of edge :math:`j \to i` is :math:`E_{ij} = \exp(c_{ij}A_iB_j^\top)` with
:math:`c_{ij} = \min(1, \rho/n_{ij})`, :math:`n_{ij} = \max(\lVert A_iB_j^\top\rVert_F, \lVert B_j^\top A_i\rVert_F)`,
and the pure-gauge factor of token :math:`j` is :math:`g_j = \exp(c_jAB_j^\top)` with the same norm of
:math:`AB_j^\top`. The checks compare the rank-r forms the code uses with float64 ``matrix_exp`` of the scaled
exponent, with the scale computed from dense K x K products; confirm :math:`\lVert E\rVert_2 \le e^\rho` on factors
whose :math:`B^\top A` vanishes while :math:`AB^\top` does not (the case a cap on :math:`\lVert B^\top A\rVert`
alone misses); confirm that an inactive cap changes nothing bit for bit and that the backward pass stays finite at the
zero-initialized sender map; and reproduce the K=128 crash mechanism on a tiny model: an inflated sender map overflows
the float32 forward without the cap and stays finite with it.
"""

from __future__ import annotations

from tests.profiles import test_config

import math
import warnings
from typing import Any, Dict

import pytest
import torch

from vfe3.config import VFE3Config
from vfe3.model import edge_links as el
from vfe3.model.model import VFEModel

V, N = 24, 8


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


def _factors(Bt: int, n: int, K: int, r: int, scale: float, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(Bt, n, K, r, generator=g, dtype=torch.float64)
    B = scale * torch.randn(Bt, n, K, r, generator=g, dtype=torch.float64)
    beta = torch.softmax(torch.randn(Bt, 2, n, n, generator=g, dtype=torch.float64)
                         .masked_fill(~torch.ones(n, n, dtype=torch.bool).tril(), float("-inf")), dim=-1)
    return A, B, beta


def _scale(A: torch.Tensor, B: torch.Tensor, rho: float) -> float:      # one (K, r) pair -> c
    r""":math:`\min(1, \rho/\max(\lVert AB^\top\rVert_F, \lVert B^\top A\rVert_F))` from the dense products."""
    n = max(float(torch.linalg.matrix_norm(A @ B.T)), float(torch.linalg.matrix_norm(B.T @ A)))
    return min(1.0, rho / n) if n > 0 else 1.0


def _cap(A: torch.Tensor, B: torch.Tensor, rho: float) -> torch.Tensor:  # (Bt, N, K, r) x 2 -> (Bt, N, N) c_ij
    Bt, n = A.shape[:2]
    return torch.tensor([[[_scale(A[b, i], B[b, j], rho) for j in range(n)] for i in range(n)] for b in range(Bt)],
                        dtype=torch.float64)


def _spec(M: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(M, ord=2))


# ----------------------------------------------------------------------------------------------
# The coefficients
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("causal", [False, True])
def test_lowrank_links_are_the_exponential_of_the_scaled_exponent(causal: bool) -> None:
    rho = 20.0
    A, B, beta = _factors(2, 5, 6, 2, scale=3.0)
    Phi, _, mask = el.edge_coefficients(A, B, beta, "lowrank", causal, max_norm=rho)
    c = _cap(A, B, rho)                                                  # (Bt, N, N)
    routed = c[mask]
    assert bool((routed < 1).any()) and bool((routed == 1).any())        # the cap binds on some edges only
    eye = torch.eye(6, dtype=torch.float64)
    for b in range(2):
        for i in range(5):
            for j in range(i + 1):                                       # routed (causal) pairs
                E = eye + A[b, i] @ Phi[b, i, j] @ B[b, j].T
                X = c[b, i, j] * (A[b, i] @ B[b, j].T)
                assert torch.allclose(E, torch.linalg.matrix_exp(X), rtol=1e-10, atol=1e-10)
                assert float(torch.linalg.matrix_norm(X)) <= rho * (1 + 1e-12)
                assert _spec(E) <= math.exp(rho) * (1 + 1e-10)


def test_the_cap_bounds_the_link_norm_and_not_only_its_spectrum() -> None:
    r"""Factors with :math:`B^\top A = 0` and :math:`\lVert AB^\top\rVert = s^2`: a cap on :math:`\lVert B^\top A\rVert`
    leaves :math:`E = I + s^2uv^\top` unscaled; the cap on both norms gives :math:`\lVert E\rVert_2 \le e^\rho`. With
    :math:`AB^\top = 0` and a large nilpotent :math:`B^\top A` the link is the identity and stays so under the cap,
    with a bounded coefficient."""
    rho, K, s = 2.0, 6, 8.0
    u = torch.zeros(K, dtype=torch.float64); u[0] = 1.0
    v = torch.zeros(K, dtype=torch.float64); v[1] = 1.0
    beta = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    A = (s * u).reshape(1, 1, K, 1)                                      # (Bt, N, K, r = 1)
    B = (s * v).reshape(1, 1, K, 1)
    eye = torch.eye(K, dtype=torch.float64)
    plain, _, _ = el.edge_coefficients(A, B, beta, "lowrank")
    assert _spec(eye + A[0, 0] @ plain[0, 0, 0] @ B[0, 0].T) > 60.0      # s^2 = 64 > e^2 without the cap
    Phi, _, _ = el.edge_coefficients(A, B, beta, "lowrank", max_norm=rho)
    E = eye + A[0, 0] @ Phi[0, 0, 0] @ B[0, 0].T
    assert torch.allclose(E, torch.linalg.matrix_exp(_scale(A[0, 0], B[0, 0], rho) * (A[0, 0] @ B[0, 0].T)),
                          rtol=1e-12, atol=1e-12)
    assert _spec(E) <= math.exp(rho)
    # a_1 = s u, a_2 = -s u, b_1 = b_2 = s u: A B^T = 0, B^T A = s^2 [[1, -1], [1, -1]] (nilpotent).
    A2 = torch.stack([s * u, -s * u], dim=-1).reshape(1, 1, K, 2)
    B2 = torch.stack([s * u, s * u], dim=-1).reshape(1, 1, K, 2)
    Phi2, _, _ = el.edge_coefficients(A2, B2, beta, "lowrank", max_norm=rho)
    assert torch.allclose(eye + A2[0, 0] @ Phi2[0, 0, 0] @ B2[0, 0].T, eye, rtol=0, atol=1e-12)
    assert _spec(Phi2[0, 0, 0]) <= (math.exp(rho) - 1.0) / rho          # ||c phi_1(cM)|| <= phi_1(rho)


def test_an_inactive_cap_changes_no_coefficient() -> None:
    A, B, beta = _factors(2, 5, 6, 2, scale=0.1)
    for causal in (False, True):
        plain, _, _ = el.edge_coefficients(A, B, beta, "lowrank", causal)
        capped, _, _ = el.edge_coefficients(A, B, beta, "lowrank", causal, max_norm=1e6)
        assert torch.equal(plain, capped)


def test_pure_gauge_factors_stay_inverse_pairs_under_the_cap() -> None:
    rho, K, r, n = 3.0, 6, 2, 5
    g = torch.Generator().manual_seed(1)
    xi = torch.randn(2, n, K, generator=g, dtype=torch.float64)
    beta = torch.softmax(torch.randn(2, 2, n, n, generator=g, dtype=torch.float64), dim=-1)
    T = torch.eye(K, dtype=torch.float64)
    sender_map = 2.0 * torch.randn(K * r, K, generator=g, dtype=torch.float64)
    basis = torch.randn(K, r, generator=g, dtype=torch.float64)
    ctx = el.build_edge_context(xi, beta, T, T, T, T, "pure_gauge", sender_map, basis, max_norm=rho)
    _, B_raw = el.edge_factors(el.rms_normalize(xi), "pure_gauge", sender_map, basis)
    c = torch.tensor([[_scale(basis, B_raw[b, j], rho) for j in range(n)] for b in range(2)], dtype=torch.float64)
    assert bool((c < 1).any())
    eye = torch.eye(K, dtype=torch.float64)
    for b in range(2):
        for j in range(n):
            g_j = eye + basis @ ctx.g_phi[b, j] @ ctx.B[b, j].T
            g_inv = eye + basis @ ctx.Phi[b, j] @ ctx.B[b, j].T
            assert torch.allclose(g_j, torch.linalg.matrix_exp(c[b, j] * (basis @ B_raw[b, j].T)),
                                  rtol=1e-10, atol=1e-10)
            assert torch.allclose(g_inv @ g_j, eye, rtol=0, atol=1e-10)
            assert max(_spec(g_j), _spec(g_inv)) <= math.exp(rho) * (1 + 1e-10)


def test_the_link_oracle_applies_the_cap() -> None:
    rho, K, r, n = 4.0, 6, 2, 4
    g = torch.Generator().manual_seed(2)
    xi = torch.randn(1, n, K, generator=g, dtype=torch.float64)
    beta = torch.full((1, 2, n, n), 1.0 / n, dtype=torch.float64)
    T = torch.eye(K, dtype=torch.float64)
    W_B = 3.0 * torch.randn(K * r, K, generator=g, dtype=torch.float64)
    W_A = torch.randn(K * r, K, generator=g, dtype=torch.float64)
    ctx = el.build_edge_context(xi, beta, T, T, T, T, "lowrank", W_B, W_A, max_norm=rho)
    G = el.edge_link_matrices(ctx)                                       # (1, N, N, K, K)
    c = _cap(ctx.A, ctx.B, rho)
    assert bool((c < 1).any())
    for i in range(n):
        for j in range(n):
            exact = torch.linalg.matrix_exp(c[0, i, j] * (ctx.A[0, i] @ ctx.B[0, j].T))
            assert torch.allclose(G[0, i, j], exact, rtol=1e-10, atol=1e-10)


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------

def _cfg(**over: Any) -> VFE3Config:
    values: Dict[str, Any] = dict(vocab_size=V, embed_dim=8, n_heads=2, max_seq_len=N, eval_stride=4, n_layers=2,
                                  batch_size=2, attention_mode="projected_predictive", block_mlp_expansion=2,
                                  content_link_chart="exponential", content_link_edges="lowrank",
                                  content_link_edge_rank=2, norm_type_block="layernorm")
    values.update(over)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return test_config(**values)


def test_the_cap_is_off_by_default_and_validated() -> None:
    assert VFE3Config.__dataclass_fields__["content_link_edge_max_norm"].default is None
    assert _cfg(content_link_edge_max_norm=30.0).content_link_edge_max_norm == 30.0
    for bad in (0.0, -1.0, math.inf, math.nan, True, "30"):
        with pytest.raises(ValueError, match="content_link_edge_max_norm"):
            _cfg(content_link_edge_max_norm=bad)
    with pytest.raises(ValueError, match="content_link_edge_max_norm"):
        _cfg(content_link_edge_max_norm=30.0, content_link_edges="off", content_link_chart="affine")
    with pytest.raises(ValueError, match="content_link_edge_max_norm"):
        _cfg(content_link_edge_max_norm=30.0, content_link_latent=True)


# ----------------------------------------------------------------------------------------------
# On the model
# ----------------------------------------------------------------------------------------------

def _model(cfg: VFE3Config, sender_std: float) -> VFEModel:
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VFEModel(cfg).eval()
    if sender_std:
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for op in model.relational_operators_by_layer:
                op.edge_sender_map.copy_(sender_std * torch.randn(op.edge_sender_map.shape, generator=g))
    return model


def _tokens() -> torch.Tensor:
    return torch.randint(0, V, (2, N), generator=torch.Generator().manual_seed(0))


@torch.no_grad()
def test_an_inactive_cap_leaves_the_model_bit_identical() -> None:
    plain = _model(_cfg(), 0.0)(_tokens())
    capped = _model(_cfg(content_link_edge_max_norm=30.0), 0.0)(_tokens())
    assert torch.equal(plain, capped)


@torch.no_grad()
def test_the_cap_keeps_an_overflowing_float32_forward_finite() -> None:
    with pytest.raises(ValueError, match="projected means must contain only finite values"):
        _model(_cfg(), 6.0)(_tokens())
    for rho in (30.0, 3.0):
        logits = _model(_cfg(content_link_edge_max_norm=rho), 6.0)(_tokens())
        assert torch.isfinite(logits).all()


def test_the_capped_backward_is_finite_at_the_zero_sender_map() -> None:
    r"""``edge_sender_map`` starts at zero, so :math:`B = 0` and both exponent norms vanish; the cap must not take a
    square root there, whose derivative would turn the zero gradient of the unscaled branch into NaN."""
    model = _model(_cfg(content_link_edge_max_norm=3.0), 0.0).train()
    tokens = _tokens()
    _, loss, _ = model(tokens, tokens)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    sender = model.relational_operators_by_layer[0].edge_sender_map.grad
    assert sender is not None and float(sender.abs().max()) > 0.0
