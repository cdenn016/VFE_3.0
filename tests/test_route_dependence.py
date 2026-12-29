"""Tiny float64 contracts for the route experiment, never trained-model evidence."""

import torch

from route_dependence.core import (
    compare_maps, content_route, induction_scores, probe_routes, route_coherence,
)


def test_framed_content_routes_and_head_mean_null() -> None:
    torch.manual_seed(4)
    dtype = torch.float64
    maps = torch.randn(2, 2, 4, 4, dtype=dtype)
    frames = torch.eye(4, dtype=dtype)[None] + .1 * torch.randn(5, 4, 4, dtype=dtype)
    m0, m1 = maps.sum(1)
    routes = []
    for j in (1, 2):
        left = frames[4] @ m1 @ torch.linalg.inv(frames[j])
        right = frames[j] @ m0 @ torch.linalg.inv(frames[0])
        routes.append(left @ right)
    torch.testing.assert_close(routes[0], routes[1], atol=1e-12, rtol=1e-12)
    beta = torch.rand(2, 2, 5, 5, dtype=dtype).tril()
    beta /= beta.sum(-1, keepdim=True)
    p, lp = content_route(maps[0], maps[1], beta[0], beta[1], 0, 1, 4, True)
    q, lq = content_route(maps[0], maps[1], beta[0], beta[1], 0, 2, 4, True)
    assert compare_maps(p, q, lp, lq)["delta"] < 1e-12
    p, lp = content_route(maps[0], maps[1], beta[0], beta[1], 0, 1, 4, False)
    q, lq = content_route(maps[0], maps[1], beta[0], beta[1], 0, 2, 4, False)
    assert compare_maps(p, q, lp, lq)["delta"] > 1e-3


def test_degenerate_maps_and_coherence() -> None:
    z, a = torch.zeros(2, 2), torch.eye(2)
    assert compare_maps(z, a)["delta"] is None
    assert compare_maps(a, z)["delta"] == 1.
    assert route_coherence(torch.stack([a, a])) == 1.
    assert route_coherence(torch.stack([a, -a])) == 0.
    assert route_coherence(torch.stack([z, z])) is None


def test_probe_route_matches_dense_chain_and_skip_expansion() -> None:
    torch.manual_seed(3)
    x = torch.randn(5, 4, dtype=torch.float64)
    w0, w1 = torch.randn(4, 4, dtype=x.dtype), torch.randn(4, 4, dtype=x.dtype)
    beta0, beta1 = torch.rand(5, 5, dtype=x.dtype).tril(), torch.rand(5, 5, dtype=x.dtype).tril()

    def f0(v: torch.Tensor) -> torch.Tensor:
        return v + beta0 @ v @ w0.T

    def f1(v: torch.Tensor) -> torch.Tensor:
        return v + beta1 @ v @ w1.T

    probes = torch.eye(4, dtype=x.dtype)
    out = probe_routes(f0, f1, x, f0(x).detach(), 0, 4, probes, residual=True)
    for j in range(1, 4):
        expected = beta1[4, j] * beta0[j, 0] * w1 @ w0
        torch.testing.assert_close(out["interior"][j-1], expected.T)
    expected_total = beta1[4, 0]*w1 + beta0[4, 0]*w0 + (beta1@beta0)[4, 0]*w1@w0
    torch.testing.assert_close(out["total"], expected_total.T)
    torch.testing.assert_close(out["attention"].sum(0)+out["skip_first"]+out["skip_second"], out["total"])


def test_induction_detection_uses_preceding_token_and_causal_support() -> None:
    ids = torch.tensor([1, 2, 3, 1, 2])
    beta = torch.eye(5, dtype=torch.float64)[None].repeat(2, 1, 1)
    beta[0, 3] = 0; beta[0, 3, 1] = 1
    score = induction_scores(beta, ids)
    assert score["eligible_queries"] == 2
    assert score["prefix_match"][0] == .5
    assert score["prefix_match"][1] == 0.
