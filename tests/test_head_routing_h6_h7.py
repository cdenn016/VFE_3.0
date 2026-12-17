r"""H6/H7 routing interventions (:mod:`vfe3.posthoc.head_routing`) on tiny CPU models.

Models have vocabulary 24, K=4, two heads of dimension 2, two layers and 8-token windows, in float64. The
independent checks compare an edit of the routing weights with a parameter change that has the same effect:
ablating head h under the affine chart equals zeroing that head's receiving map O_h, and exchanging the weights
of two heads under a head-independent prior equals exchanging their comparison maps.
"""

from __future__ import annotations

from tests.profiles import test_config

import warnings
from typing import Any, Dict, List

import pytest
import torch
from torch.utils.data import DataLoader

from vfe3.config import VFE3Config
from vfe3.data.datasets import TokenWindows
from vfe3.model.model import VFEModel
from vfe3.posthoc import head_routing as hr
from vfe3.posthoc.interventions import NotApplicable
from vfe3.train import evaluate as train_evaluate

V = 24
N = 8


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


def _cfg(**over: Any) -> VFE3Config:
    values: Dict[str, Any] = dict(vocab_size=V, embed_dim=4, n_heads=2, max_seq_len=N, eval_stride=4,
                                  n_layers=2, batch_size=2, attention_mode="projected_predictive",
                                  block_mlp_expansion=2)
    values.update(over)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return test_config(**values)


def _model(cfg: VFE3Config, *, seed: int = 0) -> VFEModel:
    r"""A tiny float64 model moved off its initialization so that heads and layers differ."""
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


def _causal_softmax(shape: List[int], seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, generator=g, dtype=torch.float64)
    n = shape[-1]
    mask = torch.ones(n, n, dtype=torch.bool).tril()
    return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


# ----------------------------------------------------------------------------------------------
# The weight transforms
# ----------------------------------------------------------------------------------------------

def test_top_k_keeps_the_largest_weights_and_renormalizes() -> None:
    beta = _causal_softmax([2, 3, 6, 6])                                     # (B, H, N, N)
    out, mass = hr.top_k_weights(beta, 2)
    largest = beta.topk(2, dim=-1)
    assert torch.allclose(mass, largest.values.sum(-1), rtol=0, atol=1e-15)
    assert torch.allclose(out.sum(-1), torch.ones_like(mass), rtol=0, atol=1e-14)
    assert int((out > 0).sum(-1).max()) <= 2
    kept = torch.zeros_like(beta).scatter(-1, largest.indices, 1.0).bool()
    assert torch.equal(out > 0, kept & (beta > 0))
    assert torch.allclose(out[kept], (beta / mass.unsqueeze(-1))[kept], rtol=0, atol=1e-15)


def test_top_k_at_or_above_the_row_length_is_the_identity() -> None:
    beta = _causal_softmax([2, 3, 6, 6])
    out, mass = hr.top_k_weights(beta, 6)
    assert out is beta
    assert torch.equal(mass, beta.sum(-1))


def test_top_k_leaves_empty_rows_empty() -> None:
    beta = _causal_softmax([1, 2, 5, 5])
    beta[..., 0, :] = 0.0                                                    # a query with no admissible key
    out, mass = hr.top_k_weights(beta, 1)
    assert torch.isfinite(out).all()
    assert torch.equal(out[..., 0, :], torch.zeros_like(out[..., 0, :]))
    assert torch.equal(mass[..., 0], torch.zeros_like(mass[..., 0]))


def test_ablate_and_swap_act_on_the_head_axis() -> None:
    beta = _causal_softmax([2, 3, 4, 4])
    ablated = hr.ablate_head(beta, 1)
    assert torch.equal(ablated[:, 1], torch.zeros_like(beta[:, 1]))
    assert torch.equal(ablated[:, 0], beta[:, 0]) and torch.equal(ablated[:, 2], beta[:, 2])
    swapped = hr.swap_heads(beta, (0, 2))
    assert torch.equal(swapped[:, 0], beta[:, 2]) and torch.equal(swapped[:, 2], beta[:, 0])
    assert torch.equal(swapped[:, 1], beta[:, 1])
    assert torch.equal(hr.swap_heads(swapped, (0, 2)), beta)


def test_transforms_accept_causal_row_tiles() -> None:
    beta = _causal_softmax([2, 3, 6, 6])
    tiles = [beta[..., 0:2, :2], beta[..., 2:4, :4], beta[..., 4:6, :6]]   # (..., H, I, i1) causal row tiles
    for edit in (hr.RoutingEdit("top_k", k=2), hr.RoutingEdit("ablate", layer=0, head=1),
                 hr.RoutingEdit("swap", layer=0, pair=(0, 2))):
        whole = hr.transform_weights(beta, edit, n_heads=3)
        parts = hr.transform_weights(tiles, edit, n_heads=3)
        assert isinstance(parts, list) and len(parts) == 3
        assert torch.allclose(parts[0], whole[..., 0:2, :2], rtol=0, atol=1e-15)
        assert torch.allclose(parts[1], whole[..., 2:4, :4], rtol=0, atol=1e-15)
        assert torch.allclose(parts[2], whole[..., 4:6, :6], rtol=0, atol=1e-15)


def test_a_routing_grid_without_the_expected_head_axis_is_refused() -> None:
    with pytest.raises(RuntimeError, match="head axis"):
        hr.transform_weights(_causal_softmax([2, 3, 4, 4]), hr.RoutingEdit("ablate", layer=0, head=0), n_heads=2)


# ----------------------------------------------------------------------------------------------
# Edits
# ----------------------------------------------------------------------------------------------

def test_edits_validate_their_arguments_and_have_stable_keys() -> None:
    assert hr.RoutingEdit("top_k", k=4).key == "top_k=4"
    assert hr.RoutingEdit("top_k", k=4, layer=2).key == "top_k=4_L2"
    assert hr.RoutingEdit("ablate", layer=1, head=3).key == "ablate_L1_h3"
    assert hr.RoutingEdit("swap", layer=0, pair=(2, 1)).key == "swap_L0_h1h2"
    for bad in (dict(kind="top_k", k=0), dict(kind="ablate", head=0), dict(kind="ablate", layer=0),
                dict(kind="swap", layer=0, pair=(1, 1)), dict(kind="swap", pair=(0, 1)), dict(kind="drop")):
        with pytest.raises(ValueError):
            hr.RoutingEdit(**bad)


def test_h6_h7_edits_enumerate_every_head_and_pair() -> None:
    edits = hr.h6_h7_edits(n_layers=2, n_heads=3, k_values=(1, 2))
    keys = [e.key for e in edits]
    assert keys[:2] == ["top_k=1", "top_k=2"]
    assert sum(e.kind == "ablate" for e in edits) == 6
    assert sum(e.kind == "swap" for e in edits) == 6
    assert len(set(keys)) == len(keys)
    assert len(hr.h6_h7_edits(n_layers=2, n_heads=3, k_values=(1,), ablations=False, swaps=False)) == 1


# ----------------------------------------------------------------------------------------------
# On the model
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("covariance", ["passthrough", "moment_matched"])
def test_identity_edits_reproduce_the_model_exactly(covariance: str) -> None:
    model = _model(_cfg(predictive_covariance=covariance))
    tokens = _tokens()
    reference = _logits(model, tokens)
    with hr.routing_edit(model, hr.RoutingEdit("top_k", k=N)) as record:
        same = _logits(model, tokens)
    assert torch.equal(same, reference)
    per_layer = 2 if covariance == "moment_matched" else 1                  # the content, and the covariance update
    assert record["intercepted_calls"] == 2 * per_layer
    swap = hr.RoutingEdit("swap", layer=0, pair=(0, 1))
    with hr.routing_edit(model, swap), hr.routing_edit(model, swap):
        twice = _logits(model, tokens)
    assert torch.equal(twice, reference)


def test_an_edit_reaches_only_its_layer_and_is_undone_on_exit() -> None:
    model = _model(_cfg())
    tokens = _tokens()
    reference = _logits(model, tokens)
    with hr.routing_edit(model, hr.RoutingEdit("ablate", layer=1, head=0)) as record:
        changed = _logits(model, tokens)
    assert record["intercepted_calls"] == 1
    assert record["layers"] == [1]
    assert not torch.allclose(changed, reference)
    for op in model.relational_operators_by_layer:
        assert "predictive_content" not in vars(op)
        assert "predictive_covariance_update" not in vars(op)
    assert torch.equal(_logits(model, tokens), reference)


def test_top_k_records_the_retained_mass() -> None:
    model = _model(_cfg())
    with hr.routing_edit(model, hr.RoutingEdit("top_k", k=1)) as record:
        _logits(model, _tokens())
    rows = record["retained_rows"]
    assert rows == 2 * 2 * 2 * N                                              # layers x batch x heads x queries
    assert 0.0 < record["retained_mass_sum"] / rows < 1.0


def test_ablating_a_head_equals_zeroing_its_receiving_map() -> None:
    model = _model(_cfg(content_link_chart="affine"))
    tokens = _tokens()
    with hr.routing_edit(model, hr.RoutingEdit("ablate", layer=1, head=1)):
        edited = _logits(model, tokens)
    O = model.relational_operators_by_layer[1].O                             # (H, K, d)
    saved = O.detach().clone()
    with torch.no_grad():
        O[1].zero_()
    try:
        zeroed = _logits(model, tokens)
    finally:
        with torch.no_grad():
            O.copy_(saved)
    assert torch.allclose(edited, zeroed, rtol=0, atol=1e-12)


def test_swapping_two_heads_equals_swapping_their_comparison_maps() -> None:
    model = _model(_cfg(beta_attention_prior="causal"))
    tokens = _tokens()
    with hr.routing_edit(model, hr.RoutingEdit("swap", layer=0, pair=(0, 1))):
        edited = _logits(model, tokens)
    op = model.relational_operators_by_layer[0]
    saved = {name: getattr(op, name).detach().clone() for name in ("raw_score_q", "raw_score_k")}
    with torch.no_grad():
        for name in saved:
            getattr(op, name).copy_(saved[name][[1, 0]])                     # (H, r, K) with the heads exchanged
    try:
        exchanged = _logits(model, tokens)
    finally:
        with torch.no_grad():
            for name, value in saved.items():
                getattr(op, name).copy_(value)
    assert torch.allclose(edited, exchanged, rtol=0, atol=1e-12)
    assert not torch.allclose(edited, _logits(model, tokens))


def test_receivers_without_kernel_routing_are_refused() -> None:
    for over in (dict(predictive_readout="minimal_agent"),
                 dict(content_link_edges="pure_gauge", content_link_chart="exponential")):
        model = _model(_cfg(**over))
        with pytest.raises(NotApplicable):
            with hr.routing_edit(model, hr.RoutingEdit("top_k", k=1)):
                pass


def test_a_layer_or_head_outside_the_model_is_refused() -> None:
    model = _model(_cfg())
    for edit in (hr.RoutingEdit("ablate", layer=2, head=0), hr.RoutingEdit("ablate", layer=0, head=2),
                 hr.RoutingEdit("swap", layer=0, pair=(0, 5))):
        with pytest.raises(ValueError):
            with hr.routing_edit(model, edit):
                pass


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------

def test_evaluation_aggregates_like_one_corpus_evaluation() -> None:
    model = _model(_cfg())
    loader = DataLoader(_windows(), batch_size=2, shuffle=False)
    edits = [hr.RoutingEdit("top_k", k=N), hr.RoutingEdit("ablate", layer=0, head=0)]
    report = hr.evaluate_routing_edits(model, loader, edits)
    whole = train_evaluate(model, loader)
    assert report["full"]["ce"] == pytest.approx(whole["ce"], rel=0, abs=1e-12)
    assert report["full"]["scored_targets"] == whole["scored_targets"]
    identity = report["edits"]["top_k=8"]
    assert identity["delta_ce"] == 0.0 and identity["se_delta_ce"] == 0.0
    assert identity["retained_mass_mean"] == pytest.approx(1.0, abs=1e-12)
    ablated = report["edits"]["ablate_L0_h0"]
    assert ablated["n_batches"] == len(loader)
    assert ablated["delta_ce"] != 0.0 and ablated["se_delta_ce"] > 0.0
    assert report["by_layer"]["0"]["ablate"]["0"] == pytest.approx(ablated["delta_ce"])


def test_an_edit_the_model_cannot_take_is_recorded_not_raised() -> None:
    model = _model(_cfg(predictive_readout="minimal_agent"))
    loader = DataLoader(_windows(), batch_size=2, shuffle=False)
    report = hr.evaluate_routing_edits(model, loader, [hr.RoutingEdit("top_k", k=1)])
    assert report["edits"]["top_k=1"]["not_applicable"]
