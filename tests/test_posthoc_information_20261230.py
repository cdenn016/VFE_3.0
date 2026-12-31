r"""Information passed between tokens (:mod:`vfe3.posthoc.information_transfer`) on tiny CPU models.

The attention-edge measure is compared with an explicit joint-covariance evaluation and with the model's own
attention output; the substitution measure with brute-force enumeration of every token of a seven-word vocabulary.
"""

from __future__ import annotations

from tests.profiles import test_config

import math
import warnings
from typing import Any, Dict

import numpy as np
import pytest
import torch

from vfe3.model.model import VFEModel
from vfe3.posthoc import information_transfer as it

V = 7


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


def _model(*, seed: int = 0, **over: Any) -> VFEModel:
    r"""A tiny float64 model moved off its initialization."""
    values: Dict[str, Any] = dict(vocab_size=V, embed_dim=4, n_heads=2, max_seq_len=8, n_layers=2, batch_size=2,
                                  attention_mode="projected_predictive", predictive_covariance="passthrough",
                                  gauge_group="block_glk", family="gaussian_diagonal",
                                  content_link_chart="exponential", attention_residual=True, block_mlp_expansion=2)
    values.update(over)
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VFEModel(test_config(**values)).eval()
    with torch.no_grad():
        model.prior_bank.mu_embed.normal_(0.0, 1.0)
        model.prior_bank.sigma_log_embed.normal_(0.0, 0.5)
        model.prior_bank.phi_embed.normal_(0.0, 0.3)
        for op in model.relational_operators_by_layer:
            for p in op.parameters():
                p.add_(0.3 * torch.randn_like(p))
    return model.to(torch.float64)


def _random_inputs(N: int, H: int, d: int, seed: int = 0) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    K = H * d
    draw = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    beta = torch.softmax(draw(H, N, N).masked_fill(~torch.tril(torch.ones(N, N, dtype=torch.bool)), -math.inf), -1)
    return {"factor": draw(N, K, K) + 2.0 * torch.eye(K, dtype=torch.float64), "beta": beta,
            "send": draw(K, K), "receive": draw(K, K)}


def _brute_edge(inputs: Dict[str, torch.Tensor], i: int, j: int, residual: bool) -> float:
    r"""I(xi_j; y_i) from the explicit links A_ik = delta_ik I + O' D_ik T and two determinants."""
    factor, beta, T, O = (inputs[k] for k in ("factor", "beta", "send", "receive"))
    K, H = T.shape[0], beta.shape[0]
    eye = torch.eye(K, dtype=torch.float64)
    links = [O @ torch.diag(beta[:, i, k].repeat_interleave(K // H)) @ T + (eye if residual and k == i else 0 * eye)
             for k in range(beta.shape[-1])]
    terms = [A @ factor[k] @ factor[k].T @ A.T for k, A in enumerate(links)]
    total = sum(terms)
    return 0.5 * float(torch.linalg.slogdet(total).logabsdet - torch.linalg.slogdet(total - terms[j]).logabsdet)


@pytest.mark.parametrize("residual", [True, False])
def test_edge_information_equals_the_joint_gaussian_value(residual: bool) -> None:
    inputs = _random_inputs(N=5, H=2, d=3)
    got = it.edge_information(**inputs, residual=residual)
    for i in range(1, 5):
        for j in range(i):
            if not residual and i < 2:
                continue                        # one other sender cannot fill K dimensions without the residual
            assert float(got[i, j]) == pytest.approx(_brute_edge(inputs, i, j, residual), rel=1e-7, abs=1e-9)


def test_edge_information_is_zero_without_routing_weight_and_above_the_diagonal() -> None:
    inputs = _random_inputs(N=5, H=2, d=3)
    inputs["beta"][:, 4, 1] = 0.0
    got = it.edge_information(**inputs)
    assert float(got[4, 1]) == 0.0
    assert torch.equal(torch.triu(got), torch.zeros_like(got))
    assert float(got[4, 2]) > 0.0


def test_edge_information_respects_the_sender_distance() -> None:
    inputs = _random_inputs(N=6, H=2, d=2)
    full, near = it.edge_information(**inputs), it.edge_information(**inputs, max_distance=2)
    assert float(near[5, 2]) == 0.0
    assert float(near[5, 3]) == pytest.approx(float(full[5, 3]), rel=1e-10)


def test_captured_inputs_reproduce_the_models_attention_output() -> None:
    model = _model()
    tokens = torch.tensor([1, 4, 2, 6, 0, 3])
    layers = it.capture_layer_inputs(model, tokens)
    assert len(layers) == 2
    for layer in layers:
        K = layer.send.shape[0]
        sent = layer.canonical_in @ layer.send.T                                             # (N, K)
        pooled = torch.stack([torch.einsum("ij,js->is", layer.beta[h], sent[:, h * K // 2:(h + 1) * K // 2])
                              for h in range(2)], dim=1).reshape(sent.shape)
        out = layer.canonical_in + pooled @ layer.receive.T
        assert torch.allclose(out, layer.canonical_out, rtol=1e-9, atol=1e-10)
        assert layer.factor.shape == (6, K, K)


def test_captured_covariance_factor_is_the_reference_covariance() -> None:
    model = _model()
    tokens = torch.tensor([1, 4, 2, 6, 0, 3])
    frames = it.capture_layer_inputs(model, tokens, keep_frames=True)
    for layer in frames:
        cov = layer.factor @ layer.factor.transpose(-1, -2)                                  # (N, K, K)
        U_inv = layer.frame_inverse                                                          # (N, K, K)
        expected = U_inv @ torch.diag_embed(layer.sigma) @ U_inv.transpose(-1, -2)
        assert torch.allclose(cov, expected, rtol=1e-9, atol=1e-10)


def _brute_log_probs(model: VFEModel, window: torch.Tensor, position: int, token: int) -> torch.Tensor:
    changed = window.clone()
    changed[position] = token
    with torch.no_grad():
        return torch.log_softmax(model(changed[None])[0].double(), dim=-1)                    # (N, V)


def _transformer(*, seed: int = 0) -> torch.nn.Module:
    r"""A tiny float32 baseline transformer matched to the tiny gauge model's shape, moved off its initialization."""
    from vfe3.baseline import BaselineConfig, BaselineTransformer

    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = BaselineConfig.matched_to(test_config(
            vocab_size=V, embed_dim=4, n_heads=2, max_seq_len=8, n_layers=2, batch_size=2, block_mlp_expansion=2))
        model = BaselineTransformer(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5 * torch.randn_like(p))
    return model


@pytest.mark.parametrize("build", [_model, _transformer], ids=["gauge", "transformer"])
def test_token_information_equals_enumeration_over_the_vocabulary(build: Any) -> None:
    model = build()
    tokens = torch.tensor([1, 4, 2, 6, 0, 3, 5])
    j, context, horizon = 3, 3, 2
    window = tokens[j - context:j + horizon + 1][:context + horizon]                          # rows j-3 .. j+1
    got = it.token_information(model, tokens, j, context=context, horizon=horizon, n_substitutes=None)
    prior = _brute_log_probs(model, window, context, int(tokens[j]))[context - 1].exp()       # p(x_j | prefix)
    table = torch.stack([_brute_log_probs(model, window, context, b) for b in range(V)])      # (V, N, V)
    a = int(tokens[j])
    weights = prior.clone()
    pmi = 0.0
    for lag in range(horizon):
        row = context + lag
        mixture = (weights / weights.sum()) @ table[:, row].exp()                             # (V,)
        kl = float((table[a, row].exp() * (table[a, row] - mixture.log())).sum())
        assert got["kl"][lag] == pytest.approx(kl, rel=1e-6, abs=1e-6)                        # fp32 logits
        observed = int(tokens[j + lag + 1])
        gain = float(table[a, row, observed]) - math.log(float(mixture[observed]))
        assert got["gain"][lag] == pytest.approx(gain, rel=1e-6, abs=1e-6)
        assert got["nll"][lag] == pytest.approx(-float(table[a, row, observed]), rel=1e-6)
        pmi += gain
        weights = weights * table[:, row, observed].exp()                                     # condition on x_{j+lag+1}
    assert got["pmi"] == pytest.approx(pmi, rel=1e-6, abs=1e-6)
    assert got["surprisal"] == pytest.approx(-math.log(float(prior[a])), rel=1e-6)


def test_comparison_splits_the_loss_gap_into_what_each_model_gets_from_the_token() -> None:
    first = {"position": np.array([5, 9]), "token_id": np.array([0, 1]),
             "nll": np.array([[2.0, 1.0], [3.0, 1.0]]), "gain": np.array([[0.5, 0.0], [1.0, 0.2]])}
    second = {"position": np.array([5, 9]), "token_id": np.array([0, 1]),
              "nll": np.array([[1.5, 1.0], [2.0, 0.9]]), "gain": np.array([[0.8, 0.1], [1.9, 0.2]])}
    got = it.compare_substitution(first, second, {0: " the", 1: " ,"}.__getitem__)
    assert got["gap_by_lag"] == pytest.approx([0.75, 0.05])                    # nll_first - nll_second
    assert got["extra_from_token_by_lag"] == pytest.approx([0.6, 0.05])        # gain_second - gain_first
    assert got["gap_without_token_by_lag"] == pytest.approx([0.15, 0.0])
    assert got["gap"] == pytest.approx(0.8) and got["extra_from_token"] == pytest.approx(0.65)
    rows = {row["class"]: row for row in got["by_class"]}
    assert rows["function word"]["gap"] == pytest.approx(0.5) and rows["punctuation"]["extra"] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="positions"):
        it.compare_substitution(first, {**second, "position": np.array([5, 10])}, {0: " the", 1: " ,"}.__getitem__)


def test_token_information_is_zero_when_every_token_is_the_same_to_the_model() -> None:
    model = _model()
    with torch.no_grad():
        for bank in (model.prior_bank.mu_embed, model.prior_bank.sigma_log_embed, model.prior_bank.phi_embed):
            bank.copy_(bank[:1].expand_as(bank).clone())
    got = it.token_information(model, torch.tensor([1, 4, 2, 6, 0, 3, 5]), 3, context=3, horizon=2,
                               n_substitutes=None)
    assert got["kl"] == pytest.approx([0.0, 0.0], abs=1e-10)
    assert got["pmi"] == pytest.approx(0.0, abs=1e-10)


def test_sampled_token_information_never_exceeds_the_surprisal() -> None:
    model = _model()
    got = it.token_information(model, torch.tensor([1, 4, 2, 6, 0, 3, 5]), 3, context=3, horizon=3,
                               n_substitutes=4, generator=torch.Generator().manual_seed(0))
    assert all(value >= -1e-12 for value in got["kl"])
    assert got["pmi"] <= got["surprisal"] + 1e-9


def test_edge_records_sum_each_senders_information_over_its_later_receivers() -> None:
    model = _model()
    stream = torch.randint(0, V, (20,), generator=torch.Generator().manual_seed(1))
    records = it.edge_records(model, stream, starts=[0, 6], length=6, max_distance=2)
    assert records["token_id"].tolist() == stream[[0, 1, 2, 3, 6, 7, 8, 9]].tolist()    # complete horizons only
    assert records["info"].shape == records["weight"].shape == (8, 2)                     # (senders, layers)
    layer = it.capture_layer_inputs(model, stream[6:12])[1]
    info = it.edge_information(layer.factor, layer.beta, layer.send, layer.receive, max_distance=2)
    assert records["info"][5, 1] == pytest.approx(float(info[2, 1] + info[3, 1]), rel=1e-10)
    assert records["weight"][5, 1] == pytest.approx(float(layer.beta[:, 2:4, 1].sum(-1).mean()), rel=1e-10)


def test_substitution_records_keep_one_row_per_position() -> None:
    model = _model()
    stream = torch.randint(0, V, (20,), generator=torch.Generator().manual_seed(1))
    records = it.substitution_records(model, stream, positions=[4, 9], context=3, horizon=2, n_substitutes=None,
                                      seed=0)
    assert records["token_id"].tolist() == stream[[4, 9]].tolist() and records["kl"].shape == (2, 2)
    alone = it.token_information(model, stream, 9, context=3, horizon=2, n_substitutes=None)
    assert records["kl"][1].tolist() == pytest.approx(alone["kl"])
    assert records["pmi"][1] == pytest.approx(alone["pmi"])


def test_class_table_averages_within_each_token_class() -> None:
    pieces = {0: " the", 1: " ,", 2: " of"}
    rows = it.class_table(np.array([0, 1, 2, 1]), {"nats": np.array([1.0, 5.0, 3.0, 7.0])}, pieces.__getitem__)
    assert {row["class"]: (row["count"], row["nats"]) for row in rows} == {
        "function word": (2, 2.0), "punctuation": (2, 6.0)}


@pytest.mark.parametrize("build", [_model, _transformer], ids=["gauge", "transformer"])
def test_context_losses_are_the_losses_after_exactly_that_many_tokens(build: Any) -> None:
    model = build()
    stream = torch.randint(0, V, (30,), generator=torch.Generator().manual_seed(2))
    targets, contexts = [8, 13, 21], [1, 3, 8]
    got = it.context_losses(model, stream, targets, contexts, batch_tokens=6)     # several batches per context
    assert got.shape == (3, 3)
    for row, t in enumerate(targets):
        for column, k in enumerate(contexts):
            with torch.no_grad():
                logits = model(stream[t - k:t][None])[0, -1].double()
            expected = -float(torch.log_softmax(logits, -1)[stream[t]])
            assert got[row, column] == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_context_comparison_reads_the_loss_gap_and_how_it_grows_with_context() -> None:
    first = np.array([[5.0, 4.0, 3.0], [6.0, 4.0, 2.5]])                           # (targets, contexts 1, 8, 64)
    second = np.array([[5.0, 4.0, 2.0], [6.5, 3.5, 2.0]])
    got = it.compare_context_losses(first, second, contexts=[1, 8, 64], token_ids=np.array([0, 1]),
                                    decode={0: " the", 1: " ,"}.__getitem__, pivot=8)
    assert got["gap"] == pytest.approx([-0.25, 0.25, 0.75])                        # first - second
    assert got["gap_added_by_band"] == pytest.approx([0.5, 0.5])                   # 1->8, 8->64
    assert got["loss_first"] == pytest.approx([5.5, 4.0, 2.75])
    rows = {row["class"]: row for row in got["by_class"]}
    assert rows["function word"]["gap_at_pivot"] == pytest.approx(0.0)
    assert rows["function word"]["gap_at_longest"] == pytest.approx(1.0)
    assert rows["punctuation"]["gap_added_beyond_pivot"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="pivot"):
        it.compare_context_losses(first, second, contexts=[1, 8, 64], token_ids=np.array([0, 1]),
                                  decode={0: " the", 1: " ,"}.__getitem__, pivot=5)


def test_token_classes() -> None:
    cases = {"\n": "newline", " ,": "punctuation", " 1999": "number", " the": "function word", "The": "function word",
             " London": "capitalized word", " river": "content word", "ing": "word piece"}
    assert {piece: it.token_class(piece) for piece in cases} == cases


def test_ranking_orders_token_types_by_their_mean_and_drops_rare_ones() -> None:
    rows = it.rank_types(np.array([5, 5, 2, 2, 2, 9]), np.array([1.0, 3.0, 0.1, 0.2, 0.3, 50.0]), min_count=2)
    assert [row["token_id"] for row in rows] == [5, 2]
    assert rows[0]["mean"] == pytest.approx(2.0) and rows[0]["count"] == 2
    assert rows[1]["sem"] == pytest.approx(np.std([0.1, 0.2, 0.3], ddof=1) / math.sqrt(3))
