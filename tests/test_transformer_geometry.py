r"""Attention-map geometry (:mod:`vfe3.posthoc.transformer_geometry`) on tiny CPU inputs, in float64.

The spectral and projector diagnostics are checked against matrices with known answers. Each weight extractor is
checked against its library's own forward pass on a single token, where attention puts weight 1 on that token and
the layer output is exactly :math:`\sum_h W_O^h W_V^h x` (biases zeroed): ``vfe3.baseline.BaselineAttention`` at
K=8 with two heads, Hugging Face GPT-2 and GPT-NeoX at hidden size 8 with two heads and one layer, and a synthetic
TransformerLens state. The VFE extractor is checked on a synthetic K=4, two-head relational state in the affine
and exponential charts.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

from vfe3.posthoc import transformer_geometry as tg

# transformers otherwise probes TensorFlow, whose DLLs fail to load in the anaconda interpreter (a handled
# 0xc0000139 that faulthandler prints as a fatal-exception stack); no test here needs TensorFlow.
os.environ.setdefault("USE_TF", "0")


def _ov(layers: List[tg.LayerMaps], layer: int = 0) -> np.ndarray:
    _, _, W_V, W_O = layers[layer]
    return np.einsum("hkd,hdm->km", W_O, W_V)                              # (K, K)


# ----------------------------------------------------------------------------------------------
# Diagnostics with known answers
# ----------------------------------------------------------------------------------------------

def test_culver_spectrum_separates_real_log_from_principal_log() -> None:
    odd = tg.culver_spectrum(np.diag([-2.0, 3.0, 4.0]))
    assert odd["culver_real_log_obstructed"] and odd["principal_log_obstructed"]
    assert odd["n_neg_real_eigs"] == 1 and odd["det_sign"] < 0

    # -I_2 = exp of a rotation generator by pi: a real logarithm exists, the principal one does not.
    pair = tg.culver_spectrum(np.diag([-1.0, -1.0, 2.0]))
    assert not pair["culver_real_log_obstructed"] and pair["principal_log_obstructed"]
    assert pair["max_neg_cluster_size"] == 2

    angle = math.pi - 0.1                                                  # complex pair near -1
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    complex_pair = tg.culver_spectrum(rotation)
    assert not complex_pair["culver_real_log_obstructed"] and not complex_pair["principal_log_obstructed"]

    assert tg.culver_spectrum(np.diag([0.0, 1.0]))["culver_real_log_obstructed"]


def test_oblique_projector_norm_is_the_inverse_sine_of_the_head_angle() -> None:
    theta = math.radians(30.0)
    T = np.array([[1.0, 0.0], [math.cos(theta), math.sin(theta)]])         # two heads of width 1
    np.testing.assert_allclose(tg.oblique_projector_norms(T, 2), [2.0, 2.0], rtol=1e-12)

    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((6, 6)))
    np.testing.assert_allclose(tg.oblique_projector_norms(Q, 3), np.ones(3), rtol=1e-12)


def test_layer_geometry_uses_identity_only_for_the_residual_layer() -> None:
    rng = np.random.default_rng(1)
    H, d, K = 2, 2, 4
    W_Q, W_K, W_V = (rng.standard_normal((H, d, K)) for _ in range(3))
    W_O = rng.standard_normal((H, K, d))
    OV = np.einsum("hkd,hdm->km", W_O, W_V)
    with_identity = tg.layer_geometry(W_Q, W_K, W_V, W_O, residual_identity=True)
    without = tg.layer_geometry(W_Q, W_K, W_V, W_O, residual_identity=False)
    assert with_identity["full_ov"]["det_sign"] == np.sign(np.linalg.det(np.eye(K) + OV))
    assert without["full_ov"]["det_sign"] == np.sign(np.linalg.det(OV))
    assert with_identity["oblique_projectors"]["pi_norm_median"] >= 1.0


def test_summarize_layers_without_square_stack_reports_no_projectors() -> None:
    rng = np.random.default_rng(2)
    layers = [(rng.standard_normal((2, 1, 4)), rng.standard_normal((2, 1, 4)), rng.standard_normal((2, 1, 4)),
               rng.standard_normal((2, 4, 1)))]                             # H d = 2 < K = 4
    summary = tg.summarize_layers(layers)["summary"]
    assert summary["cond_T_median"] is None and summary["pi_norm_median"] is None
    assert "n/a" in tg.format_summary("tiny", summary)


# ----------------------------------------------------------------------------------------------
# Extractors against their libraries' forward passes
# ----------------------------------------------------------------------------------------------

def test_baseline_layers_reproduce_single_token_attention(tmp_path: Path) -> None:
    from vfe3.baseline import BaselineAttention

    torch.manual_seed(0)
    attn = BaselineAttention(8, 2, init_std=0.3, out_std=0.3).double()
    u = torch.randn(1, 1, 8, dtype=torch.float64)                          # (B, N, K)
    prior = torch.zeros(2, 1, 1, dtype=torch.float32)                      # (H, N, N)
    out = attn(u, prior)[0, 0].detach().numpy()                            # (K,)
    state = {f"blocks.0.attn.{k}": v for k, v in attn.state_dict().items()}
    layers = tg.baseline_layers(state, 2)
    np.testing.assert_allclose(_ov(layers) @ u[0, 0].numpy(), out, rtol=1e-12, atol=1e-14)

    torch.save({"model_state": state, "config": {"n_heads": 2}}, tmp_path / "best_model.pt")
    np.testing.assert_array_equal(_ov(tg.baseline_checkpoint_layers(tmp_path / "best_model.pt")), _ov(layers))
    torch.save({"model_state": state, "config": {}}, tmp_path / "no_heads.pt")
    with pytest.raises(ValueError, match="n_heads"):
        tg.baseline_checkpoint_layers(tmp_path / "no_heads.pt")


def test_gpt2_layers_reproduce_single_token_attention() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_embd=8, n_head=2, n_layer=1, n_positions=4, vocab_size=10,
                                  attn_implementation="eager")
    model = transformers.GPT2Model(cfg).double().eval()
    attn = model.h[0].attn
    with torch.no_grad():
        attn.c_attn.bias.zero_()
        attn.c_proj.bias.zero_()
        x = torch.randn(1, 1, 8, dtype=torch.float64)
        out = attn(x)[0][0, 0].numpy()
    np.testing.assert_allclose(_ov(tg.gpt2_layers(model)) @ x[0, 0].numpy(), out, rtol=1e-12, atol=1e-14)


def test_gpt_neox_layers_reproduce_single_token_attention_and_naive_split_does_not() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPTNeoXConfig(hidden_size=8, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16,
                                     vocab_size=10, max_position_embeddings=4, rotary_pct=0.5,
                                     attn_implementation="eager")
    model = transformers.GPTNeoXModel(cfg).double().eval()
    attn = model.layers[0].attention
    with torch.no_grad():
        attn.query_key_value.bias.zero_()
        attn.dense.bias.zero_()
        x = torch.randn(1, 1, 8, dtype=torch.float64)
        position_embeddings = model.rotary_emb(x, torch.zeros(1, 1, dtype=torch.long))
        out = attn(x, attention_mask=None, position_embeddings=position_embeddings)[0][0, 0].numpy()
    xv = x[0, 0].numpy()
    np.testing.assert_allclose(_ov(tg.gpt_neox_layers(model)) @ xv, out, rtol=1e-12, atol=1e-14)

    W = attn.query_key_value.weight.detach().numpy()                       # (3K, K)
    naive_ov = attn.dense.weight.detach().numpy() @ W[16:24]               # contiguous last third as values
    assert not np.allclose(naive_ov @ xv, out)


def test_transformer_lens_layers_match_the_row_vector_convention() -> None:
    rng = np.random.default_rng(3)
    H, K, d = 2, 4, 2
    tl = {f"blocks.0.attn.W_{n}": torch.from_numpy(rng.standard_normal((H, K, d))) for n in "QKV"}
    tl["blocks.0.attn.W_O"] = torch.from_numpy(rng.standard_normal((H, d, K)))
    x = rng.standard_normal(K)
    expected = sum((x @ tl["blocks.0.attn.W_V"][h].numpy()) @ tl["blocks.0.attn.W_O"][h].numpy() for h in range(H))
    np.testing.assert_allclose(_ov(tg.transformer_lens_layers(tl)) @ x, expected, rtol=1e-12)


def test_transformer_lens_state_is_read_from_a_cache_without_refs(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    rng = np.random.default_rng(5)
    tl = {f"blocks.0.attn.W_{n}": torch.from_numpy(rng.standard_normal((2, 4, 2))) for n in "QKV"}
    tl["blocks.0.attn.W_O"] = torch.from_numpy(rng.standard_normal((2, 2, 4)))
    snapshot = tmp_path / "models--org--tiny" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)                                            # no refs/main, as in the real cache
    torch.save(tl, snapshot / "model_final.pth")
    state = tg.load_transformer_lens_state("org/tiny")
    torch.testing.assert_close(state["blocks.0.attn.W_O"], tl["blocks.0.attn.W_O"])

    (snapshot.parent / "def456").mkdir()
    with pytest.raises(ValueError, match="expected one cached snapshot"):
        tg.load_transformer_lens_state("org/tiny")


def _vfe_state(seed: int = 4) -> dict:
    g = torch.Generator().manual_seed(seed)
    H, d, K = 2, 2, 4
    T = torch.eye(K, dtype=torch.float64) + 0.2 * torch.randn(K, K, generator=g, dtype=torch.float64)
    O = 0.3 * torch.randn(K, K, generator=g, dtype=torch.float64)
    return {
        "relational_operators.raw_score_q": torch.randn(H, d, K, generator=g, dtype=torch.float64),
        "relational_operators.raw_score_k": torch.randn(H, d, K, generator=g, dtype=torch.float64),
        "relational_operators.T": T.reshape(H, d, K),                               # row stack
        "relational_operators.O": O.reshape(K, H, d).permute(1, 0, 2).contiguous(),  # column stack
    }


def test_vfe_layers_give_the_chart_link(tmp_path: Path) -> None:
    state = _vfe_state()
    T = state["relational_operators.T"].reshape(4, 4)
    O = state["relational_operators.O"].permute(1, 0, 2).reshape(4, 4)

    torch.save({"model_state": state, "config": {"content_link_chart": "exponential"}}, tmp_path / "exp.pt")
    layers = tg.vfe_layers(tmp_path / "exp.pt")
    np.testing.assert_allclose(_ov(layers), torch.linalg.matrix_exp(O @ T).numpy(), rtol=1e-10, atol=1e-12)
    summary = tg.summarize_layers(layers, residual_identity=False)["summary"]
    assert summary["full_ov_culver_obstructed_layers"] == 0                 # e^{OT} has the real log OT

    snapshots = tmp_path / "map_snapshots"
    snapshots.mkdir()
    torch.save({"state": state, "step": 5}, snapshots / "step_5.pt")
    with pytest.raises(ValueError, match="content_link_chart"):
        tg.vfe_layers(snapshots)
    np.testing.assert_allclose(_ov(tg.vfe_layers(snapshots, "affine")), (O @ T).numpy(), rtol=1e-12)
    with pytest.raises(ValueError, match="contradicts"):
        tg.vfe_layers(tmp_path / "exp.pt", "affine")


def test_analyze_source_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        tg.analyze_source("bert", "nowhere")
