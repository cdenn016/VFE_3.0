"""Native-block and derivative parity for tiny, randomly initialized HF models."""

from typing import Any

import pytest
import torch

from route_dependence import prepare_transformers

prepare_transformers()
pytest.importorskip("transformers")
from transformers import GPT2Config, GPT2Model, GPTNeoXConfig, GPTNeoXModel

from route_dependence.hf_models import HFAdapter


def test_identity_norm_tangent_preserves_small_value_at_large_residual() -> None:
    """The identity tangent must not subtract and re-add a large residual."""
    from route_dependence.hf_models import _norm

    norm = torch.nn.LayerNorm(8)
    x = (torch.arange(40).float().reshape(5,8)*1e5).requires_grad_(True)
    expected = norm(x)
    actual = _norm(norm,x,True)
    assert torch.equal(actual,expected)
    tangent = torch.autograd.functional.jvp(lambda z:_norm(norm,z,True),x,torch.ones_like(x))[1]
    torch.testing.assert_close(tangent,torch.ones_like(x))


def test_random_initialization_overrides_checkpoint_half_dtype() -> None:
    from route_dependence.hf_models import random_model

    cfg = GPTNeoXConfig(vocab_size=7,hidden_size=8,num_hidden_layers=2,
                       num_attention_heads=2,intermediate_size=8,rotary_pct=.5,dtype="float16")
    model = random_model(cfg,6)
    assert {p.dtype for p in model.parameters()} == {torch.float32}


@pytest.fixture(params=["gpt2", "gpt_neox"])
def adapter(request: Any) -> HFAdapter:
    """No checkpoint download and no production-sized model construction."""
    torch.manual_seed(704)
    if request.param == "gpt2":
        config = GPT2Config(
            vocab_size=7, n_positions=8, n_embd=8, n_layer=2, n_head=2,
            n_inner=8, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        )
        config._attn_implementation = "eager"
        model = GPT2Model(config)
    else:
        config = GPTNeoXConfig(
            vocab_size=7, max_position_embeddings=8, hidden_size=8,
            num_hidden_layers=2, num_attention_heads=2, intermediate_size=8,
            rotary_pct=0.5, hidden_dropout=0.0, attention_dropout=0.0,
            use_parallel_residual=True,
        )
        config._attn_implementation = "eager"
        model = GPTNeoXModel(config)
    return HFAdapter(model.double())


def test_hf_native_hidden_captures_inputs_and_before_final_norm(adapter: HFAdapter) -> None:
    """Catches capturing post-final-LN output as the last raw block state."""
    ids = torch.tensor([0, 2, 4, 2, 6])
    hidden = adapter.native_hidden(ids)
    assert len(hidden) == 3
    torch.testing.assert_close(hidden[0], adapter.embed(ids))
    for layer in range(2):
        torch.testing.assert_close(hidden[layer + 1], adapter.native_layer(layer, hidden[layer]))
    final_norm = (
        adapter.model.ln_f if adapter.model.config.model_type == "gpt2"
        else adapter.model.final_layer_norm
    )
    native = adapter.model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    torch.testing.assert_close(final_norm(hidden[-1]), native)
    assert all(not p.requires_grad for p in adapter.model.parameters())


def test_hf_manual_native_parity_for_all_derivative_toggles(adapter: HFAdapter) -> None:
    """Catches omitted biases, wrong QKV layout, RoPE or residual ordering."""
    x = adapter.embed(torch.tensor([0, 2, 4, 2, 6])).detach()
    for layer in range(2):
        native = adapter.native_layer(layer, x)
        for freeze_routing in (False, True):
            for bypass_local in (False, True):
                actual, beta = adapter.evaluate(layer, x, freeze_routing, bypass_local)
                torch.testing.assert_close(actual, native, atol=2e-12, rtol=2e-12)
                assert beta.shape == (2, 5, 5)
                torch.testing.assert_close(beta.sum(-1), torch.ones_like(beta[..., 0]))
                assert torch.count_nonzero(torch.triu(beta, diagonal=1)) == 0
        x = native.detach()


def test_hf_head_maps_have_column_action_and_correct_value_slices(adapter: HFAdapter) -> None:
    """Catches the GPT-2 Conv1D transpose and NeoX interleaved value slices."""
    layer = adapter.layers[0]
    maps = adapter.head_maps(0)
    probe = torch.tensor([1.0, -0.5, 0.3, 0.2, -0.7, 0.8, 0.1, -0.4], dtype=torch.float64)
    assert maps.shape == (2, 8, 8)
    for head in range(2):
        if adapter.model.config.model_type == "gpt2":
            value = (probe @ layer.attn.c_attn.weight[:, 16:24]).reshape(2, 4)[head]
            explicit = value @ layer.attn.c_proj.weight[head * 4:(head + 1) * 4]
        else:
            qkv = (layer.attention.query_key_value.weight @ probe).reshape(2, 3, 4)
            values = torch.zeros(2, 4, dtype=torch.float64)
            values[head] = qkv[head, 2]
            explicit = layer.attention.dense.weight @ values.flatten()
        torch.testing.assert_close(maps[head] @ probe, explicit)


def test_hf_stop_gradient_toggles_change_jacobians_without_changing_values(adapter: HFAdapter) -> None:
    """Catches a toggle that changes forward values or never detaches its branch."""
    x = adapter.embed(torch.tensor([0, 2, 4, 2, 6])).detach().requires_grad_(True)
    probe = torch.arange(40, dtype=torch.float64).reshape(5, 8).sin()
    results: dict[tuple[bool, bool], torch.Tensor] = {}
    for freeze in (False, True):
        for bypass in (False, True):
            function = lambda z: adapter.evaluate(0, z, freeze, bypass)[0]
            _, tangent = torch.autograd.functional.jvp(function, x, probe)
            results[freeze, bypass] = tangent
    assert (results[False, False] - results[True, False]).norm() > 1e-9
    assert (results[False, False] - results[False, True]).norm() > 1e-5
    assert (results[True, False] - results[True, True]).norm() > 1e-5


def test_hf_native_capture_does_not_leave_hooks(adapter: HFAdapter) -> None:
    """Catches a capture leaking hooks into later JVP block evaluations."""
    counts = [(len(layer._forward_hooks), len(layer._forward_pre_hooks)) for layer in adapter.layers]
    adapter.native_hidden(torch.tensor([0, 1, 2, 3, 4]))
    assert counts == [(len(layer._forward_hooks), len(layer._forward_pre_hooks)) for layer in adapter.layers]


def test_hf_full_jvp_matches_native_block(adapter: HFAdapter) -> None:
    """Native forward parity alone cannot certify a measurement derivative."""
    x = adapter.embed(torch.tensor([0, 2, 4, 2, 6])).detach()
    v = torch.arange(40, dtype=torch.float64).reshape(5, 8).sin()
    for layer in range(2):
        measured = torch.autograd.functional.jvp(lambda z: adapter.evaluate(layer, z)[0], x, v)[1]
        native = torch.autograd.functional.jvp(lambda z: adapter.native_layer(layer, z), x, v)[1]
        torch.testing.assert_close(measured, native, atol=1e-10, rtol=1e-10)
