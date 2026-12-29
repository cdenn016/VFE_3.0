"""Tiny CPU checks for the unprocessed Redwood shortformer attention control."""

from typing import Any

import pytest
import torch

from route_dependence.attention_only import AttentionOnlyAdapter, random_state


@pytest.fixture
def tiny() -> AttentionOnlyAdapter:
    """Use two layers, two heads, width eight, seven tokens, and five positions."""
    config: dict[str, Any] = {
        "n_layers": 2, "d_model": 8, "n_heads": 2, "d_head": 4,
        "n_ctx": 5, "d_vocab": 7, "eps": 1e-5, "attn_only": True,
        "normalization_type": "LN", "positional_embedding_type": "shortformer",
        "attention_dir": "causal", "use_attn_scale": True,
        "scale_attn_by_inverse_layer_idx": False, "init_mode": "gpt2",
        "initializer_range": 0.2,
    }
    state = {name: value.double() for name, value in random_state(config, 481).items()}
    # Nonzero biases and LN affine weights catch omitted trained parameters.
    for layer in range(2):
        prefix = f"blocks.{layer}."
        state[prefix + "ln1.w"] = torch.linspace(0.7, 1.3, 8, dtype=torch.float64)
        state[prefix + "ln1.b"] = torch.linspace(-0.1, 0.15, 8, dtype=torch.float64)
        for name in ("b_Q", "b_K", "b_V"):
            state[prefix + "attn." + name] = torch.linspace(-0.12, 0.13, 8, dtype=torch.float64).reshape(2, 4)
        state[prefix + "attn.b_O"] = torch.linspace(-0.05, 0.04, 8, dtype=torch.float64)
    return AttentionOnlyAdapter(config, state)


def explicit_block(adapter: AttentionOnlyAdapter, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An independent loop expansion catches transposes and wrong shortformer placement."""
    state = adapter.state
    prefix = f"blocks.{layer}."
    centered = x - x.mean(dim=-1, keepdim=True)
    normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
    normalized = normalized * state[prefix + "ln1.w"] + state[prefix + "ln1.b"]
    position = state["pos_embed.W_pos"][:x.shape[0]]
    output = torch.zeros_like(x)
    patterns = []
    for head in range(2):
        q = (normalized + position) @ state[prefix + "attn.W_Q"][head] + state[prefix + "attn.b_Q"][head]
        k = (normalized + position) @ state[prefix + "attn.W_K"][head] + state[prefix + "attn.b_K"][head]
        v = normalized @ state[prefix + "attn.W_V"][head] + state[prefix + "attn.b_V"][head]
        scores = q @ k.T / 2.0
        scores = scores.masked_fill(torch.triu(torch.ones_like(scores, dtype=torch.bool), diagonal=1), -torch.inf)
        beta = scores.softmax(dim=-1)
        output = output + beta @ v @ state[prefix + "attn.W_O"][head]
        patterns.append(beta)
    return x + output + state[prefix + "attn.b_O"], torch.stack(patterns)


def test_shortformer_block_matches_expansion_and_is_causal(tiny: AttentionOnlyAdapter) -> None:
    """Catches adding positions to V/residual, wrong mask, or omitted LN/biases."""
    ids = torch.tensor([0, 1, 5, 1, 6])
    x = tiny.embed(ids)
    torch.testing.assert_close(x, tiny.state["embed.W_E"][ids])
    for layer in range(2):
        expected, expected_beta = explicit_block(tiny, layer, x)
        for freeze in (False, True):
            for bypass in (False, True):
                actual, beta = tiny.evaluate(layer, x, freeze, bypass)
                torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
                torch.testing.assert_close(beta, expected_beta, rtol=2e-12, atol=2e-12)
                assert torch.count_nonzero(torch.triu(beta, diagonal=1)) == 0
                torch.testing.assert_close(beta.sum(-1), torch.ones_like(beta[..., 0]))
        torch.testing.assert_close(tiny.native_layer(layer, x), expected, rtol=2e-12, atol=2e-12)
        x = expected


def test_head_maps_have_column_action_and_exclude_ln(tiny: AttentionOnlyAdapter) -> None:
    """Catches reversing OV or accidentally absorbing LN into linear content maps."""
    probe = torch.tensor([0.2, -0.1, 0.7, 0.4, -0.5, 0.8, 0.3, -0.9], dtype=torch.float64)
    maps = tiny.head_maps(0)
    assert maps.shape == (2, 8, 8)
    for head in range(2):
        value = probe @ tiny.state["blocks.0.attn.W_V"][head]
        expected = value @ tiny.state["blocks.0.attn.W_O"][head]
        torch.testing.assert_close(maps[head] @ probe, expected)


def test_toggles_split_routing_and_normalization_derivatives(tiny: AttentionOnlyAdapter) -> None:
    """Catches detaching the value branch or a normalization toggle with no effect."""
    x = tiny.embed(torch.tensor([0, 1, 5, 1, 6])).detach().requires_grad_(True)
    probe = torch.arange(40, dtype=torch.float64).reshape(5, 8).cos()
    tangents: dict[tuple[bool, bool], torch.Tensor] = {}
    for freeze in (False, True):
        for bypass in (False, True):
            function = lambda z: tiny.evaluate(0, z, freeze, bypass)[0]
            _, tangents[freeze, bypass] = torch.autograd.functional.jvp(function, x, probe)
    assert (tangents[False, False] - tangents[True, False]).norm() > 1e-7
    assert (tangents[True, False] - tangents[True, True]).norm() > 1e-5
    # With routing frozen and LN derivative bypassed, the entire derivative is I+A.
    beta = tiny.evaluate(0, x, True, True)[1]
    expected = probe.clone()
    for head in range(2):
        expected = expected + beta[head] @ probe @ tiny.state["blocks.0.attn.W_V"][head] @ tiny.state["blocks.0.attn.W_O"][head]
    torch.testing.assert_close(tangents[True, True], expected, rtol=2e-12, atol=2e-12)


def test_native_hidden_contains_raw_block_outputs(tiny: AttentionOnlyAdapter) -> None:
    """Catches applying final LN or position embeddings to saved residual states."""
    ids = torch.tensor([0, 1, 5, 1, 6])
    hidden = tiny.native_hidden(ids)
    assert len(hidden) == 3
    expected = tiny.state["embed.W_E"][ids]
    torch.testing.assert_close(hidden[0], expected)
    for layer in range(2):
        expected, _ = explicit_block(tiny, layer, expected)
        torch.testing.assert_close(hidden[layer + 1], expected)


def test_random_state_is_reproducible_without_changing_global_rng(tiny: AttentionOnlyAdapter) -> None:
    """Catches accidentally reusing trained weights or global RNG side effects."""
    before = torch.random.get_rng_state().clone()
    first = random_state(tiny.config, 7)
    second = random_state(tiny.config, 7)
    third = random_state(tiny.config, 8)
    assert torch.equal(before, torch.random.get_rng_state())
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
    assert not torch.equal(first["embed.W_E"], third["embed.W_E"])
    torch.testing.assert_close(first["blocks.0.ln1.w"], torch.ones(8))
    assert torch.count_nonzero(first["blocks.0.attn.b_V"]) == 0


def test_unsupported_architecture_and_malformed_weights_are_rejected(tiny: AttentionOnlyAdapter) -> None:
    """Catches silently measuring the wrong architecture or malformed state slices."""
    with pytest.raises(ValueError, match="shortformer"):
        AttentionOnlyAdapter({**tiny.config, "positional_embedding_type": "standard"}, tiny.state)
    bad = {**tiny.state, "blocks.0.attn.W_V": torch.zeros(2, 4, 8)}
    with pytest.raises(ValueError, match="blocks.0.attn.W_V"):
        AttentionOnlyAdapter(tiny.config, bad)
