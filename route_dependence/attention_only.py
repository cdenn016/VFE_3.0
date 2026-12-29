r"""The unprocessed Redwood two-layer, attention-only shortformer control.

The native checkpoint is ``NeelNanda/redwood-attn-only-2l`` with artifacts
``config.json`` and ``model_final.pth``. The caller pins its immutable Hub
revision. This module neither imports TransformerLens nor changes its weights
by folding LN, centering writes, or folding value biases.

Architecture sources, consulted before implementing this adapter:
https://huggingface.co/NeelNanda/redwood-attn-only-2l/blob/cff40bd821a56005cca45e728bacfd7570c41330/config.json
https://github.com/TransformerLensOrg/TransformerLens/blob/v2.15.4/transformer_lens/components/transformer_block.py
https://github.com/TransformerLensOrg/TransformerLens/blob/v2.15.4/transformer_lens/components/abstract_attention.py
https://github.com/TransformerLensOrg/TransformerLens/blob/v2.15.4/transformer_lens/HookedTransformer.py

Shortformer positions enter Q and K after LN; they never enter V or the residual
stream. ``head_maps`` returns column-action linear content maps only. LN and all
biases participate in the block Jacobian, but do not enter those linear maps.
"""

import json
import math
import re
from typing import Any

import torch
import torch.nn.functional as F


def _required_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Describe exactly the state needed for raw residual block measurements."""
    d_model = int(config["d_model"])
    n_heads = int(config["n_heads"])
    d_head = int(config["d_head"])
    shapes = {
        "embed.W_E": (int(config["d_vocab"]), d_model),
        "pos_embed.W_pos": (int(config["n_ctx"]), d_model),
    }
    for layer in range(int(config["n_layers"])):
        prefix = f"blocks.{layer}."
        shapes[prefix + "ln1.w"] = (d_model,)
        shapes[prefix + "ln1.b"] = (d_model,)
        for letter in ("Q", "K", "V"):
            shapes[prefix + f"attn.W_{letter}"] = (n_heads, d_model, d_head)
            shapes[prefix + f"attn.b_{letter}"] = (n_heads, d_head)
        shapes[prefix + "attn.W_O"] = (n_heads, d_head, d_model)
        shapes[prefix + "attn.b_O"] = (d_model,)
    return shapes


def random_state(config: dict[str, Any], seed: int) -> dict[str, torch.Tensor]:
    r"""Draw the GPT-2 initialization law for all measured control tensors.

TransformerLens ``init_mode='gpt2'`` draws every matrix ``W_*`` independently
from ``N(0, initializer_range**2)``, sets LN scales to one, and biases to zero.
The local CPU generator avoids changing global RNG state. This reproduces that
distribution, not the unknown original training initialization or its draw order.
The final LN and vocabulary readout are outside the measured residual blocks.
"""
    if config.get("init_mode", "gpt2") != "gpt2":
        raise ValueError("The attention-only random control requires init_mode='gpt2'.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scale = float(config.get("initializer_range", 0.8 / math.sqrt(int(config["d_model"]))))
    state: dict[str, torch.Tensor] = {}
    for name, shape in _required_shapes(config).items():
        if "W_" in name:
            state[name] = torch.randn(shape, generator=generator, dtype=torch.float32) * scale
        elif name.endswith("ln1.w"):
            state[name] = torch.ones(shape, dtype=torch.float32)
        else:
            state[name] = torch.zeros(shape, dtype=torch.float32)
    return state


class AttentionOnlyAdapter:
    """Residual-block adapter for the native LN shortformer checkpoint format."""

    def __init__(self, config: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
        if config.get("positional_embedding_type") != "shortformer":
            raise ValueError("The attention-only adapter requires shortformer positions.")
        if config.get("normalization_type") != "LN" or not config.get("attn_only"):
            raise ValueError("The attention-only adapter requires attn_only=True and normalization_type='LN'.")
        if config.get("attention_dir", "causal") != "causal":
            raise ValueError("The attention-only adapter requires causal attention.")
        if config.get("use_local_attn", False) or config.get("parallel_attn_mlp", False):
            raise ValueError("Local attention and parallel MLP blocks are unsupported by this control.")
        if config.get("use_normalization_before_and_after", False):
            raise ValueError("Post-attention normalization is unsupported by this control.")
        if int(config["n_heads"]) * int(config["d_head"]) != int(config["d_model"]):
            raise ValueError("The control requires n_heads * d_head == d_model.")
        self.config = dict(config)
        self.layers = list(range(int(config["n_layers"])))
        self.state: dict[str, torch.Tensor] = {}
        device_dtype: tuple[torch.device, torch.dtype] | None = None
        for name, shape in _required_shapes(config).items():
            if name not in state:
                raise ValueError(f"Missing control tensor {name}.")
            tensor = state[name]
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError(f"Control tensor {name} must have shape {shape}.")
            if tensor.dtype not in (torch.float32, torch.float64):
                raise ValueError("Use float32 or float64 for route Jacobian measurements.")
            if device_dtype is None:
                device_dtype = (tensor.device, tensor.dtype)
            elif device_dtype != (tensor.device, tensor.dtype):
                raise ValueError("All measured control tensors must share a device and dtype.")
            self.state[name] = tensor.detach()
        self.shortformer_position: torch.Tensor | None = None

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        revision: str,
        trained: bool = True,
        seed: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AttentionOnlyAdapter":
        """Load a pinned native state, or an independent random control of its architecture.

        The caller controls approval and GPU selection. No model is downloaded or
        device queried at module import. ``weights_only=True`` loads the native
        state dictionary. Unembedding and final-LN tensors are not moved to the
        measurement device because the measurements stop at raw block outputs.
        """
        from huggingface_hub import hf_hub_download

        if re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
            raise ValueError("Pin revision to an immutable 40-character Hub commit SHA.")
        config_path = hf_hub_download(repo_id, filename="config.json", revision=revision)
        with open(config_path, encoding="utf-8") as handle:
            config: dict[str, Any] = json.load(handle)
        if trained:
            weights_path = hf_hub_download(repo_id, filename="model_final.pth", revision=revision)
            payload = torch.load(weights_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ValueError("The native attention-only checkpoint must be a state dictionary.")
            state = {name: payload[name].to(device=device, dtype=dtype) for name in _required_shapes(config) if name in payload}
        else:
            state = {name: tensor.to(device=device, dtype=dtype) for name, tensor in random_state(config, seed).items()}
        return cls(config, state)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Return token-only residuals [N,D] and retain QK positions [N,D]."""
        if ids.ndim != 1 or ids.numel() == 0 or ids.numel() > int(self.config["n_ctx"]):
            raise ValueError("Provide one nonempty, unpadded token window within n_ctx.")
        self.shortformer_position = self.state["pos_embed.W_pos"][:ids.numel()]
        return self.state["embed.W_E"][ids.to(device=self.state["embed.W_E"].device)]

    def _position(self, x: torch.Tensor) -> torch.Tensor:
        """Reject a stale position context rather than silently changing coordinates."""
        if self.shortformer_position is None or self.shortformer_position.shape != x.shape:
            raise ValueError("Call embed(ids) for this window before evaluating a block.")
        return self.shortformer_position

    def evaluate(
        self,
        layer: int,
        x: torch.Tensor,
        freeze_routing: bool = False,
        bypass_local: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Evaluate ``y=x+attention(LN(x),position)`` with derivative-only toggles.

        Freezing routing detaches beta. Bypassing local operations replaces LN's
        derivative by identity via ``x + stopgrad(LN(x)-x)``. Both retain native
        forward values. This control has no MLP; its local derivative is LN only.
        """
        prefix = f"blocks.{layer}."
        position = self._position(x)
        centered = x - x.mean(dim=-1, keepdim=True)
        normalized = centered / (centered.square().mean(dim=-1, keepdim=True) + float(self.config["eps"])).sqrt()
        normalized = normalized * self.state[prefix + "ln1.w"] + self.state[prefix + "ln1.b"]
        if bypass_local:
            normalized = normalized.detach() + (x - x.detach())
        qk_input = normalized + position
        # Q,K,V: [H,N,d]; beta: [H,N,N], with query index before source index.
        q = torch.einsum("nd,hdf->hnf", qk_input, self.state[prefix + "attn.W_Q"]) + self.state[prefix + "attn.b_Q"][:, None]
        k = torch.einsum("nd,hdf->hnf", qk_input, self.state[prefix + "attn.W_K"]) + self.state[prefix + "attn.b_K"][:, None]
        v = torch.einsum("nd,hdf->hnf", normalized, self.state[prefix + "attn.W_V"]) + self.state[prefix + "attn.b_V"][:, None]
        scale = math.sqrt(int(self.config["d_head"])) if self.config.get("use_attn_scale", True) else 1.0
        if self.config.get("scale_attn_by_inverse_layer_idx", False):
            scale *= layer + 1
        scores = q @ k.transpose(-1, -2) / scale
        allowed = torch.ones(x.shape[0], x.shape[0], dtype=torch.bool, device=x.device).tril()
        beta = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        if freeze_routing:
            beta = beta.detach()
        z = beta @ v  # [H,N,d].
        output = torch.einsum("hnf,hfd->nd", z, self.state[prefix + "attn.W_O"]) + self.state[prefix + "attn.b_O"]
        return x + output, beta

    def head_maps(self, layer: int) -> torch.Tensor:
        r"""Return ``M_h=(W_V[h] @ W_O[h]).T``, shape [H,D,D], on columns."""
        prefix = f"blocks.{layer}.attn."
        return (self.state[prefix + "W_V"] @ self.state[prefix + "W_O"]).transpose(-1, -2)

    def native_layer(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Independent per-head block reference using PyTorch LN and SDPA.

        This reconstructs the cited native architecture; it is not a call into
        TransformerLens. It is separate from the decomposed measurement path.
        """
        prefix = f"blocks.{layer}."
        normalized = F.layer_norm(
            x, (int(self.config["d_model"]),), self.state[prefix + "ln1.w"],
            self.state[prefix + "ln1.b"], float(self.config["eps"]),
        )
        qk_input = normalized + self._position(x)
        scale = math.sqrt(int(self.config["d_head"])) if self.config.get("use_attn_scale", True) else 1.0
        if self.config.get("scale_attn_by_inverse_layer_idx", False):
            scale *= layer + 1
        output = torch.zeros_like(x)
        for head in range(int(self.config["n_heads"])):
            q = qk_input @ self.state[prefix + "attn.W_Q"][head] + self.state[prefix + "attn.b_Q"][head]
            k = qk_input @ self.state[prefix + "attn.W_K"][head] + self.state[prefix + "attn.b_K"][head]
            v = normalized @ self.state[prefix + "attn.W_V"][head] + self.state[prefix + "attn.b_V"][head]
            z = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, dropout_p=0.0, scale=1.0 / scale)[0]
            output = output + z @ self.state[prefix + "attn.W_O"][head]
        return x + output + self.state[prefix + "attn.b_O"]

    def native_hidden(self, ids: torch.Tensor) -> list[torch.Tensor]:
        """Capture embedding and each raw block output, excluding final LN/readout."""
        with torch.no_grad():
            x = self.embed(ids)
            hidden = [x.detach()]
            for layer in self.layers:
                x = self.native_layer(layer, x)
                hidden.append(x.detach())
        return hidden
