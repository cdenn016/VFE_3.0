r"""Reference-coordinate measurement adapters for GPT-2 and Pythia/GPT-NeoX.

The native blocks are evaluated in eager, evaluation mode without KV caches.
The two derivative switches preserve the forward values: ``freeze_routing``
replaces beta by stopgrad(beta), while ``bypass_local`` gives LayerNorm an
identity derivative and removes the derivative of each MLP branch. They form
a 2 x 2 factorial intervention; their interaction need not be additive.
"""

from typing import Any

import torch
from torch import Tensor, nn


def random_model(config: Any, seed: int) -> nn.Module:
    """Initialize in fp32 even when a pretrained config advertises fp16."""
    from transformers import AutoModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return AutoModel.from_config(config, dtype=torch.float32)


def _norm(module: nn.Module, x: Tensor, bypass_local: bool) -> Tensor:
    """Preserve LN(x), optionally substituting its derivative by the identity."""
    normalized = module(x)
    return normalized.detach() + (x - x.detach()) if bypass_local else normalized


class HFAdapter:
    """One unpadded token window, with tensors in [token, hidden] convention.

    Accepts GPT2Model/GPTNeoXModel or their causal-LM wrappers. Parameters are
    frozen, but input gradients remain enabled. ``head_maps`` returns column
    maps M_h = W_O^h W_V^h; biases are kept in block evaluation and excluded
    from these linear maps. Final model LayerNorm is outside the depth pairs.
    """

    def __init__(self, model: nn.Module) -> None:
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        if model_type == "gpt2":
            self.model = getattr(model, "transformer", model)
            self.layers = list(self.model.h)
        elif model_type == "gpt_neox":
            self.model = getattr(model, "gpt_neox", model)
            self.layers = list(self.model.layers)
        else:
            raise ValueError(f"Unsupported transformer model type: {model_type!r}")
        self.model_type = model_type
        self.model.config._attn_implementation = "eager"
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def embed(self, ids: Tensor) -> Tensor:
        """Return actual first-block inputs for an unpadded window at position 0."""
        if ids.ndim != 1:
            raise ValueError("Expected one unpadded token window with shape [N].")
        if self.model_type == "gpt2":
            positions = torch.arange(ids.shape[0], device=ids.device)
            return self.model.drop(self.model.wte(ids) + self.model.wpe(positions))
        return self.model.emb_dropout(self.model.embed_in(ids))

    def _neox_arguments(self, x: Tensor) -> dict[str, Any]:
        """Construct the same causal mask and rotary data as the native model."""
        from transformers.masking_utils import create_causal_mask

        cache_position = torch.arange(x.shape[1], device=x.device)
        position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(
            config=self.model.config,
            input_embeds=x,
            attention_mask=None,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )
        return {
            "attention_mask": mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "position_embeddings": self.model.rotary_emb(x, position_ids),
        }

    def native_layer(self, layer: int, x: Tensor) -> Tensor:
        """Evaluate one native block, excluding the model's final LayerNorm."""
        batched = x.unsqueeze(0)
        arguments = self._neox_arguments(batched) if self.model_type == "gpt_neox" else {}
        return self.layers[layer](
            batched, use_cache=False, output_attentions=False, **arguments
        )[0][0]

    def native_hidden(self, ids: Tensor) -> list[Tensor]:
        """Capture actual native block inputs and the last output before final LN.

        Hooks are confined to this synchronous call and removed even on error.
        No model hooks remain during subsequent Jacobian evaluations.
        """
        if ids.ndim != 1:
            raise ValueError("Expected one unpadded token window with shape [N].")
        hidden: list[Tensor] = []

        def capture_input(module: nn.Module, args: tuple[Any, ...]) -> None:
            hidden.append(args[0][0].detach())

        def capture_last(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            value = output[0] if isinstance(output, tuple) else output
            hidden.append(value[0].detach())

        handles = [layer.register_forward_pre_hook(capture_input) for layer in self.layers]
        try:
            handles.append(self.layers[-1].register_forward_hook(capture_last))
            with torch.no_grad():
                self.model(input_ids=ids.unsqueeze(0), use_cache=False, output_attentions=False)
        finally:
            for handle in handles:
                handle.remove()
        if len(hidden) != len(self.layers) + 1:
            raise RuntimeError("Native hidden-state capture did not visit every block exactly once.")
        return hidden

    def head_maps(self, layer: int) -> Tensor:
        r"""Return M_h = W_O^h W_V^h with shape [H, D_out, D_in]."""
        block = self.layers[layer]
        if self.model_type == "gpt2":
            attention = block.attn
            size = attention.split_size
            width = attention.head_dim
            # GPT-2 Conv1D stores [input, output], unlike nn.Linear.
            value_rows = attention.c_attn.weight[:, 2 * size:3 * size]
            maps = [
                (
                    value_rows[:, head * width:(head + 1) * width]
                    @ attention.c_proj.weight[head * width:(head + 1) * width, :]
                ).T
                for head in range(attention.num_heads)
            ]
        else:
            attention = block.attention
            width = attention.head_size
            heads = self.model.config.num_attention_heads
            # GPT-NeoX packs [Q_h, K_h, V_h] inside each head's row group.
            qkv = attention.query_key_value.weight.reshape(heads, 3, width, -1)
            maps = [
                attention.dense.weight[:, head * width:(head + 1) * width] @ qkv[head, 2]
                for head in range(heads)
            ]
        return torch.stack(maps)

    def _gpt2_attention(
        self, block: nn.Module, x: Tensor, freeze_routing: bool
    ) -> tuple[Tensor, Tensor]:
        from transformers.models.gpt2.modeling_gpt2 import eager_attention_forward

        attention = block.attn
        query, key, value = attention.c_attn(x).split(attention.split_size, dim=-1)
        shape = (*key.shape[:-1], attention.num_heads, attention.head_dim)
        query, key, value = (part.reshape(shape).transpose(1, 2) for part in (query, key, value))
        if attention.reorder_and_upcast_attn:
            output, beta = attention._upcast_and_reordered_attn(query, key, value)
        else:
            output, beta = eager_attention_forward(attention, query, key, value, None)
        if freeze_routing:
            beta = beta.detach()
            output = (beta @ value).transpose(1, 2)
        output = output.reshape(*x.shape[:-1], -1).contiguous()
        return attention.resid_dropout(attention.c_proj(output)), beta

    def _neox_attention(
        self, block: nn.Module, x: Tensor, freeze_routing: bool
    ) -> tuple[Tensor, Tensor]:
        from transformers.models.gpt_neox.modeling_gpt_neox import (
            apply_rotary_pos_emb,
            eager_attention_forward,
        )

        attention = block.attention
        qkv = attention.query_key_value(x).reshape(
            *x.shape[:-1], -1, 3 * attention.head_size
        ).transpose(1, 2)
        query, key, value = qkv.chunk(3, dim=-1)
        arguments = self._neox_arguments(x)
        cosine, sine = arguments["position_embeddings"]
        query, key = apply_rotary_pos_emb(query, key, cosine, sine)
        output, beta = eager_attention_forward(
            attention, query, key, value, arguments["attention_mask"],
            scaling=attention.scaling, dropout=0.0,
        )
        if freeze_routing:
            beta = beta.detach()
            output = (beta @ value).transpose(1, 2).contiguous()
        output = output.reshape(*x.shape[:-1], -1).contiguous()
        return attention.dense(output), beta

    def evaluate(
        self, layer: int, x: Tensor, freeze_routing: bool = False, bypass_local: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Evaluate the native forward values with selected derivative branches.

        Returns block output [N,D] and attention beta [H,N,N]. Residual skips
        retain their identity derivative; strict off-diagonal edge JVPs exclude
        the skip automatically. Bias derivatives through beta remain present
        unless routing is frozen.
        """
        if x.ndim != 2:
            raise ValueError("Expected a hidden-state window with shape [N,D].")
        if self.model.training:
            raise ValueError("Measurement requires model.eval() with dropout disabled.")
        block = self.layers[layer]
        x = x.unsqueeze(0)
        if self.model_type == "gpt2":
            attention, beta = self._gpt2_attention(
                block, _norm(block.ln_1, x, bypass_local), freeze_routing
            )
            after_attention = attention + x
            mlp = block.mlp(_norm(block.ln_2, after_attention, bypass_local))
            y = after_attention + (mlp.detach() if bypass_local else mlp)
        else:
            attention, beta = self._neox_attention(
                block, _norm(block.input_layernorm, x, bypass_local), freeze_routing
            )
            attention = block.post_attention_dropout(attention)
            mlp_input = x if block.use_parallel_residual else attention + x
            mlp = block.post_mlp_dropout(block.mlp(
                _norm(block.post_attention_layernorm, mlp_input, bypass_local)
            ))
            mlp = mlp.detach() if bypass_local else mlp
            y = mlp + attention + x if block.use_parallel_residual else mlp + mlp_input
        return y[0], beta[0]
