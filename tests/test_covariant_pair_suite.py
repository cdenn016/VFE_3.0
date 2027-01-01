r"""The arms of the Colab suite ``tier1_covariant_pairs`` at tiny scale.

Each arm's configuration is the suite's own, resized. A frame pair :math:`(A_i, B_i)` has no inverse closure, so the
passive change of frame acts on it as

.. math::
    (\mu_i, \Sigma_i, A_i, B_i) \mapsto (g_i\mu_i,\ g_i\Sigma_ig_i^\top,\ g_iA_i,\ B_ig_i^{-1}),

with an independent :math:`g_i` for every batch row and position, applied by patching ``prior_bank.encode`` (any patch
leaves the per-content factor fast path, so the patched moments and frames are the ones read). The logits and the loss
must not move; moving the beliefs without their frames must. The signed pair's table cannot represent
:math:`(g_iA_i, B_ig_i^{-1})`, so it runs the same pair layer and is only trained here.
"""
import warnings

import pytest
import torch

import colab_experiments as ce
import paper_arms as pa
from vfe3.geometry.lie_ops import embed_phi, extract_phi
from vfe3.geometry.matrix_log import logm_principal
from vfe3.model.model import VFEModel
from vfe3.train import train

B, N = 2, 4
_TINY = dict(vocab_size=7, embed_dim=4, n_heads=2, n_layers=2, max_seq_len=N, batch_size=B, block_mlp_expansion=2,
             max_steps=2, warmup_steps=1, log_interval=0, eval_interval=0, checkpoint_interval=0, eval_stride=None,
             fp32_matmul_precision=None, relational_diag_moments_kernel="torch", decode_ce_triton=False)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _arm(slug: str):
    spec = ce.build_suite_specs("tier1_covariant_pairs", {**ce.CONFIG, "covariant_pair_arms": (slug,)})[0]
    return pa.rebuild(spec.cfg, _TINY, f"tiny {slug}")


def _model(cfg) -> VFEModel:
    r"""A float64 model with every parameter moved off its initialization."""
    torch.manual_seed(0)
    model = VFEModel(cfg).double()
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return model


def _batch(cfg):
    gen = torch.Generator().manual_seed(3)
    return (torch.randint(0, cfg.vocab_size, (B, N), generator=gen),
            torch.randint(0, cfg.vocab_size, (B, N), generator=gen))


def _run(model: VFEModel, encode):
    ids, targets = _batch(model.cfg)
    model.prior_bank.encode = encode
    try:
        with torch.no_grad():
            logits = model(ids)
            loss = model(ids, targets)[1]
    finally:
        del model.prior_bank.encode                                    # the class method again
    return logits, loss


def _blocks(M: torch.Tensor, heads: int) -> torch.Tensor:             # (..., K, K) -> (..., H, d, d)
    d = M.shape[-1] // heads
    return torch.stack([M[..., h*d:(h+1)*d, h*d:(h+1)*d] for h in range(heads)], dim=-3)


def _frame_change(model: VFEModel, g: torch.Tensor, *, frames: bool):
    encode = model.prior_bank.encode
    G = model.group.generators.double()                                # (n_gen, K, K)
    heads, d = model.cfg.n_heads, model.cfg.embed_dim // model.cfg.n_heads

    def changed(token_ids):
        prior = encode(token_ids)
        moved = prior._replace(mu=(g @ prior.mu.unsqueeze(-1)).squeeze(-1),
                               sigma=g @ prior.sigma @ g.transpose(-1, -2))
        if not frames:
            return moved
        if model.cfg.frame_parameterization == "group_exp":
            log_gU, failed, _ = logm_principal(g @ torch.linalg.matrix_exp(embed_phi(prior.phi, G)))
            assert not bool(failed.any())
            return moved._replace(phi=extract_phi(log_gU, G))
        eye = torch.eye(d, dtype=torch.float64)
        delta_a = prior.phi.reshape(*prior.phi.shape[:-1], heads, d, d)
        g_blocks = _blocks(g, heads)
        if model.cfg.frame_parameterization == "group_affine":          # B is rebuilt as (gA)^-1 = B g^-1
            return moved._replace(phi=(g_blocks @ (eye + delta_a) - eye).flatten(-3))
        delta_b = prior.phi._vfe3_nongroup_phi_inv.reshape(delta_a.shape)
        phi = (g_blocks @ (eye + delta_a) - eye).flatten(-3)
        setattr(phi, "_vfe3_nongroup_phi_inv", ((eye + delta_b) @ torch.linalg.inv(g_blocks) - eye).flatten(-3))
        return moved._replace(phi=phi)
    return changed


def _relative(x: torch.Tensor, reference: torch.Tensor) -> float:
    return float((x - reference).abs().max() / reference.abs().max())


@pytest.mark.parametrize("slug", ["covariant_group", "covariant_full_pair", "covariant_group_type_bias",
                                  "covariant_group_affine"])
def test_arm_is_invariant_under_a_local_change_of_frame(slug: str) -> None:
    model = _model(_arm(slug))
    original = model.prior_bank.encode
    G = model.group.generators.double()
    a = torch.randn(B, N, G.shape[0], generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    g = torch.linalg.matrix_exp(0.3 * embed_phi(a, G))                  # (B, N, K, K)
    logits, loss = _run(model, lambda ids: original(ids))
    gauged_logits, gauged_loss = _run(model, _frame_change(model, g, frames=True))
    moved_logits, _ = _run(model, _frame_change(model, g, frames=False))
    assert _relative(gauged_logits, logits) < 1e-9
    assert float((gauged_loss - loss).abs() / loss.abs()) < 1e-9
    assert _relative(moved_logits, logits) > 1e-3                       # the frames carry the invariance


def test_a_pair_with_inverse_read_map_is_the_group_arm() -> None:
    group, pair = _model(_arm("covariant_group")), _model(_arm("covariant_full_pair"))
    G = group.group.generators.double()
    X = embed_phi(group.prior_bank.phi_embed.detach(), G)               # (V, K, K)
    heads, d = group.cfg.n_heads, group.cfg.embed_dim // group.cfg.n_heads
    eye = torch.eye(d, dtype=torch.float64)
    state = dict(group.state_dict())
    state["prior_bank.phi_embed"] = (_blocks(torch.linalg.matrix_exp(X), heads) - eye).flatten(-3)
    state["prior_bank.phi_inv_embed"] = (_blocks(torch.linalg.matrix_exp(-X), heads) - eye).flatten(-3)
    pair.load_state_dict(state, strict=True)
    logits, loss = _run(group, lambda ids, encode=group.prior_bank.encode: encode(ids))
    pair_logits, pair_loss = _run(pair, lambda ids, encode=pair.prior_bank.encode: encode(ids))
    assert _relative(pair_logits, logits) < 1e-9
    assert float((pair_loss - loss).abs() / loss.abs()) < 1e-9

    state["prior_bank.phi_inv_embed"] = state["prior_bank.phi_inv_embed"] + 0.1     # B_v != A_v^-1
    pair.load_state_dict(state, strict=True)
    moved, _ = _run(pair, lambda ids, encode=pair.prior_bank.encode: encode(ids))
    assert _relative(moved, pair_logits) > 1e-3


@pytest.mark.parametrize("slug", list(ce.COVARIANT_PAIR_ARMS))
def test_arm_trains(slug: str) -> None:
    cfg = _arm(slug)
    torch.manual_seed(53)
    model = VFEModel(cfg)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch = _batch(cfg)
    losses = train(model, [batch] * 3, cfg, val_loader=[batch], generate_samples=False)
    assert len(losses) == cfg.max_steps and all(torch.isfinite(torch.tensor(v)) for v in losses)
    moved = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert "prior_bank.phi_embed" in moved
    if cfg.per_type_hidden_bias:
        assert "per_type_hidden_bias" in moved
    if cfg.frame_parameterization == "nongroup_affine_pair":
        assert "prior_bank.phi_inv_embed" in moved
