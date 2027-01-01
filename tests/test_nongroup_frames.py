"""CPU unit tests for opt-in non-group frame controls (``nongroup_affine_pair``, ``nongroup_affine_signed``, ``nongroup_lowrank_pair``)."""

from __future__ import annotations

import json
import pytest
import torch

from tests.profiles import reference_k8_config, test_config, tiny_config
from vfe3.config import VFE3Config, config_from_serialized, serialize_config
from vfe3.contracts import CanonicalFrameContext
from vfe3.gauge_covariant import fully_gauge_covariant_overrides, gauge_covariance_failures
from vfe3.model.frame_actions import nongroup_affine_frame_pair
from vfe3.model.model import VFEModel
from vfe3.run_artifacts import _pure_path_report
from vfe3.train import build_optimizer, train, train_step


def _nongroup_cfg(**overrides) -> VFE3Config:
    base = dict(
        vocab_size=11,
        embed_dim=8,
        n_heads=2,
        max_seq_len=5,
        batch_size=2,
        n_layers=2,
        n_e_steps=1,
        attention_mode="projected_predictive",
        predictive_covariance="moment_matched",
        attention_residual=True,
        content_link_chart="affine",
        family="gaussian_diagonal",
        decode_mode="linear",
        decode_coordinates="local",
        block_coordinates="local",
        norm_type_block="layernorm",
        layernorm_affine=True,
        use_block_mlp=True,
        block_mlp_mode="coordinate",
        block_mlp_expansion=2,
        gauge_group="block_glk",
        gauge_transport="on",
        frame_parameterization="nongroup_affine_pair",
        pos_phi="none",
        rope_mode="comparison_invariant",
        phi_scale=0.035,
        m_phi_lr=0.02,
        phi_weight_decay=0.05,
        m_phi_update_mode="adamw",
        phi_frame_condition_max=None,
        phi_mstep_max_matrix_norm=None,
        amp_dtype=None,
        fp32_matmul_precision=None,
        decode_unigram_prior=False,
        untie_decode_bank=True,
        max_steps=3,
        warmup_steps=1,
        log_interval=0,
        eval_interval=0,
        checkpoint_interval=0,
    )
    base.update(overrides)
    return test_config(**base)


def _sample_batch(cfg: VFE3Config, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.max_seq_len), generator=g)
    targets = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.max_seq_len), generator=g)
    return tokens, targets


def test_default_group_exp_state_dict_and_bit_identical_outputs() -> None:
    """Default ``group_exp`` adds no state_dict keys and is bit-identical across repeated runs."""
    cfg_default = reference_k8_config()
    cfg_explicit = reference_k8_config(frame_parameterization="group_exp")
    assert cfg_default.frame_parameterization == "group_exp"
    assert cfg_default == cfg_explicit

    torch.manual_seed(7)
    model_a = VFEModel(cfg_default)
    torch.manual_seed(7)
    model_b = VFEModel(cfg_explicit)

    assert "prior_bank.phi_inv_embed" not in model_a.state_dict()
    assert model_a.prior_bank.phi_inv_embed is None
    assert list(model_a.state_dict().keys()) == list(model_b.state_dict().keys())

    tokens, targets = _sample_batch(cfg_default)
    logits_a = model_a(tokens)
    logits_b = model_b(tokens)
    assert torch.equal(logits_a, logits_b)

    _, loss_a, ce_a = model_a(tokens, targets)
    _, loss_b, ce_b = model_b(tokens, targets)
    assert torch.equal(loss_a, loss_b)
    assert torch.equal(ce_a, ce_b)

    loss_a.backward()
    loss_b.backward()
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert torch.equal(pa.grad, pb.grad)


def test_nongroup_parameter_count_and_near_identity_init() -> None:
    """``nongroup_affine_pair`` adds exactly ``V * n_gen`` params and initializes ``(A, B)`` near ``(I, I)``."""
    cfg_group = _nongroup_cfg(frame_parameterization="group_exp")
    cfg_ng = _nongroup_cfg(frame_parameterization="nongroup_affine_pair")

    torch.manual_seed(11)
    m_group = VFEModel(cfg_group)
    torch.manual_seed(11)
    m_ng = VFEModel(cfg_ng)

    n_gen = m_ng.group.generator_shape[0]
    expected_extra = cfg_ng.vocab_size * n_gen
    params_group = sum(p.numel() for p in m_group.parameters())
    params_ng = sum(p.numel() for p in m_ng.parameters())
    assert params_ng - params_group == expected_extra
    assert "prior_bank.phi_inv_embed" in m_ng.state_dict()
    assert m_ng.prior_bank.phi_inv_embed.shape == (cfg_ng.vocab_size, n_gen)

    # Identical legacy draws for mu_embed, phi_embed, output_proj_weight (phi_inv_embed drawn last).
    assert torch.equal(m_group.prior_bank.mu_embed, m_ng.prior_bank.mu_embed)
    assert torch.equal(m_group.prior_bank.phi_embed, m_ng.prior_bank.phi_embed)
    assert torch.equal(m_group.prior_bank.output_proj_weight, m_ng.prior_bank.output_proj_weight)
    # Independent draws for Delta A and Delta B -> B != A^{-1} generically even at init.
    assert not torch.equal(m_ng.prior_bank.phi_embed, m_ng.prior_bank.phi_inv_embed)

    rows = torch.arange(cfg_ng.vocab_size)
    frame = m_ng.token_type_frames(rows)
    assert frame.block_diagonal is True
    assert frame.require_mutual_inverse is False
    eye = torch.eye(cfg_ng.d_head).expand_as(frame.forward)
    assert (frame.forward - eye).abs().max().item() < 0.35
    assert (frame.inverse - eye).abs().max().item() < 0.35
    assert (frame.inverse @ frame.forward - eye).abs().max().item() > 1e-4

    # At phi_scale=0.0, exact (I, I) at init.
    m_zero = VFEModel(_nongroup_cfg(phi_scale=0.0))
    f_zero = m_zero.token_type_frames(rows)
    assert torch.equal(f_zero.forward, eye)
    assert torch.equal(f_zero.inverse, eye)


def test_nongroup_zero_matrix_exp_and_zero_linalg_inv(monkeypatch: pytest.MonkeyPatch) -> None:
    """``nongroup_affine_pair`` executes zero ``matrix_exp`` and zero ``linalg.inv`` calls on frames."""
    def _forbid(name: str):
        def _boom(*args, **kwargs):
            raise AssertionError(f"{name} must not be called under frame_parameterization='nongroup_affine_pair'")
        return _boom

    monkeypatch.setattr(torch.linalg, "matrix_exp", _forbid("torch.linalg.matrix_exp"))
    monkeypatch.setattr(torch, "matrix_exp", _forbid("torch.matrix_exp"))
    monkeypatch.setattr(torch.linalg, "inv", _forbid("torch.linalg.inv"))
    monkeypatch.setattr(torch.linalg, "inv_ex", _forbid("torch.linalg.inv_ex"))

    for extra in (
        dict(decode_mode="linear", block_coordinates="local", decode_coordinates="local"),
        dict(decode_mode="diagonal_chunked", block_coordinates="reference", decode_coordinates="reference"),
        dict(family="gaussian_frame_diagonal", decode_mode="diagonal_chunked",
             block_coordinates="reference", decode_coordinates="reference"),
        dict(block_mlp_mode="canonical_frame", decode_mode="linear"),
        dict(gauge_tying="shared", decode_mode="linear"),
    ):
        cfg = _nongroup_cfg(**extra)
        torch.manual_seed(19)
        model = VFEModel(cfg)
        opt = build_optimizer(model, cfg)
        tokens, targets = _sample_batch(cfg)

        # Inference logits
        logits = model(tokens)
        assert torch.isfinite(logits).all()

        # Training forward + backward + optimizer step
        _, loss, ce = model(tokens, targets)
        assert torch.isfinite(loss) and torch.isfinite(ce)
        loss.backward()
        assert model.prior_bank.phi_embed.grad is not None
        assert model.prior_bank.phi_inv_embed.grad is not None
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Diagnostics (including _frame_class_diagnostics)
        diag = model.diagnostics(tokens)
        assert torch.isfinite(torch.tensor(diag["vertex_cond_median"]))


def test_nongroup_independent_forward_and_inverse_slots_and_gradients() -> None:
    """Verify A enters forward slots, B enters inverse slots, and both receive finite nonzero gradients."""
    cfg = _nongroup_cfg(
        family="gaussian_frame_diagonal",
        decode_mode="diagonal_chunked",
        block_coordinates="reference",
        decode_coordinates="reference",
        phi_scale=0.05,
    )
    torch.manual_seed(29)
    model = VFEModel(cfg)
    tokens, targets = _sample_batch(cfg)

    # Check exact forward/inverse slot sensitivity by perturbing Delta A alone vs Delta B alone.
    with torch.no_grad():
        base_logits = model(tokens).clone()
        model.prior_bank.phi_embed.add_(0.05)
        after_a_logits = model(tokens).clone()
        model.prior_bank.phi_embed.sub_(0.05)
        model.prior_bank.phi_inv_embed.add_(0.05)
        after_b_logits = model(tokens).clone()
        model.prior_bank.phi_inv_embed.sub_(0.05)

    assert not torch.allclose(base_logits, after_a_logits), "perturbing Delta A must change outputs"
    assert not torch.allclose(base_logits, after_b_logits), "perturbing Delta B must change outputs"
    assert not torch.allclose(after_a_logits, after_b_logits), "Delta A and Delta B must act on distinct slots"

    # Backward: finite nonzero gradients on both phi_embed and phi_inv_embed.
    _, loss, _ = model(tokens, targets)
    loss.backward()
    g_a = model.prior_bank.phi_embed.grad
    g_b = model.prior_bank.phi_inv_embed.grad
    assert g_a is not None and g_b is not None
    assert torch.isfinite(g_a).all() and torch.isfinite(g_b).all()
    assert g_a.abs().max().item() > 0.0
    assert g_b.abs().max().item() > 0.0
    # Gradients should not be tied or opposite (g_b != -g_a).
    assert not torch.allclose(g_a, -g_b)


def test_nongroup_breaks_inverse_identity_after_one_step() -> None:
    """Even starting from exact (A, B) = (I, I) at phi_scale=0, 1 optimizer step breaks B @ A == I."""
    cfg = _nongroup_cfg(
        phi_scale=0.0,
        m_phi_lr=0.05,
        phi_weight_decay=0.0,
        decode_mode="diagonal_chunked",
        block_coordinates="local",
        decode_coordinates="local",
    )
    torch.manual_seed(41)
    model = VFEModel(cfg)
    opt = build_optimizer(model, cfg)
    tokens, targets = _sample_batch(cfg)

    rows = torch.unique(tokens.reshape(-1))
    eye = torch.eye(cfg.d_head).expand(rows.numel(), cfg.n_heads, cfg.d_head, cfg.d_head)

    f0 = model.token_type_frames(rows)
    assert torch.equal(f0.inverse @ f0.forward, eye)

    _, loss, _ = model(tokens, targets)
    loss.backward()
    assert model.prior_bank.phi_embed.grad.abs().max().item() > 0.0
    assert model.prior_bank.phi_inv_embed.grad.abs().max().item() > 0.0
    opt.step()

    f1 = model.token_type_frames(rows)
    residual = (f1.inverse @ f1.forward - eye).abs().max().item()
    assert residual > 1e-3, f"expected ||B @ A - I|| > 0 after 1 optimizer step, got {residual}"


def test_nongroup_optimizer_grouping_matches_phi_embed() -> None:
    """``phi_inv_embed`` shares ``phi_embed``'s optimizer group (lr, weight_decay, role, sparse_rows)."""
    for sparse in (False, True):
        cfg = _nongroup_cfg(m_phi_lr=0.007, phi_weight_decay=0.12, m_phi_sparse_rows=sparse)
        model = VFEModel(cfg)
        opt = build_optimizer(model, cfg)
        phi_groups = [g for g in opt.param_groups if g.get("role") == "phi"]
        assert len(phi_groups) == 1
        g = phi_groups[0]
        assert g["lr"] == pytest.approx(0.007)
        assert g["weight_decay"] == pytest.approx(0.12)
        assert bool(g.get("sparse_rows", False)) is sparse
        param_ids = [id(p) for p in g["params"]]
        assert id(model.prior_bank.phi_embed) in param_ids
        assert id(model.prior_bank.phi_inv_embed) in param_ids


@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
@pytest.mark.parametrize("table_opt", ["adamw", "fisher"])
@pytest.mark.parametrize("family", ["gaussian_diagonal", "gaussian_frame_diagonal"])
def test_nongroup_full_train_mini_loop(
    decode_mode: str,
    table_opt: str,
    family: str,
) -> None:
    """End-to-end ``train()`` mini-loop across linear/KL decode, adamw/fisher tables, and both families."""
    cfg = _nongroup_cfg(
        family=family,
        decode_mode=decode_mode,
        m_table_update_mode=table_opt,
        m_phi_sparse_rows=(table_opt == "adamw" and decode_mode == "linear"),
        block_coordinates="reference" if family == "gaussian_frame_diagonal" else "local",
        decode_coordinates="reference" if family == "gaussian_frame_diagonal" else "local",
        diagnose_canonical_free_energy=(decode_mode == "diagonal_chunked" and table_opt == "adamw"),
        max_steps=3,
        warmup_steps=1,
        log_interval=2,
        eval_interval=3,
        checkpoint_interval=0,
    )
    torch.manual_seed(53)
    model = VFEModel(cfg)
    tokens, targets = _sample_batch(cfg, seed=77)
    train_loader = [(tokens, targets)] * 4
    val_loader = [(tokens, targets)]

    losses = train(
        model,
        train_loader,
        cfg,
        val_loader=val_loader,
        generate_samples=False,
    )
    assert len(losses) == cfg.max_steps
    assert all(torch.isfinite(torch.tensor(v)) for v in losses)

    # Confirm B @ A != I after training.
    rows = torch.unique(tokens.reshape(-1))
    frame = model.token_type_frames(rows)
    eye = torch.eye(cfg.d_head).expand_as(frame.forward)
    assert (frame.inverse @ frame.forward - eye).abs().max().item() > 1e-4

    # Checkpoint state_dict save/reload preserves both phi_embed and phi_inv_embed bit-identically.
    reloaded = VFEModel(cfg)
    reloaded.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(reloaded.prior_bank.phi_embed, model.prior_bank.phi_embed)
    assert torch.equal(reloaded.prior_bank.phi_inv_embed, model.prior_bank.phi_inv_embed)
    assert torch.equal(reloaded(tokens), model(tokens))


def test_nongroup_pure_path_report_and_gauge_covariant_switch() -> None:
    """``nongroup_affine_pair`` is explicitly non-gauge-covariant and overridden by ``fully_gauge_covariant``."""
    cfg_cov = _nongroup_cfg(
        frame_parameterization="group_exp",
        family="gaussian_frame_diagonal",
        decode_mode="diagonal_chunked",
        block_coordinates="reference",
        decode_coordinates="reference",
        sigma_max=None,
        lambda_alpha_mode="state_dependent",
    )
    rep_cov = _pure_path_report(cfg_cov, [])
    assert rep_cov["gauge_flags"]["group_frame_parameterization"] is True
    assert rep_cov["on_gauge_pure_path"] is True
    assert rep_cov["config_toggles"]["frame_parameterization"] == "group_exp"
    assert gauge_covariance_failures(cfg_cov) == []

    cfg_ng = _nongroup_cfg(
        frame_parameterization="nongroup_affine_pair",
        family="gaussian_frame_diagonal",
        decode_mode="diagonal_chunked",
        block_coordinates="reference",
        decode_coordinates="reference",
        sigma_max=None,
        lambda_alpha_mode="state_dependent",
    )
    rep_ng = _pure_path_report(cfg_ng, [])
    assert rep_ng["gauge_flags"]["group_frame_parameterization"] is False
    assert rep_ng["on_gauge_pure_path"] is False
    assert rep_ng["config_toggles"]["frame_parameterization"] == "nongroup_affine_pair"
    assert "group_frame_parameterization" in gauge_covariance_failures(cfg_ng)

    overrides = fully_gauge_covariant_overrides({
        "frame_parameterization": "nongroup_affine_pair",
        "family": "gaussian_frame_diagonal",
        "decode_mode": "diagonal_chunked",
        "block_coordinates": "reference",
        "decode_coordinates": "reference",
        "attention_mode": "projected_predictive",
        "norm_type_block": "layernorm",
        "use_block_mlp": True,
        "block_mlp_mode": "coordinate",
    })
    assert overrides["frame_parameterization"] == "group_exp"

    # Untouched when already group_exp.
    overrides_clean = fully_gauge_covariant_overrides({
        "frame_parameterization": "group_exp",
        "family": "gaussian_frame_diagonal",
        "decode_mode": "diagonal_chunked",
        "block_coordinates": "reference",
        "decode_coordinates": "reference",
        "attention_mode": "projected_predictive",
        "norm_type_block": "layernorm",
        "use_block_mlp": True,
        "block_mlp_mode": "coordinate",
    })
    assert "frame_parameterization" not in overrides_clean


def test_nongroup_config_validation_and_serialization() -> None:
    """Invalid combinations fail closed; serialization round-trips and legacy records default to ``group_exp``."""
    with pytest.raises(ValueError, match="frame_parameterization"):
        _nongroup_cfg(frame_parameterization="bogus")
    with pytest.raises(ValueError, match="gauge_group='block_glk'"):
        _nongroup_cfg(gauge_group="block_so")
    with pytest.raises(ValueError, match="pos_phi='none'"):
        _nongroup_cfg(pos_phi="learned")
    with pytest.raises(ValueError, match="encode_mode='per_token'"):
        _nongroup_cfg(encode_mode="per_token_additive")
    with pytest.raises(ValueError, match="m_phi_update_mode='adamw'"):
        _nongroup_cfg(m_phi_update_mode="pullback_group")
    with pytest.raises(ValueError, match="phi_frame_condition_max=None"):
        _nongroup_cfg(phi_frame_condition_max=10.0)
    with pytest.raises(ValueError, match="phi_mstep_max_matrix_norm=None"):
        _nongroup_cfg(phi_mstep_max_matrix_norm=5.0)

    cfg = _nongroup_cfg()
    payload = serialize_config(cfg)
    assert payload["frame_parameterization"] == "nongroup_affine_pair"
    reloaded = config_from_serialized(json.loads(json.dumps(payload)), source="test")
    assert reloaded == cfg

    # Missing field in older serialized config defaults cleanly to "group_exp".
    legacy_payload = serialize_config(tiny_config())
    legacy_payload.pop("frame_parameterization")
    reloaded_legacy = config_from_serialized(legacy_payload, source="legacy")
    assert reloaded_legacy.frame_parameterization == "group_exp"

    # CanonicalFrameContext with require_mutual_inverse=False rejects NaN/inf but admits B @ A != I.
    a, b = nongroup_affine_frame_pair(torch.randn(2, 8), torch.randn(2, 8), 2, 2)
    ctx = CanonicalFrameContext(a, b, block_diagonal=True, require_mutual_inverse=False)
    assert ctx.require_mutual_inverse is False
    with pytest.raises(ValueError, match="mutual inverses"):
        CanonicalFrameContext(a, b, block_diagonal=True, require_mutual_inverse=True)
    bad = a.clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        CanonicalFrameContext(bad, b, block_diagonal=True, require_mutual_inverse=False)


# ------------------------------------------------------------------------------------------------
# Parameter-matched non-group controls: nongroup_affine_signed and nongroup_lowrank_pair
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["nongroup_affine_signed", "nongroup_lowrank_pair"])
def test_param_matched_nongroup_exact_parity_and_init_scale(mode: str) -> None:
    """Both matched non-group modes have exact 1:1 parameter parity with ``group_exp`` and no ``phi_inv_embed``."""
    cfg_group = _nongroup_cfg(frame_parameterization="group_exp")
    cfg_mode = _nongroup_cfg(frame_parameterization=mode)

    torch.manual_seed(17)
    m_group = VFEModel(cfg_group)
    torch.manual_seed(17)
    m_mode = VFEModel(cfg_mode)

    assert "prior_bank.phi_inv_embed" not in m_mode.state_dict()
    assert m_mode.prior_bank.phi_inv_embed is None
    assert list(m_group.state_dict().keys()) == list(m_mode.state_dict().keys())
    assert sum(p.numel() for p in m_mode.parameters()) == sum(p.numel() for p in m_group.parameters())
    assert torch.equal(m_group.prior_bank.mu_embed, m_mode.prior_bank.mu_embed)
    assert torch.equal(m_group.prior_bank.output_proj_weight, m_mode.prior_bank.output_proj_weight)

    rows = torch.arange(cfg_mode.vocab_size)
    frame = m_mode.token_type_frames(rows)
    assert frame.block_diagonal is True
    assert frame.require_mutual_inverse is False
    eye = torch.eye(cfg_mode.d_head).expand_as(frame.forward)

    if mode == "nongroup_affine_signed":
        # A = I + Delta, B = I - Delta -> A + B == 2 I and B @ A = I - Delta^2 != I.
        assert torch.allclose(frame.forward + frame.inverse, 2.0 * eye, atol=1e-6)
        assert (frame.inverse @ frame.forward - eye).abs().max().item() > 1e-4
    else:
        # Independent low-rank perturbations at init: A + B != 2 I and B @ A != I.
        assert not torch.allclose(frame.forward + frame.inverse, 2.0 * eye, atol=1e-4)
        assert (frame.inverse @ frame.forward - eye).abs().max().item() > 1e-4

    # At phi_scale=0.0, exact (I, I) at init.
    m_zero = VFEModel(_nongroup_cfg(frame_parameterization=mode, phi_scale=0.0))
    f_zero = m_zero.token_type_frames(rows)
    assert torch.equal(f_zero.forward, eye)
    assert torch.equal(f_zero.inverse, eye)


def test_nongroup_lowrank_init_std_matches_phi_scale_at_small_scale() -> None:
    """``nongroup_lowrank_pair`` rescales factors so entrywise std of ``L @ R^T`` matches ``phi_scale``."""
    phi_scale = 0.001
    cfg = _nongroup_cfg(
        vocab_size=256,
        embed_dim=32,
        n_heads=2,  # head_dim=16 -> rank=4
        frame_parameterization="nongroup_lowrank_pair",
        phi_scale=phi_scale,
    )
    torch.manual_seed(101)
    model = VFEModel(cfg)
    rows = torch.arange(cfg.vocab_size)
    frame = model.token_type_frames(rows)
    eye = torch.eye(cfg.d_head).expand_as(frame.forward)
    std_a = (frame.forward - eye).std().item()
    std_b = (frame.inverse - eye).std().item()
    assert 0.7 * phi_scale < std_a < 1.3 * phi_scale
    assert 0.7 * phi_scale < std_b < 1.3 * phi_scale


def test_nongroup_lowrank_independent_slot_sensitivity_and_gradients() -> None:
    """In ``nongroup_lowrank_pair``, (L_a, R_a) and (L_b, R_b) act independently on forward vs. inverse slots."""
    cfg = _nongroup_cfg(
        family="gaussian_frame_diagonal",
        decode_mode="diagonal_chunked",
        block_coordinates="reference",
        decode_coordinates="reference",
        frame_parameterization="nongroup_lowrank_pair",
        phi_scale=0.05,
    )
    torch.manual_seed(37)
    model = VFEModel(cfg)
    tokens, targets = _sample_batch(cfg)
    h, d, r = cfg.n_heads, cfg.d_head, cfg.d_head // 4

    with torch.no_grad():
        base_logits = model(tokens).clone()
        packed = model.prior_bank.phi_embed.view(cfg.vocab_size, h, 4, d, r)
        # Perturb forward factors (L_a, R_a) only -> indices 0, 1.
        packed[:, :, :2].add_(0.08)
        after_a_logits = model(tokens).clone()
        packed[:, :, :2].sub_(0.08)
        # Perturb inverse factors (L_b, R_b) only -> indices 2, 3.
        packed[:, :, 2:].add_(0.08)
        after_b_logits = model(tokens).clone()
        packed[:, :, 2:].sub_(0.08)

    assert not torch.allclose(base_logits, after_a_logits)
    assert not torch.allclose(base_logits, after_b_logits)
    assert not torch.allclose(after_a_logits, after_b_logits)

    _, loss, _ = model(tokens, targets)
    loss.backward()
    g_packed = model.prior_bank.phi_embed.grad.view(cfg.vocab_size, h, 4, d, r)
    assert torch.isfinite(g_packed).all()
    for slot in range(4):
        assert g_packed[:, :, slot].abs().max().item() > 0.0


@pytest.mark.parametrize("mode", ["nongroup_affine_signed", "nongroup_lowrank_pair"])
def test_param_matched_nongroup_zero_matrix_exp_and_zero_linalg_inv(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Matched non-group modes execute zero ``matrix_exp`` and zero ``linalg.inv`` across all paths."""
    def _forbid(name: str):
        def _boom(*args, **kwargs):
            raise AssertionError(f"{name} must not be called under frame_parameterization={mode!r}")
        return _boom

    monkeypatch.setattr(torch.linalg, "matrix_exp", _forbid("torch.linalg.matrix_exp"))
    monkeypatch.setattr(torch, "matrix_exp", _forbid("torch.matrix_exp"))
    monkeypatch.setattr(torch.linalg, "inv", _forbid("torch.linalg.inv"))
    monkeypatch.setattr(torch.linalg, "inv_ex", _forbid("torch.linalg.inv_ex"))

    for extra in (
        dict(decode_mode="linear", block_coordinates="local", decode_coordinates="local"),
        dict(decode_mode="diagonal_chunked", block_coordinates="reference", decode_coordinates="reference"),
        dict(family="gaussian_frame_diagonal", decode_mode="diagonal_chunked",
             block_coordinates="reference", decode_coordinates="reference"),
        dict(block_mlp_mode="canonical_frame", decode_mode="linear"),
        dict(gauge_tying="shared", decode_mode="linear"),
    ):
        cfg = _nongroup_cfg(frame_parameterization=mode, **extra)
        torch.manual_seed(23)
        model = VFEModel(cfg)
        opt = build_optimizer(model, cfg)
        tokens, targets = _sample_batch(cfg)

        logits = model(tokens)
        assert torch.isfinite(logits).all()

        _, loss, ce = model(tokens, targets)
        assert torch.isfinite(loss) and torch.isfinite(ce)
        loss.backward()
        assert model.prior_bank.phi_embed.grad is not None
        assert model.prior_bank.phi_embed.grad.abs().max().item() > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)

        diag = model.diagnostics(tokens)
        assert torch.isfinite(torch.tensor(diag["vertex_cond_median"]))


@pytest.mark.parametrize("mode", ["nongroup_affine_signed", "nongroup_lowrank_pair"])
@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
@pytest.mark.parametrize("table_opt", ["adamw", "fisher"])
def test_param_matched_nongroup_full_train_mini_loop(
    mode: str,
    decode_mode: str,
    table_opt: str,
) -> None:
    """End-to-end ``train()`` mini-loop, pure-path flags, checkpoint reload, and F1-F4 interventions."""
    from vfe3.frame_interventions import evaluate_frame_interventions

    cfg = _nongroup_cfg(
        frame_parameterization=mode,
        decode_mode=decode_mode,
        m_table_update_mode=table_opt,
        m_phi_sparse_rows=(table_opt == "adamw" and decode_mode == "linear"),
        diagnose_canonical_free_energy=(decode_mode == "diagonal_chunked" and table_opt == "adamw"),
        max_steps=3,
        warmup_steps=1,
        log_interval=2,
        eval_interval=3,
        checkpoint_interval=0,
    )
    torch.manual_seed(61)
    model = VFEModel(cfg)
    tokens, targets = _sample_batch(cfg, seed=89)
    train_loader = [(tokens, targets)] * 4
    val_loader = [(tokens, targets)]

    losses = train(
        model,
        train_loader,
        cfg,
        val_loader=val_loader,
        generate_samples=False,
    )
    assert len(losses) == cfg.max_steps
    assert all(torch.isfinite(torch.tensor(v)) for v in losses)

    rows = torch.unique(tokens.reshape(-1))
    frame = model.token_type_frames(rows)
    eye = torch.eye(cfg.d_head).expand_as(frame.forward)
    assert (frame.inverse @ frame.forward - eye).abs().max().item() > 1e-4

    # Pure-path & gauge-covariant flags
    rep = _pure_path_report(cfg, [])
    assert rep["gauge_flags"]["group_frame_parameterization"] is False
    assert rep["on_gauge_pure_path"] is False
    assert rep["config_toggles"]["frame_parameterization"] == mode
    assert "group_frame_parameterization" in gauge_covariance_failures(cfg)
    assert fully_gauge_covariant_overrides({"frame_parameterization": mode})["frame_parameterization"] == "group_exp"

    # Strict checkpoint reload
    reloaded = VFEModel(cfg)
    reloaded.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(reloaded(tokens), model(tokens))

    # F1-F4 role-wise interventions work cleanly on matched non-group models.
    if decode_mode == "linear" and table_opt == "adamw":
        res = evaluate_frame_interventions(model, val_loader)
        assert {"full", "F1_embed", "F2_attention", "F3_mlp", "F4_decode", "all_frames_identity"} <= set(res["modes"])
        assert torch.isfinite(torch.tensor(res["full_ce"]))


def test_nongroup_lowrank_validation_rejects_head_dim_not_divisible_by_4() -> None:
    """``nongroup_lowrank_pair`` fails closed when ``embed_dim // n_heads`` is not divisible by 4."""
    with pytest.raises(ValueError, match="divisible by 4"):
        _nongroup_cfg(
            embed_dim=6,
            n_heads=2,  # head_dim=3
            frame_parameterization="nongroup_lowrank_pair",
        )
    # Serialization round-trip for both matched modes.
    for mode in ("nongroup_affine_signed", "nongroup_lowrank_pair"):
        cfg = _nongroup_cfg(frame_parameterization=mode)
        payload = serialize_config(cfg)
        assert payload["frame_parameterization"] == mode
        assert config_from_serialized(json.loads(json.dumps(payload)), source="test") == cfg


# ------------------------------------------------------------------------------------------------
# Group frames in the affine chart: group_affine (A = I + Delta, B = A^-1)
# ------------------------------------------------------------------------------------------------

def test_group_affine_is_the_affine_chart_with_an_inverse_read_map() -> None:
    """``group_affine`` has the ``group_exp`` parameters, writes ``I + Delta`` and reads its inverse."""
    torch.manual_seed(17)
    m_group = VFEModel(_nongroup_cfg(frame_parameterization="group_exp"))
    cfg = _nongroup_cfg(frame_parameterization="group_affine")
    torch.manual_seed(17)
    model = VFEModel(cfg)

    assert list(model.state_dict()) == list(m_group.state_dict())
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in m_group.parameters())
    assert model.prior_bank.phi_inv_embed is None

    frame = model.token_type_frames(torch.arange(cfg.vocab_size))
    eye = torch.eye(cfg.d_head)
    delta = model.prior_bank.phi_embed.detach().reshape(cfg.vocab_size, cfg.n_heads, cfg.d_head, cfg.d_head)
    assert torch.equal(frame.forward, eye + delta)
    assert torch.allclose(frame.inverse @ frame.forward, eye.expand_as(frame.forward), atol=1e-6)
    assert torch.allclose(frame.forward @ frame.inverse, eye.expand_as(frame.forward), atol=1e-6)

    rep = _pure_path_report(cfg, [])
    assert rep["gauge_flags"]["group_frame_parameterization"] is True
    assert "group_frame_parameterization" not in gauge_covariance_failures(cfg)


def test_group_affine_matches_the_pair_whose_read_table_holds_the_inverse() -> None:
    """The mode is the pair arm restricted to ``B = A^-1``: same logits and loss as the pair given that table."""
    cfg = _nongroup_cfg(frame_parameterization="group_affine")
    torch.manual_seed(17)
    model = VFEModel(cfg).double().eval()
    pair = VFEModel(_nongroup_cfg(frame_parameterization="nongroup_affine_pair")).double().eval()
    blocks = model.prior_bank.phi_embed.detach().reshape(cfg.vocab_size, cfg.n_heads, cfg.d_head, cfg.d_head)
    eye = torch.eye(cfg.d_head, dtype=torch.float64)
    state = dict(model.state_dict())
    state["prior_bank.phi_inv_embed"] = (torch.linalg.inv(eye + blocks) - eye).flatten(-3)
    pair.load_state_dict(state, strict=True)
    tokens, targets = _sample_batch(cfg)
    with torch.no_grad():
        assert torch.allclose(model(tokens), pair(tokens), rtol=0.0, atol=1e-10)
        assert torch.allclose(model(tokens, targets)[1], pair(tokens, targets)[1], rtol=0.0, atol=1e-10)


def test_group_affine_uses_no_matrix_exp_on_any_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("matrix_exp must not be called under frame_parameterization='group_affine'")

    monkeypatch.setattr(torch.linalg, "matrix_exp", _boom)
    monkeypatch.setattr(torch, "matrix_exp", _boom)

    for extra in (
        dict(decode_mode="linear", block_coordinates="local", decode_coordinates="local"),
        dict(decode_mode="diagonal_chunked", block_coordinates="reference", decode_coordinates="reference"),
        dict(block_mlp_mode="canonical_frame", decode_mode="linear"),
        dict(gauge_tying="shared", decode_mode="linear"),
    ):
        cfg = _nongroup_cfg(frame_parameterization="group_affine", **extra)
        torch.manual_seed(23)
        model = VFEModel(cfg)
        opt = build_optimizer(model, cfg)
        tokens, targets = _sample_batch(cfg)
        _, loss, ce = model(tokens, targets)
        assert torch.isfinite(loss) and torch.isfinite(ce)
        loss.backward()
        assert model.prior_bank.phi_embed.grad.abs().max().item() > 0.0
        opt.step()
        assert torch.isfinite(torch.tensor(model.diagnostics(tokens)["vertex_cond_median"]))
