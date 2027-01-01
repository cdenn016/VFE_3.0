"""Unit tests for vfe3.frame_interventions (F1-F4 role-wise frame probes and shared rescore)."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, List, Tuple

import pytest
import torch
import torch.nn.functional as F

from tests.profiles import test_config
from vfe3.data.datasets import cache_path
from vfe3.frame_interventions import (
    ROLE_MODES,
    evaluate_frame_interventions,
    role_frame_intervention,
    run_checkpoint_f1_f4,
    run_shared_protocol_rescore,
    structural_noop_reasons,
)
from vfe3.gradients import full_link, relational
from vfe3.model import model as model_module
from vfe3.model import stack as stack_module
from vfe3.model.model import VFEModel
from vfe3.posthoc.streams import token_content_sha256
from vfe3.train import evaluate as train_evaluate


def _make_model(
    *,
    decode_mode: str = "linear",
    block_coordinates: str = "local",
    decode_coordinates: str = "local",
    predictive_covariance: str = "passthrough",
    family: str = "gaussian_diagonal",
    pos_phi: str = "none",
    rope_mode: str = "none",
    n_layers: int = 2,
    phi_scale: float = 0.35,
    seed: int = 17,
    norm_type_block: str = "layernorm",
    block_mlp_mode: str = "coordinate",
    **extra: Any,
) -> VFEModel:
    torch.manual_seed(seed)
    cfg = test_config(
        vocab_size=13,
        embed_dim=8,
        n_heads=2,
        max_seq_len=6,
        batch_size=2,
        n_layers=n_layers,
        attention_mode="projected_predictive",
        attention_residual=True,
        predictive_covariance=predictive_covariance,
        family=family,
        gauge_group="block_glk",
        gauge_transport="on",
        pos_phi=pos_phi,
        rope_mode=rope_mode,
        norm_type_block=norm_type_block,
        layernorm_affine=True,
        use_block_mlp=True,
        block_mlp_mode=block_mlp_mode,
        block_mlp_expansion=2,
        block_coordinates=block_coordinates,
        decode_mode=decode_mode,
        decode_coordinates=decode_coordinates,
        decode_unigram_prior=False,
        untie_decode_bank=(decode_mode != "linear"),
        decode_tau=0.5,
        decode_av_precision="fp32",
        decode_ranking_fp64_escalation=False,
        mu_init_std=0.4,
        sigma_init=1.3,
        phi_scale=phi_scale,
        beta_attention_prior="causal_alibi",
        fp32_matmul_precision="highest",
        amp_dtype=None,
        skip_belief_sigma_update=False,
        seed=seed,
        **extra,
    )
    model = VFEModel(cfg)
    # Give affine LayerNorm, MLP, and decode tables nontrivial weights so every channel has strong signal.
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed + 101)
        if model.prior_bank.sigma_log_embed is not None:
            model.prior_bank.sigma_log_embed.copy_(
                0.35 * torch.randn(model.prior_bank.sigma_log_embed.shape, generator=g)
            )
        if getattr(model.prior_bank, "decode_mu_embed", None) is not None:
            model.prior_bank.decode_mu_embed.copy_(
                0.5 * torch.randn(model.prior_bank.decode_mu_embed.shape, generator=g)
            )
        if getattr(model.prior_bank, "decode_sigma_log_embed", None) is not None:
            model.prior_bank.decode_sigma_log_embed.copy_(
                0.3 * torch.randn(model.prior_bank.decode_sigma_log_embed.shape, generator=g)
            )
        if model.block_norm is not None and hasattr(model.block_norm, "weight"):
            model.block_norm.weight.copy_(
                1.0 + 0.25 * torch.randn(model.block_norm.weight.shape, generator=g)
            )
            model.block_norm.bias.copy_(
                0.2 * torch.randn(model.block_norm.bias.shape, generator=g)
            )
        if model.block_mlps is not None:
            for mlp in model.block_mlps:
                for p in mlp.parameters():
                    p.copy_(0.35 * torch.randn(p.shape, generator=g))
    model.eval()
    return model


def _make_loader(
    vocab_size: int = 13,
    seq_len: int = 6,
    batch_size: int = 2,
    n_batches: int = 3,
    seed: int = 99,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for b in range(n_batches):
        tokens = torch.randint(0, vocab_size, (batch_size, seq_len), generator=g)
        targets = torch.randint(0, vocab_size, (batch_size, seq_len), generator=g)
        if b == n_batches - 1:
            targets[0, :2] = -100  # exercise sliding-window overlap ignore mask
        batches.append((tokens, targets))
    return batches


def test_full_matches_unhooked_evaluate_bit_for_bit() -> None:
    model = _make_model(decode_mode="linear", predictive_covariance="moment_matched")
    loader = _make_loader()
    device = torch.device("cpu")

    direct = train_evaluate(model, loader, device=device)
    report = evaluate_frame_interventions(model, loader, device=device, modes=("full",))

    assert report["modes"]["full"]["ce"] == direct["ce"]
    assert report["modes"]["full"]["ppl"] == direct["ppl"]
    assert report["modes"]["full"]["delta_ce_vs_full"] == 0.0
    assert report["modes"]["full"]["scored_targets"] == direct["scored_targets"]
    assert report["full_ce"] == direct["ce"]
    # Report must be cleanly JSON-serializable.
    encoded = json.dumps(report)
    assert json.loads(encoded)["full_ce"] == direct["ce"]


@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
@pytest.mark.parametrize("predictive_covariance", ["passthrough", "moment_matched"])
def test_channel_isolation_distinct_finite_deltas(
    decode_mode: str,
    predictive_covariance: str,
) -> None:
    model = _make_model(
        decode_mode=decode_mode,
        predictive_covariance=predictive_covariance,
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
        phi_scale=0.4,
    )
    loader = _make_loader()
    device = torch.device("cpu")

    report = evaluate_frame_interventions(model, loader, device=device, modes=ROLE_MODES)
    assert report["structural_noops"] == {}

    channel_modes = ("F1_embed", "F2_attention", "F3_mlp", "F4_decode")
    ces = {}
    for mode in ROLE_MODES:
        row = report["modes"][mode]
        assert math.isfinite(row["ce"])
        assert math.isfinite(row["ppl"])
        assert math.isfinite(row["delta_ce_vs_full"])
        assert row["structural_noop"] is False
        ces[mode] = row["ce"]

    # Every individual channel and all_frames_identity must change CE appreciably.
    for mode in (*channel_modes, "all_frames_identity"):
        assert abs(report["modes"][mode]["delta_ce_vs_full"]) > 1e-4, (
            f"{mode} had near-zero delta under decode_mode={decode_mode}, cov={predictive_covariance}"
        )

    # All four individual channels F1..F4 must produce distinct CEs (genuine isolation).
    for i, m1 in enumerate(channel_modes):
        for m2 in channel_modes[i + 1 :]:
            assert abs(ces[m1] - ces[m2]) > 1e-5, (
                f"{m1} and {m2} produced indistinguishable CEs ({ces[m1]} vs {ces[m2]})"
            )


@pytest.mark.parametrize("predictive_covariance", ["passthrough", "moment_matched"])
def test_composite_f1_f2_f3_f4_matches_all_frames_identity(predictive_covariance: str) -> None:
    """Simultaneous F1+F2+F3+F4 removal must reproduce all_frames_identity up to round-trip error."""
    model = _make_model(
        decode_mode="linear",
        predictive_covariance=predictive_covariance,
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
        phi_scale=0.3,
    )
    loader = _make_loader()
    device = torch.device("cpu")

    with role_frame_intervention(model, "all_frames_identity"):
        all_id = train_evaluate(model, loader, device=device)

    with ExitStack() as stack:
        for mode in ("F1_embed", "F2_attention", "F3_mlp", "F4_decode"):
            stack.enter_context(role_frame_intervention(model, mode))
        composite = train_evaluate(model, loader, device=device)

    assert abs(composite["ce"] - all_id["ce"]) < 1e-4


@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
def test_f4_decode_fused_ce_matches_dense_logits(decode_mode: str) -> None:
    """F4_decode must intercept both fused chunked CE (evaluate) and dense logits identically."""
    model = _make_model(
        decode_mode=decode_mode,
        predictive_covariance="moment_matched",
        decode_coordinates="local",
        pos_phi="none",
    )
    tokens, targets = _make_loader(n_batches=1)[0]

    with torch.no_grad(), role_frame_intervention(model, "F4_decode"):
        _, _, fused_ce = model(tokens, targets)
        logits = model(tokens)
        dense_ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
        )

    assert torch.allclose(fused_ce, dense_ce, atol=1e-5, rtol=1e-5)


def test_block_coordinates_reference_makes_f3_exact_zero() -> None:
    model = _make_model(
        decode_mode="linear",
        block_coordinates="reference",
        decode_coordinates="local",
        pos_phi="none",
    )
    loader = _make_loader()
    device = torch.device("cpu")

    noops = structural_noop_reasons(model)
    assert noops["F3_mlp"] is not None
    assert noops["F1_embed"] is None
    assert noops["F2_attention"] is None
    assert noops["F4_decode"] is None

    report = evaluate_frame_interventions(model, loader, device=device)
    assert report["modes"]["F3_mlp"]["structural_noop"] is True
    assert report["modes"]["F3_mlp"]["delta_ce_vs_full"] == 0.0
    assert "F3_mlp" in report["structural_noops"]
    assert abs(report["modes"]["F1_embed"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["F2_attention"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["F4_decode"]["delta_ce_vs_full"]) > 1e-4


@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
def test_decode_coordinates_reference_makes_f4_exact_zero(decode_mode: str) -> None:
    model = _make_model(
        decode_mode=decode_mode,
        block_coordinates="local",
        decode_coordinates="reference",
        pos_phi="none",
    )
    loader = _make_loader()
    device = torch.device("cpu")

    noops = structural_noop_reasons(model)
    assert noops["F4_decode"] is not None
    assert noops["F1_embed"] is None
    assert noops["F2_attention"] is None
    assert noops["F3_mlp"] is None

    report = evaluate_frame_interventions(model, loader, device=device)
    assert report["modes"]["F4_decode"]["structural_noop"] is True
    assert report["modes"]["F4_decode"]["delta_ce_vs_full"] == 0.0
    assert "F4_decode" in report["structural_noops"]
    assert abs(report["modes"]["F1_embed"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["F2_attention"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["F3_mlp"]["delta_ce_vs_full"]) > 1e-4


@pytest.mark.parametrize("decode_mode", ["linear", "diagonal_chunked"])
def test_zeroed_phi_embed_gives_exact_zero_delta_across_all_modes(decode_mode: str) -> None:
    model = _make_model(
        decode_mode=decode_mode,
        predictive_covariance="moment_matched",
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
    )
    with torch.no_grad():
        model.prior_bank.phi_embed.zero_()

    loader = _make_loader()
    device = torch.device("cpu")
    report = evaluate_frame_interventions(model, loader, device=device, modes=ROLE_MODES)

    for mode in ROLE_MODES:
        assert report["modes"][mode]["delta_ce_vs_full"] == 0.0, (
            f"mode={mode} had nonzero delta {report['modes'][mode]['delta_ce_vs_full']} when phi_embed=0"
        )


def test_context_manager_restores_all_state_on_exception() -> None:
    model = _make_model(
        decode_mode="diagonal_chunked",
        predictive_covariance="moment_matched",
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="learned",
        phi_scale=0.35,
    )
    loader = _make_loader(n_batches=2)
    device = torch.device("cpu")

    baseline = train_evaluate(model, loader, device=device)

    orig_vfe_stack = model_module.vfe_stack
    orig_vfe_block = stack_module.vfe_block
    orig_rel_score = relational.relational_score
    orig_fl_score = full_link.relational_score
    orig_phi_ptr = model.prior_bank.phi_embed.data_ptr()
    orig_phi_clone = model.prior_bank.phi_embed.detach().clone()
    orig_pos_ptr = model.pos_phi_free.data_ptr()
    orig_pos_clone = model.pos_phi_free.detach().clone()
    orig_decode_coords = model.prior_bank.decode_coordinates
    orig_model_vars = set(vars(model).keys())
    orig_op_vars = [set(vars(op).keys()) for op in model.relational_operators_by_layer]

    for mode in ROLE_MODES:
        with pytest.raises(RuntimeError, match="injected boom"):
            with role_frame_intervention(model, mode):
                # Exercise one forward under the hook before blowing up.
                tokens, targets = loader[0]
                with torch.no_grad():
                    model(tokens, targets)
                raise RuntimeError("injected boom")

        assert model_module.vfe_stack is orig_vfe_stack
        assert stack_module.vfe_block is orig_vfe_block
        assert relational.relational_score is orig_rel_score
        assert full_link.relational_score is orig_fl_score
        assert model.prior_bank.phi_embed.data_ptr() == orig_phi_ptr
        assert torch.equal(model.prior_bank.phi_embed, orig_phi_clone)
        assert model.pos_phi_free.data_ptr() == orig_pos_ptr
        assert torch.equal(model.pos_phi_free, orig_pos_clone)
        assert model.prior_bank.decode_coordinates == orig_decode_coords
        assert set(vars(model).keys()) == orig_model_vars
        for op, expected_keys in zip(model.relational_operators_by_layer, orig_op_vars):
            assert set(vars(op).keys()) == expected_keys

        after = train_evaluate(model, loader, device=device)
        assert after["ce"] == baseline["ce"]


_NONGROUP = dict(m_phi_update_mode="adamw", phi_frame_condition_max=None, phi_mstep_max_matrix_norm=None)


def test_group_affine_channel_modes_are_not_applicable_and_say_why() -> None:
    from vfe3.frame_interventions import inapplicable_reasons

    reasons = inapplicable_reasons(_make_model(frame_parameterization="group_affine", **_NONGROUP))
    channels = ("F1_embed", "F2_attention", "F3_mlp", "F4_decode")
    assert all("group_affine" in reasons[m] and "B_i A_i != I" not in reasons[m] for m in channels)
    assert reasons["full"] is None and reasons["all_frames_identity"] is None


@pytest.mark.parametrize("parameterization", ["nongroup_affine_signed", "nongroup_affine_pair"])
def test_nongroup_frames_make_channel_modes_not_applicable(parameterization: str) -> None:
    from vfe3.frame_interventions import inapplicable_reasons
    from vfe3.posthoc.interventions import NotApplicable

    model = _make_model(frame_parameterization=parameterization, **_NONGROUP)
    channels = ("F1_embed", "F2_attention", "F3_mlp", "F4_decode")
    reasons = inapplicable_reasons(model)
    assert all("B_i A_i != I" in reasons[m] for m in channels)
    assert reasons["full"] is None and reasons["all_frames_identity"] is None
    with pytest.raises(NotApplicable, match="F1_embed"):
        with role_frame_intervention(model, "F1_embed"):
            pass

    report = evaluate_frame_interventions(model, _make_loader(), device=torch.device("cpu"))
    for mode in channels:
        entry = report["modes"][mode]
        assert entry["not_applicable"] and entry["ce"] is None and entry["delta_ce_vs_full"] is None
    assert set(report["not_applicable"]) == set(channels)
    identity = report["modes"]["all_frames_identity"]
    assert not identity["not_applicable"] and math.isfinite(identity["delta_ce_vs_full"])
    assert report["intervention_schema"] == 2
    json.dumps(report)


def test_f3_is_not_applicable_where_the_block_has_no_reference_route() -> None:
    from vfe3.frame_interventions import inapplicable_reasons
    from vfe3.posthoc.interventions import NotApplicable

    # The validator admits block_coordinates='reference' only with norm 'none' or 'layernorm'; F3 would otherwise
    # pair the reference mean with the local covariance in the Mahalanobis norm.
    model = _make_model(norm_type_block="mahalanobis", block_norm_covariance="passthrough")
    reasons = inapplicable_reasons(model)
    assert "no reference-coordinate route" in reasons["F3_mlp"] and "mahalanobis" in reasons["F3_mlp"]
    assert all(reasons[m] is None for m in ROLE_MODES if m != "F3_mlp")
    with pytest.raises(NotApplicable):
        with role_frame_intervention(model, "F3_mlp"):
            pass
    report = evaluate_frame_interventions(model, _make_loader(), device=torch.device("cpu"),
                                          modes=("full", "F3_mlp", "F4_decode"))
    assert report["modes"]["F3_mlp"]["not_applicable"]
    assert math.isfinite(report["modes"]["F4_decode"]["delta_ce_vs_full"])

    assert inapplicable_reasons(_make_model())["F3_mlp"] is None    # LayerNorm + coordinate MLP keeps F3


def test_invalid_mode_raises() -> None:
    model = _make_model()
    with pytest.raises(ValueError, match="mode must be one of"):
        with role_frame_intervention(model, "F99_nonexistent"):
            pass
    with pytest.raises(ValueError, match="unknown modes"):
        evaluate_frame_interventions(model, _make_loader(n_batches=1), device="cpu", modes=("full", "bad"))


def _write_fake_run(
    run_dir: Path,
    model: VFEModel,
    *,
    dataset: str,
    val_tokens: torch.Tensor,
    test_tokens: torch.Tensor,
    checkpoint_name: str = "best_model.pt",
    inject_legacy_field: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(model.cfg)
    if inject_legacy_field:
        cfg_dict["retired_legacy_toggle_for_test"] = True
    torch.save(
        {
            "config": cfg_dict,
            "model_state": model.state_dict(),
        },
        run_dir / checkpoint_name,
    )
    (run_dir / "config.json").write_text(
        json.dumps({"dataset": dataset, **cfg_dict}),
        encoding="utf-8",
    )
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "val_data_sha256": token_content_sha256(val_tokens),
                "val_data_n_tokens": int(val_tokens.numel()),
                "test_data_sha256": token_content_sha256(test_tokens),
                "test_data_n_tokens": int(test_tokens.numel()),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(json.dumps({"best_step": 10}), encoding="utf-8")


def test_run_checkpoint_f1_f4_and_shared_protocol_rescore(tmp_path: Path) -> None:
    dataset = "wikitext-2"
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(42)
    val_tokens = torch.randint(0, 13, (40,), dtype=torch.long, generator=g)
    test_tokens = torch.randint(0, 13, (40,), dtype=torch.long, generator=g)
    torch.save(val_tokens, cache_path(dataset, "validation", suffix="pt", cache_dir=cache_dir))
    torch.save(test_tokens, cache_path(dataset, "test", suffix="pt", cache_dir=cache_dir))

    model_a = _make_model(decode_mode="linear", seed=17, pos_phi="none")
    model_b = _make_model(decode_mode="diagonal_chunked", seed=29, pos_phi="none")

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    _write_fake_run(
        run_a, model_a, dataset=dataset, val_tokens=val_tokens, test_tokens=test_tokens,
        checkpoint_name="best_model.pt", inject_legacy_field=True,
    )
    _write_fake_run(
        run_b, model_b, dataset=dataset, val_tokens=val_tokens, test_tokens=test_tokens,
        checkpoint_name="final_model.pt", inject_legacy_field=False,
    )

    f1_f4 = run_checkpoint_f1_f4(
        run_a,
        split="validation",
        max_seq_len=6,
        eval_stride=4,
        device="cpu",
        precision="fp32",
        cache_dir=cache_dir,
        log=lambda _: None,
    )
    out_file = run_a / "frame_interventions_validation.json"
    assert out_file.is_file()
    assert f1_f4["checkpoint"] == "best_model.pt"
    assert "retired_legacy_toggle_for_test" in f1_f4["dropped_config_fields"]
    assert f1_f4["stream"]["status"] == "verified"
    assert set(f1_f4["modes"].keys()) == set(ROLE_MODES)
    for mode in ("F1_embed", "F2_attention", "F3_mlp", "F4_decode", "all_frames_identity"):
        assert abs(f1_f4["modes"][mode]["delta_ce_vs_full"]) > 1e-4

    rescore_out = tmp_path / "shared_rescore.json"
    rescore = run_shared_protocol_rescore(
        [run_a, run_b],
        max_seq_len=6,
        eval_stride=4,
        split="test",
        device="cpu",
        precision="fp32",
        out_path=rescore_out,
        cache_dir=cache_dir,
        log=lambda _: None,
    )
    assert rescore_out.is_file()
    assert len(rescore["results"]) == 2
    assert rescore["results"][0]["checkpoint"] == "best_model.pt"
    assert rescore["results"][1]["checkpoint"] == "final_model.pt"
    assert math.isfinite(rescore["results"][0]["splits"]["test"]["ce"])
    assert math.isfinite(rescore["results"][1]["splits"]["test"]["ce"])
    assert "comparison_table" in rescore and "run_a" in rescore["comparison_table"]


def test_flagship_style_exponential_comparison_invariant_route() -> None:
    """Exercise the paper's flagship/matched-suite config switches: exponential chart, comparison_invariant
    RoPE, query_shifted clamp, moment_matched covariance, diagonal_chunked decode, shared canonical mean."""
    model = _make_model(
        decode_mode="diagonal_chunked",
        predictive_covariance="moment_matched",
        content_link_chart="exponential",
        rope_mode="comparison_invariant",
        routing_kl_max_reference="query_shifted",
        relational_shared_canonical_mean=True,
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
        phi_scale=0.35,
    )
    loader = _make_loader()
    report = evaluate_frame_interventions(model, loader, device="cpu", modes=ROLE_MODES)

    assert report["structural_noops"] == {}
    for mode in ("F1_embed", "F2_attention", "F3_mlp", "F4_decode", "all_frames_identity"):
        row = report["modes"][mode]
        assert math.isfinite(row["ce"])
        assert abs(row["delta_ce_vs_full"]) > 1e-4


def test_cross_check_against_posthoc_interventions_normal_form() -> None:
    """On linear+passthrough where vfe3.posthoc.interventions applies, F1-F4 must match rows 9-12."""
    from vfe3.posthoc import evaluate as ph_eval
    from vfe3.posthoc import interventions as ph_int

    model = _make_model(
        decode_mode="linear",
        predictive_covariance="passthrough",
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
        phi_scale=0.3,
    )
    batches = _make_loader(n_batches=2)
    tokens = torch.cat([x for x, _ in batches], dim=0)
    targets = torch.cat([y for _, y in batches], dim=0)
    loader = [(tokens, targets)]

    mapping = (
        ("F1_embed", ph_int.frames_removed_input_moments),
        ("F2_attention", ph_int.frames_removed_routing_covariance),
        ("F3_mlp", ph_int.frames_removed_norm_mlp),
        ("F4_decode", ph_int.frames_removed_decoder),
    )
    for mode, ph_cm in mapping:
        with role_frame_intervention(model, mode):
            our_ce = train_evaluate(model, loader, device=torch.device("cpu"))["ce"]
        with torch.no_grad(), ph_cm(model):
            _, nll = ph_eval.scored_target_nll(model, tokens, targets)
            ref_ce = float(nll.double().mean().item())
        assert abs(our_ce - ref_ce) < 1e-5, f"{mode}: ours={our_ce} vs posthoc.interventions={ref_ce}"


def test_frame_diagonal_and_mean_distance_f2_structural_noops() -> None:
    model_fd = _make_model(
        family="gaussian_frame_diagonal",
        decode_mode="diagonal_chunked",
        predictive_covariance="moment_matched",
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
    )
    report_fd = evaluate_frame_interventions(model_fd, _make_loader(), device="cpu")
    assert report_fd["modes"]["F2_attention"]["structural_noop"] is True
    assert report_fd["modes"]["F2_attention"]["delta_ce_vs_full"] == 0.0
    assert abs(report_fd["modes"]["F1_embed"]["delta_ce_vs_full"]) > 1e-4

    model_md = _make_model(
        decode_mode="linear",
        relational_routing="mean_distance",
        predictive_covariance="passthrough",
        block_coordinates="local",
        decode_coordinates="local",
        pos_phi="none",
    )
    report_md = evaluate_frame_interventions(model_md, _make_loader(), device="cpu")
    assert report_md["modes"]["F2_attention"]["structural_noop"] is True
    assert report_md["modes"]["F2_attention"]["delta_ce_vs_full"] == 0.0
    assert abs(report_md["modes"]["F1_embed"]["delta_ce_vs_full"]) > 1e-4


def test_gaussian_block_covariant_full_chunked_route() -> None:
    """Covariant REST-tier config: gaussian_block + reference block/decode + full_chunked."""
    model = _make_model(
        family="gaussian_block",
        decode_mode="full_chunked",
        predictive_covariance="moment_matched",
        block_coordinates="reference",
        decode_coordinates="reference",
        pos_phi="none",
        phi_scale=0.35,
    )
    report = evaluate_frame_interventions(model, _make_loader(), device="cpu")
    assert report["modes"]["F3_mlp"]["structural_noop"] is True
    assert report["modes"]["F3_mlp"]["delta_ce_vs_full"] == 0.0
    assert report["modes"]["F4_decode"]["structural_noop"] is True
    assert report["modes"]["F4_decode"]["delta_ce_vs_full"] == 0.0
    assert abs(report["modes"]["F1_embed"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["F2_attention"]["delta_ce_vs_full"]) > 1e-4
    assert abs(report["modes"]["all_frames_identity"]["delta_ce_vs_full"]) > 1e-4

