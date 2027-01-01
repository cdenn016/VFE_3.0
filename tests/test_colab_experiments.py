r"""CPU unit tests for ``colab_experiments.py``, ``colab_rtx6000.ipynb``, and Linux import safety."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

import colab_experiments as ce
from vfe3.paper.runs import RUN_SEARCH_ROOTS, AmbiguousRunFolder, RunFolderNotFound, find_run_folder

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_colab_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests hermetic when launched from a shell or notebook setting VFE3_COLAB_*."""
    import os

    for key in list(os.environ):
        if key.startswith("VFE3_COLAB_"):
            monkeypatch.delenv(key, raising=False)


def _write_fake_run(
    parent_dir: Path,
    folder_name: str,
    *,
    seed: int,
    data_seed: int,
    test_best_ce: float | None = 3.55,
    test_ce: float | None = 3.56,
    dataset: str = "wikitext-103",
    write_test_results: bool = True,
    write_failure: bool = False,
    checkpoint_steps: tuple[int, ...] = (),
) -> Path:
    run_dir = parent_dir / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({"dataset": dataset, "n_params": 123456, "config": {"seed": seed}}),
        encoding="utf-8",
    )
    (run_dir / "provenance.json").write_text(
        json.dumps({"seed": seed, "data_seed": data_seed, "git_sha": "abc1234", "git_dirty": False}),
        encoding="utf-8",
    )
    if test_best_ce is not None or test_ce is not None:
        summary = {
            "n_steps": 15000,
            "wall_time_s": 1200.0,
            "best_val_ppl": math.exp(test_best_ce) if test_best_ce is not None and math.isfinite(test_best_ce) else None,
            "test_best_ce": test_best_ce,
            "test_ce": test_ce,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if write_test_results:
        (run_dir / "test_results.json").write_text(
            json.dumps({"test_best_ce": test_best_ce, "test_ce": test_ce}),
            encoding="utf-8",
        )
    if write_failure:
        (run_dir / "failure.json").write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    if checkpoint_steps:
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for step in checkpoint_steps:
            (ckpt_dir / f"step_{step}.pt").write_bytes(f"ckpt-step-{step}".encode("ascii"))
    return run_dir


# ------------------------------------------------------------------------------------------------
# 1. Linux / headless safety checks
# ------------------------------------------------------------------------------------------------

def test_process_utils_has_no_unconditional_wintypes_import() -> None:
    """``vfe3/process_utils.py`` must guard ``ctypes.wintypes`` under ``os.name == 'nt'`` for Linux/Colab."""
    src_path = REPO_ROOT / "vfe3" / "process_utils.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "wintypes" not in alias.name, "Top-level unconditional wintypes import breaks Linux"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.name for a in node.names]
            assert "wintypes" not in mod and "wintypes" not in names, (
                "Top-level unconditional 'from ctypes import wintypes' crashes on Linux"
            )
    # Confirm module still imports cleanly on the host OS.
    import vfe3.process_utils as pu

    assert hasattr(pu, "spawn_process_tree")
    assert hasattr(pu, "run_process_tree")


def test_headless_matplotlib_backend_set() -> None:
    import os

    assert os.environ.get("MPLBACKEND") == "Agg"
    import vfe3.viz.figures as figs

    assert figs.matplotlib.get_backend().lower() == "agg"


# ------------------------------------------------------------------------------------------------
# 2. Config resolution, base configs, and suite validation
# ------------------------------------------------------------------------------------------------

def test_effective_config_env_overrides() -> None:
    cfg = ce.effective_config(
        env={
            "VFE3_COLAB_SUITE": "tier2_2512_controls",
            "VFE3_COLAB_DRIVE_DIR": "/tmp/fake_drive",
            "VFE3_COLAB_LOCAL_DIR": "/tmp/fake_local",
            "VFE3_COLAB_DRY_RUN": "1",
            "VFE3_COLAB_REQUIRE_CLEAN_GIT": "false",
            "VFE3_COLAB_SECOND_CORPUS": "wiki-ja",
            "VFE3_COLAB_POSTHOC_CHECKPOINTS": "/a/run1, /b/run2",
        }
    )
    assert cfg["suite"] == "tier2_2512_controls"
    assert cfg["drive_sync_dir"] == "/tmp/fake_drive"
    assert cfg["local_work_dir"] == "/tmp/fake_local"
    assert cfg["dry_run"] is True
    assert cfg["require_clean_git"] is False
    assert cfg["second_corpus"] == "wiki-ja"
    assert cfg["posthoc_checkpoints"] == ["/a/run1", "/b/run2"]

    with pytest.raises(ValueError, match="Unknown suite"):
        ce.effective_config(env={"VFE3_COLAB_SUITE": "nonexistent_suite"})
    with pytest.raises(ValueError, match="second_corpus"):
        ce.effective_config(env={"VFE3_COLAB_SECOND_CORPUS": "invalid-corpus"})


def test_embedded_base_configs_valid_and_match_archives_if_present() -> None:
    cfg128 = ce.load_k128_base_cfg()
    assert (cfg128.embed_dim, cfg128.n_heads, cfg128.n_layers, cfg128.max_steps) == (128, 4, 6, 15000)

    cfg192 = ce.load_k192_base_cfg()
    assert (cfg192.embed_dim, cfg192.n_heads, cfg192.n_layers, cfg192.max_steps) == (192, 6, 8, 120000)

    for name, raw in (("35.06_wikitext-103_K128_paper-arms", ce.K128_PAPER_ARMS_BASE_RAW),
                      ("25.12_wikitext-103_K192_block_glk_mlp_s6", ce.K192_2512_BASE_RAW)):
        try:                                     # archive folders only ($VFE3_RUN_ARCHIVE), not vfe3_runs
            archive = find_run_folder(name, roots=RUN_SEARCH_ROOTS[1:]) / "config.json"
        except (RunFolderNotFound, AmbiguousRunFolder):
            continue
        assert raw == json.loads(archive.read_text(encoding="utf-8"))["config"]


def test_all_training_suites_build_and_validate_configs() -> None:
    # 1. tier1_nongroup
    ng_specs = ce.build_suite_specs("tier1_nongroup", compute_counts=True)
    slugs = [s.arm_slug for s in ng_specs]
    assert slugs == [
        "evaluated",
        "nongroup_affine_signed",
        "nongroup_lowrank_pair",
        "nongroup_affine_pair",
        "group_type_bias",
    ]
    by_slug = {s.arm_slug: s for s in ng_specs}
    assert by_slug["evaluated"].cfg.frame_parameterization == "group_exp"
    assert by_slug["nongroup_affine_signed"].cfg.frame_parameterization == "nongroup_affine_signed"
    assert by_slug["nongroup_lowrank_pair"].cfg.frame_parameterization == "nongroup_lowrank_pair"
    assert by_slug["nongroup_affine_pair"].cfg.frame_parameterization == "nongroup_affine_pair"
    # Exact 1:1 parameter parity for evaluated, nongroup_affine_signed, and nongroup_lowrank_pair.
    assert by_slug["evaluated"].params["total"] == 233_557_504
    assert by_slug["nongroup_affine_signed"].params["total"] == by_slug["evaluated"].params["total"]
    assert by_slug["nongroup_lowrank_pair"].params["total"] == by_slug["evaluated"].params["total"]
    assert by_slug["nongroup_affine_pair"].params["total"] == 439_410_176
    # The size control: group frames and a per-type table of the second frame table's size, at its step size.
    control = by_slug["group_type_bias"]
    assert control.params["total"] == by_slug["nongroup_affine_pair"].params["total"]
    assert control.cfg.frame_parameterization == "group_exp" and control.cfg.per_type_hidden_bias is True
    assert control.cfg.m_per_type_hidden_bias_lr == control.cfg.m_phi_lr
    assert control.cfg.phi_frame_condition_max is None
    for sp in ng_specs:
        assert sp.seeds == [(6, 3), (23, 23), (54, 54)]
        assert sp.cfg.checkpoint_interval == 3000

    # 2. tier1_covariant_rest
    rest_specs = ce.build_suite_specs("tier1_covariant_rest", compute_counts=False)
    rest_by_slug = {s.arm_slug: s for s in rest_specs}
    assert set(rest_by_slug) == {
        "block_family_reference",
        "block_family_cholesky",
        "reference_block",
        "intertwiner_block",
    }
    assert rest_by_slug["block_family_reference"].cfg.family == "gaussian_block"
    assert rest_by_slug["block_family_reference"].cfg.block_coordinates == "reference"
    assert rest_by_slug["block_family_reference"].cfg.decode_coordinates == "reference"
    assert rest_by_slug["block_family_cholesky"].cfg.prior_covariance_table == "block_cholesky"
    assert rest_by_slug["block_family_cholesky"].cfg.gauge_transport == "off"

    # 3. tier1_corpora (wiki-en and wiki-ja)
    for second in ("wiki-en", "wiki-ja"):
        corp_specs = ce.build_suite_specs(
            "tier1_corpora",
            {**ce.CONFIG, "second_corpus": second},
            compute_counts=False,
        )
        assert len(corp_specs) == 8
        word_specs = [s for s in corp_specs if s.dataset == "wikitext-103-word-eos"]
        sec_specs = [s for s in corp_specs if s.dataset == second]
        assert len(word_specs) == 4
        assert len(sec_specs) == 4
        for sp in word_specs:
            assert sp.cfg.vocab_size == 267735
            if sp.kind == "vfe":
                assert sp.cfg.decode_ce_checkpoint == "auto_aggregate"
        for sp in sec_specs:
            assert sp.cfg.vocab_size == 100277

    # 4. tier2_2512_controls
    t2_specs = ce.build_suite_specs("tier2_2512_controls", compute_counts=False)
    t2_by_slug = {s.arm_slug: s for s in t2_specs}
    assert list(t2_by_slug) == ["2512_decode_constant", "2512_chart_affine", "2512_no_residual"]
    assert t2_by_slug["2512_decode_constant"].cfg.decode_covariance == "constant"
    assert t2_by_slug["2512_chart_affine"].cfg.content_link_chart == "affine"
    assert t2_by_slug["2512_no_residual"].cfg.attention_residual is False
    for sp in t2_specs:
        assert (sp.cfg.embed_dim, sp.cfg.n_heads, sp.cfg.n_layers, sp.cfg.max_steps) == (192, 6, 8, 120000)

    # 5. tier1_receiver_links
    rl_specs = ce.build_suite_specs("tier1_receiver_links", compute_counts=False)
    assert len(rl_specs) == 9

    # 6. tier1_deconfound
    dc_specs = ce.build_suite_specs("tier1_deconfound", compute_counts=False)
    assert len(dc_specs) == 4

    # 7. tier1_covariant_pairs
    cp_specs = ce.build_suite_specs("tier1_covariant_pairs", compute_counts=False)
    assert len(cp_specs) == 5

    # 8. tier1_two_sided_table
    ts_specs = ce.build_suite_specs("tier1_two_sided_table", compute_counts=False)
    assert len(ts_specs) == 1

    # 9. tier1_linear_decoder
    ld_specs = ce.build_suite_specs("tier1_linear_decoder", compute_counts=False)
    assert len(ld_specs) == 1

    # 10. all
    all_specs = ce.build_suite_specs("all", compute_counts=False)
    assert len(all_specs) == (len(ng_specs) + len(rest_specs) + 8 + len(rl_specs) + len(dc_specs)
                              + len(cp_specs) + len(ts_specs) + len(ld_specs) + len(t2_specs))


def test_two_sided_table_suite_joins_the_two_sided_table_with_the_tuned_optimizer() -> None:
    import dataclasses

    import paper_arms as pa

    tuned_read, two_sided = ("Per-type read table, ALiBi, realization optimizer",
                             "Per-type read-and-write table, ALiBi")
    (spec,) = ce.build_suite_specs("tier1_two_sided_table", compute_counts=True)
    assert (spec.suite, spec.arm_slug, spec.kind) == (
        "tier1_two_sided_table", "tf_type_table_rw_alibi_opt", "baseline")
    assert spec.seeds == [(6, 3), (23, 23), (54, 54)] and spec.reference_slug is None
    cfg = spec.cfg
    assert (cfg.per_type_table, cfg.adam_beta2, cfg.weight_decay, cfg.per_type_table_weight_decay) == (
        "block_rw", 0.999, 0.0, 0.1)
    assert (cfg.beta_attention_prior, cfg.pos_rotation, cfg.lr) == ("causal_alibi", "none", 3e-3)

    # One step from each existing row: the table's sides from the tuned arm, the optimizer from the two-sided arm.
    base = pa.Base(name="k128_paper_arms", run_dir=ce.ROOT, cfg=ce.load_k128_base_cfg(), dataset="wikitext-103")
    plans = {label: pa.resolve_arm(base, label, pa.ARMS[label], budget="base_protocol", seeds=spec.seeds,
                                   counts=True, baseline_overrides=ce.CONFIG["baseline_overrides"])
             for label in (tuned_read, two_sided)}
    def differs(label: str) -> set:
        other = dataclasses.asdict(plans[label].cfg)
        return {key for key, value in dataclasses.asdict(cfg).items() if value != other[key]}
    assert differs(tuned_read) == {"per_type_table"}
    assert differs(two_sided) == {"adam_beta2", "weight_decay", "per_type_table_weight_decay"}
    assert spec.params["total"] == plans[two_sided].params["total"] == plans[tuned_read].params["total"]


def test_linear_decoder_suite_is_the_paper_arm_one_change_from_the_base() -> None:
    import dataclasses

    (spec,) = ce.build_suite_specs("tier1_linear_decoder", compute_counts=True)
    assert (spec.suite, spec.arm_slug, spec.kind) == ("tier1_linear_decoder", "linear_decoder", "vfe")
    assert spec.seeds == [(6, 3), (23, 23), (54, 54)] and spec.reference_slug is None
    base = dataclasses.asdict(ce.load_k128_base_cfg())
    changed = {key for key, value in dataclasses.asdict(spec.cfg).items() if value != base[key]}
    assert changed <= {"decode_mode", "checkpoint_interval"} and spec.cfg.decode_mode == "linear"
    assert base["decode_mode"] != "linear"
    assert spec.cfg.checkpoint_interval == ce.CONFIG["checkpoint_interval"]
    assert spec.params["total"] > 0


def test_dry_run_mode_validates_all_suites_without_training(tmp_path: Path) -> None:
    result = ce.run_suite(
        {
            **ce.CONFIG,
            "suite": "all",
            "dry_run": True,
            "local_work_dir": str(tmp_path / "local"),
            "drive_sync_dir": str(tmp_path / "drive"),
        }
    )
    assert result["dry_run"] is True
    assert result["suite"] == "all"
    assert result["n_specs"] == 40     # 26, the deconfound, covariant pair, added H5, two-sided and linear-decoder arms
    assert not (tmp_path / "local").exists()

    ph_result = ce.run_suite(
        {
            **ce.CONFIG,
            "suite": "posthoc_f1_f4",
            "dry_run": True,
            "local_work_dir": str(tmp_path / "local"),
            "drive_sync_dir": str(tmp_path / "drive"),
        }
    )
    assert ph_result["dry_run"] is True
    assert ph_result["suite"] == "posthoc_f1_f4"

    h67_result = ce.run_suite(
        {
            **ce.CONFIG,
            "suite": "posthoc_h6_h7",
            "dry_run": True,
            "local_work_dir": str(tmp_path / "local"),
            "drive_sync_dir": str(tmp_path / "drive"),
        }
    )
    assert h67_result == {"dry_run": True, "suite": "posthoc_h6_h7", "n_specs": 0}


def test_receiver_links_suite_changes_one_setting_per_arm() -> None:
    specs = ce.build_suite_specs("tier1_receiver_links", compute_counts=True)
    by_slug = {s.arm_slug: s for s in specs}
    assert list(by_slug) == ["evaluated", "minimal_agent", "edges_pure_gauge", "edges_lowrank_cap3",
                             "edges_pure_gauge_r8", "edges_lowrank_cap1",
                             "evaluated_propagated", "minimal_agent_propagated", "minimal_agent_exact"]
    evaluated = by_slug["evaluated"]
    assert evaluated.reference_slug is None
    assert (evaluated.cfg.predictive_readout, evaluated.cfg.content_link_edges) == ("kernel", "off")
    assert by_slug["minimal_agent"].cfg.predictive_readout == "minimal_agent"
    assert by_slug["edges_pure_gauge"].cfg.content_link_edges == "pure_gauge"
    assert by_slug["edges_lowrank_cap3"].cfg.content_link_edges == "lowrank"
    # The curved arm caps its link exponent at 3 (uncapped it overflowed float32; at 30 its links reached 1e13); the
    # pure-gauge control is uncapped.
    assert by_slug["edges_lowrank_cap3"].cfg.content_link_edge_max_norm == 3.0
    assert by_slug["edges_pure_gauge"].cfg.content_link_edge_max_norm is None
    assert evaluated.cfg.content_link_edge_max_norm is None
    # The rank-8 control is the pure-gauge arm with twice the rank and no cap. Its edge parameters match the curved
    # arm's to 1,024 per layer (the 128 x 8 site basis); the rank-4 control is 65,024 per layer short of the curved arm.
    r8 = by_slug["edges_pure_gauge_r8"]
    assert (r8.cfg.content_link_edges, r8.cfg.content_link_edge_rank) == ("pure_gauge", 8)
    assert r8.cfg.content_link_edge_max_norm is None
    assert by_slug["edges_pure_gauge"].cfg.content_link_edge_rank == 4
    assert by_slug["edges_lowrank_cap3"].cfg.content_link_edge_rank == 4
    context = {slug: spec.params["context_processing"] for slug, spec in by_slug.items()}
    assert context["edges_pure_gauge_r8"] - context["edges_lowrank_cap3"] == 6 * 1_024
    assert context["edges_lowrank_cap3"] - context["edges_pure_gauge"] == 6 * 65_024
    assert r8.params["per_type_tables"] == evaluated.params["per_type_tables"]
    # The two controls keep separate run folders: neither label matches the other's.
    for s, d in r8.seeds:
        assert not ce._matches_label_dir(f"34.42_{ce.run_label('edges_pure_gauge', s, d)}",
                                         ce.run_label("edges_pure_gauge_r8", s, d))
        assert not ce._matches_label_dir(f"34.10_{ce.run_label('edges_pure_gauge_r8', s, d)}",
                                         ce.run_label("edges_pure_gauge", s, d))
    # The cap-1 arm is the curved arm with its cap lowered from 3 to 1: the same links and parameter count, in
    # run folders of its own. At cap 3 every trained edge sat at the cap, so the cap sets the size of the curvature.
    cap1 = by_slug["edges_lowrank_cap1"]
    assert (cap1.cfg.content_link_edges, cap1.cfg.content_link_edge_max_norm) == ("lowrank", 1.0)
    assert cap1.cfg.content_link_edge_rank == 4
    assert cap1.params == by_slug["edges_lowrank_cap3"].params
    for s, d in cap1.seeds:
        assert not ce._matches_label_dir(f"33.74_{ce.run_label('edges_lowrank_cap3', s, d)}",
                                         ce.run_label("edges_lowrank_cap1", s, d))
        assert not ce._matches_label_dir(f"34.00_{ce.run_label('edges_lowrank_cap1', s, d)}",
                                         ce.run_label("edges_lowrank_cap3", s, d))
    # The superseded slug is gone, and the new labels match none of its Drive run folders, so the suite neither skips
    # the new arm as completed nor resumes it from the old checkpoints.
    assert "edges_lowrank" not in ce.RECEIVER_LINK_ARMS
    for old in ("35.41_edges_lowrank_s23_d23", "38.86_edges_lowrank_s6_d3", "_in_progress_edges_lowrank_s54_d54"):
        assert not any(ce._matches_label_dir(old, ce.run_label("edges_lowrank_cap3", s, d))
                       for s, d in by_slug["edges_lowrank_cap3"].seeds)
    for spec in specs:
        assert spec.seeds == [(6, 3), (23, 23), (54, 54)]
        if not spec.arm_slug.endswith("_propagated"):
            assert spec.cfg.predictive_covariance == "passthrough"        # both receivers keep the covariance
        assert spec.cfg.content_link_chart == "exponential"
        assert (spec.cfg.embed_dim, spec.cfg.n_heads, spec.cfg.n_layers, spec.cfg.max_steps) == (128, 4, 6, 15000)
        if spec.arm_slug != "evaluated":
            assert spec.reference_slug == "evaluated"
    # The derived receiver has no O and ties its key to the content: fewer context parameters, same tables.
    assert (evaluated.params["context_processing"] - by_slug["minimal_agent"].params["context_processing"]
            == 196_584)
    assert by_slug["minimal_agent"].params["per_type_tables"] == evaluated.params["per_type_tables"]

    only_h5 = ce.build_suite_specs("tier1_receiver_links", {**ce.CONFIG, "receiver_links_arms": ("minimal_agent",)},
                                   compute_counts=False)
    assert [s.arm_slug for s in only_h5] == ["evaluated", "minimal_agent"]
    latent = ce.build_suite_specs("tier1_receiver_links",
                                  {**ce.CONFIG, "receiver_links_arms": ("edges_lowrank_latent",)},
                                  compute_counts=False)
    assert latent[1].cfg.content_link_latent is True
    with pytest.raises(ValueError, match="receiver_links_arms"):
        ce.effective_config({**ce.CONFIG, "receiver_links_arms": ("edges_flat",)}, env={})


def test_receiver_links_propagated_arms_complete_a_two_by_two() -> None:
    import paper_arms as pa

    specs = ce.build_suite_specs("tier1_receiver_links", compute_counts=True)
    by_slug = {s.arm_slug: s for s in specs}
    kept, kept_derived = by_slug["evaluated"], by_slug["minimal_agent"]
    carried, carried_derived = by_slug["evaluated_propagated"], by_slug["minimal_agent_propagated"]
    # Each new arm differs from the trained arm of the same receiver in the covariance settings alone.
    covariance = {"predictive_covariance", "block_norm_covariance", "decode_covariance"}
    assert set(pa.config_difference(kept.cfg, carried.cfg)) == covariance
    assert set(pa.config_difference(kept_derived.cfg, carried_derived.cfg)) == covariance
    # The two new arms differ in the receiver, each with the covariance rule that keeps the spread between senders.
    assert set(pa.config_difference(carried.cfg, carried_derived.cfg)) == {"predictive_readout",
                                                                            "predictive_covariance"}
    assert carried.cfg.predictive_covariance == "moment_matched"
    assert carried_derived.cfg.predictive_covariance == "spread_corrected"
    assert carried_derived.cfg.minimal_agent_inference == "mean_field"
    for spec in (carried, carried_derived):
        assert spec.cfg.block_norm_covariance == "pushforward"
        assert spec.cfg.decode_covariance == "encoded"      # the decoder reads what it reads in the trained arms
    assert carried.params == kept.params
    assert carried_derived.params == kept_derived.params


@pytest.mark.parametrize("slug", ["evaluated_propagated", "minimal_agent_propagated"])
def test_propagated_arm_overrides_carry_covariance_through_a_tiny_model(
    slug: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import vfe3.model.stack as stack
    from tests.profiles import tiny_config
    from vfe3.model.model import VFEModel

    seen = []
    block = stack.vfe_block

    def spy(belief, *args, **kwargs):
        out = block(belief, *args, **kwargs)
        seen.append((belief.sigma.detach().clone(), out.sigma.detach().clone()))
        return out

    monkeypatch.setattr(stack, "vfe_block", spy)
    torch.manual_seed(0)
    model = VFEModel(tiny_config(
        **ce.RECEIVER_LINK_ARMS[slug][1], n_layers=2, norm_type_block="layernorm", layernorm_affine=True,
        use_block_mlp=True, block_mlp_covariance="passthrough", minimal_agent_inference="mean_field"))
    loss = model(torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]]))[1]
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    (first_in, first_out), (second_in, _) = seen
    assert torch.equal(second_in, first_out)                 # the next layer receives the updated covariance
    assert not torch.allclose(first_out, first_in)


def test_receiver_links_exact_arm_is_the_h5_arm_with_the_exact_posterior() -> None:
    import paper_arms as pa

    specs = ce.build_suite_specs("tier1_receiver_links", compute_counts=True)
    by_slug = {s.arm_slug: s for s in specs}
    derived, exact = by_slug["minimal_agent"], by_slug["minimal_agent_exact"]
    # The posterior is the one change in the model; the recompute flag is there for GPU memory.
    assert set(pa.config_difference(derived.cfg, exact.cfg)) == {"minimal_agent_inference",
                                                                  "predictive_covariance_checkpoint"}
    assert exact.cfg.minimal_agent_inference == "exact"
    assert exact.cfg.predictive_covariance_checkpoint is True
    assert exact.params == derived.params


def test_exact_arm_overrides_reach_the_exact_posterior_in_a_tiny_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import vfe3.model.minimal_agent as minimal_agent
    from tests.profiles import tiny_config
    from vfe3.model.model import VFEModel

    calls = []
    posterior = minimal_agent.exact_record_posterior

    def spy(*args, **kwargs):
        calls.append(1)
        return posterior(*args, **kwargs)

    monkeypatch.setattr(minimal_agent, "exact_record_posterior", spy)

    def run(**overrides):
        calls.clear()
        torch.manual_seed(0)
        model = VFEModel(tiny_config(**{**ce.RECEIVER_LINK_ARMS["minimal_agent_exact"][1], **overrides}))
        loss = model(torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]]))[1]
        loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), grads, len(calls)

    loss, grads, n_recomputed = run(n_layers=2)
    plain_loss, plain_grads, n_plain = run(n_layers=2, predictive_covariance_checkpoint=False)
    assert n_recomputed > n_plain > 0                        # the backward pass recomputes the exact posterior
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, plain_loss)             # the recompute changes memory, not values
    assert grads and grads.keys() == plain_grads.keys()
    for name, grad in grads.items():
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, plain_grads[name])


def test_posthoc_h6_h7_suite_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    import vfe3.posthoc.head_routing as hr
    from vfe3.posthoc.interventions import NotApplicable

    signature = inspect.signature(hr.run_checkpoint_h6_h7)
    for kw in ("split", "max_seq_len", "eval_stride", "device", "k_values", "max_windows", "out_path"):
        assert kw in signature.parameters, f"run_checkpoint_h6_h7 missing parameter {kw!r}"

    drive_root = tmp_path / "drive"
    runs = []
    for name in ("35.06_evaluated_s6_d3", "36.00_minimal_agent_s6_d3"):
        run = _write_fake_run(drive_root / "tier1_receiver_links" / name.split("_")[1], name, seed=6, data_seed=3)
        (run / "best_model.pt").write_bytes(b"fake-vfe")
        runs.append(run)
    calls: list[tuple] = []

    def fake_h6_h7(run_dir, *, split="validation", max_seq_len=None, eval_stride=None, device="cpu",
                   k_values=(), max_windows=None, out_path=None):
        calls.append((Path(run_dir).name, split, max_seq_len, eval_stride, tuple(k_values), max_windows))
        if "minimal_agent" in Path(run_dir).name:
            raise NotApplicable("predictive_readout='minimal_agent'")
        out = {"full": {"ce": 3.55}, "top_k": {"1": {"delta_ce": 0.4}}, "by_layer": {}}
        Path(out_path).write_text(json.dumps(out), encoding="utf-8")
        return out

    monkeypatch.setattr(hr, "run_checkpoint_h6_h7", fake_h6_h7)
    result = ce.run_suite(
        {
            **ce.CONFIG,
            "suite": "posthoc_h6_h7",
            "dry_run": False,
            "require_clean_git": False,
            "device": "cpu",
            "local_work_dir": str(tmp_path / "local"),
            "drive_sync_dir": str(drive_root),
        }
    )
    assert [c[0] for c in calls] == [r.name for r in sorted(runs)]
    assert calls[0][1:] == ("validation", 256, 64, (1, 2, 4, 8, 16, 32), 512)
    reports = {r["run_name"]: r for r in result["reports"]}
    assert reports["35.06_evaluated_s6_d3"]["top_k"]["1"]["delta_ce"] == 0.4
    assert "minimal_agent" in reports["36.00_minimal_agent_s6_d3"]["not_applicable"]
    assert (drive_root / "posthoc_h6_h7" / "35.06_evaluated_s6_d3_head_routing_validation.json").is_file()
    summary_md = (drive_root / "colab_summary.md").read_text(encoding="utf-8")
    assert "## Post-Hoc H6/H7 Routing Interventions" in summary_md
    assert "| `35.06_evaluated_s6_d3` | `validation` | 3.5500 | +0.4000 | -- |" in summary_md
    assert "`36.00_minimal_agent_s6_d3`: not applicable (predictive_readout='minimal_agent')" in summary_md


def test_posthoc_h8_suite_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    import vfe3.posthoc.edge_holonomy as eh
    from vfe3.posthoc.interventions import NotApplicable

    assert "posthoc_h8" in ce.POSTHOC_SUITES and "posthoc_h8" in ce.VALID_SUITES
    signature = inspect.signature(eh.run_checkpoint_edge_holonomy)
    for kw in ("split", "max_seq_len", "eval_stride", "device", "n_triangles", "max_windows", "out_path"):
        assert kw in signature.parameters, f"run_checkpoint_edge_holonomy missing parameter {kw!r}"

    drive_root = tmp_path / "drive"
    runs: dict[str, Path] = {}
    for slug, name, edges in (
        ("edges_pure_gauge", "34.40_edges_pure_gauge_s6_d3", {"content_link_edges": "pure_gauge"}),
        ("edges_pure_gauge_r8", "34.10_edges_pure_gauge_r8_s6_d3",
         {"content_link_edges": "pure_gauge", "content_link_edge_rank": 8}),
        ("edges_lowrank_cap3", "35.00_edges_lowrank_cap3_s6_d3",
         {"content_link_edges": "lowrank", "content_link_edge_max_norm": 3.0}),
        ("evaluated", "35.06_evaluated_s6_d3", {"content_link_edges": "off"}),
        ("edges_lowrank", "38.86_edges_lowrank_s6_d3", {"content_link_edges": "lowrank"}),   # the superseded slug
    ):
        run = _write_fake_run(drive_root / "tier1_receiver_links" / slug, name, seed=6, data_seed=3)
        (run / "config.json").write_text(
            json.dumps({"dataset": "wikitext-103", "config": {"seed": 6, **edges}}), encoding="utf-8")
        (run / "best_model.pt").write_bytes(b"fake-vfe")
        runs[slug] = run
    calls: list[tuple] = []

    def fake_h8(run_dir, *, split="validation", max_seq_len=None, eval_stride=None, device="cpu",
                n_triangles=256, max_windows=None, out_path=None):
        name = Path(run_dir).name
        calls.append((name, split, max_seq_len, eval_stride, n_triangles, max_windows))
        if "evaluated" in name:
            raise NotApplicable("content_link_edges='off'")
        curved = "lowrank" in name
        stat = {"mean": 0.7 if curved else 2e-13, "rms": 0.8, "q10": 0.1, "q50": 0.6 if curved else 1e-13,
                "q90": 1.4, "max": 2.0}
        signed = {"mean": 0.01, "rms": 0.25 if curved else 3e-16, "q10": -0.3, "q50": 0.0, "q90": 0.3, "max": 0.9}
        out = {"mode": "lowrank" if curved else "pure_gauge", "max_norm": 3.0 if "cap3" in name else None,
               "layers": [{"layer": 0, "n_triangles": 8, "n_nonfinite": 0, "edge_loop_defect": stat,
                           "class_defect": stat, "edge_part_norm": stat, "trace_defect": signed,
                           "logdet_defect": signed, "exponent_norm": {**stat, "q50": 4.5},
                           "capped_fraction": 0.875 if "cap3" in name else None}]}
        Path(out_path).write_text(json.dumps(out), encoding="utf-8")
        return out

    monkeypatch.setattr(eh, "run_checkpoint_edge_holonomy", fake_h8)
    base = {**ce.CONFIG, "suite": "posthoc_h8", "require_clean_git": False, "device": "cpu",
            "local_work_dir": str(tmp_path / "local"), "drive_sync_dir": str(drive_root)}
    assert ce.run_suite({**base, "dry_run": True}) == {"dry_run": True, "suite": "posthoc_h8", "n_specs": 0}
    assert calls == []

    # Auto-discovery scores the edge-link arms of RECEIVER_LINK_ARMS only: not the reference, not the old slug.
    result = ce.run_suite({**base, "dry_run": False})
    scored = [runs[slug].name for slug in ("edges_lowrank_cap3", "edges_pure_gauge", "edges_pure_gauge_r8")]
    assert [c[0] for c in calls] == scored
    assert calls[0][1:] == ("validation", 256, 64, 256, 64)
    reports = {r["run_name"]: r for r in result["reports"]}
    assert set(reports) == set(scored)
    assert reports[runs["edges_lowrank_cap3"].name]["mode"] == "lowrank"
    assert reports[runs["edges_lowrank_cap3"].name]["layers"][0]["edge_loop_defect"]["q50"] == 0.6
    assert (drive_root / "posthoc_h8" / "35.00_edges_lowrank_cap3_s6_d3_edge_holonomy_validation.json").is_file()
    manifest = json.loads((drive_root / "colab_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["posthoc_h8"]["reports"]) == 3
    summary = (drive_root / "colab_summary.md").read_text(encoding="utf-8")
    assert "Post-Hoc H8" in summary
    assert all(name in summary for name in scored)
    # The class functions, the exponent norm the cap bounds and the share of capped edges have their own columns.
    for column in ("Trace defect rms", "Log-det defect rms", "Exponent norm q50", "Capped edges", "Non-finite"):
        assert column in summary, column
    rows = {name: next(line for line in summary.splitlines() if line.startswith(f"| `{name}`")) for name in scored}
    curved_row = rows[runs["edges_lowrank_cap3"].name]
    assert curved_row.endswith("| 2.500e-01 | 2.500e-01 | 4.500e+00 | 87.5% | 0 |")
    assert rows[runs["edges_pure_gauge"].name].endswith("| 3.000e-16 | 3.000e-16 | 4.500e+00 | -- | 0 |")

    # An explicit list is scored as given; a run without edge links is recorded, not raised.
    calls.clear()
    explicit = ce.run_suite({**base, "dry_run": False,
                             "posthoc_checkpoints": [str(runs["edges_lowrank"]), str(runs["evaluated"])]})
    assert [c[0] for c in calls] == [runs["edges_lowrank"].name, runs["evaluated"].name]
    by_name = {r["run_name"]: r for r in explicit["reports"]}
    assert by_name[runs["edges_lowrank"].name]["mode"] == "lowrank"
    assert "content_link_edges" in by_name[runs["evaluated"].name]["not_applicable"]


# ------------------------------------------------------------------------------------------------
# 3. Skip-completed, checkpoint-resume, Drive sync, and manifest / markdown summary
# ------------------------------------------------------------------------------------------------

def test_skip_completed_and_checkpoint_resume_discovery(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive"
    local_root = tmp_path / "local"
    suite, slug = "tier1_nongroup", "nongroup_affine_pair"
    drive_arm = drive_root / suite / slug
    local_arm = local_root / suite / slug

    # Seed (6, 3): complete on Drive (both summary.json + test_results.json)
    done_run = _write_fake_run(
        drive_arm,
        f"34.80_{ce.run_label(slug, 6, 3)}",
        seed=6,
        data_seed=3,
        test_best_ce=math.log(34.80),
        write_test_results=True,
    )
    assert ce.is_run_completed(done_run)
    assert ce.find_completed_run([drive_root, local_root], suite, slug, 6, 3) == done_run

    # Seed (23, 23): missing test_results.json -> NOT completed
    partial_run = _write_fake_run(
        drive_arm,
        f"20261129-120000_{ce.run_label(slug, 23, 23)}",
        seed=23,
        data_seed=23,
        test_best_ce=3.60,
        write_test_results=False,
        checkpoint_steps=(3000, 6000),
    )
    assert not ce.is_run_completed(partial_run)
    assert ce.find_completed_run([drive_root, local_root], suite, slug, 23, 23) is None

    # A crashed run at step 9000 carrying failure.json must NOT be chosen for resume
    _write_fake_run(
        local_arm,
        f"20261129-130000_{ce.run_label(slug, 23, 23)}",
        seed=23,
        data_seed=23,
        test_best_ce=None,
        test_ce=None,
        write_test_results=False,
        write_failure=True,
        checkpoint_steps=(9000,),
    )

    resumed = ce.find_resumable_checkpoint([drive_root, local_root], suite, slug, 23, 23, max_steps=15000)
    assert resumed is not None
    step, ckpt_path, src_dir = resumed
    assert step == 6000
    assert ckpt_path.name == "step_6000.pt"
    assert src_dir == partial_run

    # Stage checkpoint from Drive onto local SSD
    staged_ckpt = ce.stage_resume_source_locally(src_dir, ckpt_path, local_root)
    assert staged_ckpt.is_file()
    assert staged_ckpt.resolve().is_relative_to(local_root.resolve())
    assert (staged_ckpt.parent.parent / "config.json").is_file()


def test_drive_sync_and_periodic_checkpoint_syncer(tmp_path: Path) -> None:
    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    suite, slug = "tier1_nongroup", "nongroup_affine_pair"
    label = ce.run_label(slug, 54, 54)
    local_arm = local_root / suite / slug
    drive_arm = drive_root / suite / slug

    # Create an active local run with step_3000.pt
    active = _write_fake_run(
        local_arm,
        f"20261129-140000_{label}",
        seed=54,
        data_seed=54,
        test_best_ce=None,
        test_ce=None,
        write_test_results=False,
        checkpoint_steps=(3000,),
    )
    syncer = ce.PeriodicCheckpointSyncer(local_arm, drive_arm, label, poll_interval_s=60.0)
    assert syncer.sync_once() == 3000
    assert syncer.sync_once() is None  # no change -> no redundant copy

    in_prog_ckpts = drive_arm / f"_in_progress_{label}" / "checkpoints"
    assert (in_prog_ckpts / "step_3000.pt").is_file()
    assert (drive_arm / f"_in_progress_{label}" / "config.json").is_file()

    # Write step_6000.pt locally -> syncer copies step_6000.pt and prunes step_3000.pt on Drive
    (active / "checkpoints" / "step_6000.pt").write_bytes(b"ckpt-step-6000")
    assert syncer.sync_once() == 6000
    assert (in_prog_ckpts / "step_6000.pt").is_file()
    assert not (in_prog_ckpts / "step_3000.pt").exists()

    # Complete run and sync whole run folder to Drive, then clean up _in_progress_
    completed = _write_fake_run(
        local_arm,
        f"35.10_{label}",
        seed=54,
        data_seed=54,
        test_best_ce=math.log(35.10),
        write_test_results=True,
    )
    synced = ce.sync_run_dir_to_drive(completed, drive_arm)
    ce.cleanup_in_progress_dir(drive_arm, label)
    assert synced.is_dir()
    assert ce.is_run_completed(synced)
    assert not (drive_arm / f"_in_progress_{label}").exists()


def test_tier1_deconfound_arms_differ_from_the_base_in_their_declared_overrides_only() -> None:
    from dataclasses import asdict

    base = asdict(ce.load_k128_base_cfg())
    cadence = {"checkpoint_interval"}                              # _apply_checkpoint_cadence, as in every suite
    specs = {s.arm_slug: s for s in ce.build_suite_specs("tier1_deconfound", compute_counts=False)}
    assert set(specs) == set(ce.DECONFOUND_ARMS)
    for slug, spec in specs.items():
        changed = {k for k, v in asdict(spec.cfg).items() if base.get(k) != v} - cadence
        assert changed == set(ce.DECONFOUND_ARMS[slug][1]), slug
        assert spec.suite == "tier1_deconfound" and spec.kind == "vfe" and len(spec.seeds) == 3
    assert specs["mean_distance_row_min"].reference_slug == "evaluated_row_min"
    assert specs["block_family_adamw"].reference_slug == "evaluated_adamw"
    assert specs["evaluated_row_min"].reference_slug is None and specs["evaluated_adamw"].reference_slug is None

    with_decoder = {s.arm_slug: s.cfg for s in ce.build_suite_specs(
        "tier1_deconfound", {**ce.CONFIG, "deconfound_h3_decode_covariance": "constant"}, compute_counts=False)}
    assert {s for s, c in with_decoder.items() if c.decode_covariance == "constant"} == set(ce._H3_DECONFOUND_ARMS)

    only_h4 = ce.build_suite_specs("tier1_deconfound", {**ce.CONFIG, "deconfound_arms": ("block_family_adamw",)})
    assert [s.reference_slug for s in only_h4] == [None]          # its reference is not in this invocation
    with pytest.raises(ValueError, match="deconfound_arms"):
        ce.build_suite_specs("tier1_deconfound", {**ce.CONFIG, "deconfound_arms": ("nope",)})


def test_tier1_covariant_pair_arms_share_one_covariant_stack() -> None:
    from dataclasses import asdict

    from vfe3.gauge_covariant import gauge_covariance_failures

    base = asdict(ce.load_k128_base_cfg())
    specs = {s.arm_slug: s for s in ce.build_suite_specs("tier1_covariant_pairs", compute_counts=True)}
    assert list(specs) == list(ce.COVARIANT_PAIR_ARMS)
    stack = asdict(specs["covariant_group"].cfg)
    declared = {
        "covariant_group": set(),
        "covariant_full_pair": {"frame_parameterization"},
        "covariant_group_type_bias": {"per_type_hidden_bias", "m_per_type_hidden_bias_lr"},
        "covariant_signed_pair": {"frame_parameterization"},
        "covariant_group_affine": {"frame_parameterization"},
    }
    for slug, spec in specs.items():
        assert {k for k, v in asdict(spec.cfg).items() if stack[k] != v} == declared[slug], slug
        # The only gauge flag a pair arm leaves false is the one that asks for group-valued frames.
        pair = spec.cfg.frame_parameterization.startswith("nongroup")
        assert gauge_covariance_failures(spec.cfg) == (["group_frame_parameterization"] if pair else []), slug
        assert spec.suite == "tier1_covariant_pairs" and len(spec.seeds) == 3
        assert spec.reference_slug == (None if slug == "covariant_group" else "covariant_group")
    assert {k: stack[k] for k in ce.COVARIANT_STACK} == ce.COVARIANT_STACK
    assert {k for k, v in stack.items() if base[k] != v} <= {*ce.COVARIANT_STACK, "checkpoint_interval"}
    totals = {slug: spec.params["total"] for slug, spec in specs.items()}
    assert totals["covariant_full_pair"] == totals["covariant_group_type_bias"] == 439_410_176
    assert totals["covariant_group"] == totals["covariant_signed_pair"] == totals["covariant_group_affine"] == 233_557_504

    only = ce.build_suite_specs("tier1_covariant_pairs", {**ce.CONFIG, "covariant_pair_arms": ("covariant_full_pair",)})
    assert [s.reference_slug for s in only] == [None]             # its reference is not in this invocation
    with pytest.raises(ValueError, match="covariant_pair_arms"):
        ce.build_suite_specs("tier1_covariant_pairs", {**ce.CONFIG, "covariant_pair_arms": ("nope",)})


def test_refresh_keeps_the_arms_of_an_earlier_refresh_of_the_same_suite(tmp_path: Path) -> None:
    # A later invocation of a suite can build other arms (tier1_corpora with second_corpus switched from wiki-en
    # to wiki-ja builds wiki_ja__* where the first built wiki_en__*); the earlier arms must stay indexed.
    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    by_slug = {spec.arm_slug: spec for spec in ce.build_suite_specs("tier1_nongroup", compute_counts=False)}
    for slug, ce_val in (("evaluated", 3.50), ("nongroup_affine_pair", 3.60), ("nongroup_lowrank_pair", 3.62)):
        for s, d in by_slug[slug].seeds:
            _write_fake_run(drive_root / "tier1_nongroup" / slug, f"{math.exp(ce_val):.2f}_{ce.run_label(slug, s, d)}",
                            seed=s, data_seed=d, test_best_ce=ce_val)

    manifest = ce.load_existing_manifest(local_root, drive_root)
    roots = [drive_root, local_root]
    ce.refresh_suite_manifest_entry(manifest, [by_slug["evaluated"], by_slug["nongroup_affine_pair"]], roots)
    ce.refresh_suite_manifest_entry(manifest, [by_slug["evaluated"], by_slug["nongroup_lowrank_pair"]], roots)

    arms = manifest["suites"]["tier1_nongroup"]["arms"]
    assert {"evaluated", "nongroup_affine_pair", "nongroup_lowrank_pair"} <= set(arms)
    n_seeds = len(by_slug["nongroup_affine_pair"].seeds)
    assert len(arms["nongroup_affine_pair"]["runs"]) == n_seeds
    assert arms["nongroup_affine_pair"]["paired_vs_ref"]["n_paired"] == n_seeds
    assert arms["nongroup_lowrank_pair"]["paired_vs_ref"]["n_paired"] == n_seeds


def test_manifest_paired_delta_ce_and_latex_summary(tmp_path: Path) -> None:
    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    specs = ce.build_suite_specs("tier1_nongroup", compute_counts=False)

    # Create 3 paired runs for evaluated and nongroup_affine_pair
    eval_ces = {(6, 3): 3.50, (23, 23): 3.52, (54, 54): 3.54}
    ng_ces = {(6, 3): 3.60, (23, 23): 3.64, (54, 54): 3.68}  # deltas: +0.10, +0.12, +0.14 -> mean +0.12, SE sqrt(0.0004/3)

    for (s, d), ce_val in eval_ces.items():
        _write_fake_run(
            drive_root / "tier1_nongroup" / "evaluated",
            f"{math.exp(ce_val):.2f}_{ce.run_label('evaluated', s, d)}",
            seed=s,
            data_seed=d,
            test_best_ce=ce_val,
        )
    for (s, d), ce_val in ng_ces.items():
        _write_fake_run(
            drive_root / "tier1_nongroup" / "nongroup_affine_pair",
            f"{math.exp(ce_val):.2f}_{ce.run_label('nongroup_affine_pair', s, d)}",
            seed=s,
            data_seed=d,
            test_best_ce=ce_val,
        )

    manifest = ce.load_existing_manifest(local_root, drive_root)
    manifest["suite"] = "tier1_nongroup"
    ce.refresh_suite_manifest_entry(manifest, specs, [drive_root, local_root])
    manifest["posthoc_f1_f4"] = {
        "interventions": [
            {
                "run_name": "35.06_demo",
                "split": "validation",
                "modes": {
                    "full": {"ce": 3.55, "delta_ce_vs_full": 0.0},
                    "F1_embed": {"ce": 3.65, "delta_ce_vs_full": 0.10},
                    "F2_attention": {"ce": 3.70, "delta_ce_vs_full": 0.15},
                    "F3_mlp": {"ce": 3.85, "delta_ce_vs_full": 0.30},
                    "F4_decode": {"ce": 3.60, "delta_ce_vs_full": 0.05},
                    "all_frames_identity": {"ce": 4.10, "delta_ce_vs_full": 0.55},
                },
            }
        ],
        "rescore": None,
    }
    manifest_path, summary_path = ce.update_manifest_and_summary(local_root, drive_root, manifest)

    assert manifest_path.is_file()
    assert summary_path.is_file()
    assert (drive_root / "colab_manifest.json").is_file()
    assert (drive_root / "colab_summary.md").is_file()

    ng_entry = manifest["suites"]["tier1_nongroup"]["arms"]["nongroup_affine_pair"]
    paired = ng_entry["paired_vs_ref"]
    assert paired["n_paired"] == 3
    assert math.isclose(paired["mean_delta_ce"], 0.12, abs_tol=1e-12)
    expected_se = math.sqrt(((0.02**2 + 0.0 + 0.02**2) / 2.0) / 3.0)
    assert math.isclose(paired["se_delta_ce"], expected_se, abs_tol=1e-12)

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "## Suite: `tier1_nongroup`" in summary_text
    assert "## Post-Hoc F1--F4 Role-Wise Frame Interventions" in summary_text
    assert "```latex" in summary_text
    assert "+0.1200" in summary_text
    assert "\\pm" in summary_text


# ------------------------------------------------------------------------------------------------
# 4. Colab notebook nbformat-4 & Python syntax validation
# ------------------------------------------------------------------------------------------------

def test_colab_notebook_valid_nbformat4_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "colab_rtx6000.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    assert isinstance(nb.get("metadata"), dict)
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 4

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 4, f"Expected 4 code cells, found {len(code_cells)}"

    combined_source = []
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        assert src.strip(), f"Code cell {idx} is empty"
        ast.parse(src, filename=f"colab_rtx6000.ipynb:cell_{idx}")
        combined_source.append(src)

    full_text = "\n".join(combined_source)
    assert "cdenn016/VFE_3.0" in full_text
    assert "build_wikitext103_gpt2_cache" in full_text
    assert "build_wikitext103_word_cache" in full_text
    assert "build_wiki_cl100k_cache" in full_text
    assert "BUILD_WIKI_EN" in full_text
    assert "BUILD_WIKI_JA" in full_text
    assert "wikitext-103-word-eos" in full_text
    assert "colab_experiments.py" in full_text
    assert "colab_summary.md" in full_text
    assert "MPLBACKEND" in full_text


# ------------------------------------------------------------------------------------------------
# 5. Post-hoc F1-F4 suite signature compatibility, checkpoint discovery, and summary integration
# ------------------------------------------------------------------------------------------------

def test_posthoc_f1_f4_suite_dispatch_and_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    import vfe3.frame_interventions as fi

    # Verify exact public API signatures in vfe3.frame_interventions match colab_experiments's calls
    sig_f1 = inspect.signature(fi.run_checkpoint_f1_f4)
    for kw in ("split", "max_seq_len", "eval_stride", "device", "out_path"):
        assert kw in sig_f1.parameters, f"run_checkpoint_f1_f4 missing parameter {kw!r}"

    sig_rs = inspect.signature(fi.run_shared_protocol_rescore)
    for kw in ("max_seq_len", "eval_stride", "split", "device", "out_path", "overwrite"):
        assert kw in sig_rs.parameters, f"run_shared_protocol_rescore missing parameter {kw!r}"

    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"

    # VFE run (should be discovered)
    vfe_run = _write_fake_run(
        drive_root / "tier1_nongroup" / "evaluated",
        "35.06_evaluated_s6_d3",
        seed=6,
        data_seed=3,
    )
    (vfe_run / "best_model.pt").write_bytes(b"fake-vfe")

    # Conventional baseline run (should be filtered out by auto-discovery)
    base_run = _write_fake_run(
        drive_root / "tier1_corpora" / "wiki_en__tf_matched_total",
        "42.00_tf_s6_d3",
        seed=6,
        data_seed=3,
    )
    (base_run / "config.json").write_text(
        json.dumps({"dataset": "wiki-en", "config": {"model_family": "conventional_transformer", "seed": 6}}),
        encoding="utf-8",
    )
    (base_run / "best_model.pt").write_bytes(b"fake-baseline")

    discovered = ce.discover_posthoc_checkpoints({"posthoc_checkpoints": []}, [drive_root, local_root])
    assert discovered == [vfe_run]

    calls: list[tuple[str, object]] = []

    def fake_f1_f4(run_dir, *, split="validation", max_seq_len=None, eval_stride=None, device="cuda", out_path=None):
        calls.append(("f1_f4", (Path(run_dir), split, max_seq_len, eval_stride, device)))
        out = {
            "modes": {
                "full": {"ce": 3.55, "delta_ce_vs_full": 0.0},
                "F1_embed": {"ce": 3.60, "delta_ce_vs_full": 0.05},
                "F2_attention": {"ce": 3.75, "delta_ce_vs_full": 0.20},
                "F3_mlp": {"ce": 3.90, "delta_ce_vs_full": 0.35},
                "F4_decode": {"ce": 3.58, "delta_ce_vs_full": 0.03},
                "all_frames_identity": {"ce": 4.20, "delta_ce_vs_full": 0.65},
            }
        }
        if out_path is not None:
            Path(out_path).write_text(json.dumps(out), encoding="utf-8")
        return out

    def fake_rescore(run_dirs, *, max_seq_len=256, eval_stride=64, split="test", device="cuda", out_path=None, overwrite=False):
        calls.append(("rescore", ([Path(r) for r in run_dirs], max_seq_len, eval_stride, split, device, overwrite)))
        out = {"comparison_table": "run | ce | ppl\n35.06_evaluated_s6_d3 | 3.5570 | 35.06\n"}
        if out_path is not None:
            Path(out_path).write_text(json.dumps(out), encoding="utf-8")
        return out

    monkeypatch.setattr(fi, "run_checkpoint_f1_f4", fake_f1_f4)
    monkeypatch.setattr(fi, "run_shared_protocol_rescore", fake_rescore)

    result = ce.run_suite(
        {
            **ce.CONFIG,
            "suite": "posthoc_f1_f4",
            "dry_run": False,
            "require_clean_git": False,
            "device": "cpu",
            "local_work_dir": str(local_root),
            "drive_sync_dir": str(drive_root),
        }
    )
    assert len(result["interventions"]) == 1
    assert result["rescore"]["comparison_table"].startswith("run | ce | ppl")
    assert calls[0][0] == "f1_f4"
    assert calls[1][0] == "rescore"
    assert calls[1][1][-1] is True  # overwrite=True
    assert (drive_root / "colab_manifest.json").is_file()
    summary_md = (drive_root / "colab_summary.md").read_text(encoding="utf-8")
    assert "Appendix F (`tab:interventions`) LaTeX Rows" in summary_md
    assert "Shared-Protocol Rescore Comparison" in summary_md
    assert "+0.3500" in summary_md


def test_posthoc_f1_f4_suite_records_failures_and_reuses_scored_reports(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import vfe3.frame_interventions as fi

    local_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    for name in ("35.06_evaluated_s6_d3", "36.10_nongroup_affine_pair_s6_d3"):
        run = _write_fake_run(drive_root / "tier1_nongroup" / name.split("_s6")[0].split("_", 1)[1], name,
                              seed=6, data_seed=3)
        (run / "best_model.pt").write_bytes(b"fake-vfe")
    why = "frame_parameterization='nongroup_affine_pair' stores (A_i, B_i) with B_i A_i != I"
    calls: list[str] = []
    fail = {"36.10_nongroup_affine_pair_s6_d3"}

    def fake_f1_f4(run_dir, *, split="validation", max_seq_len=None, eval_stride=None, device="cuda", out_path=None):
        name = Path(run_dir).name
        calls.append(name)
        if name in fail:
            raise RuntimeError("stream cache missing")
        na = {"F1_embed": why} if "nongroup" in name else {}
        out = {"split": split, "protocol": {"seq_len": max_seq_len, "eval_stride": eval_stride},
               "intervention_schema": fi.INTERVENTION_SCHEMA, "not_applicable": na,
               "modes": {"full": {"ce": 3.55, "delta_ce_vs_full": 0.0},
                         "F1_embed": {"ce": None if na else 3.6, "delta_ce_vs_full": None if na else 0.05}}}
        Path(out_path).write_text(json.dumps(out), encoding="utf-8")
        return out

    monkeypatch.setattr(fi, "run_checkpoint_f1_f4", fake_f1_f4)
    monkeypatch.setattr(fi, "run_shared_protocol_rescore", lambda run_dirs, **kw: {"comparison_table": "t"})
    cfg = {**ce.CONFIG, "suite": "posthoc_f1_f4", "dry_run": False, "require_clean_git": False, "device": "cpu",
           "local_work_dir": str(local_root), "drive_sync_dir": str(drive_root)}

    first = {r["run_name"]: r for r in ce.run_suite(cfg)["interventions"]}
    assert first["36.10_nongroup_affine_pair_s6_d3"]["error"] == "RuntimeError: stream cache missing"
    assert first["35.06_evaluated_s6_d3"]["modes"]["F1_embed"]["delta_ce_vs_full"] == 0.05

    fail.clear()
    calls.clear()
    second = {r["run_name"]: r for r in ce.run_suite(cfg)["interventions"]}
    assert calls == ["36.10_nongroup_affine_pair_s6_d3"]              # the scored checkpoint is reused
    assert second["35.06_evaluated_s6_d3"]["reused"] is True
    summary_md = (drive_root / "colab_summary.md").read_text(encoding="utf-8")
    assert f"`36.10_nongroup_affine_pair_s6_d3` F1_embed: not applicable ({why})" in summary_md

    stale = local_root / "posthoc_f1_f4" / "35.06_evaluated_s6_d3_frame_interventions_validation.json"
    payload = json.loads(stale.read_text(encoding="utf-8"))
    payload.pop("intervention_schema")
    stale.write_text(json.dumps(payload), encoding="utf-8")
    (drive_root / "posthoc_f1_f4" / stale.name).write_text(json.dumps(payload), encoding="utf-8")
    assert ce._reusable_f1_f4_report(stale, "validation", 256, 64) is None   # pre-guard reports are rescored

