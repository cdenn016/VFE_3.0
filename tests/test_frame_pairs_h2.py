r"""The round-trip map of a non-group frame pair by token type (:mod:`vfe3.posthoc.frame_pairs`).

On tiny non-group models (vocabulary 11, K = 8, two heads of width 4, two layers): the write and read blocks are the
``forward`` and ``inverse`` slots of the model's own builder and :math:`\Gamma_v = B_vA_v` in that order; the
statistics of :math:`\Gamma_v` do not change under a change of frame :math:`(A, B)\mapsto(gA, Bg^{-1})`, and its
spectral statistics do not change under a common reference change :math:`\Gamma\mapsto a^{-1}\Gamma a`; the reference
covariance blocks are the model's own :math:`C_v = B_v\Sigma_vB_v^\top`; the covariance fit recovers a planted
relation :math:`\Gamma_v = C_vM` and its permutation control does not; a group-valued run is reported as not
applicable; and the checkpoint runner writes a new JSON report and array file and leaves the run directory unchanged.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import torch

from tests.test_nongroup_frames import _nongroup_cfg
from tests.test_posthoc_20260928 import _write_cache
from vfe3.config import serialize_config
from vfe3.contracts import CanonicalFrameContext
from vfe3.model.frame_actions import reference_covariance_compact
from vfe3.model.model import VFEModel
from vfe3.posthoc import frame_pairs as fp
from vfe3.posthoc.interventions import NotApplicable

MODES = ("nongroup_affine_pair", "nongroup_affine_signed", "nongroup_lowrank_pair")
DATASET = "synthetic-period3"
V, H, D = 11, 2, 4                                   # vocabulary, heads, head width of _nongroup_cfg


@pytest.fixture(autouse=True)
def _one_thread() -> None:
    torch.set_num_threads(1)


def _model(mode: str, seed: int = 0) -> VFEModel:
    r"""A tiny model of ``mode`` with its frame and variance tables moved well away from the initialization."""
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VFEModel(_nongroup_cfg(frame_parameterization=mode)).eval()
    bank = model.prior_bank
    with torch.no_grad():
        bank.phi_embed.normal_(0.0, 0.4)
        if getattr(bank, "phi_inv_embed", None) is not None:
            bank.phi_inv_embed.normal_(0.0, 0.4)
        bank.sigma_log_embed.normal_(0.0, 0.5)
    return model


def _run(tmp_path: Path, mode: str) -> Tuple[Path, Path, VFEModel]:
    r"""A run directory holding ``final_model.pt`` of a tiny ``mode`` model, and a cache with its training stream."""
    run_dir, cache_dir = tmp_path / "run", tmp_path / "cache"
    run_dir.mkdir()
    if mode == "group_exp":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.manual_seed(0)
            model = VFEModel(_nongroup_cfg(frame_parameterization="group_exp")).eval()
    else:
        model = _model(mode)
    # type 0 never occurs, type 1 once, type 2 twice, and every other type three times
    train = torch.tensor([1, 2, 2] + [v for v in range(3, V) for _ in range(3)])
    _write_cache(cache_dir, DATASET, "train", train)
    torch.save({"model_state": model.state_dict(), "config": serialize_config(model.cfg),
                "selection_data_identity": {"dataset": DATASET}}, run_dir / "final_model.pt")
    (run_dir / "provenance.json").write_text(json.dumps({"device_name": "cpu"}), encoding="utf-8")
    return run_dir, cache_dir, model


def _snapshot(run_dir: Path) -> Dict[str, bytes]:
    return {str(p.relative_to(run_dir)): p.read_bytes() for p in sorted(run_dir.rglob("*")) if p.is_file()}


# ----------------------------------------------------------------------------------------------
# The pair and its round trip
# ----------------------------------------------------------------------------------------------

def test_affine_pair_blocks_are_the_two_tables_and_gamma_is_read_times_write() -> None:
    model = _model("nongroup_affine_pair")
    rows = torch.arange(V)
    write, read = fp.frame_pair_tables(model, rows)
    eye = torch.eye(D, dtype=torch.float64)
    delta_a = model.prior_bank.phi_embed.detach().double().reshape(V, H, D, D)
    delta_b = model.prior_bank.phi_inv_embed.detach().double().reshape(V, H, D, D)
    assert write.dtype == torch.float64 and write.shape == (V, H, D, D)
    assert torch.equal(write, eye + delta_a)                      # the forward slot A_v = I + Delta A_v
    assert torch.equal(read, eye + delta_b)                       # the inverse slot B_v = I + Delta B_v
    gamma = fp.round_trip(write, read)
    assert torch.allclose(gamma, (eye + delta_b) @ (eye + delta_a), rtol=0.0, atol=1e-14)
    # the two blocks do not commute here, so the opposite order is a different matrix
    assert (gamma - write @ read).abs().max() > 1e-2


def test_signed_pair_has_gamma_equal_to_identity_minus_delta_squared() -> None:
    model = _model("nongroup_affine_signed")
    write, read = fp.frame_pair_tables(model, torch.arange(V))
    eye = torch.eye(D, dtype=torch.float64)
    delta = model.prior_bank.phi_embed.detach().double().reshape(V, H, D, D)
    assert torch.equal(write, eye + delta) and torch.equal(read, eye - delta)
    assert torch.allclose(fp.round_trip(write, read), eye - delta @ delta, rtol=0.0, atol=1e-14)


def test_lowrank_pair_gamma_differs_from_the_identity_by_rank_at_most_two_r() -> None:
    model = _model("nongroup_lowrank_pair")
    write, read = fp.frame_pair_tables(model, torch.arange(V))
    eye = torch.eye(D, dtype=torch.float64)
    rank = D // 4                                                 # one factor column per map at d = 4
    assert int(torch.linalg.matrix_rank(write - eye, tol=1e-10).max()) == rank
    assert int(torch.linalg.matrix_rank(read - eye, tol=1e-10).max()) == rank
    assert int(torch.linalg.matrix_rank(fp.round_trip(write, read) - eye, tol=1e-10).max()) == 2 * rank


@pytest.mark.parametrize("mode", ["group_exp", "group_affine"])
def test_group_valued_frames_are_not_applicable(mode: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VFEModel(_nongroup_cfg(frame_parameterization=mode)).eval()
    with pytest.raises(NotApplicable):
        fp.frame_pair_tables(model, torch.arange(V))


# ----------------------------------------------------------------------------------------------
# Statistics and their invariance
# ----------------------------------------------------------------------------------------------

def test_statistics_match_direct_linear_algebra() -> None:
    model = _model("nongroup_affine_pair")
    write, read = fp.frame_pair_tables(model, torch.arange(V))
    stats = fp.pair_statistics(write, read)
    assert set(stats) == set(fp.STATISTICS) and all(value.shape == (V, H) for value in stats.values())
    gamma = (read @ write).numpy()
    eye = np.eye(D)
    for v, h in ((0, 0), (3, 1), (10, 0)):
        eigenvalues = np.linalg.eigvals(gamma[v, h])
        expected = {
            "gamma_minus_identity_fro": np.linalg.norm(gamma[v, h] - eye),
            "gamma_minus_identity_op": np.linalg.norm(gamma[v, h] - eye, 2),
            "gamma_spectral_radius": np.abs(eigenvalues).max(),
            "gamma_min_abs_eig": np.abs(eigenvalues).min(),
            "gamma_negative_real_fraction": float((eigenvalues.real < 0).mean()),
            "gamma_log_abs_det": np.log(np.abs(np.linalg.det(gamma[v, h]))),
            "read_condition": np.linalg.cond(read[v, h].numpy()),
            "write_condition": np.linalg.cond(write[v, h].numpy()),
        }
        for name, value in expected.items():
            assert float(stats[name][v, h]) == pytest.approx(value, rel=1e-9, abs=1e-12), name


def test_gamma_statistics_do_not_change_under_a_change_of_frame() -> None:
    model = _model("nongroup_affine_pair")
    write, read = fp.frame_pair_tables(model, torch.arange(V))
    generator = torch.Generator().manual_seed(5)
    g = torch.eye(D, dtype=torch.float64) + 0.3 * torch.randn(V, H, D, D, generator=generator, dtype=torch.float64)
    moved_write, moved_read = g @ write, read @ torch.linalg.inv(g)        # (A, B) -> (g A, B g^{-1})
    before, after = fp.pair_statistics(write, read), fp.pair_statistics(moved_write, moved_read)
    for name in fp.STATISTICS:
        if name.startswith("gamma_"):
            assert torch.allclose(before[name], after[name], rtol=1e-8, atol=1e-10), name
    # the control: the conditioning of the read map is a property of the frame and does change
    assert (before["read_condition"] - after["read_condition"]).abs().max() > 1e-3


def test_spectral_statistics_do_not_change_under_a_common_reference_change() -> None:
    model = _model("nongroup_affine_pair")
    write, read = fp.frame_pair_tables(model, torch.arange(V))
    generator = torch.Generator().manual_seed(7)
    a = torch.eye(D, dtype=torch.float64) + 0.3 * torch.randn(D, D, generator=generator, dtype=torch.float64)
    moved_write, moved_read = write @ a, torch.linalg.inv(a) @ read        # Gamma -> a^{-1} Gamma a
    before, after = fp.pair_statistics(write, read), fp.pair_statistics(moved_write, moved_read)
    assert set(fp.REFERENCE_INVARIANT) < set(fp.STATISTICS)
    for name in fp.REFERENCE_INVARIANT:
        assert torch.allclose(before[name], after[name], rtol=1e-7, atol=1e-9), name
    # the control: the Frobenius size of Gamma - I depends on the common reference
    assert (before["gamma_minus_identity_fro"] - after["gamma_minus_identity_fro"]).abs().max() > 1e-3


# ----------------------------------------------------------------------------------------------
# The reference covariance and its relation to Gamma
# ----------------------------------------------------------------------------------------------

def test_reference_covariance_blocks_are_the_models_own() -> None:
    model = _model("nongroup_affine_pair")
    rows = torch.arange(V)
    write, read = fp.frame_pair_tables(model, rows)
    blocks = fp.reference_covariance_blocks(model, rows, read)
    assert blocks.shape == (V, H, D, D) and blocks.dtype == torch.float64
    belief = model.prior_bank.encode(rows.unsqueeze(0))                                 # (1, V, K) local moments
    frame = CanonicalFrameContext(forward=write.unsqueeze(0), inverse=read.unsqueeze(0), block_diagonal=True,
                                  require_mutual_inverse=False)
    expected = reference_covariance_compact(belief.mu.double(), belief.sigma.double(), frame)[0]
    assert torch.allclose(blocks, expected, rtol=1e-12, atol=1e-14)
    # C_v = B_v Sigma_v B_v^T, with the read block and not the write block
    wrong = (write * belief.sigma[0].double().reshape(V, H, 1, D)) @ write.transpose(-1, -2)
    assert (blocks - wrong).abs().max() > 1e-2
    assert bool((torch.linalg.eigvalsh(blocks) > 0).all())


def test_relation_fit_recovers_a_planted_relation_and_the_permutation_control_does_not() -> None:
    generator = torch.Generator().manual_seed(11)
    n = 400
    root = torch.randn(n, 1, D, D, generator=generator, dtype=torch.float64)
    cov = root @ root.transpose(-1, -2) + 0.5 * torch.eye(D, dtype=torch.float64)       # (n, 1, d, d) SPD
    m = torch.randn(D, D, generator=generator, dtype=torch.float64)
    offset = torch.randn(D, D, generator=generator, dtype=torch.float64)
    noise = 1e-3 * torch.randn(n, 1, D, D, generator=generator, dtype=torch.float64)
    permutation = torch.randperm(n, generator=generator)

    linear = fp.relation_fit(cov @ m + noise, cov)                                      # Gamma_v = C_v M
    assert float(linear["explained_linear"][0]) > 0.999
    assert float(linear["explained_affine"][0]) > 0.999
    control = fp.relation_fit(cov @ m + noise, cov[permutation])
    assert float(control["explained_affine"][0]) < 0.2

    affine = fp.relation_fit(cov @ m + offset + noise, cov)                             # Gamma_v = C_v M + N
    assert float(affine["explained_affine"][0]) > 0.999
    assert float(affine["explained_linear"][0]) < float(affine["explained_affine"][0]) - 1e-3

    unrelated = torch.randn(n, 1, D, D, generator=generator, dtype=torch.float64)
    assert float(fp.relation_fit(unrelated, cov)["explained_affine"][0]) < 0.2


def test_swapped_write_control_keeps_the_read_map_and_the_covariance_of_the_token() -> None:
    r"""The covariances are built through B_v, so the control that keeps them matched to B_v swaps only A_v."""
    model = _model("nongroup_affine_pair")
    report, _ = fp.measure_frame_pairs(model, log=lambda _: None)
    ids = torch.arange(V)
    write, read = fp.frame_pair_tables(model, ids)
    cov = fp.reference_covariance_blocks(model, ids, read)
    partner = torch.randperm(V, generator=torch.Generator().manual_seed(0))
    swapped = read @ write[partner]                                  # own read block, another token's write block
    expected = {"covariance": fp.relation_fit(swapped, cov),
                "precision":  fp.relation_fit(swapped, torch.linalg.inv(cov))}
    for head in report["heads"]:
        h = head["head"]
        for name, fit in expected.items():
            relation = head["covariance_relation"][name]
            assert relation["swapped_write_explained_affine"] == pytest.approx(
                float(fit["explained_affine"][h]), rel=1e-9)
            assert relation["swapped_write_explained_linear"] == pytest.approx(
                float(fit["explained_linear"][h]), rel=1e-9)
            # a different control from permuting the covariances among tokens
            assert abs(relation["swapped_write_explained_affine"] - relation["permuted_explained_affine"]) > 1e-6
    assert "swapped write" in fp.summary_table({"run": "r", "min_count": None, **report})


def test_token_variation_fraction_separates_a_shared_gamma_from_one_that_varies_by_type() -> None:
    generator = torch.Generator().manual_seed(17)
    eye = torch.eye(D, dtype=torch.float64)
    shared = eye + torch.randn(D, D, generator=generator, dtype=torch.float64)          # one Gamma for every type
    root = torch.randn(40, 1, D, D, generator=generator, dtype=torch.float64)
    cov = root @ root.transpose(-1, -2) + eye
    same = fp.relation_fit(shared.expand(40, 1, D, D), cov)
    assert float(same["token_variation_fraction"][0]) == pytest.approx(0.0, abs=1e-12)
    assert torch.isnan(same["explained_affine"][0])                  # nothing varies, so there is nothing to explain
    assert torch.isnan(same["explained_linear"][0])
    half = torch.randn(20, 1, D, D, generator=generator, dtype=torch.float64)
    centered = torch.cat([eye + half, eye - half])                   # Gamma_v - I has zero mean over the types
    assert float(fp.relation_fit(centered, cov)["token_variation_fraction"][0]) == pytest.approx(1.0, rel=1e-12)


def test_relation_sums_accumulate_over_chunks() -> None:
    generator = torch.Generator().manual_seed(13)
    gamma = torch.randn(30, H, D, D, generator=generator, dtype=torch.float64)
    root = torch.randn(30, H, D, D, generator=generator, dtype=torch.float64)
    cov = root @ root.transpose(-1, -2) + torch.eye(D, dtype=torch.float64)
    whole = fp.relation_fit(gamma, cov)
    sums = fp.RelationSums(H, D)
    for start in (0, 7, 19):
        stop = {0: 7, 7: 19, 19: 30}[start]
        sums.update(gamma[start:stop], cov[start:stop])
    chunked = sums.result()
    for name, value in whole.items():
        assert torch.allclose(value, chunked[name], rtol=1e-9, atol=1e-12), name


def test_rank_correlation_is_one_for_a_monotone_relation_and_minus_one_when_reversed() -> None:
    x = torch.tensor([0.3, -1.0, 2.5, 0.9, 7.0], dtype=torch.float64)
    assert fp.rank_correlation(x, torch.exp(x)) == pytest.approx(1.0)
    assert fp.rank_correlation(x, -x ** 3) == pytest.approx(-1.0)
    assert fp.rank_correlation(x, torch.tensor([1.0, 2.0, 0.5, 9.0, 3.0], dtype=torch.float64)) == pytest.approx(0.1)
    assert fp.rank_correlation(x[:2], x[:2]) is None                 # too few points to rank


# ----------------------------------------------------------------------------------------------
# The checkpoint runner
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_runner_writes_a_new_report_and_leaves_the_run_unchanged(tmp_path: Path, mode: str) -> None:
    run_dir, cache_dir, model = _run(tmp_path, mode)
    before = _snapshot(run_dir)
    out_path = tmp_path / "out" / "report.json"
    report = fp.run_checkpoint_frame_pairs(run_dir, out_path=out_path, token_strings=False, top_n=3,
                                           cache_dir=cache_dir, log=lambda _: None)
    assert _snapshot(run_dir) == before
    assert json.loads(out_path.read_text(encoding="utf-8"))["mode"] == mode
    assert report["mode"] == mode and report["checkpoint"] == "final_model.pt"
    assert (report["vocab_size"], report["n_heads"], report["head_dim"]) == (V, H, D)
    assert report["min_count"] is None and report["n_types_selected"] == V and report["counts"] is None

    write, read = fp.frame_pair_tables(model, torch.arange(V))
    stats = fp.pair_statistics(write, read)
    arrays = np.load(report["arrays_path"])
    assert arrays["selected"].tolist() == [True] * V
    for name in fp.STATISTICS:
        assert arrays[name].shape == (V, H)
        assert np.allclose(arrays[name], stats[name].numpy(), rtol=1e-6, atol=1e-7), name
    for head in report["heads"]:
        column = stats["gamma_minus_identity_fro"][:, head["head"]].numpy()
        assert head["gamma_minus_identity_fro"]["q50"] == pytest.approx(float(np.quantile(column, 0.5)), rel=1e-9)
        assert head["gamma_minus_identity_fro"]["max"] == pytest.approx(float(column.max()), rel=1e-9)
        assert set(head["covariance_relation"]) == {"covariance", "precision", "rank_correlation_log_det",
                                                    "rank_correlation_size"}
    size = stats["gamma_minus_identity_fro"].mean(dim=1)
    assert [row["token_id"] for row in report["largest"]] == torch.argsort(size, descending=True)[:3].tolist()
    assert [row["token_id"] for row in report["smallest"]] == torch.argsort(size)[:3].tolist()
    assert all(row["token"] is None for row in report["largest"])


def test_runner_selects_types_by_training_count_and_weights_by_occurrence(tmp_path: Path) -> None:
    run_dir, cache_dir, model = _run(tmp_path, "nongroup_affine_signed")
    report = fp.run_checkpoint_frame_pairs(run_dir, out_path=tmp_path / "report.json", min_count=2, top_n=2,
                                           vocab=[f"w{v}" for v in range(V)], cache_dir=cache_dir,
                                           log=lambda _: None)
    counts = torch.tensor([0, 1, 2] + [3] * (V - 3))
    assert report["min_count"] == 2 and report["n_types_selected"] == V - 2
    assert report["counts"]["status"] == "unverified" and report["counts"]["n_tokens"] == int(counts.sum())
    arrays = np.load(report["arrays_path"])
    assert arrays["selected"].tolist() == (counts >= 2).tolist()
    assert arrays["counts"].tolist() == counts.tolist()

    write, read = fp.frame_pair_tables(model, torch.arange(V))
    size = fp.pair_statistics(write, read)["gamma_minus_identity_fro"]
    keep = counts >= 2
    head0 = report["heads"][0]["gamma_minus_identity_fro"]
    assert head0["q50"] == pytest.approx(float(np.quantile(size[keep, 0].numpy(), 0.5)), rel=1e-9)
    weights = counts[keep].double() / counts[keep].sum()
    assert head0["occurrence_weighted_mean"] == pytest.approx(float((size[keep, 0] * weights).sum()), rel=1e-9)
    assert all(row["token_id"] >= 2 and row["token"] == f"w{row['token_id']}" for row in report["largest"])
    assert all(row["count"] == int(counts[row["token_id"]]) for row in report["largest"])


def test_runner_refuses_a_missing_training_stream_instead_of_dropping_the_filter(tmp_path: Path) -> None:
    run_dir, _, _ = _run(tmp_path, "nongroup_affine_pair")
    with pytest.raises(FileNotFoundError):
        fp.run_checkpoint_frame_pairs(run_dir, out_path=tmp_path / "report.json", min_count=2, token_strings=False,
                                      cache_dir=tmp_path / "empty_cache", log=lambda _: None)
    assert not (tmp_path / "report.json").exists()


def test_runner_reports_a_group_valued_run_as_not_applicable(tmp_path: Path) -> None:
    run_dir, cache_dir, _ = _run(tmp_path, "group_exp")
    with pytest.raises(NotApplicable):
        fp.run_checkpoint_frame_pairs(run_dir, out_path=tmp_path / "report.json", token_strings=False,
                                      cache_dir=cache_dir, log=lambda _: None)
    assert not (tmp_path / "report.json").exists()


def test_click_to_run_entrypoint_writes_one_report_per_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "KMP_DUPLICATE_LIB_OK"):
        monkeypatch.setenv(name, "1")                             # restored after the test; the import resets them
    import frame_pair_analysis as entry

    run_dir, cache_dir, _ = _run(tmp_path, "nongroup_affine_pair")
    assert entry.CONFIG["runs"] == ()                             # the committed file names no run
    monkeypatch.setitem(entry.CONFIG, "runs", (str(run_dir),))
    monkeypatch.setitem(entry.CONFIG, "min_count", None)
    monkeypatch.setitem(entry.CONFIG, "token_strings", False)
    monkeypatch.setitem(entry.CONFIG, "cache_dir", str(cache_dir))
    monkeypatch.setitem(entry.CONFIG, "out_dir", str(tmp_path / "reports"))
    entry.main()
    assert (tmp_path / "reports" / "run.json").is_file() and (tmp_path / "reports" / "run.npz").is_file()
    assert "nongroup_affine_pair" in capsys.readouterr().out
