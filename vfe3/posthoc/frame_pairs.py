r"""The round-trip map of a non-group frame pair by token type. Tables only: no forward pass and no training.

A non-group ``frame_parameterization`` gives each token type :math:`v` and head a write block :math:`A_v` (the
``forward`` slot, through which a layer writes into the state) and a read block :math:`B_v` (the ``inverse`` slot,
through which a belief is read out), with no constraint :math:`B_v = A_v^{-1}`
(:func:`vfe3.model.frame_actions.nongroup_frame_pair`). A change of frame acts by
:math:`(\mu_v, \Sigma_v, A_v, B_v) \mapsto (g\mu_v, g\Sigma_vg^\top, gA_v, B_vg^{-1})` with :math:`g \in GL(d)`. It
leaves the reference moments :math:`\xi_v = B_v\mu_v`, :math:`C_v = B_v\Sigma_vB_v^\top` and the product

.. math::
    \Gamma_v = B_vA_v

unchanged, and in reference coordinates the layer update is
:math:`B_i\mu_i^{\mathrm{att}} = c_{\mathrm{res}}\xi_i + \Gamma_i\sum_{j,h}\beta^{(h)}_{ij}\widetilde O_hT_h\xi_j`.
With :math:`B_v` invertible the pair is therefore the group-valued frame :math:`U_v = B_v^{-1}` of a receiver that
applies :math:`\Gamma_v\widetilde O_h` in place of :math:`\widetilde O_h`. ``group_exp`` has :math:`\Gamma_v = I`.

This module reads :math:`A_v` and :math:`B_v` from the stored tables of a checkpoint and reports, per head block,

* the size and spectrum of :math:`\Gamma_v - I` and the conditioning of the two maps (:func:`pair_statistics`);
* how much of :math:`\Gamma_v - I` varies with the token type, since a :math:`\Gamma` shared by all types could be
  absorbed into the shared receiving map (``token_variation_fraction``);
* how :math:`\Gamma_v` relates to the reference covariance :math:`C_v` of the layer-0 belief of that type
  (:class:`RelationSums`): the least-squares fits :math:`\Gamma_v \approx X_vM` and :math:`\Gamma_v \approx X_vM + N`
  with :math:`X_v = C_v` or :math:`C_v^{-1}`, each beside two controls. ``swapped_write`` keeps the :math:`B_v` and
  :math:`X_v` of each type and takes :math:`A_{\pi(v)}` from a random other type, :math:`\Gamma_v^\pi = B_vA_{\pi(v)}`.
  It is the one to compare with: :math:`C_v = B_v\Sigma_vB_v^\top` is built through the read map that also enters
  :math:`\Gamma_v`, so a fit can be large with no relation between the two maps of a type. ``permuted`` permutes the
  :math:`X_v` among the types, which removes the shared read map as well and shows only what chance explains.
  The fit with :math:`X_v = C_v` tests whether :math:`\Gamma_v` acts as the left factor :math:`C_i` of the
  receiver gain :math:`G_{ij} = C_iS_Q^\top V_{ij}^{-1}`, for which :math:`\Gamma_i\Gamma_k^{-1} = C_iC_k^{-1}`.

The common reference change :math:`(A_v, B_v) \mapsto (A_va, a^{-1}B_v)` sends :math:`\Gamma_v` to
:math:`a^{-1}\Gamma_va`. The statistics named in :data:`REFERENCE_INVARIANT` depend on the eigenvalues alone and do not
change under it; the norms of :math:`\Gamma_v - I` and the fits are taken in the reference that the trained shared maps
fix. A frame-space RoPE conjugates the pair of a position by an orthogonal rotation, which changes none of the
statistics of :math:`\Gamma_v`; the type-level blocks here are the un-rotated ones.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from vfe3.posthoc.interventions import NotApplicable

STATISTICS: Tuple[str, ...] = (
    "gamma_minus_identity_fro",          # ||Gamma - I||_F
    "gamma_minus_identity_op",           # ||Gamma - I||_2
    "gamma_spectral_radius",             # max |lambda(Gamma)|
    "gamma_min_abs_eig",                 # min |lambda(Gamma)|
    "gamma_negative_real_fraction",      # share of eigenvalues with Re lambda < 0
    "gamma_log_abs_det",                 # log |det Gamma|
    "read_condition",                    # 2-norm condition number of B (the frame is U = B^{-1})
    "write_condition",                   # 2-norm condition number of A
)
REFERENCE_INVARIANT: Tuple[str, ...] = (
    "gamma_spectral_radius", "gamma_min_abs_eig", "gamma_negative_real_fraction", "gamma_log_abs_det")
QUANTILES: Tuple[Tuple[str, float], ...] = (("q05", 0.05), ("q25", 0.25), ("q50", 0.5), ("q75", 0.75), ("q95", 0.95))
_GROUP_VALUED: Tuple[str, ...] = ("group_exp", "group_affine")     # B_v = A_v^-1 by construction
DEFAULT_CHUNK_ROWS = 2048
DEFAULT_TOP = 20


# ----------------------------------------------------------------------------------------------
# The pair, its round trip and the reference covariance
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def frame_pair_tables(
    model: torch.nn.Module,
    rows:  torch.Tensor,                           # (R,) token type ids
) -> Tuple[torch.Tensor, torch.Tensor]:            # (R, H, d, d) float64 write blocks A_v and read blocks B_v
    r"""The write and read blocks :math:`(A_v, B_v)` of the token types ``rows``, built by the model's own builder.

    Raises :class:`~vfe3.posthoc.interventions.NotApplicable` for ``frame_parameterization`` ``'group_exp'`` and
    ``'group_affine'``, where :math:`B_v = A_v^{-1}` and :math:`\Gamma_v = I` by construction.
    """
    from vfe3.model.frame_actions import nongroup_frame_pair

    cfg = model.cfg
    mode = getattr(cfg, "frame_parameterization", "group_exp")
    if mode in _GROUP_VALUED:
        raise NotApplicable(f"frame_parameterization={mode!r}: the read block is the inverse of the write block, "
                            "so Gamma_v = I for every token type and there is nothing to measure")
    bank = model.prior_bank
    n_heads, head_dim = len(model.group.irrep_dims), int(model.group.irrep_dims[0])
    delta = bank.phi_embed[rows].detach().double()                                      # (R, n_gen)
    delta_read = bank.phi_inv_embed[rows].detach().double() if mode == "nongroup_affine_pair" else None
    write, read = nongroup_frame_pair(mode, delta, delta_read, n_heads, head_dim,
                                      shared=cfg.gauge_tying == "shared")              # (R, H, d, d) each
    return write.contiguous(), read.contiguous()


def round_trip(
    write: torch.Tensor,                           # (..., d, d) A_v
    read:  torch.Tensor,                           # (..., d, d) B_v
) -> torch.Tensor:                                 # (..., d, d)
    r"""The round-trip map :math:`\Gamma_v = B_vA_v`: write a reference vector into the state, then read it out."""
    return read @ write


@torch.no_grad()
def pair_statistics(
    write: torch.Tensor,                           # (R, H, d, d) A_v
    read:  torch.Tensor,                           # (R, H, d, d) B_v
) -> Dict[str, torch.Tensor]:                      # each (R, H) float64
    r"""The scalars of :data:`STATISTICS` for every token type and head block."""
    gamma = round_trip(write.double(), read.double())                                   # (R, H, d, d)
    eye = torch.eye(gamma.shape[-1], dtype=gamma.dtype, device=gamma.device)
    difference = gamma - eye
    modulus = torch.linalg.eigvals(gamma)                                               # (R, H, d) complex
    negative = (modulus.real < 0).double().mean(dim=-1)
    modulus = modulus.abs()
    sv_read = torch.linalg.svdvals(read.double())                                       # (R, H, d) descending
    sv_write = torch.linalg.svdvals(write.double())
    return {
        "gamma_minus_identity_fro":     torch.linalg.matrix_norm(difference),
        "gamma_minus_identity_op":      torch.linalg.matrix_norm(difference, ord=2),
        "gamma_spectral_radius":        modulus.amax(dim=-1),
        "gamma_min_abs_eig":            modulus.amin(dim=-1),
        "gamma_negative_real_fraction": negative,
        "gamma_log_abs_det":            torch.linalg.slogdet(gamma).logabsdet,
        "read_condition":               sv_read[..., 0] / sv_read[..., -1],
        "write_condition":              sv_write[..., 0] / sv_write[..., -1],
    }


@torch.no_grad()
def reference_covariance_blocks(
    model: torch.nn.Module,
    rows:  torch.Tensor,                           # (R,) token type ids
    read:  torch.Tensor,                           # (R, H, d, d) B_v of the same rows
) -> torch.Tensor:                                 # (R, H, d, d) float64, symmetric
    r"""The reference covariance blocks :math:`C_v = B_v\Sigma_vB_v^\top` of the layer-0 beliefs of ``rows``.

    :math:`\Sigma_v` is the encoder's covariance of the type (``prior_bank.encode``, evaluation mode): a variance
    vector, or a dense matrix whose head blocks are taken (the token table is head-block diagonal in every family).
    The frame-diagonal family stores :math:`C_v` itself as a variance vector, which is returned as a diagonal block.
    """
    from vfe3.families.base import get_family

    bank = model.prior_bank
    was_training = bank.training
    bank.eval()
    try:
        sigma = bank.encode(rows.unsqueeze(0)).sigma[0].detach().double()               # (R, K) or (R, K, K)
    finally:
        bank.train(was_training)
    R, H, d = read.shape[0], read.shape[1], read.shape[-1]
    read = read.double()
    if sigma.dim() == 2:
        variances = sigma.reshape(R, H, d)                                              # (R, H, d)
        if get_family(model.cfg.family).frame_diagonal_covariance:
            return torch.diag_embed(variances)
        blocks = (read * variances.unsqueeze(-2)) @ read.transpose(-1, -2)              # B diag(sigma) B^T
    else:
        dense = sigma.reshape(R, H, d, H, d)
        local = torch.diagonal(dense, dim1=1, dim2=3).movedim(-1, 1)                    # (R, H, d, d) head blocks
        if not torch.allclose(local.square().sum(), dense.square().sum(), rtol=1e-10, atol=0.0):
            raise ValueError("the encoder covariance couples head blocks, so C_v is not block diagonal")
        blocks = read @ local @ read.transpose(-1, -2)
    return 0.5 * (blocks + blocks.transpose(-1, -2))


# ----------------------------------------------------------------------------------------------
# Relation of Gamma to a regressor
# ----------------------------------------------------------------------------------------------

class RelationSums:
    r"""Running sums for the least-squares relation of :math:`\Gamma_v` to a regressor :math:`X_v`, per head block.

    Three models of the :math:`n` blocks seen so far are compared by their squared Frobenius residuals:
    the shared matrix :math:`\Gamma_v = N` with residual :math:`E_0 = \sum_v\|\Gamma_v - \bar\Gamma\|_F^2`, the linear
    relation :math:`\Gamma_v = X_vM` with residual :math:`E_1`, and the affine relation :math:`\Gamma_v = X_vM + N`
    with residual :math:`E_2`. :meth:`result` returns ``explained_linear`` :math:`= 1 - E_1/E_0` (negative when the
    linear relation fits worse than a shared matrix), ``explained_affine`` :math:`= 1 - E_2/E_0 \in [0, 1]`, and
    ``token_variation_fraction`` :math:`= E_0/\sum_v\|\Gamma_v - I\|_F^2`, the share of :math:`\Gamma_v - I` that varies
    with the token type. An :math:`E_0` within rounding of zero is reported as zero, with both ratios undefined (NaN).
    The sums are :math:`\sum_v X_v^\top X_v`, :math:`\sum_v X_v^\top\Gamma_v` and the first
    moments, so the blocks never have to be held together.
    """

    def __init__(self, n_heads: int, head_dim: int) -> None:
        shape = (n_heads, head_dim, head_dim)
        self.n = 0
        self.head_dim = head_dim
        self.sum_g = torch.zeros(shape, dtype=torch.float64)
        self.sum_x = torch.zeros(shape, dtype=torch.float64)
        self.sum_xx = torch.zeros(shape, dtype=torch.float64)
        self.sum_xg = torch.zeros(shape, dtype=torch.float64)
        self.sum_gg = torch.zeros(n_heads, dtype=torch.float64)

    def update(
        self,
        gamma:     torch.Tensor,                   # (n, H, d, d)
        regressor: torch.Tensor,                   # (n, H, d, d)
    ) -> None:
        g, x = gamma.double().cpu(), regressor.double().cpu()
        self.n += int(g.shape[0])
        self.sum_g += g.sum(dim=0)
        self.sum_x += x.sum(dim=0)
        self.sum_xx += (x.transpose(-1, -2) @ x).sum(dim=0)
        self.sum_xg += (x.transpose(-1, -2) @ g).sum(dim=0)
        self.sum_gg += g.square().sum(dim=(0, 2, 3))

    def result(self) -> Dict[str, torch.Tensor]:   # each (H,) float64; NaN where a ratio is undefined
        n = max(self.n, 1)
        mean_g, mean_x = self.sum_g / n, self.sum_x / n
        constant = self.sum_gg - n * mean_g.square().sum(dim=(-2, -1))                  # E_0
        slope = torch.linalg.pinv(self.sum_xx, hermitian=True) @ self.sum_xg            # (H, d, d) M
        linear = self.sum_gg - (self.sum_xg * slope).sum(dim=(-2, -1))                  # E_1
        centered_xx = self.sum_xx - n * mean_x.transpose(-1, -2) @ mean_x
        centered_xg = self.sum_xg - n * mean_x.transpose(-1, -2) @ mean_g
        centered_slope = torch.linalg.pinv(centered_xx, hermitian=True) @ centered_xg
        affine = constant - (centered_xg * centered_slope).sum(dim=(-2, -1))            # E_2
        trace_g = torch.diagonal(self.sum_g, dim1=-2, dim2=-1).sum(dim=-1)
        off_identity = self.sum_gg - 2.0 * trace_g + n * self.head_dim                  # sum_v ||Gamma_v - I||_F^2
        nan = torch.full_like(constant, float("nan"))
        varies = constant > 1e-12 * self.sum_gg                        # above the rounding of the two sums
        constant = torch.where(varies, constant, torch.zeros_like(constant))
        return {
            "explained_linear":         torch.where(varies, 1.0 - linear / constant, nan),
            "explained_affine":         torch.where(varies, 1.0 - affine / constant, nan),
            "token_variation_fraction": torch.where(off_identity > 0, constant / off_identity, nan),
        }


def relation_fit(
    gamma:     torch.Tensor,                       # (n, H, d, d)
    regressor: torch.Tensor,                       # (n, H, d, d)
) -> Dict[str, torch.Tensor]:                      # each (H,)
    r"""The result of :class:`RelationSums` on one set of blocks."""
    sums = RelationSums(int(gamma.shape[1]), int(gamma.shape[-1]))
    sums.update(gamma, regressor)
    return sums.result()


def rank_correlation(
    x: torch.Tensor,                               # (n,)
    y: torch.Tensor,                               # (n,)
) -> Optional[float]:
    r"""Spearman's rank correlation of two samples without ties; None below three points or for a constant sample."""
    keep = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[keep].double(), y[keep].double()
    if x.numel() < 3:
        return None
    rank_x = torch.argsort(torch.argsort(x)).double()
    rank_y = torch.argsort(torch.argsort(y)).double()
    rank_x, rank_y = rank_x - rank_x.mean(), rank_y - rank_y.mean()
    scale = float(rank_x.norm() * rank_y.norm())
    if scale == 0.0 or float(x.max() - x.min()) == 0.0 or float(y.max() - y.min()) == 0.0:
        return None
    return float((rank_x * rank_y).sum()) / scale


# ----------------------------------------------------------------------------------------------
# The measurement on a model
# ----------------------------------------------------------------------------------------------

def _summary(
    values:  np.ndarray,                           # (n,) or (n, H) values of the selected types
    weights: Optional[np.ndarray],                 # (n,) occurrence counts of the same types, or None
) -> Dict[str, Any]:
    flat = values.reshape(-1)
    out: Dict[str, Any] = {name: float(np.quantile(flat, q)) for name, q in QUANTILES}
    out["max"] = float(flat.max())
    out["mean"] = float(flat.mean())
    if weights is not None:
        per_type = values if values.ndim == 1 else values.mean(axis=1)
        out["occurrence_weighted_mean"] = float((per_type * weights).sum() / weights.sum())
    return out


@torch.no_grad()
def measure_frame_pairs(
    model: torch.nn.Module,

    *,
    counts:     Optional[torch.Tensor] = None,     # (V,) occurrences of each type in the training stream
    min_count:  Optional[int] = None,              # keep the types with counts >= min_count
    top_n:      int = DEFAULT_TOP,
    seed:       int = 0,                           # of the random pairing the two controls use
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    vocab:      Optional[Sequence[str]] = None,    # per-id strings for the listed types
    log:        Callable[[str], None] = print,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    r"""Measure :math:`\Gamma_v` on every token type of ``model``: ``(report, arrays)``.

    ``arrays`` holds one ``(V, H)`` float64 array per name of :data:`STATISTICS`, ``cov_log_det`` and
    ``cov_mean_variance`` (:math:`\log\det C_v` and :math:`\operatorname{tr}C_v/d`), the ``(V,)`` mask ``selected``,
    and ``counts`` when given. The report summarizes the selected types per head and pooled over heads, with the
    relation of :math:`\Gamma_v` to :math:`C_v` and :math:`C_v^{-1}` beside its swapped-write and permutation controls.
    """
    if min_count is not None and counts is None:
        raise ValueError("min_count needs the per-type training counts")
    cfg = model.cfg
    V = int(cfg.vocab_size)
    n_heads, head_dim = len(model.group.irrep_dims), int(model.group.irrep_dims[0])
    device = model.prior_bank.phi_embed.device
    frame_pair_tables(model, torch.zeros(1, dtype=torch.long, device=device))           # NotApplicable before any work
    if counts is not None and int(counts.numel()) != V:
        raise ValueError(f"counts has {int(counts.numel())} entries for a vocabulary of {V}")
    selected = torch.ones(V, dtype=torch.bool) if min_count is None else counts.cpu() >= int(min_count)
    ids = torch.nonzero(selected).flatten()                                             # (n,) selected type ids
    if ids.numel() == 0:
        raise ValueError(f"no token type has a training count of at least {min_count}")
    generator = torch.Generator().manual_seed(int(seed))
    partner = ids[torch.randperm(int(ids.numel()), generator=generator)]                # the controls' random pairing

    arrays = {name: np.full((V, n_heads), np.nan) for name in (*STATISTICS, "cov_log_det", "cov_mean_variance")}
    regressors = ("covariance", "precision")
    kinds = ("matched", "permuted", "swapped_write")
    sums = {(name, kind): RelationSums(n_heads, head_dim) for name in regressors for kind in kinds}

    def blocks_of(rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        write, read = frame_pair_tables(model, rows.to(device))
        return write, read, reference_covariance_blocks(model, rows.to(device), read)

    def precision_of(cov: torch.Tensor) -> torch.Tensor:
        inverse, info = torch.linalg.inv_ex(cov)
        return torch.where((info == 0)[..., None, None], inverse, torch.full_like(inverse, float("nan")))

    started = time.perf_counter()
    for start in range(0, V, int(chunk_rows)):                                          # every type: the arrays
        rows = torch.arange(start, min(start + int(chunk_rows), V))
        write, read, cov = blocks_of(rows)
        for name, value in pair_statistics(write, read).items():
            arrays[name][rows.numpy()] = value.cpu().numpy()
        arrays["cov_log_det"][rows.numpy()] = torch.linalg.slogdet(cov).logabsdet.cpu().numpy()
        arrays["cov_mean_variance"][rows.numpy()] = \
            (torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1) / head_dim).cpu().numpy()
    for start in range(0, int(ids.numel()), int(chunk_rows)):                           # selected types: the fits
        rows, others = ids[start:start + int(chunk_rows)], partner[start:start + int(chunk_rows)]
        write, read, cov = blocks_of(rows)
        gamma = round_trip(write, read)
        other_write, _, other_cov = blocks_of(others)
        swapped = round_trip(other_write, read)                                     # B_v A_{pi(v)}
        for name, x, other_x in (("covariance", cov, other_cov),
                                 ("precision", precision_of(cov), precision_of(other_cov))):
            sums[(name, "matched")].update(gamma, x)
            sums[(name, "permuted")].update(gamma, other_x)
            sums[(name, "swapped_write")].update(swapped, x)
    log(f"[frame pairs] {V} token types, {int(ids.numel())} selected, {n_heads} heads of width {head_dim}: "
        f"{time.perf_counter() - started:.1f}s")

    keep = selected.numpy()
    weights = counts.cpu().numpy()[keep].astype(np.float64) if counts is not None else None
    fits = {key: value.result() for key, value in sums.items()}
    heads: List[Dict[str, Any]] = []
    for h in range(n_heads):
        row: Dict[str, Any] = {"head": h}
        for name in STATISTICS:
            row[name] = _summary(arrays[name][keep, h], weights)
        row["token_variation_fraction"] = float(fits[("covariance", "matched")]["token_variation_fraction"][h])
        relation: Dict[str, Any] = {}
        for name in regressors:
            relation[name] = {
                prefix + key: float(fits[(name, kind)][key][h])
                for kind, prefix in (("matched", ""), ("permuted", "permuted_"), ("swapped_write", "swapped_write_"))
                for key in ("explained_linear", "explained_affine")
            }
        relation["rank_correlation_log_det"] = rank_correlation(
            torch.from_numpy(arrays["gamma_log_abs_det"][keep, h]), torch.from_numpy(arrays["cov_log_det"][keep, h]))
        relation["rank_correlation_size"] = rank_correlation(
            torch.from_numpy(arrays["gamma_minus_identity_fro"][keep, h]),
            torch.from_numpy(arrays["cov_mean_variance"][keep, h]))
        row["covariance_relation"] = relation
        heads.append(row)

    size = arrays["gamma_minus_identity_fro"].mean(axis=1)                              # (V,) head mean
    order = ids[torch.argsort(torch.from_numpy(size[keep]), descending=True)].tolist()

    def listed(token_ids: List[int]) -> List[Dict[str, Any]]:
        return [{"token_id": int(v), "token": None if vocab is None else str(vocab[v]),
                 "count": None if counts is None else int(counts[v]),
                 "gamma_minus_identity_fro": float(size[v])} for v in token_ids]

    arrays["selected"] = keep.copy()
    if counts is not None:
        arrays["counts"] = counts.cpu().numpy().astype(np.int64)
    report = {
        "mode":             cfg.frame_parameterization,
        "gauge_tying":      cfg.gauge_tying,
        "rope_mode":        getattr(cfg, "rope_mode", None),
        "family":           cfg.family,
        "vocab_size":       V,
        "n_heads":          n_heads,
        "head_dim":         head_dim,
        "min_count":        None if min_count is None else int(min_count),
        "n_types_selected": int(ids.numel()),
        "seed":             int(seed),
        "heads":            heads,
        "pooled":           {name: _summary(arrays[name][keep], weights) for name in STATISTICS},
        "largest":          listed(order[:int(top_n)]),
        "smallest":         listed(order[::-1][:int(top_n)]),
    }
    return report, arrays


# ----------------------------------------------------------------------------------------------
# The measurement on a checkpoint
# ----------------------------------------------------------------------------------------------

def run_checkpoint_frame_pairs(
    run_dir: Union[str, Path],

    *,
    checkpoint:    Optional[str] = None,           # None -> best_model.pt, else final_model.pt
    min_count:     Optional[int] = None,           # None -> every type, and the training stream is not read
    top_n:         int = DEFAULT_TOP,
    seed:          int = 0,
    chunk_rows:    int = DEFAULT_CHUNK_ROWS,
    out_path:      Optional[Union[str, Path]] = None,
    save:          bool = True,
    token_strings: bool = True,                    # look the listed types up in the run's vocabulary
    vocab:         Optional[Sequence[str]] = None,  # explicit per-id strings; overrides the lookup
    allow_stream_mismatch:      bool = False,
    drop_unknown_config_fields: bool = True,
    cache_dir:     Optional[Union[str, Path]] = None,
    log:           Callable[[str], None] = print,
) -> Dict[str, Any]:
    r"""Load a non-group checkpoint and measure :math:`\Gamma_v = B_vA_v` on its token types.

    With ``min_count`` the run's cached training stream is read (identity-checked as every post-hoc pass checks it)
    and only the types seen at least that often are summarized; a missing stream is an error, never a silent fall
    back to every type. Writes the report to ``out_path`` (default ``run_dir/frame_pairs.json``) and the per-type
    arrays to the same path with the suffix ``.npz`` when ``save``. No run artifact is read for writing. Raises
    :class:`~vfe3.posthoc.interventions.NotApplicable` for a run with group-valued frames.
    """
    from vfe3.checkpoint_average import _write_json
    from vfe3.frame_interventions import _resolve_checkpoint_name
    from vfe3.posthoc import evaluate as ev
    from vfe3.posthoc import streams as st

    run_path = Path(run_dir)
    ckpt_name = _resolve_checkpoint_name(run_path, checkpoint)
    info = st.load_run_info(run_path, ckpt_name, drop_unknown_config_fields=drop_unknown_config_fields)
    mode = getattr(info.cfg, "frame_parameterization", "group_exp")
    if mode in _GROUP_VALUED:                                                           # before the model is built
        raise NotApplicable(f"frame_parameterization={mode!r}: the read block is the inverse of the write block, "
                            "so Gamma_v = I for every token type and there is nothing to measure")
    cache = Path(cache_dir) if cache_dir is not None else None
    notes: List[str] = []
    counts: Optional[torch.Tensor] = None
    counts_record: Optional[Dict[str, Any]] = None
    if min_count is not None:
        tokens, counts_record = st.resolve_stream(info, "train", cache_dir=cache, allow_mismatch=allow_stream_mismatch)
        counts = torch.bincount(tokens.flatten().to(torch.int64), minlength=int(info.cfg.vocab_size)).cpu()
    strings: Optional[Sequence[str]] = vocab
    if strings is None and token_strings:
        try:
            from vfe3.semantics.vocab import vocab_for_run

            strings = vocab_for_run(info.dataset, info.selection_identity, int(info.cfg.vocab_size),
                                    cache_dir=cache).strings
        except Exception as exc:                                                        # recorded, ids are still listed
            notes.append(f"token strings unavailable ({type(exc).__name__}: {exc}); the lists carry ids only")

    started = time.perf_counter()
    loaded = ev.load_model(run_path, ckpt_name, device=torch.device("cpu"), precision="fp32",
                           drop_unknown_config_fields=drop_unknown_config_fields)
    try:
        report, arrays = measure_frame_pairs(loaded.model, counts=counts, min_count=min_count, top_n=top_n, seed=seed,
                                             chunk_rows=chunk_rows, vocab=strings, log=log)
        notes.extend(loaded.notes)
    finally:
        del loaded
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run_path.name, "checkpoint": ckpt_name,
              "dataset": info.dataset, **report, "counts": counts_record,
              "dropped_config_fields": dict(info.dropped_config_fields), "notes": notes,
              "wall_time_s": time.perf_counter() - started, "arrays_path": None}
    if save:
        out = Path(out_path) if out_path is not None else run_path / "frame_pairs.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        arrays_path = out.with_suffix(".npz")
        np.savez(arrays_path, **arrays)
        report["arrays_path"] = str(arrays_path)
        report["out_path"] = str(out)
        _write_json(out, report)
    return report


def summary_table(report: Dict[str, Any]) -> str:
    r"""A plain-text table of the per-head medians and the covariance relation of a report."""
    lines = [f"{report['run']}: {report['mode']}, {report['n_types_selected']} of {report['vocab_size']} token types"
             + ("" if report["min_count"] is None else f" (training count >= {report['min_count']})"),
             "  head  |G-I|_F q50 / q95    radius q50  min|eig| q05  cond(read) q50 / max  varies  "
             "C fit (affine)  swapped write  permuted"]
    for row in report["heads"]:
        size, relation = row["gamma_minus_identity_fro"], row["covariance_relation"]["covariance"]
        lines.append(
            f"  {row['head']:>4}  {size['q50']:>9.4f} / {size['q95']:<9.4f}  "
            f"{row['gamma_spectral_radius']['q50']:>10.4f}  "
            f"{row['gamma_min_abs_eig']['q05']:>12.4f}  {row['read_condition']['q50']:>10.2f} / "
            f"{row['read_condition']['max']:<8.2f}  {row['token_variation_fraction']:>6.3f}  "
            f"{relation['explained_affine']:>14.3f}  {relation['swapped_write_explained_affine']:>13.3f}  "
            f"{relation['permuted_explained_affine']:>8.3f}")
    return "\n".join(lines)
