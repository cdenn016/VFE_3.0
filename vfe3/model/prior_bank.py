r"""PriorBank for VFE_3.0: learnable Gaussian vocab priors + the KL decode boundary.

Holds the routed per-vocabulary prior pi_v = N(mu_v, Sigma_v) with gauge frame phi_v as
PARAMETER TABLES (nn.Parameter -- priors, not neural maps; the no-NN rule bans
nn.Linear/MLP/activations, not learnable parameters). encode(token_ids) looks the active tables
up into the initial belief (q = p); decode(mu_q, sigma_q) scores the posterior against every
active prior as logits = -KL(q || pi_v)/tau_eff (the divergence seam), replacing a linear output
projection.

Modularity:
    encode_mode registry -- ``per_token`` (table lookup, default) and implemented
        experimental encoders.
    decode_mode registry -- ``diagonal_chunked`` (fused decode+CE; inference logits from the
        dense diagonal closed form); ``full_chunked`` (full-cov KL via the diagonal-prior closed
        form); ``expected_likelihood_chunked`` (log N(mu_q; mu_v, Sigma_q + Sigma_v)
        Gaussian-convolution scoring, diagonal only); and the ``linear`` readout kernel. The dense
        ``_decode_diagonal`` / ``_decode_full`` / ``_decode_family`` helpers are unregistered private
        oracles (historical ``diagonal``/``full`` configs migrate to the chunked modes, and the
        retired generic ``family``/``family_chunked`` modes to the kernel of the family's rank).

Decode seam (PB-14): the authoritative ``reference_decode`` scores logits =
-D_configured(q || pi_v)/tau_eff through the configured family (``self.family``) and the KL
functional (the alpha = 1 member of the Renyi seam). The fast diagonal/full kernels are
the OPTIMIZED gaussian_* + renyi(alpha=1) implementations. The registry seam is
honored at the COVARIANCE-STRUCTURE granularity (``DecodeRegistration.covariance_kinds``): a new
covariance structure is added by writing-and-registering a decode kernel, never by editing a call site. The full kernels score a full q against the intentionally
DIAGONAL vocabulary-prior table (promoted with diag_embed only when the family is full).
``reference_decode`` is the slow per-V seam-call cross-check the fused canonical kernels are pinned
to EXACTLY (and under ``log_softmax``) on the canonical path.
"""

import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Protocol, Tuple

import torch
import torch.utils.checkpoint as _checkpoint
from torch import nn

from vfe3.config import _REFERENCE_DECODE_MODES
from vfe3.contracts import CanonicalFrameContext
from vfe3.model.frame_actions import frame_matvec, reference_covariance, reference_variances

from vfe3.belief import BeliefState
from vfe3.divergence import get_family, get_functional, kl
from vfe3.families.base import _logdet_chol
from vfe3.runtime import ieee_fp32_matmul
from vfe3.numerics import (
    _check_max_log,
    _count_decode_logdet_fallback,
    bounded_variance_from_log,
    safe_cholesky,
)


# --- decode a_v working precision (audit 2026-08-06 F32) -------------------------------------
# Every decode kernel needs
#     a_v = sum_k [ (sq_k + (mc_q_k - mc_v_k)^2) / sigma_v_k ] + sum_k log sigma_v_k,
# evaluated as mc_q^2 - 2 mc_q mc_v + mc_v^2 so the v-dependent part is a single (2K)-inner-product
# GEMM over the vocabulary -- the reason the chunked kernels are cheap. F32 filed this as a
# CANCELLATION defect in that expanded square and proposed differencing before squaring.
#
# MEASURED, and the attribution is wrong (K=20, V=64, uniform sigma_v, vs a float64 reference):
#
#   sigma_v   expanded fp32   exact fp32   expanded fp64   exact fp64
#   4e+00        5.20e-06      4.49e-06        1.42e-14      0.00e+00
#   1e-02        2.50e-03      1.52e-03        5.46e-12      0.00e+00
#   1e-04        2.22e-01      1.26e-01        4.66e-10      0.00e+00
#
# Differencing before squaring buys a factor of ~1.8. Doing the SAME expanded algebra in float64
# buys nine decades. So the defect is not the factorization, it is accumulating terms of size
# 1/sigma_v (2e5 at sigma_v=1e-4, against fp32's ~7 significant digits) and then dividing the
# result by 2*tau = 0.016. The exact form was implemented, measured, and dropped: a 1.8x accuracy
# gain does not pay for giving up the GEMM and materializing a (B, N, Vc, K) transient per chunk.
#
# "fp64" therefore keeps the expanded algebra and raises the working precision, and the island must
# extend THROUGH the logit -- a_v itself is large, so rounding it back to float32 before subtracting
# per_pos and dividing by tau would throw the accuracy straight back away. Callers preserve fp64 for the finished
# O(1) logit, not a_v. The island also starts AT the inputs: the decode tables and the query are upcast before c,
# mc_v, mc_q, 1/sigma_v, the log-sums and per_pos are formed, so the logits are a float64 bank's. Upcasting those
# pieces after forming them in float32 gained only about one decade (audit 2026-10-31 prior-bank-decode-1).
# The severity is latent either way: sigma_log_embed trains freely against only
# the eps=1e-6 floor, so this is harmless at init (2.4e-4 induced logit error) and about one order
# of magnitude of shrinkage from material. Default "fp32" is bit-identical to every run on disk.
_DECODE_AV_PRECISIONS = ("fp32", "fp64")
_DECODE_AV_PRECISION: str = "fp32"

# max_log of vfe3.numerics.bounded_variance_from_log, which PriorBank._decode_variance_table repeats in float64.
_DECODE_SIGMA_MAX_LOG: float = 80.0

# Prior covariance table layouts (VFE3Config.prior_covariance_table): the (V, K) log-variance table, or the
# frame-free per-head Cholesky table (V, H, d(d+1)/2) of PriorBank._prior_covariance_blocks.
PRIOR_COVARIANCE_TABLES = ("diagonal", "block_cholesky")


def packed_cholesky_covariance(
    packed: torch.Tensor,                # (..., d(d+1)/2) tril_indices order: l on the diagonal, N below
    d:      int,
    *,
    eps:    float,                       # eigenvalue floor, the prior bank's eps
) -> torch.Tensor:                       # (..., d, d) C = L L^T + eps I
    r"""SPD block from its packed row-scaled Cholesky factor (``prior_covariance_table='block_cholesky'``).

    ``packed`` holds, in ``torch.tril_indices(d, d)`` order, a log-variance :math:`\ell_k` in each diagonal slot and
    the strictly lower unit-triangular part :math:`N` below it:

    .. math::
        L = \operatorname{diag}(e^{\ell/2})(I + N),\qquad C = LL^\top + \epsilon I,\qquad
        C_{kk} = e^{\ell_k}\Bigl(1 + \sum_{j<k}N_{kj}^2\Bigr) + \epsilon.

    The factor is a bijection of :math:`(\ell, N)` onto lower-triangular matrices with positive diagonal, so
    :math:`LL^\top` ranges over SPD(d) with :math:`d(d+1)/2` parameters. The coordinates match the diagonal table's
    optimizer meaning (audit 2026-10-09 round 2, #17): :math:`\ell_k` is in log-variance units (a unit step moves
    :math:`\log C_{kk}` by one unit, as on ``sigma_log_embed``; the previous :math:`\log L_{kk}` moved it by two),
    and :math:`N` is dimensionless, so the correlations of :math:`LL^\top` depend on :math:`N` only and a step on
    :math:`N` has the same effect at every variance scale (the previous absolute off-diagonal entries of :math:`L`
    stepped correlations as :math:`1/\sqrt{\sigma}`). :math:`\epsilon I` is the eigenvalue floor matching the diagonal
    table's ``eps`` (:func:`vfe3.numerics.bounded_variance_from_log` clamps each variance at :math:`\epsilon`; here
    the floor is added, which keeps the map smooth). :math:`\ell` is clamped at 80 before exponentiation, the
    log-variance table's ``max_log``, only to keep float32 finite.
    """
    rows, cols = torch.tril_indices(d, d, device=packed.device)
    if packed.shape[-1] != rows.numel():
        raise ValueError(f"packed Cholesky entries must have d(d+1)/2 = {rows.numel()} entries, "
                         f"got {packed.shape[-1]}")
    on_diagonal = rows == cols                                                       # (P,)
    unit = torch.where(on_diagonal, torch.ones_like(packed), packed)                 # (..., P) I + N entries
    factor = packed.new_zeros(*packed.shape[:-1], d * d).index_copy(
        -1, rows * d + cols, unit).reshape(*packed.shape[:-1], d, d)                 # (..., d, d) I + N
    log_variance = packed[..., on_diagonal].clamp(max=80.0)                          # (..., d) l, diag slots in row order
    factor = torch.exp(0.5 * log_variance).unsqueeze(-1) * factor                    # diag(e^{l/2}) (I + N)
    eye = torch.eye(d, dtype=packed.dtype, device=packed.device)
    return factor @ factor.transpose(-1, -2) + eps * eye


DECODE_CE_CHECKPOINT_AUTO_BYTES: int = 2 * 1024 ** 3   # 2 GiB; see decode_ce_checkpoint in config.py

def _decode_ce_chunk_summaries(
    logits:       torch.Tensor,          # (B, N, Vc) final scores
    in_chunk:     torch.Tensor,          # (B, N) target-membership mask
    local_idx:    torch.Tensor,          # (B, N) safe chunk-local target indices
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Return max-centered LSE/target summaries.

    With the detached chunk maximum m = max_v(logit_v), returns L = logsumexp_v(logit_v - m), the
    centered target logit and m, so the CE never subtracts two large absolute scores. Detaching m
    retains the CE derivative (the CE is invariant to the shift).
    """
    maximum = logits.amax(dim=-1).detach()
    center = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    shifted = logits - center.unsqueeze(-1)
    lse = torch.logsumexp(shifted, dim=-1)
    gathered = shifted.gather(-1, local_idx.unsqueeze(-1)).squeeze(-1)
    target = torch.where(in_chunk > 0, gathered, torch.zeros_like(gathered))
    return lse, target, maximum


def _decode_ce_combine_summaries(
    lse_chunks:    List[torch.Tensor],
    max_chunks:    List[torch.Tensor],
    target_chunks: List[torch.Tensor],
    in_chunks:     List[torch.Tensor],
) -> torch.Tensor:                       # (B, N) CE rows
    r"""Compute logsumexp_c(L_c) - target relative to the global maximum M = max_c m_c."""
    maxima = torch.stack(max_chunks)
    maximum = maxima.amax(dim=0)
    any_finite = torch.isfinite(maximum)
    maximum = torch.where(any_finite, maximum, torch.zeros_like(maximum))
    shifts = torch.where(torch.isfinite(maxima), maxima - maximum, torch.zeros_like(maxima))
    lse = torch.stack(lse_chunks) + shifts
    # A generic family may exclude rows with no finite class; keep their backward finite.
    lse = torch.where(any_finite.unsqueeze(0), lse, torch.zeros_like(lse))
    target_shifts = torch.where(torch.stack(in_chunks), shifts, torch.zeros_like(shifts))
    return torch.logsumexp(lse, dim=0) - (torch.stack(target_chunks) + target_shifts).sum(dim=0)


def _decode_ce_workspace_scalar_bytes(
    ref: torch.Tensor,
    workspace_bytes_per_scalar: Optional[int],
) -> int:
    r"""Resolve the optional scalar-byte override while keeping byte arithmetic integral."""
    scalar_bytes = ref.element_size() if workspace_bytes_per_scalar is None else workspace_bytes_per_scalar
    if type(scalar_bytes) is not int or scalar_bytes <= 0:
        raise ValueError("workspace_bytes_per_scalar must be a positive integer")
    return scalar_bytes


def _decode_ce_chunk_activation_bytes(
    ref:         torch.Tensor,            # (B, N, ...) tensor sharing the closure's (B, N) and dtype
    chunk_width: int,                     # Vc for this iteration
    inner:       int                = 1,   # extra trailing-dim multiplier (e.g. K or K*K) the
                                            # closure's largest workspace carries beyond (B, N, Vc)
    *,
    workspace_bytes_per_scalar: Optional[int] = None,
) -> int:
    r"""Bytes of the largest (B, N, chunk_width[, inner]) tensor a decode_ce_*_chunked kernel's
    ``_chunk_summaries`` closure actually materializes for THIS chunk, at ``ref``'s dtype -- the
    vocabulary width callers select for transient or aggregate-retention accounting.
    Computed from the real shapes/dtype in play (batch, positions, chunk_width, dtype.itemsize),
    not a guessed formula; ``inner`` lets callers whose chunk workspace carries an extra (K) axis
    (``decode_ce_expected_likelihood_chunked``) report that workspace's true size rather than
    under-counting it as (B, N, Vc).
    """
    scalar_bytes = _decode_ce_workspace_scalar_bytes(ref, workspace_bytes_per_scalar)
    batch, positions = ref.shape[0], ref.shape[1]
    return batch * positions * chunk_width * inner * scalar_bytes


def _decode_ce_should_checkpoint(
    checkpoint_mode:  str,                # "always" | "never" | "auto" | "auto_aggregate"
    grad_active:      bool,               # torch.is_grad_enabled() and the checkpointed input requires_grad
    activation_bytes: int,                # _decode_ce_chunk_activation_bytes(...) for this chunk
) -> bool:
    r"""Central dispatch for every ``decode_ce_*_chunked`` kernel's per-chunk gradient checkpoint.

    Grad-inactive calls (eval / ``no_grad``, or a checkpointed input that itself carries no grad)
    never checkpoint in any mode -- there is nothing for a checkpoint to save memory against, and
    checkpointing it anyway would only pay a pointless recompute. Under grad: "always" reproduces
    the pre-2026-08-07 unconditional behavior (checkpoint every chunk); "never" always keeps the
    chunk workspace live for backward. Both automatic modes compare the caller's estimate with
    ``DECODE_CE_CHECKPOINT_AUTO_BYTES``: "auto" keeps historical route-specific accounting;
    "auto_aggregate" opts into whole-vocabulary retention accounting and extra recomputation.
    """
    if not grad_active:
        return False
    if checkpoint_mode == "always":
        return True
    if checkpoint_mode == "never":
        return False
    return activation_bytes > DECODE_CE_CHECKPOINT_AUTO_BYTES               # automatic modes


def _decode_av_lhs(
    sq:          torch.Tensor,                   # (..., N, K) query variances
    mc_q:        torch.Tensor,                   # (..., N, K) centered query means
) -> torch.Tensor:                        # (..., N, 2K)
    r"""The v-independent left factor, hoisted out of the chunk loop."""
    return torch.cat([sq + mc_q ** 2, -2.0 * mc_q], dim=-1)


# The a_v interval certificate bounds the fp32 inner product of length n = 2K by
# gamma = (2n + 4) u sum |l_k r_k| with u = torch.finfo(float32).eps. That bound holds only for IEEE
# fp32 multiplication, so the a_v GEMM runs under the shared IEEE fp32 pin.
_ieee_fp32_matmul = ieee_fp32_matmul


class _IEEEFP32CrossTerm(torch.autograd.Function):
    r"""The a_v cross term :math:`A = \mathrm{lhs}\,\mathrm{rhs}^\top` with the forward and both backward GEMMs at IEEE
    fp32 (``decode_backward_ieee_fp32``; audit 2026-10-31 numerics-1).

    With :math:`G = \partial L/\partial A` the backward is :math:`G\,\mathrm{rhs}` and :math:`G^\top\mathrm{lhs}`, the two
    GEMMs autograd's matmul backward runs, here inside :func:`vfe3.runtime.ieee_fp32_matmul`. With
    :math:`\mathrm{lhs} = [s_q + mc_q^2, -2mc_q]`, :math:`\mathrm{rhs} = [1/t_v, mc_v/t_v]` and the bias term they
    assemble

    .. math::
        \frac{\partial L}{\partial(1/t_{vk})} = \sum_i G_{iv}\big(s_{q,ik} + mc_{q,ik}^2\big)
            - 2\,mc_{vk}\sum_i G_{iv}\,mc_{q,ik} + mc_{vk}^2\sum_i G_{iv}
          = \sum_i G_{iv}\big(s_{q,ik} + (mc_{q,ik} - mc_{vk})^2\big),

    so under a TF32 policy (operands rounded to :math:`2^{-11}`) their relative error grows without bound as the
    variances fall against the squared spread of the means. Saves only lhs and rhs, as autograd's matmul does, and
    the backward is plain torch, so a double backward differentiates it (at the caller's policy).
    """

    @staticmethod
    def forward(
        ctx: Any,
        lhs: torch.Tensor,               # (..., N, 2K) float32
        rhs: torch.Tensor,               # (Vc, 2K) float32
    ) -> torch.Tensor:                   # (..., N, Vc)
        ctx.save_for_backward(lhs, rhs)
        with ieee_fp32_matmul():
            return lhs @ rhs.transpose(-1, -2)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        lhs, rhs = ctx.saved_tensors
        g_lhs = g_rhs = None
        with ieee_fp32_matmul():
            if ctx.needs_input_grad[0]:
                g_lhs = grad @ rhs                                                         # (..., N, 2K) = G rhs
            if ctx.needs_input_grad[1]:
                g_rhs = (grad.reshape(-1, grad.shape[-1]).transpose(-1, -2)
                         @ lhs.reshape(-1, lhs.shape[-1]))                                 # (Vc, 2K) = G^T lhs
        return g_lhs, g_rhs


def _decode_av(
    sq:    torch.Tensor,                  # (..., N, K) query variances (diag(Sigma_q) for the full family)
    mc_q:  torch.Tensor,                  # (..., N, K) centered query means
    mc_v:  torch.Tensor,                  # (Vc, K) centered prior means
    inv_v: torch.Tensor,                  # (Vc, K) 1/sigma_v
    lsum:  torch.Tensor,                  # (Vc,) sum_k log sigma_v

    *,
    lhs:         Optional[torch.Tensor] = None,  # (..., N, 2K) precomputed _decode_av_lhs
    return_error_bound: bool = False,
    precision: Optional[str] = None,
    bank_factors: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ieee_backward: bool = False,          # decode_backward_ieee_fp32: pin the cross term's backward GEMMs too
) -> 'torch.Tensor | tuple[torch.Tensor, torch.Tensor]':
    r"""``a_v`` under the active working precision -- the ONE place this algebra is written.

    Shared by all four decode kernels (diagonal/full x chunked-CE/logits) so the policy cannot apply
    to some and not others, which would let the fused CE and the logits it is pinned against
    disagree. Returns float64 under ``"fp64"`` ON PURPOSE: the caller must keep the island open
    through ``-0.5 * (a_v - per_pos) / tau_eff`` and retain fp64 logits for ranking, because a_v is the
    large quantity and rounding it here would discard the entire gain. See the module note. The
    callers upcast the tables and the query before forming the pieces; pieces passed in float32 are
    upcast here.
    """
    precision = _DECODE_AV_PRECISION if precision is None else precision
    if precision == "fp64" and sq.dtype is not torch.float64:
        return _decode_av(
            sq.double(), mc_q.double(), mc_v.double(), inv_v.double(), lsum.double(),
            lhs=None,
            return_error_bound=return_error_bound, precision=precision, bank_factors=bank_factors)
    if lhs is None or lhs.dtype is not sq.dtype:
        lhs = _decode_av_lhs(sq, mc_q)
    if bank_factors is not None and bank_factors[0].dtype == lhs.dtype:
        rhs, bias = bank_factors
    else:
        rhs = torch.cat([inv_v, mc_v * inv_v], dim=-1)             # (Vc, 2K)
        bias = (mc_v ** 2 * inv_v).sum(-1) + lsum
    # The fp32 GEMMs run under IEEE fp32 whatever the process-global matmul policy, so the eps-based
    # certificate below describes the arithmetic that actually ran. fp64 GEMMs ignore the policy. The
    # backward GEMMs follow the caller's policy unless ieee_backward pins them as well.
    pin_backward = (ieee_backward and lhs.dtype is torch.float32 and torch.is_grad_enabled()
                    and (lhs.requires_grad or rhs.requires_grad))
    with (_ieee_fp32_matmul() if lhs.dtype is torch.float32 else nullcontext()):
        cross = (_IEEEFP32CrossTerm.apply(lhs, rhs) if pin_backward
                 else lhs @ rhs.transpose(-1, -2))                                # (..., N, Vc)
        out = cross + bias                                                        # (..., N, Vc)
        if return_error_bound and sq.dtype is torch.float32 and precision == "fp32":
            absolute_sum = lhs.abs() @ rhs.abs().transpose(-1, -2) + bias.abs()
    if not return_error_bound:
        return out
    if sq.dtype is torch.float32 and precision == "fp32":
        gamma = ((2.0 * lhs.shape[-1] + 4.0) * torch.finfo(out.dtype).eps)
        error_bound = gamma * absolute_sum
    else:
        error_bound = torch.zeros_like(out)
    return out, error_bound


def _decode_analytic_kl_logits(
    a_v:          torch.Tensor,
    per_pos:      torch.Tensor,
    tau_eff:      torch.Tensor,
    output_dtype: torch.dtype,
    *,
    a_error_bound: Optional[torch.Tensor] = None,
    unigram_bias: Optional[torch.Tensor] = None,
    return_error_bound: bool = False,
) -> 'torch.Tensor | tuple[torch.Tensor, torch.Tensor]':
    r"""Apply every final-score transform and propagate a conservative absolute error interval."""
    centered = 0.5 * (a_v - per_pos)
    kl_v = centered.clamp(min=0.0)
    # A final fp32 cast can collapse distinct near-tie scores after escalation.
    result_dtype = torch.float64 if kl_v.dtype is torch.float64 else output_dtype
    logits = (-kl_v / tau_eff).to(result_dtype)
    if not return_error_bound:
        return logits

    eps = torch.finfo(a_v.dtype).eps
    av_bound = torch.zeros_like(a_v) if a_error_bound is None else a_error_bound
    per_bound = 8.0 * eps * (per_pos.abs() + 1.0)
    # clamp is 1-Lipschitz, so the input interval remains conservative through max(x, 0).
    bound = 0.5 * (av_bound + per_bound) + eps * (a_v.abs() + per_pos.abs())
    tau_abs = tau_eff.abs().clamp_min(torch.finfo(tau_eff.dtype).tiny)
    tau_bound = 4.0 * eps * (tau_abs + 1.0)
    bound = (
        bound / tau_abs
        + kl_v.abs() * tau_bound / tau_abs.square()
        + eps * logits.abs()
    )
    ranking_logits = logits
    if unigram_bias is not None:
        bias = unigram_bias.to(logits.dtype)
        ranking_logits = logits + bias
        bias_bound = eps * (bias.abs() + 1.0)
        bound = bound + bias_bound + eps * (logits.abs() + bias.abs())
    positive_inf = torch.full(
        (), float("inf"), dtype=bound.dtype, device=bound.device)
    return ranking_logits, torch.nextafter(bound, positive_inf)


def _outward_lower(logits: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    r"""Lower interval endpoint with one explicit outward ulp."""
    negative_inf = torch.full(
        (), float("-inf"), dtype=logits.dtype, device=logits.device)
    return torch.nextafter(logits - bounds, negative_inf)


def _outward_upper(logits: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    r"""Upper interval endpoint with one explicit outward ulp."""
    positive_inf = torch.full(
        (), float("inf"), dtype=logits.dtype, device=logits.device)
    return torch.nextafter(logits + bounds, positive_inf)


def _final_ranking_uncertain(logits: torch.Tensor, bounds: torch.Tensor) -> bool:
    r"""Whether any competitor interval overlaps the nominal winner interval.

    Float64 logits are not refined. Under ``decode_av_precision="fp64"`` every factor is formed after the decode
    tables and the query are upcast, so those logits are a float64 bank's, with errors at float64 rounding (about
    1e-9 logits at sigma_v = 1e-4 in the audit's probe, against about 0.09 before); before that island started at
    the inputs, its float32-rounded factors cost about a quarter of near-tie rows their exact argmax (audit
    2026-10-31 prior-bank-decode-1). The full family's per-position log-determinant still comes from the query-dtype
    Cholesky factor, a constant of each row that every logit difference cancels.
    """
    if logits.shape[-1] < 2 or logits.dtype is torch.float64:
        return False
    winner = logits.argmax(dim=-1, keepdim=True)
    winner_score = logits.gather(-1, winner).squeeze(-1)
    winner_bound = bounds.gather(-1, winner).squeeze(-1)
    winner_lower = _outward_lower(winner_score, winner_bound)
    upper = _outward_upper(logits, bounds)
    competitor_upper = upper.scatter(
        -1, winner, torch.full_like(winner, float("-inf"), dtype=upper.dtype)
    ).amax(dim=-1)
    # Only constant-size (B,N) summaries promote; no vocabulary-sized fp64 scan.
    return bool((winner_lower.double() <= competitor_upper.double()).any())


def _pairwise_decode_av(
    sq:          torch.Tensor,                   # (P, K) query variances
    mc_q:        torch.Tensor,                   # (P, K) centered query means
    mc_v:        torch.Tensor,                   # (P, K) centered prior means
    inv_v:       torch.Tensor,                   # (P, K) 1/sigma_v
    lsum:        torch.Tensor,                   # (P,)   sum_k log sigma_v
) -> torch.Tensor:                               # (P,)
    r"""The expanded-form ``a_v`` of :func:`_decode_av` for P explicit (query, prior) pairs.

    Same algebra, one prior per query row instead of a shared vocabulary table:
    :math:`a = \sum_k [(s_k + m_k^2) / \sigma_k - 2 m_k \bar m_k / \sigma_k
    + \bar m_k^2 / \sigma_k] + \ell`.
    """
    return (((sq + mc_q ** 2) - 2. * mc_q * mc_v + mc_v ** 2) * inv_v).sum(-1) + lsum


def _refined_candidate_decode(
    pb:             'PriorBank',
    mu_q:           torch.Tensor,   # (B, N, K) posterior means
    sigma_q:        torch.Tensor,   # (B, N, K) variances, or (B, N, K, K) prepared covariances
    tau_eff:        torch.Tensor,
    ranking_logits: torch.Tensor,   # (B, N, V) float32 final ranking scores
    ranking_bound:  torch.Tensor,   # (B, N, V) their certified absolute error bounds
    kernel_logits:  torch.Tensor,   # (B, N, V) float32 kernel logits (no unigram bias)
    *,
    full_covariance: bool,
) -> torch.Tensor:                  # (B, N, V) float64 kernel logits
    r"""Resolve an uncertain float32 ranking by recomputing only its candidates in float64.

    A candidate of row (b, n) is a v whose outward interval upper end reaches the nominal winner's
    outward lower end. Every non-candidate j therefore has exact score at most
    :math:`u_j < \ell_w \le s^*_w \le \max_v s^*_v`, so the exact argmax is a candidate, and the
    float64 candidate values resolve it as the full float64 recompute would. The returned kernel
    logits are the float32 values upcast (exact) with the candidates of uncertain rows replaced by
    float64 values. The unigram bias added by :meth:`PriorBank.decode` in float64 keeps every
    non-candidate inside its certified interval, so the final argmax matches a complete float64 recompute.
    Non-candidate VALUES keep float32 accuracy, exactly as when no row is uncertain; only the
    ranking is certified. Cost O(P K) float64 for P candidates, instead of the O(B N V K)
    recompute. The row and candidate selection reads one host index list, on the escalation path.
    """
    winner = ranking_logits.argmax(dim=-1, keepdim=True)
    winner_lower = _outward_lower(ranking_logits.gather(-1, winner), ranking_bound.gather(-1, winner))
    candidates = _outward_upper(ranking_logits, ranking_bound) >= winner_lower         # (B, N, V)
    candidates &= candidates.sum(dim=-1, keepdim=True) > 1                             # uncertain rows only
    b, n, v = candidates.nonzero(as_tuple=True)
    mu_v = pb._decode_mu_table().double()
    sigma_v = bounded_variance_from_log(pb._decode_sigma_log_table().double(), eps=pb.eps)
    c = mu_v.mean(dim=0, keepdim=True)                         # the full-vocabulary shift, as expanded
    mc_v, sigma_v = (mu_v - c)[v], sigma_v[v]                  # (P, K)
    inv_v = 1.0 / sigma_v
    mc_q = mu_q[b, n].double() - c                             # (P, K)
    sigma = sigma_q[b, n].double()
    if full_covariance:
        # The full-covariance helpers take (B, N, K, K) rows; the P candidates form one row batch.
        sq, logdet, _ = pb._full_cov_query_invariants(sigma.unsqueeze(0))
        sq, logdet = sq[0], logdet[0]
        per_pos = pb.K + logdet
    else:
        sq = sigma.clamp(min=pb.eps)                           # one clamp for the trace and log-det terms
        per_pos = pb.K + torch.log(sq).sum(-1)
    a_v = _pairwise_decode_av(sq, mc_q, mc_v, inv_v, torch.log(sigma_v).sum(-1))
    refined = kernel_logits.double()
    refined[b, n, v] = _decode_analytic_kl_logits(a_v, per_pos, tau_eff.double(), torch.float64)
    return refined


# Registries: mode name -> callable. Variants swap by config; add a variant by
# writing-and-registering it, never by editing call sites.
#   encode: fn(pb, token_ids) -> BeliefState
#   decode: fn(pb, mu_q, sigma_q, tau_eff) -> logits (B, N, V)
# ---------------------------------------------------------------------------
_ENCODERS: 'Dict[str, EncodeCallable]' = {}


@dataclass(frozen=True)
class EncodeRegistration:
    """An encode callable under its registered name.

    The base-table omission capabilities it carried had no reader after the canonical-content encoders retired
    (2f2772f) and were removed (audit 2026-10-31 prior-bank-decode-6).
    """

    callable:               'EncodeCallable'


_ENCODER_REGISTRATIONS: Dict[str, EncodeRegistration] = {}


@dataclass(frozen=True)
class DecodeRegistration:
    """A decode callable and all routing capabilities attached to that callable.

    ``covariance_kinds`` is the resolved set of family covariance structures the decoder scores
    ("diagonal" and/or "full"); config validates ``family_cov_kind(cfg.family) in covariance_kinds``
    rather than treating ``supports_full`` as an exclusive rank bit, so a dual-rank decoder (one registered
    with ``covariance_kinds={"diagonal", "full"}``; no built-in decoder is, since the generic ``family`` decode
    was retired) accepts BOTH a diagonal and a full family. ``supports_full`` is retained (public,
    read by legacy callers) and stays coherent with the set: it is ``"full" in covariance_kinds``.

    Direct construction ``DecodeRegistration(callable, supports_full, supports_chunked, fused_ce)``
    stays source-compatible: later capability fields default, and ``__post_init__`` derives the
    legacy singleton ``covariance_kinds`` from ``supports_full`` when it is not supplied.
    ``fused_ce_supports_stats`` is an explicit opt-in: only such registrations receive the new
    ``return_stats`` keyword, preserving legacy custom fused-callable signatures.
    """

    callable:          'DecodeCallable'
    supports_full:     bool
    supports_chunked:  bool
    fused_ce:          'Optional[FusedCECallable]'
    covariance_kinds:  'Optional[FrozenSet[str]]'  = None
    fused_ce_supports_stats: bool                  = False

    def __post_init__(self) -> None:
        if not callable(self.callable):
            raise TypeError("decoder callable must be callable")
        for field_name in (
            "supports_full",
            "supports_chunked",
            "fused_ce_supports_stats",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"decoder {field_name} declaration must be bool")
        # Resolve the covariance-kind set. Omitted -> the legacy singleton derived from
        # supports_full (a frozen dataclass, so the resolved value is written via object.__setattr__).
        if self.covariance_kinds is None:
            resolved_kinds = frozenset({"full"} if self.supports_full else {"diagonal"})
        else:
            resolved_kinds = frozenset(self.covariance_kinds)
        if not resolved_kinds or not resolved_kinds <= {"diagonal", "full"}:
            raise ValueError(
                "decoder covariance_kinds must be a nonempty subset of "
                f"{{'diagonal', 'full'}}, got {sorted(resolved_kinds)}"
            )
        resolved_full = "full" in resolved_kinds
        if self.supports_full != resolved_full:
            raise ValueError(
                "decoder has contradictory rank metadata: "
                f"supports_full={self.supports_full} but covariance_kinds="
                f"{sorted(resolved_kinds)} implies supports_full={resolved_full}"
            )
        if self.fused_ce is not None and not callable(self.fused_ce):
            raise TypeError("decoder fused_ce must be callable or None")
        if self.supports_chunked != (self.fused_ce is not None):
            raise ValueError(
                "decoder has contradictory chunk metadata: supports_chunked must be true "
                "exactly when fused_ce is provided"
            )
        if self.fused_ce_supports_stats and self.fused_ce is None:
            raise ValueError("decoder cannot support fused CE stats without fused_ce")
        object.__setattr__(self, "covariance_kinds", resolved_kinds)


_DECODERS: Dict[str, DecodeRegistration] = {}


@dataclass(frozen=True)
class DecodeCEResult:
    """Opt-in fused-decoder result with the exact, unclamped reduction denominator.

    ``ce`` is always the plug-in cross-entropy. ``objective`` is the training objective when it differs
    from that CE (the second-order linear decode, ``decode_second_order``) and None otherwise.
    """

    ce:            torch.Tensor
    scored_tokens: torch.Tensor
    excluded_tokens: Optional[torch.Tensor] = None
    objective:     Optional[torch.Tensor] = None


def _decode_ce_result(
    ce:           torch.Tensor,
    valid:        torch.Tensor,
    return_stats: bool,

    *,
    objective:    Optional[torch.Tensor] = None,
) -> 'torch.Tensor | DecodeCEResult':
    """Keep the scalar training loss as the default while exposing a device-side int64 count on request.

    The scalar return is the objective when one is given (the loss the caller trains on); the stats
    record carries the plug-in ``ce`` and the ``objective`` separately.
    """
    if not return_stats:
        return ce if objective is None else objective
    scored = valid.sum(dtype=torch.int64)
    excluded = valid.numel() - scored                      # no host-to-device copy of the count
    return DecodeCEResult(ce=ce, scored_tokens=scored, excluded_tokens=excluded, objective=objective)

# Once-per-process guard for the decode_unigram_prior=True-with-unset-table warning
# (the decode then degenerates to the current uniform-prior behavior).
_WARNED_UNIGRAM_UNSET: bool = False


def register_encode(
    name: str,

    *,
    override:               bool           = False,
) -> 'Callable[[EncodeCallable], EncodeCallable]':
    """Decorator registering an encode kernel under ``name``.

    Duplicate keys fail closed (audit 2026-07-01 round-3): a second registration under an
    existing name silently shadowed the first. Pass ``override=True`` to replace deliberately.
    """
    def _wrap(fn: 'EncodeCallable') -> 'EncodeCallable':
        if name in _ENCODERS and not override:
            raise KeyError(f"encode mode {name!r} already registered; pass override=True to replace")
        _ENCODERS[name] = fn
        _ENCODER_REGISTRATIONS[name] = EncodeRegistration(callable=fn)
        return fn
    return _wrap


def get_encode(name: str) -> 'EncodeCallable':
    """Return the registered encode kernel for ``name`` (KeyError if absent)."""
    if name not in _ENCODERS:
        raise KeyError(
            f"no encode mode registered under {name!r}; available: {sorted(_ENCODERS)}"
        )
    return _ENCODERS[name]


def get_encode_registration(name: str) -> EncodeRegistration:
    """Return the registration-owned encode capabilities for ``name`` (KeyError if absent)."""
    if name not in _ENCODERS or name not in _ENCODER_REGISTRATIONS:
        raise KeyError(
            f"no encode mode registered under {name!r}; available: {sorted(_ENCODERS)}"
        )
    registration = _ENCODER_REGISTRATIONS[name]
    if registration.callable is not _ENCODERS[name]:
        raise RuntimeError(f"encode mode {name!r} registry record is inconsistent")
    return registration


def register_decode(
    name: str,

    *,
    supports_full:     Optional[bool]              = None,
    supports_chunked:  bool                        = False,
    override:          bool                        = False,
    fused_ce:          'Optional[FusedCECallable]'      = None,
    covariance_kinds:  'Optional[FrozenSet[str]]'       = None,
    fused_ce_supports_stats: bool                       = False,
) -> 'Callable[[DecodeCallable], DecodeCallable]':
    """Decorator registering a decode kernel under ``name``.

    ``covariance_kinds`` is the resolved set of family covariance structures the decoder scores.
    OMITTED -> derive the legacy singleton from ``supports_full`` (``{"full"}`` when True, else
    ``{"diagonal"}``); SUPPLIED -> derive ``supports_full`` from membership (``"full" in kinds``) and
    reject an explicitly contradictory legacy ``supports_full``. Every existing
    ``register_decode(..., supports_full=True|False)`` call therefore keeps its old behavior.
    ``supports_chunked`` advertises a fused chunked-CE training path, whose
    callable is ``fused_ce``. ``fused_ce_supports_stats=True`` declares that callable's opt-in
    ``return_stats`` contract; the default is false so existing callables receive exactly their
    historical keyword set. The callable and all capabilities are replaced atomically, so an
    override cannot retain stale routing metadata from the prior registration.

    Duplicate keys fail closed (audit 2026-07-01 round-3): a second registration under an
    existing name silently shadowed the first. Pass ``override=True`` to replace deliberately.
    """
    if covariance_kinds is None:
        resolved_full  = bool(supports_full) if supports_full is not None else False
        resolved_kinds = frozenset({"full"} if resolved_full else {"diagonal"})
    else:
        resolved_kinds = frozenset(covariance_kinds)
        if not resolved_kinds or not resolved_kinds <= {"diagonal", "full"}:
            raise ValueError(
                f"decode mode {name!r} covariance_kinds must be a nonempty subset of "
                f"{{'diagonal', 'full'}}, got {sorted(resolved_kinds)}"
            )
        resolved_full = "full" in resolved_kinds
        if supports_full is not None and bool(supports_full) != resolved_full:
            raise ValueError(
                f"decode mode {name!r} has contradictory metadata: supports_full={supports_full} "
                f"but covariance_kinds={sorted(resolved_kinds)} implies supports_full={resolved_full}"
            )

    def _wrap(fn: 'DecodeCallable') -> 'DecodeCallable':
        if name in _DECODERS and not override:
            raise KeyError(f"decode mode {name!r} already registered; pass override=True to replace")
        if supports_chunked != (fused_ce is not None):
            raise ValueError(
                f"decode mode {name!r} must declare supports_chunked=True exactly when fused_ce "
                f"is provided"
            )
        if type(fused_ce_supports_stats) is not bool:
            raise TypeError("decoder fused-CE stats declaration must be bool")
        if fused_ce_supports_stats and fused_ce is None:
            raise ValueError(
                f"decode mode {name!r} cannot declare fused-CE stats support without fused_ce"
            )
        _DECODERS[name] = DecodeRegistration(
            callable=fn,
            supports_full=resolved_full,
            supports_chunked=supports_chunked,
            fused_ce=fused_ce,
            covariance_kinds=resolved_kinds,
            fused_ce_supports_stats=fused_ce_supports_stats,
        )
        return fn
    return _wrap


def get_decode_registration(name: str) -> DecodeRegistration:
    """Return the complete registration record for ``name`` (KeyError if absent)."""
    if name not in _DECODERS:
        raise KeyError(
            f"no decode mode registered under {name!r}; available: {sorted(_DECODERS)}"
        )
    return _DECODERS[name]


def get_decode(name: str) -> 'DecodeCallable':
    """Return the registered decode kernel for ``name`` (KeyError if absent)."""
    return get_decode_registration(name).callable


class PriorBank(nn.Module):
    r"""Learnable Gaussian vocab priors; encode (lookup) and decode (-KL/tau_eff).

    The routed mean/variance tables and ``phi_embed`` (V, n_gen) parameterize
    pi_v = N(mu_v, exp(sigma_log_v)) with gauge frame phi_v. ``mu_embed`` and ``sigma_log_embed``
    are always allocated and are the ONLY belief prior. They are PRIORS (nn.Parameter), not a
    neural map: there is no nn.Linear/MLP/activation anywhere in this module. The
    scalar ``decode_log_scale`` sets the decode temperature; ``VFEModel`` always freezes it,
    fixing tau_eff at its initialized (or loaded) value.
    """

    output_proj_weight: Optional[nn.Parameter]   # (V, K) linear-decode weight; None for prior-bank modes
    output_proj_bias:   Optional[nn.Parameter]   # (V,) linear-decode log-unigram bias (None off linear)
    mu_embed:           nn.Parameter             # (V, K) token-prior mean
    sigma_log_embed:    Optional[nn.Parameter]   # (V, K) token-prior log variance; None under 'block_cholesky'

    def __init__(
        self,
        vocab_size:   int,
        K:            int,
        n_gen:        int,

        *,
        # Keywords that mirror a VFE3Config field are required (no defaults), so they cannot drift from the config
        # (audit 2026-10-17, item 55); VFEModel passes each from cfg.
        mu_init_std:         float,
        sigma_init:          float,
        phi_scale:           float,
        decode_tau:          float,
        eps:                 float,
        family:              str,
        encode_mode:         str,
        decode_mode:         str,
        decode_chunk_size:   int,
        decode_av_precision: Optional[str],          # None: the module default _DECODE_AV_PRECISION
        decode_backward_ieee_fp32: bool,
        decode_ce_checkpoint: str,
        decode_ce_triton:     bool,
        decode_bank_triton:   bool,
        decode_ranking_fp64_escalation: bool,
        unigram_kappa:        float,
        decode_unigram_prior: bool,
        untie_decode_bank:    bool,
        decode_coordinates:     str,
        prior_covariance_table: str,
        frame_parameterization: str = "group_exp",

        diagonal_covariance: bool  = True,           # derived from the family (VFE3Config.diagonal_covariance)
        irrep_dims:             Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        if frame_parameterization not in (
            "group_exp",
            "group_affine",
            "nongroup_affine_pair",
            "nongroup_affine_signed",
            "nongroup_lowrank_pair",
        ):
            raise ValueError(
                "frame_parameterization must be 'group_exp', 'group_affine', 'nongroup_affine_pair', "
                "'nongroup_affine_signed', or 'nongroup_lowrank_pair', "
                f"got {frame_parameterization!r}")
        self.frame_parameterization = frame_parameterization
        if prior_covariance_table not in PRIOR_COVARIANCE_TABLES:
            raise ValueError(f"prior_covariance_table must be one of {PRIOR_COVARIANCE_TABLES}, "
                             f"got {prior_covariance_table!r}")
        if prior_covariance_table == "block_cholesky":
            problems = []
            if not irrep_dims or len(set(irrep_dims)) != 1:
                problems.append(f"equal head blocks (irrep_dims={irrep_dims})")
            if diagonal_covariance:
                problems.append("a full-layout family (gaussian_block or gaussian_full)")
            if decode_mode != "linear" and not untie_decode_bank:
                problems.append("untie_decode_bank=True (the decode bank keeps its own diagonal tables)")
            if problems:
                raise ValueError("prior_covariance_table='block_cholesky' requires " + ", ".join(problems))
        # 'block_cholesky' replaces the (V, K) log-variance table by per-head Cholesky factors (sigma_chol_embed).
        self.prior_covariance_table = prior_covariance_table
        if decode_coordinates not in ("local", "reference"):
            raise ValueError(f"decode_coordinates must be 'local' or 'reference', got {decode_coordinates!r}")
        if decode_coordinates == "reference" and decode_mode not in _REFERENCE_DECODE_MODES:
            raise ValueError(
                f"decode_coordinates='reference' requires decode_mode in {_REFERENCE_DECODE_MODES}; "
                f"got decode_mode={decode_mode!r}")
        # 'reference' decodes (xi, C) = (U^{-1} mu, U^{-1} Sigma U^{-T}) through the realized frame that
        # every decode boundary receives as ``canonical_frame`` (see ``_reference_query``).
        self.decode_coordinates = decode_coordinates
        self.decode_av_precision = (_DECODE_AV_PRECISION
                                    if decode_av_precision is None else decode_av_precision)
        if self.decode_av_precision not in _DECODE_AV_PRECISIONS:
            raise ValueError(f"invalid decode_av_precision {self.decode_av_precision!r}")
        if not isinstance(decode_ranking_fp64_escalation, bool):
            raise ValueError(
                "decode_ranking_fp64_escalation must be bool, got "
                f"{decode_ranking_fp64_escalation!r}")
        self.vocab_size = vocab_size
        self.K = K
        self.n_gen = n_gen
        self.decode_tau = decode_tau
        self.eps = eps
        self.diagonal_covariance = diagonal_covariance
        # The vocabulary prior and decode variance tables stay diagonal in EVERY family (PB-11).
        self.family = family
        # gaussian_frame_diagonal: the encoded table variances are the reference variances c_v of the token's prior
        # (Sigma_p = U_i diag(c_v) U_i^T), and a KL decoder reads the query through the frame (_frame_diagonal_query).
        from vfe3.families.base import get_family
        self.frame_diagonal = bool(get_family(family).frame_diagonal_covariance)
        # The reference decode scores the KL (the divergence seam implements only alpha = 1, audit
        # 2026-10-16 F93); the retired divergence_family / renyi_order arguments were removed (audit
        # 2026-10-17 item 72).
        self.encode_mode = encode_mode
        self.decode_mode = decode_mode
        self.decode_chunk_size = decode_chunk_size
        # Autocast dtype for the linear decode's logits matmul (VFE3Config.decode_logits_amp); None
        # keeps it in the fp32 decode island. Set by the model after construction.
        self.decode_logits_amp_dtype: Optional[torch.dtype] = None
        self.decode_ce_checkpoint = decode_ce_checkpoint
        # The kernel that last ran decode_ce_expected_likelihood_chunked ('torch' | 'triton'; None before
        # the first call), recorded for summary.json (audit 2026-10-10 round 2, #42).
        self.realized_expected_likelihood_kernel: Optional[str] = None
        # decode_ce_triton (VFE3Config): the diagonal_chunked / full_chunked CE runs its per-chunk elementwise
        # work in the fused Triton kernels of vfe3/kernels/kl_decode.py on CUDA tensors. The kernel that last
        # ran either CE ('torch' | 'triton'; None before the first call) is recorded for summary.json.
        if not isinstance(decode_ce_triton, bool):
            raise ValueError(f"decode_ce_triton must be bool, got {decode_ce_triton!r}")
        self.decode_ce_triton = decode_ce_triton
        self.realized_decode_ce_kernel: Optional[str] = None
        # decode_bank_triton (VFE3Config): on the fused route above, prepare rhs and bias in one Triton kernel with a
        # closed-form backward (vfe3/kernels/decode_bank.py). decode_backward_ieee_fp32: run the backward GEMMs of
        # the a_v cross term at IEEE fp32 on both CE routes (_IEEEFP32CrossTerm, kl_decode.KLDecodeCE).
        for name, value in (("decode_bank_triton", decode_bank_triton),
                            ("decode_backward_ieee_fp32", decode_backward_ieee_fp32)):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be bool, got {value!r}")
        self.decode_bank_triton = decode_bank_triton
        self.decode_backward_ieee_fp32 = decode_backward_ieee_fp32
        self.decode_ranking_fp64_escalation = decode_ranking_fp64_escalation
        self.unigram_kappa = unigram_kappa
        self.decode_unigram_prior = decode_unigram_prior
        self.irrep_dims = irrep_dims
        self.n_gen = n_gen
        # Untying applies only to prior-bank decoders; linear is already independent.
        self.untie_decode_bank = untie_decode_bank and decode_mode != "linear"

        sigma_log_init = float(torch.log(torch.tensor(sigma_init)))
        # Resolve both kernels up front so an unregistered or registry-inconsistent encode/decode
        # mode fails at construction rather than at the first encode()/decode() call.
        get_encode_registration(encode_mode)
        get_decode_registration(decode_mode)
        # The routed token-prior tables ARE the belief prior, so both are always live Parameters.
        self.mu_embed = nn.Parameter(mu_init_std * torch.randn(vocab_size, K))
        if prior_covariance_table == "block_cholesky":
            # Frame-free per-type covariance C_v = blockdiag_h(L_vh L_vh^T + eps I), L = diag(e^{l/2})(I + N):
            # packed (V, H, d(d+1)/2) in torch.tril_indices(d, d) order, l (log-variance units) on the diagonal
            # slots and N below (packed_cholesky_covariance). Initialized at l = log sigma_init, N = 0, i.e.
            # L = sqrt(sigma_init) I, the covariance the diagonal table starts at (plus the eps floor); no RNG draw.
            n_heads, d = len(irrep_dims), irrep_dims[0]
            rows, cols = torch.tril_indices(d, d)
            packed = torch.where(rows == cols, torch.tensor(sigma_log_init), torch.tensor(0.0))
            self.register_parameter("sigma_log_embed", None)
            self.sigma_chol_embed = nn.Parameter(packed.expand(vocab_size, n_heads, packed.numel()).clone())
        else:
            self.sigma_log_embed = nn.Parameter(
                torch.full((vocab_size, K), sigma_log_init), requires_grad=True)
        # Draw the historical phi initialization so every later RNG-owned table keeps the same seed
        # position.
        initial_phi = phi_scale * torch.randn(vocab_size, n_gen)
        if self.frame_parameterization == "nongroup_lowrank_pair" and phi_scale > 0.0:
            # L_a @ R_a^T sums r = head_dim // 4 products of i.i.d. N(0, s^2) entries, so its entrywise std is
            # sqrt(r) * s^2. Setting s = sqrt(phi_scale) / r^(1/4) matches the entrywise perturbation scale
            # phi_scale of group_exp / nongroup_affine_signed while avoiding a vanishing-gradient saddle at init.
            head_dim = irrep_dims[0] if irrep_dims else 0
            if head_dim < 4 or head_dim % 4 != 0:
                raise ValueError(
                    f"frame_parameterization='nongroup_lowrank_pair' requires head_dim divisible by 4, got {head_dim}")
            rank = head_dim // 4
            factor_std = (float(phi_scale) ** 0.5) / (float(rank) ** 0.25)
            initial_phi = initial_phi * (factor_std / float(phi_scale))
        # One frame table serves both attention roles: the relational transport is
        # Omega_ij = U_i U_j^{-1} from this single table. There is no separate key frame.
        self.phi_embed = nn.Parameter(initial_phi)
        self.decode_log_scale = nn.Parameter(torch.zeros(1))

        # Arm-2 control (encode_mode='per_token_additive'): a NON-structural use of the SAME learned
        # (V, n_gen) phi table. A FROZEN random readout R (K, n_gen) maps each token's n_gen-dim code
        # to an additive K-dim mean shift, and encode returns phi=0 so Omega = exp(phi.G) = I (no gl(g)
        # transport). Isolates raw phi-table CAPACITY (V*n_gen learned params, matched to the gauge
        # cell) from the gl(g) generator STRUCTURE. R is a buffer (not a Parameter, so learned-param
        # count is unchanged), seeded for reproducibility, scaled 1/sqrt(n_gen) so the per-dim shift
        # std matches phi_scale at init. Deliberately breaks gauge equivariance -- that IS the control.
        if encode_mode == "per_token_additive":
            _r_gen = torch.Generator().manual_seed(0)
            self.register_buffer(
                "additive_R",
                torch.randn(K, n_gen, generator=_r_gen) / (float(n_gen) ** 0.5),
            )

        # decode_mode='linear': decode is a plain linear projection
        # logits = mu_q @ W^T through a learned (V, K) weight, the single authorized neural
        # exception (a lone linear output readout; see CLAUDE.md). Realized as a raw nn.Parameter
        # matmul -- NOT an nn.Linear/MLP -- so no neural-layer class enters the module. Created
        # only on the linear path so prior-bank modes carry no extra weight.
        # Xavier-uniform init (PyTorch's nn.Linear default), no bias (a constant shift in
        # V that softmax/cross-entropy absorbs). Encode stays the prior-bank lookup either way.
        if decode_mode != "linear":
            self.output_proj_weight = None
            self.output_proj_bias   = None
        else:
            self.output_proj_weight = nn.Parameter(torch.empty(vocab_size, K))
            nn.init.xavier_uniform_(self.output_proj_weight)
            # Per-vocab bias (always on; the decode_bias toggle was removed 2026-10-12): a
            # *per-class* bias is NOT a softmax-invariant constant shift -- it is a learned
            # log-unigram prior, and a 50k Zipfian vocab is the opposite of balanced, so the
            # bias-free map can represent token base rates only by spending rank-K mean capacity.
            # Zero-init -> logits bit-identical to a bias-free map at construction (drawn AFTER the
            # weight, so the weight's RNG is unchanged); the CE gradient drives it toward
            # log p(token). Routed to a weight-decay-free optimizer group in build_optimizer
            # (decaying a unigram prior toward zero biases it to flat).
            self.output_proj_bias = nn.Parameter(torch.zeros(vocab_size))

        # Unigram log-prior decode table (decode_unigram_prior=True): a non-trainable (V,) buffer
        # log pi_v holding the smoothed corpus unigram log-frequencies, added to EVERY decode
        # path's logits as kappa * log pi_v (the Bayes class prior; a DATA statistic set by
        # set_unigram_log_prior, not a learned parameter). Created only on the toggled path
        # (matching additive_R) so the default state_dict is byte-identical.
        # Init zeros = the current implicit uniform prior; decode warns once per process while
        # the table is still unset.
        if decode_unigram_prior:
            self.register_buffer("unigram_log_prior", torch.zeros(vocab_size))
            self._unigram_set = False                                   # flips on set_unigram_log_prior
        # Untied decode bank (untie_decode_bank=True, prior-bank modes only): decode reads its
        # OWN (V, K) tables decode_mu_embed / decode_sigma_log_embed, cloned from the token prior
        # tables the shared route would read (mu_embed / sigma_log_embed) so step 0 is
        # byte-identical, then trained separately. Encode and the alpha-KL self-coupling target keep
        # the original tables. Cloning draws no RNG, so the default path's table init is byte-unchanged.
        if self.untie_decode_bank:
            self.decode_mu_embed        = nn.Parameter(self._prior_mu_table().clone().detach())
            # Under 'block_cholesky' there is no diagonal prior table to clone; the decode bank starts at the
            # value that table would have held (sigma_init everywhere).
            decode_sigma_log = (torch.full((vocab_size, K), sigma_log_init) if self.sigma_log_embed is None
                                else self._prior_sigma_log_table())
            self.decode_sigma_log_embed = nn.Parameter(decode_sigma_log.clone().detach())
        # Non-group two-matrix affine control (frame_parameterization='nongroup_affine_pair'): independent
        # unconstrained Delta B table for the inverse-frame slot (B = I + Delta B), initialized at the same
        # phi_scale after all legacy RNG draws so default 'group_exp' keeps 100% identical state_dict keys and RNG.
        if self.frame_parameterization == "nongroup_affine_pair":
            self.phi_inv_embed: Optional[nn.Parameter] = nn.Parameter(
                phi_scale * torch.randn(vocab_size, n_gen))
        else:
            self.phi_inv_embed = None

    def encode(
        self,
        token_ids: torch.Tensor,         # (B, N) integer token ids
    ) -> BeliefState:
        r"""Look up the per-token Gaussian prior as the initial belief (q = p)."""
        belief = get_encode(self.encode_mode)(self, token_ids)
        return belief

    def _prior_mu_table(self) -> torch.Tensor:
        r"""The (V, K) mean prior table feeding p_i: the token table ``mu_embed``.

        Routed through ONE accessor so encode (q_i(0)=p_i), the E-step self-coupling target
        alpha*KL(q_i||p_i), and the decode per-vocab readout -KL(q||p_v) all consume the SAME prior.
        """
        return self.mu_embed

    def _prior_sigma_log_table(self) -> torch.Tensor:
        r"""The (V, K) log-variance prior table feeding p_i; the sigma sibling of
        ``_prior_mu_table`` (see there): the token table ``sigma_log_embed`` (None under
        ``prior_covariance_table='block_cholesky'``, whose prior covariance is :meth:`_prior_covariance_blocks`)."""
        return self.sigma_log_embed

    def _prior_covariance_blocks(
        self,
        index: Optional[torch.Tensor] = None,    # (...) integer token ids; None reads every type
    ) -> torch.Tensor:                           # (..., H, d, d) C_v = L_v L_v^T per head
        r"""Per-head prior covariance blocks of ``prior_covariance_table='block_cholesky'``
        (:func:`packed_cholesky_covariance` of the gathered ``sigma_chol_embed`` rows, eigenvalue floor ``eps``)."""
        packed = self.sigma_chol_embed if index is None else self.sigma_chol_embed[index]   # (..., H, P)
        return packed_cholesky_covariance(packed, self.irrep_dims[0], eps=self.eps)

    def _diagonal_decoder_dispersion(
        self,
        mu_q:    torch.Tensor,                   # (..., N, K)
        sigma_q: Optional[torch.Tensor],         # (..., N, K) or (..., N, K, K)
    ) -> Optional[torch.Tensor]:
        r""":math:`\mathrm{diag}\,\Sigma_q` when a diagonal-bank Gaussian decoder receives a full-layout covariance.

        Reached by a full-layout family (``gaussian_full``, ``gaussian_block``) with ``decode_mode='diagonal_chunked'``.
        Against a diagonal bank :math:`p_v = \mathcal N(\mu_v, \mathrm{diag}\,s_v)`,

        .. math::
            2\,\mathrm{KL}(q\|p_v) = \sum_k\frac{\Sigma_{kk} + (\mu_k-\mu_{vk})^2}{s_{vk}} - K + \sum_k\log s_{vk}
              - \log\det\Sigma,

        so the vocabulary-dependent part reads only :math:`\mathrm{diag}\,\Sigma`, and the diagonal kernel's
        logits differ from :math:`-\mathrm{KL}/\tau` by the per-position constant
        :math:`\tfrac{1}{2\tau}(\log\det\Sigma - \sum_k\log\Sigma_{kk})`: the softmax and cross-entropy are exact.
        Every other decoder, and every diagonal covariance, is returned unchanged.
        """
        if (sigma_q is not None and sigma_q.dim() == mu_q.dim() + 1 and self.decode_mode != "linear"
                and not get_decode_registration(self.decode_mode).supports_full):
            return torch.diagonal(sigma_q, dim1=-2, dim2=-1)
        return sigma_q

    def _decode_mu_table(self) -> torch.Tensor:
        r"""The (V, K) mean table the DECODE boundary scores against: the untied decode table
        decode_mu_embed when untie_decode_bank created it, else the shared prior table
        (_prior_mu_table). Encode and the E-step self-coupling target always read the prior
        table, so the untie toggle splits ONLY the decode readout. On a tied bank
        (untie_decode_bank=False; the default is untied) this returns the identical tensor
        _prior_mu_table does -- byte-identical.
        """
        return self.decode_mu_embed if self.untie_decode_bank else self._prior_mu_table()

    @torch.no_grad()
    def decode_sigma_v_min(self) -> float:
        r"""The smallest decode prior variance in the table -- the margin behind ``a_v``'s accuracy.

        ``a_v`` accumulates terms of size ``1/sigma_v`` and is then divided by ``2*tau``, so the
        working precision has to carry roughly ``log10(1/(sigma_v * tau))`` digits before the logits
        start moving (audit 2026-08-06 F32). This is the one number that says how much headroom is
        left: at the ``sigma_init``-scale table the induced logit error is ~2e-4, at 1e-3 it is ~1.5
        logits, and at 1e-4 ~12. The decode log-variance table (``decode_sigma_log_embed`` when untied, else
        ``sigma_log_embed``) trains freely against only the ``eps`` floor, so the margin is not structurally
        bounded -- it has to be watched; vfe3.train logs it as the ``decode_sigma_v_min`` column of every metrics
        row, beside ``decode_sigma_log_mean`` and ``decode_sigma_log_sd``. Switch
        ``decode_av_precision="fp64"`` if this falls far enough to matter.
        """
        return float(bounded_variance_from_log(
            self._decode_sigma_log_table(), eps=self.eps).min())

    def _decode_sigma_log_table(self) -> torch.Tensor:
        r"""The (V, K) log-variance decode table; the sigma sibling of _decode_mu_table (see there).

        Both tables are genuine log-variances, so this is a plain selection between the untied decode
        table and the shared token prior table.
        """
        if self.untie_decode_bank:
            return self.decode_sigma_log_embed
        return self._prior_sigma_log_table()

    @torch.no_grad()
    def set_unigram_log_prior(
        self,
        counts: torch.Tensor,            # (V,) corpus unigram COUNTS (integer or float, >= 0)
    ) -> None:
        r"""Fill the unigram decode table with add-one-smoothed log-frequencies (IN PLACE).

            log pi_v = log((counts_v + 1) / (sum_v counts_v + V)),
        the Laplace (add-one) smoothed unigram log-prior: every token gets one pseudo-count, so
        zero-count tokens carry a finite log pi_v = -log(total + V) instead of -inf, and
        sum_v pi_v = 1 exactly. Requires construction with decode_unigram_prior=True (the buffer
        exists only on the toggled path).
        """
        if not self.decode_unigram_prior:
            raise RuntimeError(
                "set_unigram_log_prior requires decode_unigram_prior=True at construction "
                "(the unigram_log_prior buffer exists only on the toggled path)."
            )
        if counts.shape != (self.vocab_size,):
            raise ValueError(
                f"counts must have shape ({self.vocab_size},), got {tuple(counts.shape)}"
            )
        counts_f = counts.to(dtype=self.unigram_log_prior.dtype,
                             device=self.unigram_log_prior.device)          # (V,)
        self.unigram_log_prior.copy_(
            torch.log((counts_f + 1.0) / (counts_f.sum() + float(self.vocab_size)))
        )
        self._unigram_set = True

    def _unigram_bias(self) -> torch.Tensor:
        r"""The (V,) additive decode bias kappa * log pi_v (decode_unigram_prior=True only).

        Warns ONCE PER PROCESS while the table is still all-zero (never set): the decode then
        degenerates to the pre-toggle uniform prior (kappa * 0 = 0, a value no-op). A table
        restored nonzero through load_state_dict counts as set.
        """
        global _WARNED_UNIGRAM_UNSET
        if not self._unigram_set:
            if bool((self.unigram_log_prior != 0.0).any()):
                self._unigram_set = True                                 # restored via state_dict
            elif not _WARNED_UNIGRAM_UNSET:
                _WARNED_UNIGRAM_UNSET = True
                warnings.warn(
                    "decode_unigram_prior=True but the unigram_log_prior table is unset "
                    "(all-zero): the decode degenerates to the uniform prior. Call "
                    "PriorBank.set_unigram_log_prior(counts) with the (V,) corpus counts.",
                    UserWarning, stacklevel=3,
                )
        return self.unigram_kappa * self.unigram_log_prior

    def _tau_eff(
        self,
        tau: Optional[float] = None,     # override decode_tau; None -> self.decode_tau
    ) -> torch.Tensor:
        r"""Effective decode temperature tau_eff = tau * exp(-clamp(decode_log_scale, -3, 3))."""
        base_tau = self.decode_tau if tau is None else tau
        return base_tau * torch.exp(-self.decode_log_scale.clamp(-3.0, 3.0))

    def _prepare_full_covariance_for_decode(
        self,
        sigma_q: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Sanitize and factor full-covariance rows without recording a fallback.

        Nonfinite rows are replaced before Cholesky, diagonals, matrix products, or divergence
        kernels can observe them. The returned validity is the conjunction of original finiteness
        and Cholesky success; failed factors are replaced by identity so downstream log-determinant
        arithmetic and backward remain finite. Scoring boundaries own the exactly-once counter.
        """
        if sigma_q.dim() < 4 or sigma_q.shape[-1] != sigma_q.shape[-2]:
            raise ValueError(
                "full-covariance decode requires (..., K, K) covariance rows, got "
                f"{tuple(sigma_q.shape)}"
            )
        finite = torch.isfinite(sigma_q).all(dim=(-2, -1))
        eye = torch.eye(sigma_q.shape[-1], dtype=sigma_q.dtype, device=sigma_q.device)
        safe_sigma = torch.where(
            finite[..., None, None], sigma_q, eye.expand_as(sigma_q))
        factor, chol_ok = safe_cholesky(safe_sigma, eps=self.eps, rounds=5)
        ok = finite & chol_ok
        safe_sigma = torch.where(
            ok[..., None, None], safe_sigma, eye.expand_as(safe_sigma))
        safe_factor = torch.where(ok[..., None, None], factor, eye.expand_as(factor))
        return safe_sigma, safe_factor, ok

    def _reference_query(
        self,
        mu_q:            torch.Tensor,                           # (..., N, K) local means
        sigma_q:         Optional[torch.Tensor],                 # (..., N, K) or (..., N, K, K) local covariance
        canonical_frame: Optional[CanonicalFrameContext],        # realized U_i: (..., N, K, K) or (..., N, G, d, d)
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        r"""The query in reference coordinates for ``decode_coordinates='reference'``.

        .. math::
            \xi_i = U_i^{-1}\mu_i,\qquad C_i = U_i^{-1}\Sigma_iU_i^{-\top}.

        A full-covariance decoder receives :math:`C_i`; a diagonal Gaussian decoder receives
        :math:`\operatorname{diag}C_i`, which against a diagonal bank :math:`p_v` gives
        :math:`\mathrm{KL}(\mathcal N(\xi_i, C_i)\|p_v)` up to the per-position constant
        :math:`\tfrac12(\log\det\operatorname{diag}C_i - \log\det C_i)`, so the softmax is exact; the
        linear decoder discards the covariance and receives it unchanged. Frame actions run with
        autocast off (float32, float64 for an escalated frame) and return the query's dtype.
        """
        if canonical_frame is None:
            raise ValueError(
                "decode_coordinates='reference' requires the realized relational frame of the same "
                "forward at every decode boundary (canonical_frame); none was supplied")
        if not isinstance(canonical_frame, CanonicalFrameContext):
            raise ValueError(
                "canonical_frame must be a CanonicalFrameContext captured from the same forward "
                f"query, got {type(canonical_frame).__name__}")
        K = mu_q.shape[-1]
        inverse = canonical_frame.inverse
        # A compact frame carries one more axis than a dense one; infer it so a context rebuilt
        # without its block flag (a CPU-offloaded record) still acts blockwise.
        compact = canonical_frame.block_diagonal or inverse.dim() == mu_q.dim() + 2
        if compact:
            valid = (inverse.dim() == mu_q.dim() + 2 and tuple(inverse.shape[:-3]) == tuple(mu_q.shape[:-1])
                     and inverse.shape[-3] * inverse.shape[-1] == K)
        else:
            valid = tuple(inverse.shape) == (*mu_q.shape[:-1], K, K)
        if not valid:
            raise ValueError(
                "canonical_frame shape must match the decode query, got inverse="
                f"{tuple(inverse.shape)} for a query of shape {tuple(mu_q.shape)}")
        if canonical_frame.inverse.device != mu_q.device:
            raise ValueError(
                f"canonical_frame device {canonical_frame.inverse.device} differs from the query's {mu_q.device}")
        frame = (canonical_frame if compact == canonical_frame.block_diagonal
                 else CanonicalFrameContext(
                     canonical_frame.forward, canonical_frame.inverse, compact,
                     require_mutual_inverse=canonical_frame.require_mutual_inverse))
        xi = frame_matvec(frame.inverse, mu_q, compact)                          # (..., N, K)
        if sigma_q is None or self.decode_mode == "linear":
            return xi, sigma_q
        if get_decode_registration(self.decode_mode).supports_full:
            return xi, reference_covariance(mu_q, sigma_q, frame)                # (..., N, K, K)
        return xi, reference_variances(mu_q, sigma_q, frame)                     # (..., N, K)

    def _reference_mean(
        self,
        mu_q:            torch.Tensor,                           # (..., N, K) local means
        canonical_frame: Optional[CanonicalFrameContext],
    ) -> torch.Tensor:                                           # (..., N, K) xi = U^{-1} mu
        r"""The linear decode's query :math:`\xi_i = U_i^{-1}\mu_i` (``decode_coordinates='reference'``)."""
        if self.decode_coordinates != "reference":
            raise ValueError("canonical_frame is only valid for decode_coordinates='reference'")
        return self._reference_query(mu_q, None, canonical_frame)[0]

    def _query_in_decode_frame_for_full_decode(
        self,
        mu_q:            torch.Tensor,
        sigma_q:         torch.Tensor,
        canonical_frame: Optional[CanonicalFrameContext],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sanitize before frame arithmetic, then return one prepared full-covariance query."""
        if self.decode_coordinates == "reference":
            # Sanitize the local rows, pull back to C = U^{-1} Sigma U^{-T}, THEN factor C, so the
            # log-determinant and the validity mask describe the covariance the decoder scores.
            if sigma_q.dim() >= 4 and sigma_q.shape[-1] == sigma_q.shape[-2]:
                input_ok = torch.isfinite(sigma_q).all(dim=(-2, -1))
                eye = torch.eye(sigma_q.shape[-1], dtype=sigma_q.dtype, device=sigma_q.device)
                sigma_q = torch.where(input_ok[..., None, None], sigma_q, eye.expand_as(sigma_q))
            else:
                input_ok = torch.isfinite(sigma_q).all(dim=-1)
                sigma_q = torch.where(input_ok[..., None], sigma_q, torch.ones_like(sigma_q))
            mu_q, sigma_q = self._reference_query(mu_q, sigma_q, canonical_frame)   # (xi, C)
            sigma_q, factor_q, output_ok = self._prepare_full_covariance_for_decode(sigma_q)
            ok = input_ok & output_ok
            eye = torch.eye(sigma_q.shape[-1], dtype=sigma_q.dtype, device=sigma_q.device)
            sigma_q = torch.where(ok[..., None, None], sigma_q, eye.expand_as(sigma_q))
            factor_q = torch.where(ok[..., None, None], factor_q, eye.expand_as(factor_q))
            return mu_q, sigma_q, factor_q, ok
        sigma_q, factor_q, input_ok = self._prepare_full_covariance_for_decode(sigma_q)
        mu_q, sigma_q = self._query_in_decode_frame(mu_q, sigma_q, canonical_frame)
        return mu_q, sigma_q, factor_q, input_ok

    @staticmethod
    def _full_cov_query_invariants_from_prepared(
        safe_sigma: torch.Tensor,
        safe_factor: torch.Tensor,
        ok: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read query-only KL invariants from one already-sanitized factorization."""
        diag_sq = torch.diagonal(safe_sigma, dim1=-2, dim2=-1)
        logdet_q = _logdet_chol(safe_factor)
        return diag_sq, logdet_q, ok

    def _query_in_decode_frame(
        self,
        mu_q:           torch.Tensor,
        sigma_q:        torch.Tensor,
        canonical_frame: Optional[CanonicalFrameContext],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Return the query in the coordinates owned by the active decode bank.

        Local-coordinate decoders score the query as given and reject a frame context, so a stale or
        accidentally threaded frame cannot change their values. ``decode_coordinates='reference'``
        requires the realized relational frame and scores the reference moments
        (``_reference_query``). A frame-diagonal family (``gaussian_frame_diagonal``) reads its stored reference
        variances through the frame in both coordinate settings (:meth:`_frame_diagonal_query`).
        """
        if self.frame_diagonal and self.decode_mode != "linear":
            return self._frame_diagonal_query(mu_q, sigma_q, canonical_frame)
        if self.decode_coordinates == "reference":
            return self._reference_query(mu_q, sigma_q, canonical_frame)
        if canonical_frame is not None:
            raise ValueError("canonical_frame is only valid for decode_coordinates='reference'")
        return mu_q, self._diagonal_decoder_dispersion(mu_q, sigma_q)

    def _frame_diagonal_query(
        self,
        mu_q:            torch.Tensor,                           # (..., N, K) local means
        c_q:             torch.Tensor,                           # (..., N, K) reference variances c_i
        canonical_frame: Optional[CanonicalFrameContext],        # realized U_i: (..., N, K, K) or (..., N, G, d, d)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""The query of a frame-diagonal belief, :math:`\Sigma_i = U_i\operatorname{diag}(c_i)U_i^\top`, for a KL decoder.

        Under ``decode_coordinates='reference'`` it is :math:`(\xi_i, c_i)`, :math:`\xi_i = U_i^{-1}\mu_i`: the reference
        covariance is :math:`\operatorname{diag}(c_i)` exactly, so the diagonal decoder scores
        :math:`\mathrm{KL}(\mathcal N(\xi_i, \operatorname{diag}c_i)\|p_v)` with no per-position constant. Under ``'local'`` it
        is :math:`(\mu_i, \operatorname{diag}\Sigma_i)`, :math:`(\Sigma_i)_{kk} = \sum_m(U_i)_{km}^2c_{i,m}`: against a diagonal
        bank the vocabulary-dependent part of the KL reads only :math:`\operatorname{diag}\Sigma_i`, so the logits differ
        from :math:`-\mathrm{KL}/\tau` by the per-position constant
        :math:`\tfrac{1}{2\tau}(\log\det\Sigma_i - \sum_k\log\Sigma_{i,kk})` and the softmax is exact
        (as :meth:`_diagonal_decoder_dispersion` for ``gaussian_block``). Both read the realized frame, which every decode
        boundary of this family receives as ``canonical_frame``.
        """
        from vfe3.model.frame_actions import frame_diagonal_local_covariance
        if canonical_frame is None:
            raise ValueError(
                "family='gaussian_frame_diagonal' decodes its reference variances through the realized relational "
                "frame of the same forward (canonical_frame); none was supplied")
        if self.decode_coordinates == "reference":
            xi, _ = self._reference_query(mu_q, None, canonical_frame)                   # (..., N, K) U^{-1} mu
            if get_decode_registration(self.decode_mode).supports_full:
                return xi, torch.diag_embed(c_q)                                         # (..., N, K, K) diag c
            return xi, c_q
        inverse = canonical_frame.inverse
        compact = canonical_frame.block_diagonal or inverse.dim() == mu_q.dim() + 2
        frame = (canonical_frame if compact == canonical_frame.block_diagonal
                 else CanonicalFrameContext(
                     canonical_frame.forward, canonical_frame.inverse, compact,
                     require_mutual_inverse=canonical_frame.require_mutual_inverse))
        full = get_decode_registration(self.decode_mode).supports_full
        return mu_q, frame_diagonal_local_covariance(c_q, frame, diagonal=not full)     # (..., N, K[, K])

    def decode(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        sigma_q: torch.Tensor,           # (B, N, K) posterior variances

        *,
        tau:             Optional[float] = None,  # override decode_tau; None -> self.decode_tau
        canonical_frame: Optional[CanonicalFrameContext] = None,
    ) -> torch.Tensor:                   # (B, N, V) logits
        r"""Decode logits through the kernel selected by ``decode_mode``.

        ``linear`` computes mu_q @ W^T and ignores sigma_q/tau_eff. Every other admitted mode
        reads out against the prior bank with its registered covariance/divergence contract.

        Under ``decode_unigram_prior=True`` the unigram log-prior bias kappa * log pi_v is added
        HERE, after the registered kernel, so every decode mode (linear included) gets it from
        one seam; toggle off adds nothing (byte-identical)."""
        mu_q, sigma_q = self._query_in_decode_frame(mu_q, sigma_q, canonical_frame)
        logits = get_decode(self.decode_mode)(self, mu_q, sigma_q, self._tau_eff(tau))
        if self.decode_unigram_prior:
            logits = logits + self._unigram_bias()                       # (B, N, V) + (V,)
        return logits

    def reference_decode(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        sigma_q: torch.Tensor,           # (B, N, K) posterior variances

        *,
        tau:     Optional[float] = None,  # override decode_tau; None -> self.decode_tau
        canonical_frame: Optional[CanonicalFrameContext] = None,
    ) -> torch.Tensor:                   # (B, N, V) logits = -D_configured(q || pi_v)/tau_eff
        r"""Authoritative reference decode: -D_configured(q_i || pi_v)/tau_eff via the seam.

        Dispatches through the CONFIGURED family (``self.family``) and the KL functional,
        broadcasting the seam over the
        vocabulary V in one shot (general but slow, O(B*N*V*K)). This is the same computation the
        registered ``family`` kernel performs, so it stays the oracle for the fast canonical kernels:
        for a canonical gaussian + renyi + alpha=1 config it equals the fused ``diagonal``/``full``
        kernels exactly (and under log-softmax); for a non-Gaussian family or a noncanonical
        divergence it reads the belief out under the SAME geometry the E-step minimized.

        The seam is invoked with ``kl_max=inf``: a DECODE must preserve the full divergence ranking
        over the vocabulary, so the saturation policy (default ``kl_max=100``, which flattens every
        distant prior to a single -100 logit and destroys the argmax) is disabled here. The full q is
        scored against the intentionally DIAGONAL vocabulary-prior table (promoted with diag_embed
        only for a full family). (``nan_to_num`` inside ``safe_kl_clamp`` still maps NaN/+inf from
        degenerate pairs to +inf -> -inf logits.)

        The query is read in the coordinates :meth:`decode` reads it (:meth:`_reference_decode_query`): under
        ``decode_coordinates='reference'`` and for a frame-diagonal family that needs the realized frame
        ``canonical_frame``, which a local-coordinate decode refuses (audit 2026-10-31 prior-bank-decode-3).
        """
        mu_q, sigma_q = self._reference_decode_query(mu_q, sigma_q, canonical_frame)
        tau_eff = self._tau_eff(tau)
        logits = _decode_family(self, mu_q, sigma_q, tau_eff)           # configured family/divergence
        if self.decode_unigram_prior:
            logits = logits + self._unigram_bias()                       # same seam as decode()
        return logits

    def _reference_decode_query(
        self,
        mu_q:            torch.Tensor,                           # (..., N, K) local means
        sigma_q:         torch.Tensor,                           # (..., N, K) or (..., N, K, K) local covariance
        canonical_frame: Optional[CanonicalFrameContext],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""The query of :meth:`reference_decode`: the moments :meth:`decode` scores, in the configured family's layout.

        A frame-diagonal family reads :meth:`_frame_diagonal_query`. Under ``decode_coordinates='reference'`` it is
        :math:`(\xi_i, C_i) = (U_i^{-1}\mu_i, U_i^{-1}\Sigma_iU_i^{-\top})` (:meth:`_reference_query`), with :math:`C_i`
        kept full for a full-layout family that :meth:`decode` scores through its diagonal, so the oracle's KL differs
        from the decoder's by the per-position constant of :meth:`_diagonal_decoder_dispersion` only. Local
        coordinates read the query as given and refuse a frame.
        """
        if self.frame_diagonal and self.decode_mode != "linear":
            return self._frame_diagonal_query(mu_q, sigma_q, canonical_frame)
        if self.decode_coordinates == "reference":
            xi, cov = self._reference_query(mu_q, sigma_q, canonical_frame)        # validates the frame
            if (self.decode_mode != "linear" and get_family(self.family).cov_kind == "full"
                    and cov is not None and cov.dim() == mu_q.dim()):
                inverse = canonical_frame.inverse
                compact = canonical_frame.block_diagonal or inverse.dim() == mu_q.dim() + 2
                frame = CanonicalFrameContext(
                    canonical_frame.forward, inverse, compact,
                    require_mutual_inverse=canonical_frame.require_mutual_inverse)
                cov = reference_covariance(mu_q, sigma_q, frame)                   # (..., N, K, K)
            return xi, cov
        if canonical_frame is not None:
            raise ValueError("canonical_frame is only valid for decode_coordinates='reference'")
        return mu_q, sigma_q

    def _decode_work_dtype(self, dtype: torch.dtype) -> torch.dtype:
        r"""The working dtype of the a_v island: float64 under ``decode_av_precision="fp64"``, else ``dtype``."""
        return torch.float64 if self.decode_av_precision == "fp64" else dtype

    def _decode_variance_table(self, dtype: torch.dtype) -> torch.Tensor:   # (V, K)
        r"""The decode variances :math:`\sigma_v = \max(e^{\min(\ell_v, 80)}, \epsilon)` of the log table, in ``dtype``.

        In the table's own dtype this is :func:`vfe3.numerics.bounded_variance_from_log`. In another dtype (float64
        under ``decode_av_precision="fp64"``) the same expression runs on the upcast table, and the overflow warning
        reads the stored table, so its identity/version cache keeps hitting instead of checking a fresh copy per call.
        """
        table = self._decode_sigma_log_table()                                     # (V, K) log-variances
        if table.dtype is dtype:
            return bounded_variance_from_log(table, eps=self.eps)
        _check_max_log(table, _DECODE_SIGMA_MAX_LOG)
        return torch.exp(table.to(dtype).clamp(max=_DECODE_SIGMA_MAX_LOG)).clamp(min=self.eps)

    def _prepare_decode_bank_factors(self) -> Dict[str, torch.Tensor]:
        r"""Prepare fixed vocabulary factors for A_v = lhs @ rhs^T + bias.

        Under ``decode_av_precision="fp64"`` the tables are upcast before c, mc_v, 1/sigma_v and the log-sum are
        formed, so every factor (c included, which the caller subtracts from the upcast query) is float64 (audit
        2026-10-31 prior-bank-decode-1).
        """
        work = self._decode_work_dtype(self._decode_mu_table().dtype)
        sigma_v = self._decode_variance_table(work)                                # (V, K)
        mu_v = self._decode_mu_table().to(work)
        inv_v = 1.0 / sigma_v
        c = mu_v.mean(dim=0, keepdim=True)
        mc_v = mu_v - c
        lsum = torch.log(sigma_v).sum(-1)
        rhs = torch.cat([inv_v, mc_v * inv_v], dim=-1)
        bias = (mc_v.square() * inv_v).sum(-1) + lsum
        return dict(c=c, mc_v=mc_v, inv_v=inv_v, lsum=lsum, rhs=rhs, bias=bias)

    def _decode_bank_factors(self) -> Dict[str, torch.Tensor]:
        """Read a scoped fixed bank, or prepare fresh differentiable training factors."""
        cache = getattr(self, "_fixed_decode_bank_cache", None)
        if cache is None or torch.is_grad_enabled():
            return self._prepare_decode_bank_factors()
        if not cache:
            cache.update(self._prepare_decode_bank_factors())
        return cache

    @contextmanager
    def fixed_decode_bank(self) -> Iterator[None]:
        """Reuse vocabulary factors during a no-grad scope with fixed bank parameters.

        Generation owns this scope and performs no parameter updates. Preparation is lazy;
        the transient dictionary never enters state_dict and is released on every exit.
        Calls with gradients enabled always prepare fresh factors.
        """
        if torch.is_grad_enabled():
            yield
            return
        previous = getattr(self, "_fixed_decode_bank_cache", None)
        self._fixed_decode_bank_cache = {} if previous is None else previous
        try:
            yield
        finally:
            if previous is None:
                del self._fixed_decode_bank_cache
            else:
                self._fixed_decode_bank_cache = previous

    def _validate_fused_ce_targets(
        self,
        targets: torch.Tensor,           # (B, N) next-token ids

        *,
        ignore_index: int = -100,
        expected_shape: Optional[Tuple[int, ...]] = None,
    ) -> bool:
        """Check exact target shape, then consume the loader's one-use ID validation."""
        if expected_shape is not None and tuple(targets.shape) != tuple(expected_shape):
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match query rows {tuple(expected_shape)}")
        validated = targets.__dict__.pop("_vfe3_host_target_validation", None)
        if (validated is not None
                and validated[:4] == (id(targets), targets._version, self.vocab_size, ignore_index)):
            return validated[4]
        counted = targets != ignore_index
        invalid = counted & ((targets < 0) | (targets >= self.vocab_size))
        has_invalid, has_ignored = torch.stack((invalid.any(), (~counted).any())).tolist()
        if has_invalid:
            invalid_target = int(targets[invalid][0].item())
            raise IndexError(f"Target {invalid_target} is out of bounds.")
        return has_ignored

    def _decode_ce_triton_active(
        self,
        lhs:   torch.Tensor,                     # (..., N, ...) a query-side tensor of the call (its device is read)
        u_all: Optional[torch.Tensor],           # (V,) unigram bias or None
    ) -> bool:
        r"""Whether this KL decode CE call runs the fused Triton kernels, and record the kernel that runs."""
        fused = self.decode_ce_triton and lhs.is_cuda and (u_all is None or not u_all.requires_grad)
        self.realized_decode_ce_kernel = "triton" if fused else "torch"
        return fused

    def _decode_ce_triton_rows(
        self,
        lhs:         torch.Tensor,               # (B, N, 2K) _decode_av_lhs(sq, mc_q), working dtype
        per_pos:     torch.Tensor,               # (B, N, 1) per-position v-independent term, working dtype
        mu_v_all:    torch.Tensor,               # (V, K) decode mean table, working dtype
        sigma_v_all: Optional[torch.Tensor],     # (V, K) decode variances, working dtype; None under decode_bank_triton
        c:           torch.Tensor,               # (1, K) centering offset mean_v(mu_v)
        u_all:       Optional[torch.Tensor],     # (V,) unigram bias or None
        tau_eff:     torch.Tensor,               # (1,) effective temperature
        targets:     torch.Tensor,               # (B, N) target ids in [0, V)
        chunk:       int,                        # vocabulary chunk width
        bytes_ref:   torch.Tensor,               # (B, N, ...) the query in its own dtype, for the checkpoint accounting
    ) -> torch.Tensor:                           # (B, N) CE rows = -log-softmax at the target
        r"""The chunked KL decode CE rows through the fused Triton kernels (``decode_ce_triton``).

        Same factors and working precision as the torch loop of ``_kl_decode_ce``: the ``_decode_av`` expanded
        form (in float64 from the upcast tables and query under ``decode_av_precision='fp64'``), the bias add, clamp,
        temperature and unigram bias of ``_decode_analytic_kl_logits``, and the cross-entropy of
        ``_decode_ce_combine_summaries``. The (S, Vc) cross term is kept for backward exactly when the torch
        route would keep its chunk workspace (``decode_ce_checkpoint`` accounting) and recomputed otherwise.
        Rounding-level differences are listed in ``vfe3/kernels/kl_decode.py``. Under ``decode_bank_triton`` the
        right factor and bias come from one fused kernel with a closed-form backward
        (``vfe3/kernels/decode_bank.py``; audit 2026-10-31 perf-live-path-3), rounding-level from the torch
        preparation below.
        """
        from vfe3.kernels.kl_decode import kl_decode_ce_rows
        V = self.vocab_size
        work = lhs.dtype
        if sigma_v_all is None:
            from vfe3.kernels.decode_bank import DECODE_BANK_MAX_LOG, decode_bank_factors
            table = self._decode_sigma_log_table()
            _check_max_log(table, DECODE_BANK_MAX_LOG)                      # the warning bounded_variance_from_log gives
            rhs, bias = decode_bank_factors(mu_v_all, table.to(work), c, eps=self.eps)   # (V, 2K), (V,)
        else:
            mc_v = mu_v_all - c                                             # (V, K) centered prior means
            inv_v = 1.0 / sigma_v_all                                       # (V, K)
            lsum = torch.log(sigma_v_all).sum(-1)                           # (V,)
            rhs = torch.cat([inv_v, mc_v * inv_v], dim=-1)                  # (V, 2K)
            bias = (mc_v ** 2 * inv_v).sum(-1) + lsum                       # (V,)
        grad_active = torch.is_grad_enabled() and any(
            value is not None and value.requires_grad for value in (lhs, per_pos, rhs, bias, tau_eff))
        aggregate = self.decode_ce_checkpoint == "auto_aggregate"
        activation_bytes = _decode_ce_chunk_activation_bytes(
            bytes_ref, V if aggregate else min(chunk, V), inner=2,
            workspace_bytes_per_scalar=(8 if aggregate and self.decode_av_precision == "fp64" else None))
        keep = grad_active and not _decode_ce_should_checkpoint(
            self.decode_ce_checkpoint, grad_active, activation_bytes)
        ce_rows = kl_decode_ce_rows(
            lhs.reshape(-1, lhs.shape[-1]), per_pos.reshape(-1), rhs, bias,
            u_all.to(work) if u_all is not None else None, tau_eff.to(work), targets.reshape(-1),
            chunk=chunk, keep=keep, ieee_backward=self.decode_backward_ieee_fp32)   # (S,)
        return ce_rows.reshape(targets.shape)

    def decode_ce_diagonal_chunked(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        sigma_q: torch.Tensor,           # (B, N, K) posterior variances
        targets: torch.Tensor,           # (B, N) next-token ids (-100 = ignore)

        *,
        tau:           Optional[float] = None,   # override decode_tau; None -> self.decode_tau
        chunk_size:    Optional[int]   = None,   # vocab-chunk width; None -> self.decode_chunk_size
        ignore_index:  int             = -100,
        return_stats:  bool            = False,
        canonical_frame: Optional[CanonicalFrameContext] = None,   # decode_coordinates='reference' only
    ) -> 'torch.Tensor | DecodeCEResult':
        r"""Fused chunked-vocab cross-entropy: the ``diagonal`` decode CE WITHOUT a (B, N, V) tensor.

        Iterates the vocabulary in chunks ``[v0, v1)``, computing each chunk's logits with the SAME
        closed form (and the SAME global centering offset ``c = mean_v(mu_v)``) as ``_decode_diagonal``,
        reducing each chunk to its per-position ``logsumexp`` and gathering the target-token logit, so
        the full ``(B, N, V)`` logit tensor is never materialized. Per position the cross-entropy is
        ``logsumexp_v(logit_v) - logit_target`` (= -log-softmax at the target); the loss is the mean
        over non-ignored positions, exactly matching ``F.cross_entropy(decode(...), targets, ignore_index)``.

        The offset ``c`` is a per-coordinate ``(1, K)`` mean over ALL V, computed in one ``O(V*K)``
        pass with no big tensor, so it is IDENTICAL to the full path (the closed form is
        offset-invariant: ``(mu_q - c) - (mu_v - c) == mu_q - mu_v``). The V-axis reduction (the
        chunk ``logsumexp`` and the target gather) happens inside a function that returns only the
        three ``(B, N)`` centered per-chunk summaries, so no ``(B, N, V)`` logit tensor is formed.
        Whether that function runs under a gradient checkpoint is decided per chunk by
        ``_decode_ce_should_checkpoint`` (``decode_ce_checkpoint``; since 2026-08-07 the checkpoint is
        not unconditional): under grad, a chunk whose activation estimate exceeds
        ``DECODE_CE_CHECKPOINT_AUTO_BYTES`` (2 GiB; under ``"auto_aggregate"`` the estimate covers the
        whole vocabulary) is checkpointed, and its ``(B, N, Vc)`` chunk logit is recomputed in backward;
        below the threshold each chunk's workspace is saved for backward, so the retained memory is of
        order ``(B, N, V)``. The fused route (``decode_ce_triton``) applies the same decision.
        Recompute is deterministic (no RNG here), so value and gradient match the full path exactly.

        ``decode_unigram_prior=True`` adds the chunk slice of kappa * log pi_v to each chunk's
        logits BEFORE its logsumexp/gather, so the streamed CE equals the dense CE over the
        shifted logits.

        Under ``decode_coordinates='reference'`` the query is first mapped to
        :math:`(\xi_i, \operatorname{diag}C_i)` through ``canonical_frame`` (``_reference_query``). A full-layout
        covariance (``gaussian_block``) is read as its diagonal (``_diagonal_decoder_dispersion``).
        """
        mu_q, sigma_q = self._query_in_decode_frame(mu_q, sigma_q, canonical_frame)
        has_ignored = self._validate_fused_ce_targets(
            targets, ignore_index=ignore_index, expected_shape=mu_q.shape[:-1])
        original_valid = targets != ignore_index
        if has_ignored:
            # Belief/frame production remains full-context; only readout rows are packed.
            mu_q = mu_q[original_valid].unsqueeze(0)       # (1, S, K)
            sigma_q = sigma_q[original_valid].unsqueeze(0) # (1, S, K[, K])
            targets = targets[original_valid].unsqueeze(0)

        # One eps-clamped query variance serves the trace term (lhs) and the per-position log-determinant, as
        # DiagonalGaussian.renyi_closed_form clamps it: a raw trace beside a clamped log-det let the zero clamp of
        # 0.5 (a_v - per_pos) tie the nearest tokens once a variance fell below eps (audit 2026-10-31
        # prior-bank-decode-2). It is the identity where sigma_q >= eps, as on the encode-table variances.
        sq = sigma_q.to(self._decode_work_dtype(mu_q.dtype)).clamp(min=self.eps)   # (B, N, K)
        # Per-position, v-INDEPENDENT term of -KL/tau_eff: it cancels in the CE difference
        # (logsumexp - target_logit) but is carried so each chunk's logits equal _decode_diagonal's.
        per_pos = self.K + torch.log(sq).sum(-1, keepdim=True)              # (B, N, 1)
        valid = targets != ignore_index                                    # (B, N) bool
        return self._kl_decode_ce(mu_q, sq, per_pos, targets, valid, original_valid,
                                  tau=tau, chunk_size=chunk_size, return_stats=return_stats)

    def decode_degenerate_positions(
        self,
        sigma_q: torch.Tensor,           # (B, N, K) diagonal or (B, N, K, K) full posterior dispersion

        *,
        canonical_frame: Optional[CanonicalFrameContext] = None,
    ) -> Optional[torch.Tensor]:         # (B, N) True where the decode cannot score, else None
        r"""Positions the full-covariance decode cannot score, for a CE consumer holding its own targets.

        The fused chunked kernels own their ignore mask and fold this in directly
        (``decode_ce_full_chunked``). The DENSE branch instead hands ``(B, N, V)`` logits to
        ``F.cross_entropy`` in the model, which has no way to learn that a position is degenerate --
        so it asks here and marks those positions ``ignore_index``, keeping the two paths in parity
        on the exclusion contract (audit 2026-08-06 F31).

        ``None`` means "nothing to exclude": a diagonal dispersion is scored without a Cholesky and
        has no failure mode to report. Does NOT touch the fallback counter -- the decode kernel this
        accompanies has already counted the same event.

        Under ``decode_coordinates='reference'`` a diagonal decoder scores ``diag C`` (nothing to
        factor), and a full decoder factors ``C = U^{-1} Sigma U^{-T}`` when the frame is supplied.
        Without the frame the local rows answer the same question, since ``Sigma`` is positive
        definite iff ``C`` is.

        A frame-diagonal family scores a diagonal (no factorization) and returns ``None``.
        """
        if self.frame_diagonal and not get_decode_registration(self.decode_mode).supports_full:
            return None                                       # diag c_i or diag Sigma_i: no factorization
        if self.decode_coordinates == "reference":
            if not get_decode_registration(self.decode_mode).supports_full:
                return None                                   # diag C: no factorization
            if canonical_frame is None:
                if sigma_q.dim() < 4 or sigma_q.shape[-1] != sigma_q.shape[-2]:
                    return None
                safe_sigma, _, ok = self._prepare_full_covariance_for_decode(sigma_q)
            else:
                is_full = sigma_q.dim() >= 4 and sigma_q.shape[-1] == sigma_q.shape[-2]
                mu_placeholder = (
                    torch.zeros_like(sigma_q[..., 0]) if is_full else torch.zeros_like(sigma_q))
                _, safe_sigma, _, ok = self._query_in_decode_frame_for_full_decode(
                    mu_placeholder, sigma_q, canonical_frame)
        elif canonical_frame is not None:
            raise ValueError("canonical_frame is only valid for decode_coordinates='reference'")
        else:
            if not get_decode_registration(self.decode_mode).supports_full:
                return None                                   # diag Sigma: no factorization
            if sigma_q.dim() < 4 or sigma_q.shape[-1] != sigma_q.shape[-2]:
                return None                                   # diagonal dispersion: no factorization
            safe_sigma, _, ok = self._prepare_full_covariance_for_decode(sigma_q)
        return ~ok

    def _full_cov_query_invariants(
        self,
        sigma_q: torch.Tensor,           # (B, N, K, K) posterior covariances
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:   # diag_sq, logdet_q, SPD-ok mask
        r"""Per-position, v-INDEPENDENT pieces of the full-cov KL against a DIAGONAL prior.

        Scoring a full q = N(mu_q, Sigma_q) against a diagonal prior pi_v = N(mu_v, diag(sigma_v))
        is the gaussian_full KL with a DIAGONAL second covariance, which collapses every per-pair
        (K, K) Cholesky into matmuls over V PLUS one per-position log|Sigma_q|. This returns the two
        pieces that depend on q only (not on the vocabulary):
            diag_sq = diag(Sigma_q)                    (B, N, K)  -- the raw query variances
            logdet_q = log|Sigma_q|                    (B, N)
        with the same round-zero-first factorization as the gaussian_full closed form
        (families/gaussian.py renyi_closed_form), so the diagonal-prior closed form is value-equal
        to ``_decode_full`` (the per-pair Cholesky seam) without ever forming a (B, N, V, K, K)
        workspace. ``safe_cholesky`` (jittered, never raises) yields a finite log-det where its
        ``ok`` mask is True. Nonfinite or non-PD rows are replaced by identity before these
        invariants are read; ``ok`` retains their original invalidity so the scoring boundary can
        exclude them. The SPD retraction is expected to keep ``ok`` all-True on the pure path.

        RESOLVED (audit 2026-08-06 F31): a degenerate position is EXCLUDED from the cross-entropy,
        not scored. It used to take ``logdet_q = -inf``, pinned as a cross-path parity contract by
        test_fullcov_alpha_roadmap_2026_06_13::test_full_cov_chunked_matches_dense_on_non_pd (audit
        2026-07-01 F6) -- but an all--inf logit row is not merely an -inf score, it is NaN
        downstream: ``log_softmax`` of it is NaN (on the DENSE path too), and in the chunked
        reduction ``logsumexp_v - target_logit`` is ``-inf - (-inf)``. So the pinned contract was
        itself the NaN generator, and one degenerate position NaN'd the scalar CE for the whole
        batch on BOTH paths.

        A position whose ``Sigma_q`` is not positive definite has no valid likelihood, so scoring it
        is a fiction under any sentinel; the honest reading is that it contributes nothing and its
        absence is visible in the token count. ``ok`` is therefore returned for the CE seams to fold
        into their ignore mask, and ``logdet_q`` gets a FINITE placeholder so nothing NaNs before the
        exclusion applies (the value is free: ``per_pos`` is v-INDEPENDENT and cancels exactly in
        every logit difference, so it cannot bias a surviving position). This helper does not touch
        the fallback counter: each scoring boundary combines every validity mask and records the
        final invalid set exactly once, so a run can tell how many tokens the denominator lost.
        """
        safe_sigma, safe_factor, ok = self._prepare_full_covariance_for_decode(sigma_q)
        return self._full_cov_query_invariants_from_prepared(
            safe_sigma, safe_factor, ok)

    def decode_ce_full_chunked(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        sigma_q: torch.Tensor,           # (B, N, K, K) posterior covariances
        targets: torch.Tensor,           # (B, N) next-token ids (-100 = ignore)

        *,
        tau:           Optional[float] = None,   # override decode_tau; None -> self.decode_tau
        chunk_size:    Optional[int]   = None,   # vocab-chunk width; None -> self.decode_chunk_size
        ignore_index:  int             = -100,
        canonical_frame: Optional[CanonicalFrameContext] = None,
        return_stats:  bool            = False,
    ) -> 'torch.Tensor | DecodeCEResult':
        r"""Fused chunked-vocab cross-entropy for the FULL-covariance KL decode WITHOUT the dense
        (B, N, V) logits OR the (B, N, V, K, K) per-pair Cholesky workspace ``_decode_full`` builds.

        The prior table is DIAGONAL (sigma_log_embed), so KL(q_full || pi_v_diag) needs no per-pair
        (K, K) Cholesky: the v-dependent trace and Mahalanobis terms are matmuls over V and the only
        (K, K) work is ONE log|Sigma_q| per position (``_full_cov_query_invariants``). This is the
        full-cov twin of ``decode_ce_diagonal_chunked`` -- same streaming logsumexp + target gather
        under the same per-chunk checkpoint decision, same global centering offset c = mean_v(mu_v) for fp32
        stability -- with the diagonal query variance replaced by diag(Sigma_q), the prior kept at
        its existing variance floor, and the per-position v-independent term K + sum_k log sigma_q
        replaced by K + log|Sigma_q|. Value-equal to F.cross_entropy(_decode_full(...)) to the
        decode's atol-1e-3 (tests/test_fullcov_alpha_roadmap_2026_06_13.py). The unigram-prior
        chunk-slice add follows ``decode_ce_diagonal_chunked`` exactly.
        """
        mu_q, sigma_q, factor_q, spd_ok = self._query_in_decode_frame_for_full_decode(
            mu_q, sigma_q, canonical_frame)
        has_ignored = self._validate_fused_ce_targets(
            targets, ignore_index=ignore_index, expected_shape=mu_q.shape[:-1])
        original_valid = targets != ignore_index
        if has_ignored:
            # Belief/frame production remains full-context; only readout rows are packed.
            mu_q = mu_q[original_valid].unsqueeze(0)       # (1, S, K)
            sigma_q = sigma_q[original_valid].unsqueeze(0) # (1, S, K[, K])
            factor_q = factor_q[original_valid].unsqueeze(0)
            spd_ok = spd_ok[original_valid].unsqueeze(0)
            targets = targets[original_valid].unsqueeze(0)

        diag_sq, logdet_q, spd_ok = self._full_cov_query_invariants_from_prepared(
            sigma_q, factor_q, spd_ok)
        work = self._decode_work_dtype(mu_q.dtype)
        # v-INDEPENDENT term of -KL/tau_eff (cancels in the CE difference, carried so each chunk's
        # logits equal _decode_full's): K + log|Sigma_q| (the full-cov analogue of K + sum_k log sigma_q).
        # Under "fp64" the log-determinant of the query-dtype factor is upcast: the factorization, and with it the
        # exclusion mask, stays the dense path's, and its rounding is a per-row constant every logit difference
        # cancels.
        per_pos = self.K + logdet_q.unsqueeze(-1).to(work)                 # (B, N, 1)
        final_ok = spd_ok
        _count_decode_logdet_fallback(final_ok)

        # A position whose Sigma_q is not PD is EXCLUDED, exactly like an ignore_index token, rather
        # than scored (audit 2026-08-06 F31); it leaves both the numerator and the denominator, and
        # _count_decode_logdet_fallback has already recorded it. The dense path drops the same
        # positions via PriorBank.decode_degenerate_positions, so the two stay in parity.
        valid = (targets != ignore_index) & final_ok                       # (B, N) bool
        scored_valid = original_valid.clone()
        if has_ignored:
            scored_valid[original_valid] = valid.flatten()
        else:
            scored_valid = valid
        return self._kl_decode_ce(mu_q, diag_sq.to(work), per_pos, targets, valid, scored_valid,
                                  tau=tau, chunk_size=chunk_size, return_stats=return_stats)

    def _kl_decode_ce(
        self,
        mu_q:         torch.Tensor,              # (B, N, K) query means in decode coordinates (rows packed), own dtype
        sq:           torch.Tensor,              # (B, N, K) query variances, working dtype (diag(Sigma_q) when full)
        per_pos:      torch.Tensor,              # (B, N, 1) per-position v-independent term, working dtype
        targets:      torch.Tensor,              # (B, N) target ids (-100 = ignore)
        valid:        torch.Tensor,              # (B, N) bool rows that enter the mean
        scored_valid: torch.Tensor,              # original-shape scored mask the stats report

        *,
        tau:          Optional[float],
        chunk_size:   Optional[int],
        return_stats: bool,
    ) -> 'torch.Tensor | DecodeCEResult':
        r"""The chunked KL decode cross-entropy shared by ``decode_ce_diagonal_chunked`` and ``decode_ce_full_chunked``.

        Both score :math:`\ell_{iv} = -\tfrac12(a_v - \mathrm{per\_pos}_i)/\tau_{\mathrm{eff}}` with the expanded-form
        :math:`a_v` of :func:`_decode_av` against the diagonal decode bank and differ only in the query variance
        (:math:`\sigma_q` or :math:`\operatorname{diag}\Sigma_q`) and the per-position term
        (:math:`K + \sum_k\log\sigma_q` or :math:`K + \log|\Sigma_q|`), which the callers form; one chunk loop serves
        both (audit 2026-10-31 dead-code-6). Under ``decode_av_precision="fp64"`` the tables and the query mean are
        upcast here, before c, mc_v, mc_q, 1/sigma_v and the log-sums are formed, and the callers pass ``sq`` and
        ``per_pos`` upcast (prior-bank-decode-1). CUDA tensors run the fused Triton rows (``_decode_ce_triton_rows``),
        everything else the torch chunk loop below.
        """
        tau_eff = self._tau_eff(tau)
        chunk = self.decode_chunk_size if chunk_size is None else chunk_size
        V = self.vocab_size
        work = sq.dtype
        u_all = self._unigram_bias() if self.decode_unigram_prior else None  # (V,) kappa*log pi_v or None
        fused = self._decode_ce_triton_active(mu_q, u_all)
        sigma_v_all = None
        if not (fused and self.decode_bank_triton):                        # the fused bank reads the log table itself
            sigma_v_all = self._decode_variance_table(work)                 # (V, K)
        mu_v_all = self._decode_mu_table().to(work)                         # (V, K) decode table (untied if set)
        c = mu_v_all.mean(dim=0, keepdim=True)                              # (1, K) global v-independent shift
        mc_q = mu_q.to(work) - c                                            # (B, N, K) centered query means
        lhs = _decode_av_lhs(sq, mc_q)                                      # (B, N, 2K) expanded-form left factor
        if fused:
            ce_per_pos = self._decode_ce_triton_rows(
                lhs, per_pos, mu_v_all, sigma_v_all, c, u_all, tau_eff, targets, chunk, mu_q)
            ce = (ce_per_pos * valid).sum() / valid.sum().clamp_min(1)
            return _decode_ce_result(ce, scored_valid, return_stats)

        def _chunk_summaries(lhs_:    torch.Tensor, per_pos_:        torch.Tensor,
                             mu_v_c:  torch.Tensor, inv_v_c:         torch.Tensor,
                             lsum_c:  torch.Tensor,
                             in_chunk_f: torch.Tensor,
                             local_idx: torch.Tensor,
                             u_c:     Optional[torch.Tensor],
                             sq_:     torch.Tensor,
                             mc_q_:   torch.Tensor) -> 'tuple[Optional[torch.Tensor], ...]':
            r"""Reduce final scores to centered LSE/target/max summaries, each (B, N).

            logit_{i,v} = -0.5(a_v - per_pos)/tau_eff over the chunk, a_v = sum_k[(sq + (mc_q-mc_v)^2)/sigma_v]
            + sum_k log sigma_v (see _decode_diagonal and _decode_full). The full (B, N, Vc) chunk logit lives
            only here so checkpointing frees it after forward. ``in_chunk_f`` is a 0/1 (B, N) mask selecting
            positions whose target falls in this chunk.

            ``sq_``/``mc_q_`` carry the UNEXPANDED query pieces alongside ``lhs_`` so the "exact"
            a_v form can difference before squaring (audit 2026-08-06 F32); the default expanded
            form uses ``lhs_`` and ignores them.
            """
            a_v = _decode_av(
                sq_, mc_q_, mu_v_c, inv_v_c, lsum_c, lhs=lhs_, precision=self.decode_av_precision,
                ieee_backward=self.decode_backward_ieee_fp32)
            logit_chunk = _decode_analytic_kl_logits(a_v, per_pos_, tau_eff, lhs_.dtype)
            if u_c is not None:
                logit_chunk = logit_chunk + u_c.to(logit_chunk.dtype)
            return _decode_ce_chunk_summaries(logit_chunk, in_chunk_f, local_idx)

        lse_chunks = []
        max_chunks = []
        target_chunks = []
        in_chunks = []

        for v0 in range(0, V, chunk):
            v1 = min(v0 + chunk, V)
            mc_v_c = (mu_v_all[v0:v1] - c)                                  # (Vc, K) centered prior means
            inv_v_c = 1.0 / sigma_v_all[v0:v1]                             # (Vc, K) = 1/sigma_v
            lsum_c = torch.log(sigma_v_all[v0:v1]).sum(-1)                 # (Vc,) = sum_k log sigma_v
            u_c = u_all[v0:v1] if u_all is not None else None              # (Vc,) or None
            # Target gather indices: positions whose target lands in [v0, v1). Ignored positions have
            # target < 0 < v0, so they never match -> target_logit stays 0 for them and `valid` excludes
            # them from the mean. local_idx is clamped to a safe range for the out-of-window rows.
            in_chunk = (targets >= v0) & (targets < v1)                    # (B, N) bool
            in_chunk_f = in_chunk.to(mu_q.dtype)                           # (B, N) 0/1, carried into the checkpoint
            local_idx = (targets - v0).clamp(min=0, max=v1 - v0 - 1)       # (B, N) safe gather index
            grad_active = torch.is_grad_enabled() and any(
                value is not None and value.requires_grad for value in
                (lhs, per_pos, mu_v_all, sigma_v_all, tau_eff))
            # The workspace accounting keeps the query's own dtype (mu_q), as before the fp64 island moved to the
            # inputs; auto_aggregate counts fp64 scores at 8 bytes.
            activation_bytes = _decode_ce_chunk_activation_bytes(
                mu_q, V if self.decode_ce_checkpoint == "auto_aggregate" else v1 - v0, inner=2,
                workspace_bytes_per_scalar=(8 if self.decode_ce_checkpoint == "auto_aggregate"
                                             and self.decode_av_precision == "fp64" else None))
            if _decode_ce_should_checkpoint(self.decode_ce_checkpoint, grad_active, activation_bytes):
                # The closure draws no random numbers, so no RNG state is stashed or restored (audit 2026-10-31
                # gap-checkpoint-recompute-semantics-4).
                chunk_result = _checkpoint.checkpoint(
                    _chunk_summaries, lhs, per_pos, mc_v_c, inv_v_c, lsum_c,
                    in_chunk_f, local_idx, u_c, sq, mc_q,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                chunk_result = _chunk_summaries(
                    lhs, per_pos, mc_v_c, inv_v_c, lsum_c, in_chunk_f, local_idx, u_c,
                    sq, mc_q,
                )
            lse_chunk, contrib, maximum = chunk_result[:3]
            lse_chunks.append(lse_chunk)
            max_chunks.append(maximum)
            target_chunks.append(contrib)
            in_chunks.append(in_chunk)

        ce_per_pos = _decode_ce_combine_summaries(
            lse_chunks, max_chunks, target_chunks, in_chunks)                           # (B, N) = -log-softmax at target
        # Device-side masked mean: clamp the denominator so an all-ignore microbatch yields a finite
        # grad-connected 0 (the numerator is then 0) without a host sync to branch on valid.sum() == 0.
        # (Matches the full path, whose F.cross_entropy mean over zero counted tokens would be NaN.)
        ce = (ce_per_pos * valid).sum() / valid.sum().clamp_min(1)
        return _decode_ce_result(ce, scored_valid, return_stats)

    def decode_ce_linear_chunked(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        targets: torch.Tensor,           # (B, N) next-token ids (-100 = ignore)

        *,
        chunk_size:    Optional[int]         = None,  # vocab-chunk width; None -> self.decode_chunk_size
        ignore_index:  int                   = -100,
        return_stats:  bool                  = False,
        canonical_frame: Optional[CanonicalFrameContext] = None,   # decode_coordinates='reference' only
        sigma_q:       Optional[torch.Tensor] = None,  # (B, N, K) diagonal variances: second-order term
    ) -> 'torch.Tensor | DecodeCEResult':
        r"""Fused chunked-vocab cross-entropy for ``decode_mode='linear'``.

        The ``_decode_linear`` CE -- ``logits = x @ W^T (+ b)`` -> ``F.cross_entropy`` -- WITHOUT
        the (B, N, V) logit tensor (plus cross_entropy's same-size log-softmax copy, both retained
        for backward on the dense path; the dominant decode VRAM at large B, vram audit 2026-06-10).
        Same streaming contract as ``decode_ce_diagonal_chunked``: each vocab chunk's logits are
        reduced to the (B, N) chunk logsumexp and target-logit summaries, under a gradient checkpoint
        when ``_decode_ce_should_checkpoint`` decides so (otherwise the chunk's workspace is saved for
        backward); recompute is deterministic, so value and gradient (to mu_q, W, and b) match the
        dense path exactly. The unigram-prior chunk-slice add follows
        ``decode_ce_diagonal_chunked``. Ignored positions are gathered out before projection;
        the original mask still supplies scored and excluded token counts. Under
        ``decode_coordinates='reference'`` the logits read :math:`\xi_i = U_i^{-1}\mu_i` through
        ``canonical_frame``, pulled back before any position is gathered out.

        With ``sigma_q`` (``decode_second_order``; local coordinates, diagonal covariance) each
        position's loss is the second-order expected log-loss under
        :math:`q = \mathcal{N}(\mu, \Sigma)`, :math:`\Sigma = \mathrm{diag}(\sigma)`. Write
        :math:`\ell(x) = \mathrm{LSE}(Wx + c) - w_y^\top x - c_y` with :math:`c` the bias plus unigram
        prior. The target term is linear in :math:`x`, so the Hessian is that of the log-sum-exp,
        :math:`\nabla^2 \ell = W^\top(\mathrm{diag}\, p - p p^\top) W` at
        :math:`p = \mathrm{softmax}(W\mu + c)`. Taylor expansion about :math:`\mu` with
        :math:`\varepsilon = x - \mu`, :math:`\mathbb{E}\varepsilon = 0` and vanishing odd Gaussian
        moments gives
        :math:`\mathbb{E}_q \ell = \ell(\mu) + \tfrac12 \mathrm{tr}(\Sigma\, \mathrm{Cov}_{v\sim p}(w_v))
        + O(\|\Sigma\|^2)`, which for diagonal :math:`\Sigma` is

        .. math::
            \mathrm{CE}(\mu) + \tfrac12 \Big[\sum_v p_v \big((W \circ W)\sigma\big)_v
            - \sum_k \sigma_k (W^\top p)_k^2\Big].

        Each chunk returns, besides its summaries, the mean and the variance of :math:`w` under its normalized
        softmax as centered moments about the chunk's most probable row (``_chunk_summaries_second_order``), from
        one :math:`(B, N, V_c) \times (V_c, 2K)` GEMM at IEEE fp32 (outside the ``decode_logits_amp`` autocast);
        the chunks are recombined by the law of total variance with weights :math:`e^{\mathrm{lse}_c - \mathrm{LSE}}`,
        a sum of nonnegative terms. The uncentered :math:`\mathbb{E}_p[w \circ w] - \mathbb{E}_p[w]^2` cancelled to
        rounding residue of either sign at a confident softmax (audit 2026-10-31 numerics-3). No (B, N, V, K)
        tensor is formed, and gradients reach :math:`\mu`, :math:`\sigma`, :math:`W` and the bias. The full-covariance analogue
        :math:`\tfrac12\mathrm{tr}(\Sigma W^\top \mathrm{diag}(p) W) - \tfrac12 (W^\top p)^\top \Sigma (W^\top p)`
        needs a per-position :math:`(K, K)` moment (K times the logits GEMM) and is not implemented.
        """
        if sigma_q is not None and (canonical_frame is not None or self.decode_coordinates == "reference"):
            raise ValueError("the second-order linear decode term needs local coordinates: the "
                             "reference covariance U^-1 Sigma U^-T is not diagonal")
        if canonical_frame is not None or self.decode_coordinates == "reference":
            mu_q = self._reference_mean(mu_q, canonical_frame)             # (B, N, K) xi = U^{-1} mu
        has_ignored = self._validate_fused_ce_targets(
            targets, ignore_index=ignore_index, expected_shape=mu_q.shape[:-1])
        original_valid = targets != ignore_index
        if has_ignored:
            # Retain the (batch, positions, K) checkpoint contract with only S scored rows.
            mu_q = mu_q[original_valid].unsqueeze(0)       # (1, S, K)
            targets = targets[original_valid].unsqueeze(0) # (1, S)
            if sigma_q is not None:
                sigma_q = sigma_q[original_valid].unsqueeze(0)  # (1, S, K)
        chunk = self.decode_chunk_size if chunk_size is None else chunk_size
        V = self.vocab_size
        W = self.output_proj_weight                                        # (V, K)
        bias = self.output_proj_bias                                       # (V,) or None
        u_all = self._unigram_bias() if self.decode_unigram_prior else None  # (V,) kappa*log pi_v or None

        def _chunk_logits(mu_: torch.Tensor, w_c: torch.Tensor,
                          b_c: Optional[torch.Tensor], u_c: Optional[torch.Tensor]) -> torch.Tensor:
            r"""One vocab chunk's logits :math:`x W_c^\top + b_c + u_c`, (B, N, Vc)."""
            logit_chunk = _linear_logits(self, mu_, w_c)                   # (B, N, Vc)
            if b_c is not None:
                if torch.promote_types(logit_chunk.dtype, b_c.dtype) == logit_chunk.dtype:
                    logit_chunk.add_(b_c)  # fresh logits; the bias slice cannot expand shape
                else:
                    logit_chunk = logit_chunk + b_c
            if u_c is not None:
                if torch.promote_types(logit_chunk.dtype, u_c.dtype) == logit_chunk.dtype:
                    logit_chunk.add_(u_c)  # fresh logits; the bias slice cannot expand shape
                else:
                    logit_chunk = logit_chunk + u_c
            return logit_chunk

        def _chunk_reduce(logit_chunk: torch.Tensor, in_chunk_f: torch.Tensor,
                          local_idx: torch.Tensor) -> 'tuple[torch.Tensor, torch.Tensor]':
            r"""(lse_chunk, target_contrib), both (B, N), from one chunk's logits."""
            lse_chunk = torch.logsumexp(logit_chunk, dim=-1)               # (B, N)
            gathered = logit_chunk.gather(-1, local_idx.unsqueeze(-1)).squeeze(-1)  # (B, N)
            # SELECT rather than multiply (audit 2026-08-06 F31): `gathered * in_chunk_f` is
            # `-inf * 0.0` = NaN in every chunk that does NOT contain the target, so a degenerate
            # position poisoned target_logit through chunks it has no business contributing to.
            # Byte-identical for finite logits (x*1.0 == x, x*0.0 == 0.0).
            return lse_chunk, torch.where(in_chunk_f > 0, gathered, torch.zeros_like(gathered))

        def _chunk_summaries(mu_:     torch.Tensor, w_c:       torch.Tensor,
                             in_chunk_f: torch.Tensor, local_idx: torch.Tensor,
                             b_c:     Optional[torch.Tensor],
                             u_c:     Optional[torch.Tensor]) -> 'tuple[torch.Tensor, torch.Tensor]':
            r"""Reduce one vocab chunk to (lse_chunk, target_contrib), both (B, N), on the inside."""
            return _chunk_reduce(_chunk_logits(mu_, w_c, b_c, u_c), in_chunk_f, local_idx)

        def _chunk_summaries_second_order(
                mu_:     torch.Tensor, w_c:       torch.Tensor,
                in_chunk_f: torch.Tensor, local_idx: torch.Tensor,
                b_c:     Optional[torch.Tensor],
                u_c:     Optional[torch.Tensor]) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor]':
            r"""As ``_chunk_summaries`` plus :math:`[\mathbb{E}_{p^c}w, \mathrm{Var}_{p^c}w]`, (B, N, 2K), under the
            chunk-normalized softmax :math:`p^c`.

            With :math:`r` the row of the chunk's most probable class and :math:`p'` the chunk softmax without it,
            one GEMM forms :math:`M_1 = \sum_v p'_v w_v` and :math:`M_2 = \sum_v p'_v\,w_v \circ w_v`, and
            :math:`m_0 = \sum_v p'_v`. Then

            .. math::
                \mathbb{E}_{p^c}w = r + (M_1 - m_0 r), \qquad
                \mathrm{Var}_{p^c}w = \big(M_2 - 2r \circ M_1 + m_0\,r \circ r\big) - (M_1 - m_0 r)^{\circ 2},

            exact for any :math:`r` (the removed class contributes :math:`w - r = 0`). Each term is of order
            :math:`m_0 = 1 - p^c_{\max}` or its square, so nothing cancels as the softmax concentrates; the variance
            is clamped at zero against rounding.
            """
            logit_chunk = _chunk_logits(mu_, w_c, b_c, u_c)                # (B, N, Vc)
            lse_chunk, contrib = _chunk_reduce(logit_chunk, in_chunk_f, local_idx)
            top = logit_chunk.argmax(dim=-1, keepdim=True)                 # (B, N, 1) most probable class
            rest = logit_chunk.scatter(-1, top, float("-inf"))             # (B, N, Vc) without it
            p_rest = torch.exp(rest - lse_chunk.unsqueeze(-1))             # (B, N, Vc) p', zero at the top class
            w_moments = torch.cat((w_c, w_c * w_c), dim=-1).to(p_rest.dtype)   # (Vc, 2K) [w_v, w_v o w_v]
            with ieee_fp32_matmul():
                moments = p_rest @ w_moments                               # (B, N, 2K) [M_1, M_2]
            k = w_c.shape[-1]
            m1, m2 = moments[..., :k], moments[..., k:]                    # (B, N, K) each
            m0 = p_rest.sum(-1, keepdim=True)                              # (B, N, 1) 1 - p_max, summed directly
            ref = w_c.to(p_rest.dtype)[top.squeeze(-1)]                    # (B, N, K) r
            offset = m1 - m0 * ref                                         # (B, N, K) E_{p^c} w - r
            variance = ((m2 - 2.0 * ref * m1 + m0 * ref * ref) - offset * offset).clamp(min=0.0)
            return lse_chunk, contrib, torch.cat((ref + offset, variance), dim=-1)   # (B, N, 2K)

        valid = targets != ignore_index                                    # (B, N) bool
        second_order = sigma_q is not None
        lse_chunks = []
        moment_chunks = []                                                 # (B, N, 2K) per chunk (second order)
        target_logit = torch.zeros(mu_q.shape[:-1], device=mu_q.device, dtype=mu_q.dtype)  # (B, N)

        for v0 in range(0, V, chunk):
            v1 = min(v0 + chunk, V)
            w_c = W[v0:v1]                                                 # (Vc, K)
            b_c = bias[v0:v1] if bias is not None else None                # (Vc,) or None
            u_c = u_all[v0:v1] if u_all is not None else None              # (Vc,) or None
            in_chunk = (targets >= v0) & (targets < v1)                    # (B, N) bool
            in_chunk_f = in_chunk.to(mu_q.dtype)                           # (B, N) 0/1, carried into the checkpoint
            local_idx = (targets - v0).clamp(min=0, max=v1 - v0 - 1)       # (B, N) safe gather index
            grad_active = torch.is_grad_enabled() and (mu_q.requires_grad or W.requires_grad)
            # The second-order closure keeps two (B, N, Vc) tensors for backward, the logits and the chunk
            # probabilities p' (audit 2026-10-12 round 2, item 16), so it counts twice the first-order workspace.
            activation_bytes = _decode_ce_chunk_activation_bytes(
                mu_q, V if self.decode_ce_checkpoint == "auto_aggregate" else v1 - v0, 2 if second_order else 1)
            summaries = _chunk_summaries_second_order if second_order else _chunk_summaries
            if _decode_ce_should_checkpoint(self.decode_ce_checkpoint, grad_active, activation_bytes):
                chunk_result = _checkpoint.checkpoint(
                    summaries, mu_q, w_c, in_chunk_f, local_idx, b_c, u_c,
                    use_reentrant=False, preserve_rng_state=False,   # no random draws in the closure
                )
            else:
                chunk_result = summaries(mu_q, w_c, in_chunk_f, local_idx, b_c, u_c)
            lse_chunk, contrib = chunk_result[:2]
            if second_order:
                moment_chunks.append(chunk_result[2])
            lse_chunks.append(lse_chunk)
            target_logit = target_logit + contrib                          # exactly one chunk contributes per valid pos

        lse_stack = torch.stack(lse_chunks, dim=0)                         # (C, B, N)
        logsumexp_v = torch.logsumexp(lse_stack, dim=0)                    # (B, N)
        ce_per_pos = logsumexp_v - target_logit                           # (B, N) = -log-softmax at target
        # Device-side masked mean: clamp the denominator so an all-ignore microbatch yields a finite
        # grad-connected 0 (the numerator is then 0) without a host sync to branch on valid.sum() == 0.
        n_valid = valid.sum().clamp_min(1)
        ce = (ce_per_pos * valid).sum() / n_valid
        if not second_order:
            return _decode_ce_result(ce, original_valid, return_stats)
        # Var_p(w) by the law of total variance over the chunks, weights exp(lse_c - LSE) summing to 1 per position:
        # every term is a chunk variance or a squared chunk offset, nonnegative, so the combination cancels nothing.
        chunk_weight = torch.exp(lse_stack - logsumexp_v).unsqueeze(-1)   # (C, B, N, 1)
        stats = torch.stack(moment_chunks, dim=0)                          # (C, B, N, 2K)
        K = mu_q.shape[-1]
        chunk_mean, chunk_var = stats[..., :K], stats[..., K:]             # (C, B, N, K) each
        mean_w = (chunk_weight * chunk_mean).sum(0)                        # (B, N, K) E_p[w]
        var_w = (chunk_weight * (chunk_var + (chunk_mean - mean_w) ** 2)).sum(0)   # (B, N, K) Var_p(w)
        # 1/2 sum_k sigma_k Var_p(w_k) = 1/2 tr(Sigma Cov_p(w)), the delta-method term.
        delta_term = 0.5 * (sigma_q * var_w).sum(-1)                       # (B, N)
        objective = ((ce_per_pos + delta_term) * valid).sum() / n_valid
        # The plug-in CE is reported, the second-order objective is trained on (audit 2026-10-12 round 2,
        # item 12): the plug-in value is the one validation scores.
        return _decode_ce_result(ce.detach(), original_valid, return_stats, objective=objective)

    def decode_ce_expected_likelihood_chunked(
        self,
        mu_q:    torch.Tensor,           # (B, N, K) posterior means
        sigma_q: torch.Tensor,           # (B, N, K) posterior variances
        targets: torch.Tensor,           # (B, N) next-token ids (-100 = ignore)

        *,
        tau:           Optional[float] = None,   # override decode_tau; None -> self.decode_tau
        chunk_size:    Optional[int]   = None,   # vocab-chunk width; None -> self.decode_chunk_size
        ignore_index:  int             = -100,
        return_stats:  bool            = False,
    ) -> 'torch.Tensor | DecodeCEResult':
        r"""Fused chunked-vocab cross-entropy for the EXPECTED-LIKELIHOOD decode (diagonal only).

        The fused-CE twin of ``decode_mode='expected_likelihood_chunked'`` (see
        ``_decode_expected_likelihood_chunked`` for the scoring math): the same streaming contract
        as ``decode_ce_diagonal_chunked`` -- each chunk's (B, N, Vc) logits are reduced to the (B, N)
        chunk logsumexp and target summaries, so the (B, N, V) tensor is never materialized, under a
        gradient checkpoint when ``_decode_ce_should_checkpoint`` decides so. The couplings
        sigma_q + sigma_v block the diagonal kernel's single-matmul trick, so each chunk broadcasts a
        (B, N, Vc, K) workspace instead (bounded by the chunk width; recomputed in backward when the
        chunk is checkpointed and saved for backward otherwise). The unigram-prior
        chunk-slice add follows ``decode_ce_diagonal_chunked``.
        """
        has_ignored = self._validate_fused_ce_targets(
            targets, ignore_index=ignore_index, expected_shape=mu_q.shape[:-1])
        original_valid = targets != ignore_index
        if has_ignored:
            # Belief/frame production remains full-context; only readout rows are packed.
            mu_q = mu_q[original_valid].unsqueeze(0)       # (1, S, K)
            sigma_q = sigma_q[original_valid].unsqueeze(0) # (1, S, K[, K])
            targets = targets[original_valid].unsqueeze(0)

        tau_eff = self._tau_eff(tau)
        chunk = self.decode_chunk_size if chunk_size is None else chunk_size
        V = self.vocab_size

        sigma_v_all = bounded_variance_from_log(
            self._decode_sigma_log_table(), eps=self.eps,
        )                                                                             # (V, K)
        mu_v_all = self._decode_mu_table()                                  # (V, K) decode table (untied if set)
        u_all = self._unigram_bias() if self.decode_unigram_prior else None  # (V,) kappa*log pi_v or None

        # CUDA tensors always take the fused Triton kernel (the expected_likelihood_kernel selector
        # was removed 2026-10-12): it streams (i, v) register tiles and never forms (B, N, Vc, K);
        # same formula, rounding-level differences listed in vfe3/kernels/expected_likelihood.py.
        # The Triton kernel is CUDA-only, so CPU tensors run the chunked torch kernel below.
        fused = mu_q.is_cuda
        self.realized_expected_likelihood_kernel = "triton" if fused else "torch"
        if fused:
            from vfe3.kernels.expected_likelihood import expected_likelihood_ce
            ce = expected_likelihood_ce(
                mu_q.reshape(-1, mu_q.shape[-1]), sigma_q.reshape(-1, sigma_q.shape[-1]),
                mu_v_all, sigma_v_all, u_all, tau_eff, targets.reshape(-1),
            )                                                               # () mean over packed rows
            return _decode_ce_result(ce, original_valid, return_stats)

        def _chunk_summaries(mu_q_:   torch.Tensor, sigma_q_:   torch.Tensor,
                             mu_v_c:  torch.Tensor, sigma_v_c:  torch.Tensor,
                             in_chunk_f: torch.Tensor, local_idx: torch.Tensor,
                             u_c:     Optional[torch.Tensor]) -> 'tuple[Optional[torch.Tensor], ...]':
            r"""Reduce final scores to centered LSE/target/max summaries, each (B, N)."""
            d = mu_q_.unsqueeze(-2) - mu_v_c                               # (B, N, Vc, K)
            s = sigma_q_.unsqueeze(-2) + sigma_v_c                         # (B, N, Vc, K) convolved variances
            logit_chunk = -0.5 * (d ** 2 / s + torch.log(s)).sum(-1) / tau_eff   # (B, N, Vc)
            if u_c is not None:
                logit_chunk = logit_chunk + u_c                            # unigram log-prior chunk slice
            return _decode_ce_chunk_summaries(logit_chunk, in_chunk_f, local_idx)

        valid = targets != ignore_index                                    # (B, N) bool
        scored_valid = original_valid
        lse_chunks = []
        max_chunks = []
        target_chunks = []
        in_chunks = []

        for v0 in range(0, V, chunk):
            v1 = min(v0 + chunk, V)
            mu_v_c = mu_v_all[v0:v1]                                       # (Vc, K)
            sigma_v_c = sigma_v_all[v0:v1]                                 # (Vc, K)
            u_c = u_all[v0:v1] if u_all is not None else None              # (Vc,) or None
            in_chunk = (targets >= v0) & (targets < v1)                    # (B, N) bool
            in_chunk_f = in_chunk.to(mu_q.dtype)                           # (B, N) 0/1, carried into the checkpoint
            local_idx = (targets - v0).clamp(min=0, max=v1 - v0 - 1)       # (B, N) safe gather index
            grad_active = torch.is_grad_enabled() and any(
            value.requires_grad for value in (mu_q, sigma_q, mu_v_all, sigma_v_all, tau_eff))
            # This closure's largest workspace is (B, N, Vc, K) (the `d`/`s` broadcast the diagonal
            # kernel's single-matmul trick cannot use, per the docstring above), so the byte estimate
            # carries the extra K factor a bare (B, N, Vc) count would miss.
            aggregate = self.decode_ce_checkpoint == "auto_aggregate"
            activation_bytes = _decode_ce_chunk_activation_bytes(
                mu_q, V if aggregate else v1 - v0, inner=self.K * (2 if aggregate else 1))
            if _decode_ce_should_checkpoint(self.decode_ce_checkpoint, grad_active, activation_bytes):
                lse_chunk, contrib, maximum = _checkpoint.checkpoint(
                    _chunk_summaries, mu_q, sigma_q, mu_v_c, sigma_v_c, in_chunk_f, local_idx,
                    u_c, use_reentrant=False, preserve_rng_state=False,   # no random draws in the closure
                )
            else:
                lse_chunk, contrib, maximum = _chunk_summaries(
                    mu_q, sigma_q, mu_v_c, sigma_v_c, in_chunk_f, local_idx, u_c
                )
            lse_chunks.append(lse_chunk)
            max_chunks.append(maximum)
            target_chunks.append(contrib)
            in_chunks.append(in_chunk)

        ce_per_pos = _decode_ce_combine_summaries(
            lse_chunks, max_chunks, target_chunks, in_chunks)                           # (B, N) = -log-softmax at target
        # Device-side masked mean: clamp the denominator so an all-ignore microbatch yields a finite
        # grad-connected 0 (the numerator is then 0) without a host sync to branch on valid.sum() == 0.
        ce = (ce_per_pos * valid).sum() / valid.sum().clamp_min(1)
        return _decode_ce_result(ce, scored_valid, return_stats)

EncodeCallable = Callable[[PriorBank, torch.Tensor], BeliefState]
DecodeCallable = Callable[
    [PriorBank, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


class GeometricFusedCECallable(Protocol):
    """Fused CE contract for covariance-aware geometric decoders."""

    def __call__(
        self,
        pb:            PriorBank,
        mu_q:          torch.Tensor,
        sigma_q:       torch.Tensor,
        targets:       torch.Tensor,

        *,
        tau:           Optional[float] = None,
        chunk_size:    Optional[int]   = None,
        ignore_index:  int             = -100,
        return_stats:  bool            = False,
    ) -> 'torch.Tensor | DecodeCEResult':
        ...


class FrameAwareGeometricFusedCECallable(Protocol):
    """Geometric fused CE contract for the projected full-covariance decode boundary."""

    def __call__(
        self,
        pb:              PriorBank,
        mu_q:            torch.Tensor,
        sigma_q:         torch.Tensor,
        targets:         torch.Tensor,

        *,
        tau:             Optional[float]                 = None,
        chunk_size:      Optional[int]                   = None,
        ignore_index:    int                             = -100,
        canonical_frame: Optional[CanonicalFrameContext] = None,
        return_stats:    bool                            = False,
    ) -> 'torch.Tensor | DecodeCEResult':
        ...


class LinearFusedCECallable(Protocol):
    """Fused CE contract for the mean-only linear decoder.

    ``VFEModel.forward`` passes ``canonical_frame`` under ``decode_coordinates='reference'`` and ``sigma_q`` (the
    diagonal variances) under ``decode_second_order`` in training, as ``PriorBank.decode_ce_linear_chunked`` accepts
    them (audit 2026-10-31 type-contracts-4).
    """

    def __call__(
        self,
        pb:              PriorBank,
        mu_q:            torch.Tensor,
        targets:         torch.Tensor,

        *,
        chunk_size:      Optional[int]                   = None,
        ignore_index:    int                             = -100,
        return_stats:    bool                            = False,
        canonical_frame: Optional[CanonicalFrameContext] = None,
        sigma_q:         Optional[torch.Tensor]          = None,
    ) -> 'torch.Tensor | DecodeCEResult':
        ...


FusedCECallable = (
    GeometricFusedCECallable
    | FrameAwareGeometricFusedCECallable
    | LinearFusedCECallable
)


def _encode_prior_sigma(
    pb:        PriorBank,
    token_ids: torch.Tensor,             # (B, N) integer token ids
) -> torch.Tensor:
    """Look up the token-table belief prior covariance at the configured family rank."""
    if pb.prior_covariance_table == "block_cholesky":
        blocks = pb._prior_covariance_blocks(token_ids)                      # (B, N, H, d, d)
        eye_h = torch.eye(blocks.shape[-3], dtype=blocks.dtype, device=blocks.device)
        return torch.einsum("...hab,hg->...hagb", blocks, eye_h).reshape(
            *token_ids.shape, pb.K, pb.K)                                    # (B, N, K, K) head-block diagonal
    variance = bounded_variance_from_log(pb._prior_sigma_log_table(), eps=pb.eps,
                                         index=token_ids)                 # (B, N, K)
    if pb.diagonal_covariance:
        return variance
    return torch.diag_embed(variance)


@register_encode("per_token")
def _encode_per_token(
    pb:        PriorBank,
    token_ids: torch.Tensor,             # (B, N) integer token ids
) -> BeliefState:
    r"""Per-token table lookup: token_ids -> (mu_v, sigma_v, phi_v) as the belief q = p.

    Diagonal family: sigma is the (B, N, K) variance vector. A full token-table prior promotes its
    diagonal variances to (B, N, K, K). The mean and gauge tables are shared across families.
    """
    mu = pb._prior_mu_table()[token_ids]                                     # (B, N, K) token prior
    sigma = _encode_prior_sigma(pb, token_ids)                               # (B,N,K) or (B,N,K,K)
    phi = pb.phi_embed[token_ids]                                            # (B, N, n_gen)
    keep = None
    if pb.training and getattr(pb, "phi_type_dropout", 0.0) > 0.0:
        keep = phi_type_keep_mask(pb, token_ids).unsqueeze(-1).to(phi.dtype)
        phi = phi * keep
    if getattr(pb, "phi_inv_embed", None) is not None:
        phi_inv = pb.phi_inv_embed[token_ids]                                # (B, N, n_gen) Delta B
        if keep is not None:
            phi_inv = phi_inv * keep
        setattr(phi, "_vfe3_nongroup_phi_inv", phi_inv)
    return BeliefState(mu=mu, sigma=sigma, phi=phi)


def phi_type_drop_probabilities(pb: PriorBank) -> torch.Tensor:          # (V,) float32
    r"""Per-type frame-drop probabilities :math:`p_v`.

    :math:`p_v = p_0` for every type, or :math:`p_v = p_0 f_0 / (f_0 + \pi_v)` with :math:`\pi_v` the corpus
    unigram frequency (the ``unigram_log_prior`` table) when ``phi_type_dropout_freq_scale`` :math:`= f_0` is set,
    which spares frequent types and drops rare and mid-frequency ones at nearly :math:`p_0`.
    """
    p0 = float(pb.phi_type_dropout)
    f0 = getattr(pb, "phi_type_dropout_freq_scale", None)
    if f0 is None:
        return torch.full((pb.vocab_size,), p0, device=pb.phi_embed.device)
    pi = pb.unigram_log_prior.exp().to(pb.phi_embed.device)                  # (V,)
    return p0 * float(f0) / (float(f0) + pi)


def phi_type_keep_mask(pb: PriorBank, token_ids: torch.Tensor) -> torch.Tensor:   # (B, N) bool
    r"""Type-level frame dropout mask: one Bernoulli draw per (sequence, type), shared by every occurrence.

    A dropped position reads :math:`\varphi = 0`, the identity frame, so all occurrences of a dropped type in a
    sequence agree. Drawn from the global torch generator; training forwards only.
    """
    b = token_ids.shape[0]
    p = phi_type_drop_probabilities(pb)                                      # (V,)
    keep_types = torch.rand(b, pb.vocab_size, device=token_ids.device) >= p.to(token_ids.device)  # (B, V)
    return torch.gather(keep_types, 1, token_ids.reshape(b, -1)).reshape(token_ids.shape)


@register_encode("per_token_additive")
def _encode_per_token_additive(
    pb:        PriorBank,
    token_ids: torch.Tensor,             # (B, N) integer token ids
) -> BeliefState:
    r"""Arm-2 control: the SAME learned (V, n_gen) phi table used NON-structurally.

    Each token's phi code is mapped by the FROZEN readout ``pb.additive_R`` (K, n_gen) to an additive
    mean shift ``mu += phi @ R^T``, and the returned phi is ZERO so the transport
    ``Omega = exp(phi.G) exp(-phi.G) = I`` (no gl(g) congruence). The learned parameter count is the
    gauge cell's (``V*n_gen`` in ``phi_embed``; ``R`` is a frozen buffer), so this isolates raw phi-table
    CAPACITY from the gl(g) generator STRUCTURE -- the capacity-vs-structure control for the blocks_K48
    REMAND (docs/2026-07-05-blocks-k48-followup-experiment-spec.md, Arm 2a). Deliberately NOT gauge
    equivariant; use with ``transport_mode='flat'`` and ``pos_phi='none'`` so no other channel transports.
    """
    mu = pb._prior_mu_table()[token_ids]                                     # (B, N, K) token prior
    sigma = _encode_prior_sigma(pb, token_ids)                               # (B,N,K) or (B,N,K,K)
    phi_code = pb.phi_embed[token_ids]                                       # (B, N, n_gen) learned table
    mu = mu + phi_code @ pb.additive_R.t()                                   # (B, N, K) structure-free shift
    phi = torch.zeros_like(phi_code)                                         # Omega = I: no gl(g) transport
    return BeliefState(mu=mu, sigma=sigma, phi=phi)


def _decode_diagonal(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) posterior variances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -KL(q || pi_v)/tau_eff
    r"""Exact diagonal -KL/tau_eff in closed form via a single fused matmul.

        KL = 0.5[ sum_k(sigma_q/sigma_v + (mu_q-mu_v)^2/sigma_v) - K + sum_k log(sigma_v/sigma_q) ]
    The v-dependent part A_v expands the Mahalanobis/trace terms into one matmul:
        lhs = [sigma_q + mc_q^2, -2 mc_q]            (B, N, 2K)
        rhs = [1/sigma_v,        mc_v/sigma_v]       (V, 2K)
        A_v = lhs @ rhs^T + sum_k(mc_v^2/sigma_v + log sigma_v)
            == sum_k(sigma_q/sigma_v + (mc_q-mc_v)^2/sigma_v) + sum_k log sigma_v
            == 2 KL + K + sum_k log sigma_q.
    The per-position (-K - sum_k log sigma_q) is v-INDEPENDENT (drops under softmax) but
    is KEPT so logits == -KL/tau_eff EXACTLY.

    NUMERICS: the Mahalanobis term ``(mu_q - mu_v)^2`` is reconstructed by the matmul as
    ``mc_q^2 - 2 mc_q mc_v + mc_v^2``, a subtraction of large near-equal quantities that
    catastrophically cancels in float32 once the means carry a large common offset (the
    error grows like eps * mu^2 / sigma_v and breaks the atol-1e-3 seam pin at modest
    |mu| / tight sigma_v). We remove the common offset BEFORE the matmul by subtracting
    the v-independent shift ``c = mean_v(mu_v)`` (per dim) from both means; since
    ``(mu_q - c) - (mu_v - c) == mu_q - mu_v`` the closed form is unchanged exactly while
    the canceled magnitude collapses to the residual spread of the means.
    """
    factors = pb._decode_bank_factors()
    c, mc_v, inv_v = factors["c"], factors["mc_v"], factors["inv_v"]
    # The query joins the island before mc_q and per_pos are formed (float64 under decode_av_precision="fp64", as
    # the bank factors are; audit 2026-10-31 prior-bank-decode-1), and one eps-clamped variance serves the trace and
    # log-det terms (prior-bank-decode-2; the identity where sigma_q >= eps).
    work = pb._decode_work_dtype(mu_q.dtype)
    sq = sigma_q.to(work).clamp(min=pb.eps)                              # (B, N, K)
    mc_q = mu_q.to(work) - c
    ranking_guard = pb.decode_ranking_fp64_escalation
    a_result = _decode_av(
        sq, mc_q, mc_v, inv_v, factors["lsum"],
        return_error_bound=ranking_guard, precision=pb.decode_av_precision,
        bank_factors=(factors["rhs"], factors["bias"]), ieee_backward=pb.decode_backward_ieee_fp32)
    if ranking_guard:
        a_v, a_bound = a_result
    else:
        a_v, a_bound = a_result, None
    # == sum_k[(sigma_q + mc_q^2 - 2 mc_q mc_v)/sigma_v] + sum_k(mc_v^2/sigma_v + log sigma_v)
    # under the default expanded form; see _decode_av for the "exact" alternative (F32).
    # a_v == sum_k(sigma_q/sigma_v + (mc_q-mc_v)^2/sigma_v) + sum_k log sigma_v
    #     == sum_k(sigma_q/sigma_v + (mu_q-mu_v)^2/sigma_v) + sum_k log sigma_v = 2 KL + K + sum_k log sigma_q
    per_pos = pb.K + torch.log(sq).sum(-1, keepdim=True)                # (B, N, 1) = K + sum_k log sigma_q
    # .to() after the clamp keeps the fp64 a_v island open through the subtraction (F32); it is an
    # identity no-op under the default fp32 policy.
    if ranking_guard:
        unigram = pb._unigram_bias() if pb.decode_unigram_prior else None
        ranking_logits, ranking_bound = _decode_analytic_kl_logits(
            a_v, per_pos, tau_eff, mu_q.dtype, a_error_bound=a_bound,
            unigram_bias=unigram, return_error_bound=True)
        if _final_ranking_uncertain(ranking_logits, ranking_bound):
            return _refined_candidate_decode(
                pb, mu_q, sigma_q, tau_eff, ranking_logits, ranking_bound,
                _decode_analytic_kl_logits(a_v, per_pos, tau_eff, mu_q.dtype),
                full_covariance=False)
    return _decode_analytic_kl_logits(a_v, per_pos, tau_eff, mu_q.dtype)


@register_decode(
    "diagonal_chunked",
    supports_chunked=True,
    fused_ce=PriorBank.decode_ce_diagonal_chunked,
    fused_ce_supports_stats=True,
)
def _decode_diagonal_chunked(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) posterior variances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -KL(q || pi_v)/tau_eff
    r"""Inference (targets=None) decode for ``decode_mode='diagonal_chunked'``: full diagonal logits.

    The chunked mode's training memory win is the FUSED decode+CE in ``decode_ce_diagonal_chunked``
    (it never forms ``(B, N, V)``). When ``decode`` is called for logits (sampling / generation /
    inference), correctness is what matters, so this delegates to the exact dense
    ``_decode_diagonal`` closed form.
    """
    return _decode_diagonal(pb, mu_q, sigma_q, tau_eff)


def _decode_full(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K, K) posterior covariances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -KL(q || pi_v)/tau_eff
    r"""Exact full-covariance decode logits_{i,v} = -KL(q_i || pi_v)/tau_eff via Cholesky.

    Scores the full-covariance posterior q_i = N(mu_q, Sigma_q) against every vocab prior
    pi_v through the ``gaussian_full`` divergence seam (Cholesky KL). The prior table is
    diagonal (sigma_log_embed), embedded as a diagonal full covariance diag(exp(sigma_log_v))
    so a full q is scored against it. As in ``reference_decode`` the seam is invoked with
    ``kl_max=inf`` so the full KL ranking over the vocabulary is preserved (decode must not
    saturate distant priors to a single logit). General but O(B*N*V*K^3) (per-pair Cholesky):
    the theoretically pure full-covariance path, not the fast diagonal kernel.

    Test oracle: no production code calls it. The registered full-covariance decode is
    ``_decode_full_chunked``, which tests pin against this dense value.
    """
    sigma_q, factor_q, spd_ok = pb._prepare_full_covariance_for_decode(sigma_q)
    mu_v = pb._decode_mu_table()                                         # (V, K) decode table (untied if set)
    sigma_v = torch.diag_embed(
        bounded_variance_from_log(pb._decode_sigma_log_table(), eps=pb.eps)
    )                                                                                       # (V, K, K) diagonal-as-full
    mu_q_b = mu_q.unsqueeze(-2)                                          # (B, N, 1, K)
    sigma_q_b = sigma_q.unsqueeze(-3)                                    # (B, N, 1, K, K)
    full = get_family("gaussian_full")
    kl_v = kl(
        full(mu_q_b, sigma_q_b),
        full(mu_v, sigma_v),
        kl_max=float("inf"),
        eps=pb.eps,
    )                                                                       # (B, N, V)
    diag_sq, _, spd_ok = pb._full_cov_query_invariants_from_prepared(
        sigma_q, factor_q, spd_ok)
    final_ok = spd_ok
    _count_decode_logdet_fallback(final_ok)
    # Same exclusion contract as the chunked twin (audit 2026-08-06 F31). Here the -inf arrived
    # indirectly -- the family seam maps a failed Cholesky to NaN and ``kl_max=inf`` maps that to
    # inf -- so the row has to be neutralized after the fact. One extra (B, N) Cholesky against this
    # kernel's own O(B*N*V*K^3) per-pair factorization is not measurable.
    kl_v = torch.where(final_ok.unsqueeze(-1), kl_v, torch.zeros_like(kl_v))
    return (-kl_v / tau_eff).to(mu_q.dtype)


@register_decode(
    "full_chunked",
    supports_full=True,
    supports_chunked=True,
    fused_ce=PriorBank.decode_ce_full_chunked,
    fused_ce_supports_stats=True,
)
def _decode_full_chunked(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K, K) posterior covariances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -KL(q || pi_v)/tau_eff
    r"""Inference (targets=None) decode for ``decode_mode='full_chunked'``: full-cov KL logits via
    the DIAGONAL-prior closed form -- NO per-pair (K, K) Cholesky.

    The training memory win is the fused decode+CE in ``decode_ce_full_chunked`` (never forms
    (B, N, V)); for logits (sampling / generation) this materializes (B, N, V) -- inherent to
    producing every vocab logit -- but still avoids the (B, N, V, K, K) Cholesky/solve workspace
    that ``_decode_full`` builds, by exploiting the diagonal prior (see ``_full_cov_query_invariants``).
    Value-equal to ``decode_mode='full'`` to atol-1e-3 (tests/test_fullcov_alpha_roadmap_2026_06_13.py).
    """
    sigma_q, factor_q, spd_ok = pb._prepare_full_covariance_for_decode(sigma_q)
    factors = pb._decode_bank_factors()
    c, mc_v, inv_v = factors["c"], factors["mc_v"], factors["inv_v"]
    diag_sq, logdet_q, spd_ok = pb._full_cov_query_invariants_from_prepared(
        sigma_q, factor_q, spd_ok)
    # The query joins the island before mc_q is formed (audit 2026-10-31 prior-bank-decode-1); the log-determinant
    # of the query-dtype factor is a per-row constant, upcast after it is formed.
    work = pb._decode_work_dtype(mu_q.dtype)
    mc_q = mu_q.to(work) - c
    ranking_guard = pb.decode_ranking_fp64_escalation
    a_result = _decode_av(
        diag_sq.to(work), mc_q, mc_v, inv_v, factors["lsum"],
        return_error_bound=ranking_guard, precision=pb.decode_av_precision,
        bank_factors=(factors["rhs"], factors["bias"]), ieee_backward=pb.decode_backward_ieee_fp32)
    if ranking_guard:
        a_v, a_bound = a_result
    else:
        a_v, a_bound = a_result, None
    per_pos = pb.K + logdet_q.unsqueeze(-1).to(work)                     # (B, N, 1) = K + log|Sigma_q|
    # .to() after the clamp keeps the fp64 a_v island open through the subtraction (F32); it is an
    # identity no-op under the default fp32 policy.
    final_ok = spd_ok
    _count_decode_logdet_fallback(final_ok)
    if ranking_guard:
        unigram = pb._unigram_bias() if pb.decode_unigram_prior else None
        ranking_logits, ranking_bound = _decode_analytic_kl_logits(
            a_v, per_pos, tau_eff, mu_q.dtype, a_error_bound=a_bound,
            unigram_bias=unigram, return_error_bound=True)
        if _final_ranking_uncertain(ranking_logits, ranking_bound):
            logits = _refined_candidate_decode(
                pb, mu_q, sigma_q, tau_eff, ranking_logits, ranking_bound,
                _decode_analytic_kl_logits(a_v, per_pos, tau_eff, mu_q.dtype),
                full_covariance=True)
        else:
            logits = _decode_analytic_kl_logits(a_v, per_pos, tau_eff, mu_q.dtype)
    else:
        logits = _decode_analytic_kl_logits(a_v, per_pos, tau_eff, mu_q.dtype)
    # A non-PD Sigma_q has no valid likelihood: emit an INFORMATIONLESS uniform row rather than a
    # score built on a placeholder log-det (audit 2026-08-06 F31). log_softmax of a uniform row is
    # -log V, finite; the all--inf row this used to produce maps to NaN. The CE seams exclude the
    # position outright -- see decode_ce_full_chunked and decode_degenerate_positions.
    return torch.where(final_ok.unsqueeze(-1), logits, torch.zeros_like(logits))


def _family_logits(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) or (B, N, K, K) posterior (co)variances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -D_configured(q || pi_v)/tau_eff
    r"""Body of the dense family-consistent LOGITS oracle ``_decode_family`` (audit 2026-08-07).

    Degenerate positions are handled exactly as ``_decode_full_chunked`` handles them (audit
    2026-08-06 F31): a non-PD Sigma_q has no valid likelihood, so it is scored on a substituted
    benign covariance and then overwritten with an INFORMATIONLESS uniform row, rather than emitting
    the NaN that ``kl_max=inf`` would otherwise produce and that would propagate through any
    downstream ``log_softmax`` or sampling step.
    """
    family_cls = get_family(pb.family)
    is_full = family_cls.cov_kind == "full"
    functional = get_functional("renyi")                                    # the KL (alpha = 1)

    degenerate = None
    if is_full:
        sigma_q, _, full_ok = pb._prepare_full_covariance_for_decode(sigma_q)
        degenerate = ~full_ok
        _count_decode_logdet_fallback(full_ok)

    q = family_cls(
        mu_q.unsqueeze(-2),
        sigma_q.unsqueeze(-3 if is_full else -2),
    )
    p_sigma_all = bounded_variance_from_log(
        pb._decode_sigma_log_table(), eps=pb.eps
    )                                                                       # (V, K) diagonal prior variances
    mu_v_all = pb._decode_mu_table()                                        # (V, K) decode table (untied if set)
    p = family_cls(
        mu_v_all,
        torch.diag_embed(p_sigma_all) if is_full else p_sigma_all,
    )
    energy = functional(q, p, alpha=1.0,
                        kl_max=float("inf"), eps=pb.eps)                    # (B, N, V)
    logits = -energy / tau_eff                                              # (B, N, V)

    if degenerate is not None:
        logits = torch.where(degenerate.unsqueeze(-1), torch.zeros_like(logits), logits)
    return logits


def _decode_family(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) or (B, N, K, K) posterior (co)variances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) logits = -D_configured(q || pi_v)/tau_eff
    r"""Family/divergence-consistent decode (PB-14): logits = -D_configured(q_i || pi_v)/tau_eff.

    Scores the posterior q_i against every vocabulary prior pi_v through the CONFIGURED belief family
    ``pb.family`` and the KL divergence functional (``alpha = 1``), so
    the readout matches the E-step geometry rather than a hardcoded gaussian alpha=1 KL. As in the
    other decode kernels the seam is invoked with ``kl_max=inf`` (a DECODE must preserve the full
    divergence ranking over the vocabulary). The vocabulary prior table is intentionally DIAGONAL in
    every family (PB-11); a full family promotes it with ``diag_embed`` so a full q is scored against
    a diagonal-as-full prior. Broadcasting the functional over V materializes a (B, N, V) energy
    (a full family a (B, N, V, K, K) workspace): general but O(B*N*V*...), so it serves only as the
    oracle of ``reference_decode``. For a canonical gaussian + renyi + alpha=1 config this equals the
    fast ``diagonal_chunked``/``full_chunked`` kernels."""
    return _family_logits(pb, mu_q, sigma_q, tau_eff)


# Bytes of one (rows, Vc, K) workspace of the expected-likelihood logits path (_decode_expected_likelihood_chunked),
# which tiles its query rows to stay under it; about four such workspaces are alive at once.
EXPECTED_LIKELIHOOD_TILE_BYTES: int = 256 * 1024 ** 2


@register_decode(
    "expected_likelihood_chunked",
    supports_chunked=True,
    fused_ce=PriorBank.decode_ce_expected_likelihood_chunked,
    fused_ce_supports_stats=True,
)
def _decode_expected_likelihood_chunked(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) posterior variances
    tau_eff: torch.Tensor,               # () effective temperature
) -> torch.Tensor:                       # (B, N, V) expected-likelihood logits
    r"""Expected-likelihood decode: logits from the exact Gaussian-convolution marginal.

        E_{x~q_i}[N(x; mu_v, Sigma_v)] = N(mu_q_i; mu_v, Sigma_q_i + Sigma_v)
    (the Gaussian convolution identity: the expectation of one Gaussian density under another
    integrates to a Gaussian in the mean difference with the SUMMED covariances). Taking the log,
    dropping the v-independent constant -(K/2) log(2 pi), and tempering by tau_eff (diagonal
    family):

        logit_{i,v} = -1/(2 tau_eff) * sum_k [ (mu_q - mu_v)^2 / (sigma_q + sigma_v)
                                               + log(sigma_q + sigma_v) ].

    Unlike the -KL readout this scores q as an OBSERVATION model marginal (Bayes-exact up to the
    dropped constant), so a diffuse prior pi_v is penalized through log(sigma_q + sigma_v) rather
    than rewarded through the KL's 1/sigma_v flattening. DIAGONAL family only (registered without
    is_full, so the config rank cross-check pairs it with diagonal families by construction).
    Chunked over the vocabulary: the couplings sigma_q + sigma_v block the diagonal kernel's
    single-matmul trick, so each chunk broadcasts a (B, N, Vc, K) workspace; the (B, N, V) output
    is inherent to producing every logit (the training memory win is the fused CE twin
    ``decode_ce_expected_likelihood_chunked``).
    """
    sigma_v_all = bounded_variance_from_log(
        pb._decode_sigma_log_table(), eps=pb.eps,
    )                                                                         # (V, K)
    mu_v_all = pb._decode_mu_table()                                     # (V, K) decode table (untied if set)
    chunk = pb.decode_chunk_size
    V = pb.vocab_size
    mu_b, sigma_b = torch.broadcast_tensors(mu_q, sigma_q)
    lead, K = mu_b.shape[:-1], mu_b.shape[-1]
    mu_rows, sigma_rows = mu_b.reshape(-1, K), sigma_b.reshape(-1, K)    # (R, K) query rows
    R = mu_rows.shape[0]

    logit_chunks = []
    for v0 in range(0, V, chunk):
        v1 = min(v0 + chunk, V)
        # Rows per tile so that each (rows, Vc, K) workspace (d, s, d^2/s, log s) stays under the byte budget: a
        # launcher-shaped batch (4096 rows, Vc = 8192, K = 192) formed 25.8 GB per transient (audit 2026-10-31
        # prior-bank-decode-4). Each logit is the same elementwise expression and k-sum of its own row (bitwise the
        # untiled values on the CPU; a CUDA reduction may group the k-sum differently at another row count).
        rows = max(1, EXPECTED_LIKELIHOOD_TILE_BYTES // max(1, (v1 - v0) * K * mu_rows.element_size()))
        tiles = []
        for r0 in range(0, max(R, 1), rows):
            d = mu_rows[r0:r0 + rows].unsqueeze(-2) - mu_v_all[v0:v1]           # (Rt, Vc, K)
            s = sigma_rows[r0:r0 + rows].unsqueeze(-2) + sigma_v_all[v0:v1]     # (Rt, Vc, K) convolved variances
            tiles.append(-0.5 * (d ** 2 / s + torch.log(s)).sum(-1) / tau_eff)   # (Rt, Vc)
        logit_chunks.append(tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0))   # (R, Vc)
    return torch.cat(logit_chunks, dim=-1).reshape(*lead, V)             # (B, N, V)


def _linear_logits(
    pb: PriorBank,
    x:  torch.Tensor,                    # (..., K) decode input
    W:  torch.Tensor,                    # (V, K) output weight (or a vocab chunk of it)
) -> torch.Tensor:                       # (..., V) logits x W^T, fp32 dtype when autocast ran
    r"""The linear decode's logits matmul :math:`x W^\top`.

    With ``pb.decode_logits_amp_dtype`` set it runs under that autocast dtype and is cast to fp32, so the bias,
    logsumexp and cross-entropy that follow run in fp32; otherwise it is the plain matmul in the caller's precision.
    Autocast rounds both operands to the low-precision dtype before the GEMM (fp32 accumulation) and stores the output
    in that dtype, so with its unit roundoff :math:`u` (:math:`2^{-8}` for bf16, :math:`2^{-11}` for fp16) each logit
    carries, to first order in :math:`u`,

    .. math::
        |\delta z| \le u\Big(2\sum_k |x_k w_k| + |z|\Big),

    the two operand casts and the output rounding. Where :math:`z` arises from cancellation the operand term
    dominates: under bf16 at V = 50257 the error reached 0.31 to 0.41 for logits between 32 and 64 (output rounding
    alone gives 0.125) and 0.05 to 0.25 for logits between 1 and 2 (audit 2026-10-31 gap-mixed-precision-routes-4).
    The fp32 cast restores no bits: the cross-entropy, its gradient and ranking metrics read the rounded logits.
    """
    dtype = getattr(pb, "decode_logits_amp_dtype", None)
    if dtype is None:
        return x @ W.transpose(-1, -2)
    with torch.autocast(device_type=x.device.type, dtype=dtype):
        logits = x @ W.transpose(-1, -2)
    return logits.float()


@register_decode(
    "linear",
    supports_chunked=True,
    fused_ce=PriorBank.decode_ce_linear_chunked,
    fused_ce_supports_stats=True,
)
def _decode_linear(
    pb:      PriorBank,
    mu_q:    torch.Tensor,               # (B, N, K) posterior means
    sigma_q: torch.Tensor,               # (B, N, K) posterior variances (DISCARDED)
    tau_eff: torch.Tensor,               # () effective temperature (DISCARDED)
) -> torch.Tensor:                       # (B, N, V) logits = mu_q @ W^T (+ b)
    r"""Linear-projection decode: logits = mu_q @ W^T (+ b).

    The one authorized neural exception: a single learned (V, K) output weight applied to the
    converged mean, with NO KL geometry at the decode boundary (the decode temperature is discarded;
    only encode + the E-step remain gauge-aware). Realized as a raw nn.Parameter matmul, not an
    nn.Linear module. A learned per-vocab log-unigram bias ``b`` (V,) is added (see __init__; a
    bank without one, such as a bias-free baseline decoder, skips it). Prior-bank KL readout remains available through the non-linear modes; this is
    the opt-in ablation the user uses to compare with/without the prior-bank decode.
    """
    x = mu_q                                                           # bare converged mean
    logits = _linear_logits(pb, x, pb.output_proj_weight)              # (B, N, V)
    if pb.output_proj_bias is not None:
        logits = logits + pb.output_proj_bias                           # learned log-unigram prior
    return logits
