r"""Post-hoc F1-F4 role-wise frame interventions and shared-protocol rescoring.

Implements non-invasive, context-managed post-hoc probes isolating the four channels through which
realized vertex frames :math:`U_i` enter the evaluated predictor in reference-coordinate normal
form (``GL(K)_attention_v2.tex``, Theorem ``cor:normal_form`` / Appendix F ``tab:interventions``):

- ``full``: intact model evaluation (exact fp64 token-weighted :func:`vfe3.train.evaluate`).
- ``F1_embed``: ablate :math:`U_i \to I` in the input embedding / encoding channel only
  (:math:`\xi_i^{(0)} = U_i^{-1}\mu_{p,x_i} \to \mu_{p,x_i}`, realized locally as
  :math:`\mu_i^{(0)} \mapsto U_i \mu_{p,x_i}`).
- ``F2_attention``: ablate :math:`U_i \to I` in attention routing and covariance transport only
  (:math:`C_i = U_i^{-1}\Sigma_i U_i^{-\top} \to \Sigma_i` and frame-free moment-matched
  covariance updates, leaving input means :math:`\xi_i = U_i^{-1}\mu_i`, block norm/MLP, and
  decoder frames intact).
- ``F3_mlp``: ablate :math:`U_i \to I` in block norm + block MLP conjugation only
  (:math:`U_i^{-1}\Phi^{(\ell)}(U_i\cdot) \to \Phi^{(\ell)}(\cdot)`; structurally a no-op under
  ``block_coordinates='reference'``).
- ``F4_decode``: ablate :math:`U_i \to I` in final readout / decode only
  (:math:`W_{\mathrm{out}} U_i \xi_i^{(L)} \to W_{\mathrm{out}} \xi_i^{(L)}` for linear decode,
  and :math:`(U_i\xi_i^{(L)}, U_i C_i^{(L)} U_i^\top) \to (\xi_i^{(L)}, C_i^{(L)})` for
  prior-bank KL decoders; structurally a no-op under ``decode_coordinates='reference'``).
- ``all_frames_identity``: ablate :math:`U_i \to I` in all four channels simultaneously.

All hooks, attribute overrides, and zero-stride parameter views are scoped inside an
:class:`contextlib.ExitStack` and guaranteed to restore the model and module bindings completely
on exit, including when an exception is raised.

A channel ablation is undefined, and reported as not applicable rather than evaluated
(:func:`inapplicable_reasons`), where the reference-coordinate normal form it presupposes does not
exist: under a non-group ``frame_parameterization`` the stored pair :math:`(A_i, B_i)` has
:math:`B_i A_i \ne I`, so F1-F4 are undefined while ``all_frames_identity`` (:math:`A_i = B_i = I`)
stays defined; and F3 is undefined where the validator does not admit
``block_coordinates='reference'`` for the model's block (a covariance-reading norm such as
``mahalanobis``, or a ``gauge_gate`` MLP), since F3 runs the block through that route.
"""

from __future__ import annotations

import dataclasses
import math
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from vfe3.checkpoint_average import _write_json
from vfe3.config import _FRAME_ROPE_MODES, _REFERENCE_DECODE_MODES
from vfe3.contracts import CanonicalFrameContext, trusted_identity_context
from vfe3.cpu_linalg import batched_cpu_lu_guard
from vfe3.model.frame_actions import (
    frame_matvec,
    frames_identity_reason,
    identity_frame,
    reference_variances,
)
from vfe3.runtime import ieee_fp32_matmul


ROLE_MODES: Tuple[str, ...] = (
    "full",
    "F1_embed",
    "F2_attention",
    "F3_mlp",
    "F4_decode",
    "all_frames_identity",
)


# ----------------------------------------------------------------------------------------------
# Low-level restoration-safe patching helpers
# ----------------------------------------------------------------------------------------------

@contextmanager
def _swap_parameter_data(parameter: torch.Tensor, replacement: torch.Tensor) -> Iterator[None]:
    """Point ``parameter.data`` at ``replacement`` and restore the original storage on exit."""
    if tuple(replacement.shape) != tuple(parameter.shape):
        raise ValueError(
            f"replacement shape {tuple(replacement.shape)} != parameter shape {tuple(parameter.shape)}"
        )
    original = parameter.data
    parameter.data = replacement
    try:
        yield
    finally:
        parameter.data = original


def _zeros_view(parameter: torch.Tensor) -> torch.Tensor:
    """Zero-allocation, zero-stride zero view matching ``parameter``'s shape, dtype, and device."""
    return torch.zeros((), dtype=parameter.dtype, device=parameter.device).expand(parameter.shape)


@contextmanager
def _instance_override(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Shadow ``obj.<name>`` with ``value`` and restore the exact prior state on exit."""
    had = name in vars(obj)
    previous = vars(obj).get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, previous)
        else:
            if name in vars(obj):
                delattr(obj, name)


@contextmanager
def _attr_override(obj: Any, name: str, value: Any) -> Iterator[None]:
    """Temporarily set an existing attribute on ``obj`` and restore its original value on exit."""
    previous = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, previous)


@contextmanager
def _patch_bindings(
    modules: Sequence[Any],
    name: str,
    replacement: Callable[..., Any],
) -> Iterator[List[Any]]:
    """Rebind ``name`` in every module of ``modules`` sharing the same original object."""
    original = getattr(modules[0], name)
    binders = [m for m in modules if getattr(m, name, None) is original]
    for module in binders:
        setattr(module, name, replacement)
    try:
        yield binders
    finally:
        for module in binders:
            setattr(module, name, original)


def _identity_frame_with_dtype(
    frame: CanonicalFrameContext,
    dtype: torch.dtype,
) -> CanonicalFrameContext:
    """Identity frame matching ``frame``'s layout and device in ``dtype`` (no copy)."""
    if frame.forward.dtype == dtype:
        return identity_frame(frame)
    eye = torch.eye(frame.forward.shape[-1], dtype=dtype, device=frame.forward.device)
    eye = eye.expand(frame.forward.shape)
    return trusted_identity_context(eye, frame.block_diagonal)


class _RefBlockCfgProxy:
    """Read-only config proxy overriding ``block_coordinates`` to ``'reference'`` without mutating ``cfg``."""

    __slots__ = ("_cfg",)

    def __init__(self, cfg: Any) -> None:
        object.__setattr__(self, "_cfg", cfg)

    @property
    def block_coordinates(self) -> str:
        return "reference"

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_cfg"), name)


class _ConjugatedNorm:
    """Mean-only block norm conjugated into reference coordinates: ``x -> U N(U^{-1} x)``."""

    def __init__(self, inner: Callable[..., torch.Tensor], frame: CanonicalFrameContext) -> None:
        self.inner = inner
        self.frame = frame

    def __call__(self, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        bd = self.frame.block_diagonal
        xi = frame_matvec(self.frame.inverse, mu, bd)
        return frame_matvec(self.frame.forward, self.inner(xi, sigma), bd)


# ----------------------------------------------------------------------------------------------
# Structural no-op detection & model metadata
# ----------------------------------------------------------------------------------------------

def _model_operators(model: nn.Module) -> Tuple[Any, ...]:
    ops = getattr(model, "relational_operators_by_layer", None)
    if ops is not None:
        return tuple(op for op in ops if op is not None)
    single = getattr(model, "relational_operators", None)
    return (single,) if single is not None else ()


def _model_n_gen(model: nn.Module) -> int:
    pb = getattr(model, "prior_bank", None)
    phi = getattr(pb, "phi_embed", None) if pb is not None else None
    if phi is not None:
        return int(phi.shape[-1])
    group = getattr(model, "group", None)
    if group is not None:
        return int(group.generator_shape[0])
    return 0


def _norm_is_local_non_covariant(model: nn.Module) -> bool:
    norm = getattr(model, "block_norm", None)
    if norm is None:
        return False
    cfg = model.cfg
    norm_type = getattr(cfg, "norm_type_block", "none")
    if norm_type == "none":
        return False
    from vfe3.geometry.norms import get_norm_registration

    if getattr(cfg, "family", None) == "gaussian_full" and get_norm_registration(norm_type).gauge_equivariant:
        return False
    return True


def _mlp_is_local_non_covariant(model: nn.Module) -> bool:
    mlps = getattr(model, "block_mlps", None)
    if not mlps:
        return False
    from vfe3.model.block_mlp import CanonicalFrameBlockMLP

    return any(not isinstance(m, CanonicalFrameBlockMLP) for m in mlps)


def _has_canonical_frame_mlp(model: nn.Module) -> bool:
    mlps = getattr(model, "block_mlps", None)
    if not mlps:
        return False
    from vfe3.model.block_mlp import CanonicalFrameBlockMLP

    return any(isinstance(m, CanonicalFrameBlockMLP) for m in mlps)


def structural_noop_reasons(model: nn.Module) -> Dict[str, Optional[str]]:
    """Map each mode in :data:`ROLE_MODES` to ``None`` (active) or a structural no-op reason."""
    cfg = model.cfg
    reasons: Dict[str, Optional[str]] = {mode: None for mode in ROLE_MODES}

    # Check if the model's realized frames are structurally the identity everywhere.
    id_reason = frames_identity_reason(cfg, _model_n_gen(model), positional=True)
    if id_reason is not None:
        for mode in ROLE_MODES:
            if mode != "full":
                reasons[mode] = id_reason
        return reasons

    # F1: input embedding / encoding channel
    if getattr(cfg, "encode_mode", "per_token") != "per_token":
        reasons["F1_embed"] = (
            f"encode_mode={getattr(cfg, 'encode_mode', None)!r}: input embedding is not a "
            "local-coordinate per_token table"
        )

    # F2: attention routing covariance & covariance transport
    ops = _model_operators(model)
    if not ops:
        reasons["F2_attention"] = "model has no relational attention operators"
    elif all(bool(getattr(op, "frame_diagonal", False)) for op in ops):
        reasons["F2_attention"] = (
            f"family={getattr(cfg, 'family', None)!r}: stored variances already live in reference "
            "coordinates and attention reads diag(c_i) through the identity frame"
        )
    elif all(
        getattr(op, "predictive_readout", "kernel") == "kernel"
        and getattr(op, "routing", "gaussian_kl") == "mean_distance"
        and getattr(op, "predictive_covariance", "passthrough") == "passthrough"
        for op in ops
    ):
        reasons["F2_attention"] = (
            "relational_routing='mean_distance' with predictive_covariance='passthrough': "
            "attention routing and readout are covariance-blind and frame-free in reference coordinates"
        )

    # F3: block norm + block MLP conjugation
    if getattr(cfg, "block_coordinates", "local") == "reference":
        reasons["F3_mlp"] = (
            "block_coordinates='reference': block norm and MLP already act in reference coordinates "
            "(mu -> U_i Phi(U_i^{-1} mu))"
        )
    elif not _norm_is_local_non_covariant(model) and not _mlp_is_local_non_covariant(model):
        reasons["F3_mlp"] = (
            "no local-coordinate non-covariant block norm or block MLP is enabled "
            f"(norm_type_block={getattr(cfg, 'norm_type_block', None)!r}, "
            f"use_block_mlp={getattr(cfg, 'use_block_mlp', False)!r}, "
            f"block_mlp_mode={getattr(cfg, 'block_mlp_mode', None)!r})"
        )

    # F4: decoder / readout channel
    if getattr(cfg, "decode_coordinates", "local") == "reference":
        reasons["F4_decode"] = (
            "decode_coordinates='reference': decoder already reads reference moments "
            "(xi_i = U_i^{-1} mu_i, C_i = U_i^{-1} Sigma_i U_i^{-T})"
        )

    return reasons


# Bumped when a saved report's meaning changes; reports without it predate the not-applicable guards.
INTERVENTION_SCHEMA: int = 2


def inapplicable_reasons(model: nn.Module) -> Dict[str, Optional[str]]:
    r"""Map each mode in :data:`ROLE_MODES` to ``None`` (defined) or why its ablation is undefined here.

    A channel ablation :math:`U_i \to I` presupposes the reference-coordinate normal form
    (``cor:normal_form``), which needs the stored inverse frame to invert the forward frame. ``group_affine``
    has that (:math:`B_i = A_i^{-1}`) but its explicit-pair route is not covered by the patches below, so F1-F4 are
    not run on it. The non-group parameterizations store :math:`(A_i, B_i)` with :math:`B_i A_i \ne I` (``vfe3/config.py``,
    ``frame_parameterization``), so F1-F4 are undefined there; F1, for one, would feed :math:`A_i\mu_p` and the
    model would read :math:`B_i A_i \mu_p \ne \mu_p`. ``all_frames_identity`` zeroes the frame tables to
    :math:`A_i = B_i = I` and stays defined. F3 runs a local block through the reference-coordinate route of
    ``vfe3.model.block``, which is defined only where the validator admits ``block_coordinates='reference'``
    for that block; on the ``canonical_frame`` route it conjugates a mean-only norm, which is defined only for
    ``norm_type_block`` ``'none'`` or ``'layernorm'``. A structural no-op (:func:`structural_noop_reasons`)
    takes precedence: its ablation is the identity map and is reported as such.
    """
    cfg = model.cfg
    reasons: Dict[str, Optional[str]] = {mode: None for mode in ROLE_MODES}
    parameterization = getattr(cfg, "frame_parameterization", "group_exp")
    if parameterization != "group_exp":
        if parameterization == "group_affine":
            why = ("frame_parameterization='group_affine' builds its frames by the explicit-pair route, which the "
                   "channel-wise U_i -> I ablations do not cover; all_frames_identity (A_i = B_i = I) is the "
                   "defined ablation")
        else:
            why = (f"frame_parameterization={parameterization!r} stores (A_i, B_i) with B_i A_i != I, so the "
                   "reference-coordinate normal form (cor:normal_form) does not exist and a channel-wise U_i -> I "
                   "ablation is undefined; all_frames_identity (A_i = B_i = I) is the defined ablation")
        for mode in ("F1_embed", "F2_attention", "F3_mlp", "F4_decode"):
            reasons[mode] = why
        return reasons
    if getattr(cfg, "block_coordinates", "local") != "reference":
        if _has_canonical_frame_mlp(model):
            norm_type = getattr(cfg, "norm_type_block", "none")
            if getattr(model, "block_norm", None) is not None and norm_type not in ("none", "layernorm"):
                reasons["F3_mlp"] = (
                    f"norm_type_block={norm_type!r} reads the covariance, and the canonical_frame route conjugates "
                    "a mean-only norm, which would pair the reference mean with the local covariance")
        else:
            try:
                dataclasses.replace(cfg, block_coordinates="reference")
            except ValueError as exc:
                reasons["F3_mlp"] = f"the block has no reference-coordinate route: {exc}"
    return reasons


def _model_metadata(model: nn.Module) -> Dict[str, Any]:
    cfg = model.cfg
    fields = (
        "gauge_group",
        "gauge_transport",
        "frame_parameterization",
        "family",
        "attention_mode",
        "predictive_readout",
        "predictive_covariance",
        "relational_routing",
        "block_coordinates",
        "norm_type_block",
        "use_block_mlp",
        "block_mlp_mode",
        "decode_coordinates",
        "decode_mode",
        "decode_covariance",
        "pos_phi",
        "rope_mode",
        "n_layers",
        "embed_dim",
        "n_heads",
        "vocab_size",
        "max_seq_len",
    )
    meta: Dict[str, Any] = {}
    for name in fields:
        if hasattr(cfg, name):
            val = getattr(cfg, name)
            meta[name] = val if isinstance(val, (str, int, float, bool)) or val is None else str(val)
    return meta


# ----------------------------------------------------------------------------------------------
# Channel-specific context installers
# ----------------------------------------------------------------------------------------------

def _install_f1_embed(
    stack: ExitStack,
    model: nn.Module,
    op_ids: set,
    record: Dict[str, Any],
) -> None:
    """Ablate ``U_i -> I`` in F1 (input embedding): ``mu^{(0)} -> U_i mu_{p,x_i}`` at stack entry."""
    from vfe3.model import model as model_module

    original_stack = model_module.vfe_stack
    record["intercepted_stack_calls"] = 0

    def patched_stack(
        belief: Any,
        mu_p: torch.Tensor,
        sigma_p: torch.Tensor,
        group: Any,
        stack_cfg: Any,
        **kwargs: Any,
    ) -> Any:
        op = kwargs.get("relational_operators")
        if op is None or id(op) not in op_ids:
            return original_stack(belief, mu_p, sigma_p, group, stack_cfg, **kwargs)
        frame: Optional[CanonicalFrameContext] = kwargs.get("relational_frame")
        if frame is not None:
            record["intercepted_stack_calls"] += 1
            bd = frame.block_diagonal
            mu_0 = frame_matvec(frame.forward, belief.mu, bd)
            mu_p = mu_0 if mu_p is belief.mu else frame_matvec(frame.forward, mu_p, bd)
            belief = belief._replace(mu=mu_0)
        return original_stack(belief, mu_p, sigma_p, group, stack_cfg, **kwargs)

    stack.enter_context(_patch_bindings([model_module], "vfe_stack", patched_stack))


def _install_f2_attention(
    stack: ExitStack,
    model: nn.Module,
    op_ids: set,
    record: Dict[str, Any],
) -> None:
    """Ablate ``U_i -> I`` in F2 (attention routing covariance and covariance transport)."""
    from vfe3.gradients import full_link, relational
    from vfe3.relational_scoring import _compute_dtype

    original_score = relational.relational_score
    record["intercepted_score_calls"] = 0
    record["intercepted_cov_calls"] = 0

    def patched_relational_score(
        mu: torch.Tensor,
        sigma: torch.Tensor,
        source_mu: torch.Tensor,
        source_sigma: torch.Tensor,
        frame: CanonicalFrameContext,
        operators: Any,
        capture: Optional[Dict[str, Any]] = None,
        *,
        row_invariant: bool = False,
        term_support: Optional[torch.Tensor] = None,
        routing_aux: Optional[Dict[str, torch.Tensor]] = None,
        query_tiles: Optional[Sequence[Tuple[int, int]]] = None,
        canonical_mean: Optional[torch.Tensor] = None,
    ) -> Any:
        if id(operators) not in op_ids or bool(getattr(operators, "frame_diagonal", False)):
            return original_score(
                mu, sigma, source_mu, source_sigma, frame, operators, capture,
                row_invariant=row_invariant, term_support=term_support,
                routing_aux=routing_aux, query_tiles=query_tiles,
                canonical_mean=canonical_mean,
            )
        record["intercepted_score_calls"] += 1
        maps = [S for pair in operators.comparison_runs() for S in pair]
        work = _compute_dtype(mu, sigma, source_mu, source_sigma, frame.inverse, *maps)
        public = _compute_dtype(mu, sigma, source_mu, source_sigma, *maps)
        with ieee_fp32_matmul():
            if canonical_mean is not None:
                xi = canonical_mean.to(work)
            else:
                xi = frame_matvec(frame.inverse, mu.to(work), frame.block_diagonal)
            source_xi = (
                xi if source_mu is mu
                else frame_matvec(frame.inverse, source_mu.to(work), frame.block_diagonal)
            )
        C = sigma.to(work)
        source_C = C if source_sigma is sigma else source_sigma.to(work)
        id_frame = _identity_frame_with_dtype(frame, work)
        score = original_score(
            xi, C, source_xi, source_C, id_frame, operators, capture,
            row_invariant=row_invariant,
            term_support=term_support,
            routing_aux=routing_aux,
            query_tiles=query_tiles,
            canonical_mean=None,
        )
        if routing_aux is not None and isinstance(routing_aux.get("key_log_volume"), torch.Tensor):
            routing_aux["key_log_volume"] = routing_aux["key_log_volume"].to(public)
        if capture is not None:
            for key in ("projected_covariance_pre", "projected_key_covariance_pre"):
                if isinstance(capture.get(key), torch.Tensor):
                    capture[key] = capture[key].to(public)
        if isinstance(score, list):
            return [tile.to(public) for tile in score]
        return score.to(public)

    stack.enter_context(
        _patch_bindings([relational, full_link], "relational_score", patched_relational_score)
    )

    # Also keep predictive covariance updates frame-free under moment_matched / spread_corrected.
    for op in _model_operators(model):
        if bool(getattr(op, "frame_diagonal", False)):
            continue
        if getattr(op, "predictive_readout", "kernel") == "minimal_agent":
            orig_ma = op.minimal_agent_update

            def _make_ma_wrapper(bound_ma: Callable[..., Any]) -> Callable[..., Any]:
                def wrapped_ma(
                    mu: torch.Tensor,
                    sigma: torch.Tensor,
                    frame: CanonicalFrameContext,
                    *args: Any,
                    **kwargs: Any,
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
                    record["intercepted_cov_calls"] += 1
                    bd = frame.block_diagonal
                    xi = frame_matvec(frame.inverse, mu, bd)
                    id_frame = identity_frame(frame)
                    mean_ref, sigma_plus = bound_ma(xi, sigma, id_frame, *args, **kwargs)
                    return frame_matvec(frame.forward, mean_ref, bd), sigma_plus

                return wrapped_ma

            stack.enter_context(_instance_override(op, "minimal_agent_update", _make_ma_wrapper(orig_ma)))
            continue

        if getattr(op, "predictive_covariance", "passthrough") != "passthrough":
            orig_cov = op.predictive_covariance_update

            def _make_cov_wrapper(bound_cov: Callable[..., Any]) -> Callable[..., Any]:
                def wrapped_cov(
                    mu: torch.Tensor,
                    sigma: torch.Tensor,
                    beta: torch.Tensor,
                    frame: CanonicalFrameContext,
                    *args: Any,
                    **kwargs: Any,
                ) -> torch.Tensor:
                    record["intercepted_cov_calls"] += 1
                    xi = frame_matvec(frame.inverse, mu, frame.block_diagonal)
                    id_frame = identity_frame(frame)
                    return bound_cov(xi, sigma, beta, id_frame, *args, **kwargs)

                return wrapped_cov

            stack.enter_context(
                _instance_override(op, "predictive_covariance_update", _make_cov_wrapper(orig_cov))
            )


def _install_f3_mlp(
    stack: ExitStack,
    model: nn.Module,
    op_ids: set,
    record: Dict[str, Any],
) -> None:
    """Ablate ``U_i -> I`` in F3 (block norm + block MLP conjugation)."""
    record["intercepted_block_calls"] = 0

    if _has_canonical_frame_mlp(model):
        # CanonicalFrameBlockMLP already conjugates itself by block_mlp_frame; conjugate only the local norm.
        from vfe3.model import model as model_module

        original_stack = model_module.vfe_stack

        def patched_stack(
            belief: Any,
            mu_p: torch.Tensor,
            sigma_p: torch.Tensor,
            group: Any,
            stack_cfg: Any,
            **kwargs: Any,
        ) -> Any:
            op = kwargs.get("relational_operators")
            if op is None or id(op) not in op_ids:
                return original_stack(belief, mu_p, sigma_p, group, stack_cfg, **kwargs)
            frame = kwargs.get("relational_frame")
            if frame is not None and kwargs.get("block_norm") is not None and _norm_is_local_non_covariant(model):
                record["intercepted_block_calls"] += 1
                kwargs["block_norm"] = _ConjugatedNorm(kwargs["block_norm"], frame)
            return original_stack(belief, mu_p, sigma_p, group, stack_cfg, **kwargs)

        stack.enter_context(_patch_bindings([model_module], "vfe_stack", patched_stack))
        return

    # Route block norm + block MLP directly through block.py's exact _reference_coordinate_block.
    from vfe3.model import stack as stack_module

    original_block = stack_module.vfe_block
    ref_cfg_proxy = _RefBlockCfgProxy(model.cfg)

    def patched_block(
        belief: Any,
        mu_p: torch.Tensor,
        sigma_p: torch.Tensor,
        group: Any,
        block_cfg: Any,
        **kwargs: Any,
    ) -> Any:
        op = kwargs.get("relational_operators")
        if op is None or id(op) not in op_ids:
            return original_block(belief, mu_p, sigma_p, group, block_cfg, **kwargs)
        record["intercepted_block_calls"] += 1
        return original_block(belief, mu_p, sigma_p, group, ref_cfg_proxy, **kwargs)

    stack.enter_context(_patch_bindings([stack_module], "vfe_block", patched_block))


def _install_f4_decode(
    stack: ExitStack,
    model: nn.Module,
    op_ids: set,
    record: Dict[str, Any],
) -> None:
    """Ablate ``U_i -> I`` in F4 (final readout / decode)."""
    cfg = model.cfg
    pb = model.prior_bank
    decode_mode = getattr(cfg, "decode_mode", "linear")
    record["decode_mode"] = decode_mode

    if decode_mode in _REFERENCE_DECODE_MODES:
        # Native reference-coordinate decode seam: handles linear, diagonal_chunked, and full_chunked
        # across both fused chunked CE (evaluate / forward with targets) and dense logits (forward_beliefs /
        # scored_target_nll), including decode_rows and decode_last slicing.
        stack.enter_context(_instance_override(model, "_decoder_reads_frame", lambda: True))
        stack.enter_context(_attr_override(pb, "decode_coordinates", "reference"))
        if (
            decode_mode != "linear"
            and getattr(cfg, "decode_covariance", "belief") == "constant"
            and not bool(getattr(pb, "frame_diagonal", False))
        ):
            # Under decode_covariance='constant' in local coordinates, sigma_q is already the frame-free
            # constant sigma_init * I; pull back only mu_q so constant variances are not distorted by U^{-1}.
            orig_ref_query = pb._reference_query

            def constant_cov_ref_query(
                mu_q: torch.Tensor,
                sigma_q: Optional[torch.Tensor],
                canonical_frame: Optional[CanonicalFrameContext],
            ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
                xi, _ = orig_ref_query(mu_q, None, canonical_frame)
                return xi, sigma_q

            stack.enter_context(_instance_override(pb, "_reference_query", constant_cov_ref_query))
        return

    # Fallback for non-reference decode modes (e.g. expected_likelihood_chunked): capture the realized
    # frame from vfe_stack and pull (mu_q, sigma_q) into reference coordinates right before decode.
    from vfe3.model import model as model_module
    from vfe3.model.prior_bank import PriorBank

    state: Dict[str, Optional[CanonicalFrameContext]] = {"frame": None}
    original_stack = model_module.vfe_stack
    bound_decode_ctx = model._decode_belief_with_context
    original_el_ce = PriorBank.decode_ce_expected_likelihood_chunked

    def capture_stack(
        belief: Any,
        mu_p: torch.Tensor,
        sigma_p: torch.Tensor,
        group: Any,
        stack_cfg: Any,
        **kwargs: Any,
    ) -> Any:
        op = kwargs.get("relational_operators")
        if op is not None and id(op) in op_ids:
            state["frame"] = kwargs.get("relational_frame")
        return original_stack(belief, mu_p, sigma_p, group, stack_cfg, **kwargs)

    def pull_moments(
        mu_q: torch.Tensor,
        sigma_q: torch.Tensor,
        frame: CanonicalFrameContext,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xi = frame_matvec(frame.inverse, mu_q, frame.block_diagonal)
        if getattr(cfg, "decode_covariance", "belief") == "constant" or bool(getattr(pb, "frame_diagonal", False)):
            return xi, sigma_q
        return xi, reference_variances(mu_q, sigma_q, frame)

    def patched_decode_ctx(mu_q: torch.Tensor, sigma_q: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        frame = state["frame"]
        if frame is not None:
            mu_q, sigma_q = pull_moments(mu_q, sigma_q, frame)
        return bound_decode_ctx(mu_q, sigma_q, **kwargs)

    def patched_el_ce(self_pb: PriorBank, mu_q: torch.Tensor, sigma_q: torch.Tensor, targets: torch.Tensor, **kwargs: Any) -> Any:
        frame = state["frame"]
        if self_pb is pb and frame is not None:
            mu_q, sigma_q = pull_moments(mu_q, sigma_q, frame)
        return original_el_ce(self_pb, mu_q, sigma_q, targets, **kwargs)

    stack.enter_context(_patch_bindings([model_module], "vfe_stack", capture_stack))
    stack.enter_context(_instance_override(model, "_decode_belief_with_context", patched_decode_ctx))
    stack.enter_context(_patch_bindings([PriorBank], "decode_ce_expected_likelihood_chunked", patched_el_ce))
    stack.callback(state.__setitem__, "frame", None)


def _install_all_frames_identity(
    stack: ExitStack,
    model: nn.Module,
    record: Dict[str, Any],
) -> None:
    """Ablate ``U_i -> I`` in all four channels simultaneously via zero-stride views & overrides."""
    cfg = model.cfg
    pb = model.prior_bank
    zeroed: List[str] = []

    # Under encode_mode='per_token_additive', phi_embed is an additive mean code and phi is already 0.
    if getattr(cfg, "encode_mode", "per_token") != "per_token_additive":
        for attr in ("phi_embed", "phi_inv_embed"):
            table = getattr(pb, attr, None)
            if isinstance(table, torch.Tensor):
                stack.enter_context(_swap_parameter_data(table, _zeros_view(table)))
                zeroed.append(f"prior_bank.{attr}")

    pos_table = getattr(model, "pos_phi_free", None)
    if isinstance(pos_table, torch.Tensor):
        stack.enter_context(_swap_parameter_data(pos_table, _zeros_view(pos_table)))
        zeroed.append("pos_phi_free")
    elif getattr(cfg, "pos_phi", "none") != "none":
        bound_right = model._pos_phi_right

        def zero_right(phi: torch.Tensor) -> Optional[torch.Tensor]:
            coords = bound_right(phi)
            return None if coords is None else torch.zeros_like(coords)

        stack.enter_context(_instance_override(model, "_pos_phi_right", zero_right))
        zeroed.append(f"pos_phi={cfg.pos_phi!r}")

    if getattr(cfg, "rope_mode", "none") in _FRAME_ROPE_MODES:
        stack.enter_context(_instance_override(model, "_rope_rotation", lambda n, device: None))
        zeroed.append(f"rope_mode={cfg.rope_mode!r}")

    record["zeroed"] = zeroed


# ----------------------------------------------------------------------------------------------
# Public context manager
# ----------------------------------------------------------------------------------------------

@contextmanager
def role_frame_intervention(model: nn.Module, mode: str) -> Iterator[Dict[str, Any]]:
    """Temporarily ablate realized frames :math:`U_i \\to I` in one channel of Theorem 12.

    Parameters
    ----------
    model:
        A :class:`~vfe3.model.model.VFEModel` instance.
    mode:
        One of :data:`ROLE_MODES`: ``"full"``, ``"F1_embed"``, ``"F2_attention"``, ``"F3_mlp"``,
        ``"F4_decode"``, or ``"all_frames_identity"``.

    Yields
    ------
    dict
        Metadata and call-count record for the active intervention. Every modification is undone
        in a ``finally:`` block, even if an exception is raised inside the ``with`` block.
    """
    if mode not in ROLE_MODES:
        raise ValueError(f"mode must be one of {ROLE_MODES}, got {mode!r}")

    noop_reason = structural_noop_reasons(model)[mode]
    if noop_reason is None:
        na_reason = inapplicable_reasons(model)[mode]
        if na_reason is not None:
            from vfe3.posthoc.interventions import NotApplicable

            raise NotApplicable(f"{mode}: {na_reason}")
    record: Dict[str, Any] = {
        "mode": mode,
        "structural_noop": noop_reason is not None,
        "noop_reason": noop_reason,
    }
    if mode == "full" or noop_reason is not None:
        yield record
        return

    op_ids = {id(op) for op in _model_operators(model)}
    with ExitStack() as stack:
        if mode == "F1_embed":
            _install_f1_embed(stack, model, op_ids, record)
        elif mode == "F2_attention":
            _install_f2_attention(stack, model, op_ids, record)
        elif mode == "F3_mlp":
            _install_f3_mlp(stack, model, op_ids, record)
        elif mode == "F4_decode":
            _install_f4_decode(stack, model, op_ids, record)
        elif mode == "all_frames_identity":
            _install_all_frames_identity(stack, model, record)
        yield record


# ----------------------------------------------------------------------------------------------
# Evaluation & checkpoint / shared-protocol entrypoints
# ----------------------------------------------------------------------------------------------

def evaluate_frame_interventions(
    model: nn.Module,
    val_loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    device: Optional[Union[str, torch.device]] = None,
    modes: Sequence[str] = ROLE_MODES,
    *,
    max_batches: Optional[int] = None,
    tokens_per_char: Optional[float] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Evaluate ``model`` across ``modes`` using exact fp64 token-weighted :func:`vfe3.train.evaluate`.

    Returns a JSON-serializable report containing per-mode ``ce``, ``ppl``, ``delta_ce_vs_full``,
    ``delta_ppl_vs_full``, target counts, structural no-op annotations, and model metadata.
    """
    from vfe3.posthoc.evaluate import resolve_device
    from vfe3.train import evaluate as train_evaluate

    requested = tuple(modes)
    if not requested:
        raise ValueError("modes must be a nonempty sequence drawn from ROLE_MODES")
    unknown = [m for m in requested if m not in ROLE_MODES]
    if unknown:
        raise ValueError(f"unknown modes {unknown}; expected subset of {ROLE_MODES}")

    resolved_device = (
        next(model.parameters()).device if device is None
        else resolve_device(device) if isinstance(device, str)
        else device
    )

    # If the caller supplied a single-use iterator/generator, materialize once so every mode sees
    # the exact same batches; a DataLoader or Sequence is iterated directly without extra RAM.
    loader: Any = val_loader
    if iter(val_loader) is val_loader:
        loader = list(val_loader)

    noops = structural_noop_reasons(model)
    inapplicable = {m: r for m, r in inapplicable_reasons(model).items() if r is not None and noops[m] is None}
    results_by_mode: Dict[str, Dict[str, Any]] = {}
    was_training = model.training
    model.eval()
    try:
        for mode in requested:
            if mode in inapplicable:
                # Undefined ablation: recorded, not evaluated, and no delta is reported.
                results_by_mode[mode] = {
                    "ce": None, "ppl": None, "bits_per_token": None, "bpc": None,
                    "scored_targets": None, "expected_targets": None, "excluded_targets": None,
                    "structural_noop": False, "noop_reason": None,
                    "not_applicable": True, "not_applicable_reason": inapplicable[mode], "seconds": 0.0,
                }
                if log is not None:
                    log(f"[f1-f4] {mode:<20} not applicable: {inapplicable[mode]}")
                continue
            t0 = time.perf_counter()
            with (
                torch.random.fork_rng(devices=[resolved_device] if resolved_device.type == "cuda" else []),
                batched_cpu_lu_guard(),
                role_frame_intervention(model, mode) as rec,
            ):
                metrics = train_evaluate(
                    model,
                    loader,
                    max_batches=max_batches,
                    tokens_per_char=tokens_per_char,
                    device=resolved_device,
                )
            elapsed = time.perf_counter() - t0
            entry: Dict[str, Any] = {
                "ce": float(metrics["ce"]),
                "ppl": float(metrics["ppl"]),
                "bits_per_token": float(metrics["bits_per_token"]),
                "bpc": (None if metrics.get("bpc") is None else float(metrics["bpc"])),
                "scored_targets": int(metrics["scored_targets"]),
                "expected_targets": int(metrics["expected_targets"]),
                "excluded_targets": int(metrics["excluded_targets"]),
                "structural_noop": bool(rec["structural_noop"]),
                "noop_reason": rec["noop_reason"],
                "not_applicable": False,
                "not_applicable_reason": None,
                "seconds": float(elapsed),
            }
            results_by_mode[mode] = entry
            if log is not None:
                tag = " [structural no-op]" if entry["structural_noop"] else ""
                log(f"[f1-f4] {mode:<20} CE={entry['ce']:.6f} | PPL={entry['ppl']:.3f} ({elapsed:.2f}s){tag}")
    finally:
        if was_training:
            model.train()

    full_ce: Optional[float] = results_by_mode["full"]["ce"] if "full" in results_by_mode else None
    full_ppl: Optional[float] = results_by_mode["full"]["ppl"] if "full" in results_by_mode else None
    for mode, entry in results_by_mode.items():
        if full_ce is None or entry["ce"] is None:
            entry["delta_ce_vs_full"] = None
            entry["delta_ppl_vs_full"] = None
        elif mode == "full":
            entry["delta_ce_vs_full"] = 0.0
            entry["delta_ppl_vs_full"] = 0.0
        else:
            entry["delta_ce_vs_full"] = float(entry["ce"] - full_ce)
            entry["delta_ppl_vs_full"] = float(entry["ppl"] - full_ppl) if full_ppl is not None else None

    return {
        "modes": results_by_mode,
        "full_ce": full_ce,
        "full_ppl": full_ppl,
        "structural_noops": {m: r for m, r in noops.items() if r is not None},
        "not_applicable": inapplicable,
        "intervention_schema": INTERVENTION_SCHEMA,
        "model_metadata": _model_metadata(model),
        "device": str(resolved_device),
        "max_batches": max_batches,
    }


def _resolve_checkpoint_name(run_dir: Path, checkpoint: Optional[str]) -> str:
    """Select an explicit checkpoint or prefer ``best_model.pt`` then ``final_model.pt``."""
    if checkpoint is not None:
        path = run_dir / checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return checkpoint
    for candidate in ("best_model.pt", "final_model.pt"):
        if (run_dir / candidate).is_file():
            return candidate
    raise FileNotFoundError(f"neither best_model.pt nor final_model.pt exists in {run_dir}")


def run_checkpoint_f1_f4(
    run_dir: Union[str, Path],
    split: str = "validation",
    max_seq_len: Optional[int] = None,
    eval_stride: Optional[int] = None,
    device: str = "cuda",
    *,
    checkpoint: Optional[str] = None,
    modes: Sequence[str] = ROLE_MODES,
    precision: str = "run",
    batch_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    max_batches: Optional[int] = None,
    out_path: Optional[Union[str, Path]] = None,
    save: bool = True,
    allow_stream_mismatch: bool = False,
    drop_unknown_config_fields: bool = True,
    cache_dir: Optional[Union[str, Path]] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Load a trained checkpoint from ``run_dir``, run F1-F4 interventions, and optionally save JSON.

    Supports both current checkpoints (``config_from_serialized``) and legacy checkpoints with
    retired config fields (``drop_unknown_config_fields=True``) via :mod:`vfe3.posthoc.streams`
    and :mod:`vfe3.posthoc.evaluate`. Cached token streams are loaded strictly from cache (never
    synthesized).
    """
    from vfe3.posthoc import evaluate as ev
    from vfe3.posthoc import streams as st
    from vfe3.protocol_rescore import check_protocol, protocol_context

    if split not in ("validation", "test"):
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")

    run_path = Path(run_dir)
    ckpt_name = _resolve_checkpoint_name(run_path, checkpoint)
    info = st.load_run_info(
        run_path, ckpt_name, drop_unknown_config_fields=drop_unknown_config_fields
    )
    trained_N = int(info.seq_len)
    trained_s = int(info.eval_stride)
    N = trained_N if max_seq_len is None else int(max_seq_len)
    s = trained_s if eval_stride is None else int(eval_stride)
    check_protocol(N, s)
    if N > trained_N and getattr(info.cfg, "pos_phi", "none") == "learned":
        raise ValueError(
            f"{run_path.name}: max_seq_len {N} exceeds the {trained_N} positions of its learned "
            "positional frame table"
        )

    started = time.perf_counter()
    resolved_device = ev.resolve_device(device)
    loaded = ev.load_model(
        run_path,
        ckpt_name,
        device=resolved_device,
        precision=precision,
        drop_unknown_config_fields=drop_unknown_config_fields,
    )
    try:
        bs = int(batch_size or info.cfg.batch_size)
        resolved_cache = Path(cache_dir) if cache_dir is not None else None
        tokens, stream_record = st.resolve_stream(
            info, split, cache_dir=resolved_cache, allow_mismatch=allow_stream_mismatch
        )
        dataset = st.eval_windows(tokens, N, s)
        indices = st.evenly_spaced(len(dataset), max_windows)
        idx_list = [int(i) for i in indices]
        subset = dataset if idx_list == list(range(len(dataset))) else Subset(dataset, idx_list)
        loader = DataLoader(subset, batch_size=bs, shuffle=False, drop_last=False)

        report = evaluate_frame_interventions(
            loaded.model,
            loader,
            device=resolved_device,
            modes=modes,
            max_batches=max_batches,
            log=log,
        )
    finally:
        del loaded
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

    report.update(
        {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_dir": str(run_path),
            "run": run_path.name,
            "checkpoint": ckpt_name,
            "split": split,
            "precision": precision,
            "batch_size": bs,
            "protocol": {
                "seq_len": N,
                "eval_stride": s,
                **protocol_context(N, s),
                "max_windows": max_windows,
                "n_windows": len(dataset),
                "n_scored_windows": int(indices.size),
            },
            "trained_protocol": {"seq_len": trained_N, "eval_stride": trained_s},
            "stream": {
                key: stream_record.get(key)
                for key in (
                    "dataset",
                    "format",
                    "status",
                    "file_sha256",
                    "content_sha256",
                    "n_tokens",
                    "tokenizer_provenance_status",
                )
            },
            "dropped_config_fields": dict(info.dropped_config_fields),
            "seconds": float(time.perf_counter() - started),
        }
    )

    if save:
        dest = Path(out_path) if out_path is not None else (run_path / f"frame_interventions_{split}.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_json(dest, report)
        report["out_path"] = str(dest)
        if log is not None:
            log(f"[f1-f4] wrote {dest}")

    return report


def run_shared_protocol_rescore(
    run_dirs: Sequence[Union[str, Path, Tuple[Union[str, Path], str]]],
    max_seq_len: int = 256,
    eval_stride: int = 64,
    split: Union[str, Sequence[str]] = "test",
    device: str = "cuda",
    *,
    checkpoint: Optional[str] = None,
    out_path: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
    precision: str = "run",
    batch_size: Optional[int] = None,
    max_windows: Optional[int] = None,
    allow_stream_mismatch: bool = False,
    drop_unknown_config_fields: bool = True,
    cache_dir: Optional[Union[str, Path]] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Re-score multiple checkpoints under one shared ``(max_seq_len, eval_stride)`` protocol.

    Wraps :func:`vfe3.protocol_rescore.run_protocol_rescore`. Each entry in ``run_dirs`` may be a
    bare run directory path (auto-selecting ``best_model.pt`` if present, else ``final_model.pt``,
    or the explicit ``checkpoint`` keyword) or a ``(run_dir, checkpoint_name)`` pair.
    """
    from vfe3.protocol_rescore import (
        ProtocolRescoreOptions,
        comparison_table,
        run_protocol_rescore,
    )

    if not run_dirs:
        raise ValueError("run_dirs must be a nonempty sequence of run directories")

    entries: List[Tuple[str, str]] = []
    for item in run_dirs:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"tuple entry must be (run_dir, checkpoint), got {item!r}")
            rdir, ckpt = Path(item[0]), str(item[1])
            _resolve_checkpoint_name(rdir, ckpt)
            entries.append((str(rdir), ckpt))
        else:
            rdir = Path(item)
            ckpt = _resolve_checkpoint_name(rdir, checkpoint)
            entries.append((str(rdir), ckpt))

    splits: Tuple[str, ...] = (split,) if isinstance(split, str) else tuple(split)
    if out_path is None:
        first_parent = Path(entries[0][0]).parent
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dest = first_parent / "protocol_rescores" / f"shared_rescore_N{int(max_seq_len)}_s{int(eval_stride)}_{stamp}.json"
    else:
        dest = Path(out_path)
        if dest.exists():
            if overwrite:
                dest.unlink()
            else:
                raise FileExistsError(f"{dest} exists; pass overwrite=True or choose a new out_path")

    options = ProtocolRescoreOptions(
        entries=tuple(entries),
        seq_len=int(max_seq_len),
        eval_stride=int(eval_stride),
        splits=splits,
        device=device,
        precision=precision,
        batch_size=batch_size,
        max_windows=max_windows,
        allow_stream_mismatch=allow_stream_mismatch,
        drop_unknown_config_fields=drop_unknown_config_fields,
        cache_dir=(None if cache_dir is None else str(cache_dir)),
    )
    report = run_protocol_rescore(dest, options=options, log=log)
    report["comparison_table"] = comparison_table(report)
    return report
