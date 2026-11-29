"""Shared type contracts for mutable runtime dictionaries."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Tuple, TypedDict

try:                                            # PEP 655 (Python 3.11); torch depends on typing_extensions
    from typing import NotRequired
except ImportError:                             # pragma: no cover - Python 3.10
    from typing_extensions import NotRequired

import torch

from vfe3.belief import BeliefState


# Raise-only on-device verdicts waiting for the next mandatory host read; None outside a deferral scope.
_DEFERRED_CHECKS: Optional[List[Tuple[torch.Tensor, Callable[[List[bool]], None]]]] = None


def add_exception_note(exc: BaseException, note: str) -> None:
    r"""Attach ``note`` to ``exc`` through PEP 678 ``add_note`` (Python 3.11), or ``__notes__`` on 3.10."""
    add_note = getattr(exc, "add_note", None)
    if callable(add_note):
        add_note(note)
        return
    notes = getattr(exc, "__notes__", None)
    if not isinstance(notes, list):
        notes = []
        try:
            exc.__notes__ = notes
        except (AttributeError, TypeError):     # pragma: no cover - exceptions without a __dict__
            return
    notes.append(note)


@contextmanager
def deferred_host_checks() -> Iterator[None]:
    r"""Defer raise-only device verdicts to the next mandatory host read inside this scope.

    A check registered through :func:`host_check` whose verdict can only raise (it selects no
    computation) is queued instead of synchronizing. :func:`host_read` (the per-layer recovery
    decision of the projected scorer or the minimal-agent readout) resolves every queued verdict in its
    own transfer, in registration order and before its own values, so each check raises its original
    exception before any later
    check or computation reads its result. Whatever is still queued at a normal scope exit is resolved
    there in one transfer, so the scope must close before anything consumes the scoped computation
    (``train_step`` closes it after the forward and before ``backward``). An exception leaving the
    scope discards the queue. Nested scopes join the outer one; outside any scope checks run at once.
    """
    global _DEFERRED_CHECKS
    if _DEFERRED_CHECKS is not None:
        yield
        return
    _DEFERRED_CHECKS = []
    try:
        yield
        host_read(None)
    finally:
        _DEFERRED_CHECKS = None


def _registering_layer() -> Optional[int]:
    r"""The ``layer_index`` local of the nearest calling frame that has one (the stack's layer loop), or None.

    Read from the interpreter frames at registration (no device work), so a deferred verdict that raises later can
    still name the layer that queued it (audit 2026-10-17 item 4). Best effort: a caller without such a local gives
    None.
    """
    frame = sys._getframe(2)
    while frame is not None:
        value = frame.f_locals.get("layer_index") if "layer_index" in frame.f_code.co_varnames else None
        if type(value) is int:
            return value
        frame = frame.f_back
    return None


def _with_failure_detail(
    verdict: Callable[[List[bool]], None],
    detail:  Callable[[], str],
    layer:   Optional[int],
) -> Callable[[List[bool]], None]:
    r"""``verdict`` that, when it raises, adds ``detail()`` (and the registering layer) to the exception as a note."""
    def checked(host: List[bool]) -> None:
        try:
            verdict(host)
        except Exception as exc:
            try:
                text = detail()
            except Exception as detail_exc:                     # noqa: BLE001 - never mask the verdict
                text = f"failure detail unavailable ({type(detail_exc).__name__}: {detail_exc})"
            add_exception_note(exc, (f"registered at layer {layer}: " if layer is not None else "") + text)
            raise
    return checked


def describe_offending_entries(
    values:   torch.Tensor,                  # (..., H, N, r) variances, or (..., H, N, r, r) covariances
    *,
    label:    str,
    positive: bool = True,                   # also count entries <= 0 (diagonal variances)
    axes:     Tuple[str, ...] = ("batch", "head", "token", "coordinate"),
) -> str:
    r"""Count, minimum and first location of the non-finite (and, with ``positive``, non-positive) entries.

    Host reads, so only for a failure path (the ``detail`` of :func:`host_check`). The location names the trailing
    axes of ``values`` by ``axes``; further leading axes are called ``dim``.
    """
    with torch.no_grad():
        data = values.detach()
        bad = ~torch.isfinite(data)
        if positive:
            bad = bad | (data <= 0)
        count = int(bad.sum())
        finite = data[torch.isfinite(data)]
        minimum = float(finite.min()) if finite.numel() else float("nan")
        where = "none"
        if count:
            index = [int(i) for i in torch.nonzero(bad, as_tuple=False)[0].tolist()]
            names = (["dim"] * (len(index) - len(axes)) + list(axes) if len(index) >= len(axes)
                     else list(axes)[len(axes) - len(index):])
            where = ", ".join(f"{name} {position}" for name, position in zip(names, index))
            first = float(data.reshape(-1)[int(torch.nonzero(bad.reshape(-1), as_tuple=False)[0])])
            where += f" (value {first:.6g})"
    return (f"{label}: {count} offending entr{'y' if count == 1 else 'ies'} of {data.numel()} "
            f"({'non-finite or non-positive' if positive else 'non-finite'}), finite minimum {minimum:.6g}, "
            f"first at {where}")


def host_check(
    flags:   torch.Tensor,
    verdict: Callable[[List[bool]], None],
    detail:  Optional[Callable[[], str]] = None,
) -> None:
    r"""Run ``verdict(flags.tolist())`` now, or queue it inside :func:`deferred_host_checks`.

    ``flags`` is a 1-D boolean tensor and ``verdict`` may only raise; a check whose result selects
    later computation must read its flags itself. ``detail`` (optional) is called only when the verdict raises; its
    text, with the ``layer_index`` of the registering stack frame when there is one, is added to the exception as a
    note, so a deferred failure still names where it happened. The success path does no added device work.
    """
    if detail is not None:
        verdict = _with_failure_detail(verdict, detail, _registering_layer())
    if _DEFERRED_CHECKS is None:
        verdict(flags.tolist())
        return
    _DEFERRED_CHECKS.append((flags, verdict))


def host_read(values: Optional[torch.Tensor]) -> Optional[list]:
    r"""``values.tolist()`` (a 1-D boolean tensor) in one transfer that also resolves every queued check.

    Queued :func:`host_check` verdicts run first, in registration order, so a deferred check raises
    before the caller acts on its own values. Queued flags on another device take their own transfer.
    """
    pending = _DEFERRED_CHECKS[:] if _DEFERRED_CHECKS else []
    if not pending:
        return None if values is None else values.tolist()
    _DEFERRED_CHECKS.clear()
    device = pending[0][0].device if values is None else values.device
    joined = [flags for flags, _ in pending if flags.device == device]
    host = torch.cat([*joined, *(() if values is None else (values,))]).tolist()
    offset = 0
    for flags, verdict in pending:
        if flags.device == device:
            verdict(host[offset:offset + flags.numel()])
            offset += flags.numel()
        else:
            verdict(flags.tolist())
    return None if values is None else host[offset:]


# Attribute naming the unique-row source of a gathered frame pair (see mark_gathered_frame_pair).
_GATHER_SOURCE = "_vfe3_frame_gather_source"


class _FrameFlagTypeError(TypeError, ValueError):
    """A non-bool frame-layout flag: a ``TypeError`` that ``ValueError`` callers still catch, as the configuration's
    type errors are (audit 2026-10-31 A325)."""


def mark_gathered_frame_pair(
    forward:        torch.Tensor,  # (n, H, d, d) occurrence rows, (U, H, d, d) gathered by a row index
    inverse:        torch.Tensor,  # (n, H, d, d)
    unique_forward: torch.Tensor,  # (U, H, d, d) every unique row, each gathered at least once
    unique_inverse: torch.Tensor,  # (U, H, d, d)
) -> None:
    r"""Record that a producer built ``(forward, inverse)`` by gathering rows of a unique pair.

    The producer certifies that every occurrence row is a bitwise copy of a unique row and that every
    unique row occurs, so every maximum and every finiteness verdict of the
    :class:`CanonicalFrameContext` residual check is the same over the unique rows as over the
    occurrences. The record holds only for these exact tensor objects at their current version, on both
    sides of the substitution: any view, slice, product or in-place write of an occurrence tensor
    produces a tensor the context validates in full, and an in-place write of a unique tensor voids the
    record (audit 2026-10-31 A315).

    Inference tensors (created under ``torch.inference_mode()``) carry no version counter, so no record is
    kept for them and the context validates the occurrence pair in full (audit 2026-10-25 F05).
    """
    if any(t.is_inference() for t in (forward, inverse, unique_forward, unique_inverse)):
        return
    record = (unique_forward, unique_inverse, forward._version, inverse._version,
              unique_forward._version, unique_inverse._version)
    setattr(forward, _GATHER_SOURCE, record)
    setattr(inverse, _GATHER_SOURCE, record)


def _gathered_source(forward: torch.Tensor, inverse: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    r"""The unique-row pair recorded by :func:`mark_gathered_frame_pair`, if it still describes this pair."""
    record = getattr(forward, _GATHER_SOURCE, None)
    if record is None or getattr(inverse, _GATHER_SOURCE, None) is not record:
        return None
    (unique_forward, unique_inverse, forward_version, inverse_version,
     unique_forward_version, unique_inverse_version) = record
    if (forward._version != forward_version or inverse._version != inverse_version
            or unique_forward._version != unique_forward_version or unique_inverse._version != unique_inverse_version
            or unique_forward.shape[1:] != forward.shape[-3:] or unique_forward.dtype != forward.dtype
            or unique_inverse.shape != unique_forward.shape or unique_inverse.dtype != inverse.dtype):
        return None
    return unique_forward, unique_inverse


@dataclass(frozen=True)
class CanonicalFrameContext:
    """Realized vertex factors: (..., K, K), or (..., H, d, d) when block_diagonal."""

    forward:                torch.Tensor
    inverse:                torch.Tensor
    block_diagonal:         bool = False
    require_mutual_inverse: bool = True

    @torch.no_grad()
    def __post_init__(self) -> None:
        if type(self.block_diagonal) is not bool:
            raise _FrameFlagTypeError(
                f"canonical block_diagonal must be a bool, got {type(self.block_diagonal).__name__}")
        if type(self.require_mutual_inverse) is not bool:
            raise _FrameFlagTypeError(
                "canonical require_mutual_inverse must be a bool, got "
                f"{type(self.require_mutual_inverse).__name__}")
        if self.block_diagonal and (self.forward.dim() < 3 or self.forward.shape[-3] < 1):
            raise ValueError("compact canonical frames require a nonempty head axis")
        if self.forward.shape != self.inverse.shape:
            raise ValueError(
                "canonical forward and inverse factors must have identical shapes, got "
                f"{tuple(self.forward.shape)} and {tuple(self.inverse.shape)}")
        if self.forward.dim() < 2 or self.forward.shape[-2] != self.forward.shape[-1]:
            raise ValueError(
                "canonical frame factors must have square trailing matrix axes, got "
                f"{tuple(self.forward.shape)}")
        if self.forward.dtype != self.inverse.dtype:
            raise ValueError(
                "canonical forward and inverse factors must have the same dtype, got "
                f"{self.forward.dtype} and {self.inverse.dtype}")
        if self.forward.device != self.inverse.device:
            raise ValueError(
                "canonical forward and inverse factors must be on the same device, got "
                f"{self.forward.device} and {self.inverse.device}")
        if not self.forward.is_floating_point() or not self.inverse.is_floating_point():
            raise ValueError("canonical frame factors must use a floating-point dtype")
        # Meta tensors carry shape/dtype/device contracts but no materialized values. Let callers
        # reject a meta frame at their explicit device boundary instead of forcing Tensor.item()
        # while attempting a data-dependent finiteness/inverse check here.
        if self.forward.device.type == "meta":
            return
        # A pair its producer gathered from unique token rows (mark_gathered_frame_pair) is validated
        # on those rows: the residual and scale maxima and the product finiteness are the same values,
        # at the unique-token instead of the occurrence count (audit 2026-10-09 #41).
        source = _gathered_source(self.forward, self.inverse) if self.block_diagonal else None
        validated_forward, validated_inverse = (self.forward, self.inverse) if source is None else source
        if not self.require_mutual_inverse:
            # Non-group two-matrix affine pair (A_i, B_i): validate finiteness only, without enforcing B A = I.
            flags = torch.stack((
                torch.isfinite(validated_forward).all() & torch.isfinite(validated_inverse).all(),
            ))
            host_check(flags, self._nongroup_frame_verdict)
            return
        # Every verdict is computed on device and read back in ONE host transfer (audit 2026-10-07
        # F02/F60); the checks still fail closed in their original order with their original messages.
        validation_dtype = torch.float64
        validation_forward = validated_forward.to(dtype=validation_dtype)
        validation_inverse = validated_inverse.to(dtype=validation_dtype)
        block_dim = self.forward.shape[-1]
        dimension = block_dim * self.forward.shape[-3] if self.block_diagonal else block_dim
        identity = torch.eye(
            block_dim,
            dtype=validation_dtype,
            device=self.forward.device,
        )
        forward_inverse = validation_forward @ validation_inverse
        inverse_forward = validation_inverse @ validation_forward
        residual = torch.maximum(
            (forward_inverse - identity).abs().amax(dim=(-2, -1)),
            (inverse_forward - identity).abs().amax(dim=(-2, -1)),
        )
        forward_scale = validation_forward.abs().sum(dim=-1).amax(dim=-1)
        inverse_scale = validation_inverse.abs().sum(dim=-1).amax(dim=-1)
        if self.block_diagonal:
            # Dense block-diagonal infinity norms and residual use the maximum across heads.
            # Retain the full K tolerance, rather than giving each head a different contract.
            residual = residual.amax(dim=-1)
            forward_scale = forward_scale.amax(dim=-1)
            inverse_scale = inverse_scale.amax(dim=-1)
        conditioning_scale = torch.clamp(forward_scale * inverse_scale, min=1.0)
        unbounded_tolerance = (
            64.0
            * float(dimension)
            * torch.finfo(self.forward.dtype).eps
            * conditioning_scale
        )
        tolerance = torch.clamp(unbounded_tolerance, max=1e-2)
        # The factor finiteness reads the validated rows too: on a gathered pair every occurrence is a bitwise copy
        # of a unique row and every unique row occurs, so the verdict is the occurrence verdict without the two
        # occurrence-sized passes (audit 2026-10-31, transport-geometry-5 and -6).
        flags = torch.stack((
            torch.isfinite(validated_forward).all() & torch.isfinite(validated_inverse).all(),
            torch.isfinite(forward_inverse).all() & torch.isfinite(inverse_forward).all(),
            (torch.isfinite(residual).all() & torch.isfinite(conditioning_scale).all()
             & torch.isfinite(unbounded_tolerance).all()),
            torch.all(residual <= tolerance),
        ))
        # The verdict only raises, so inside deferred_host_checks it joins the next mandatory host read.
        policy = torch.get_float32_matmul_precision()
        host_check(flags, lambda host: self._frame_verdict(host, residual, tolerance, policy))

    def _nongroup_frame_verdict(self, host: List[bool]) -> None:
        """Raise when a non-group frame pair contains non-finite entries."""
        if not host[0]:
            raise ValueError("canonical frame factors must contain only finite values")

    def _frame_verdict(self, host: List[bool], residual: torch.Tensor, tolerance: torch.Tensor,
                       policy: str) -> None:
        """Raise the first failed frame contract of ``__post_init__`` from its host-side flags."""
        finite_factors, finite_products, finite_validation, within_tolerance = host
        if not finite_factors:
            raise ValueError("canonical frame factors must contain only finite values")
        if not finite_products:
            raise ValueError("canonical frame factors must produce finite products")
        if not finite_validation:
            raise ValueError(
                "canonical frame inverse validation must have finite residuals and tolerances"
            )
        if not within_tolerance:
            hint = ""
            if self.forward.dtype == torch.float32:
                hint = (f"; fp32_matmul_precision is {policy!r}, so a producer that composed this "
                        "pair outside vfe3.runtime.ieee_fp32_matmul rounded it at TF32/bf16 "
                        "precision" if policy != "highest" else
                        "; a float32 frame this ill-conditioned needs "
                        "VFE3Config.frame_pair_escalation_tol (e.g. 1e-4)")
            raise ValueError(
                "canonical forward and inverse factors must be mutual inverses within a "
                "dtype-scaled residual; got max residual "
                f"{float(residual.max().detach().cpu()):.6g} and tolerance "
                f"{float(tolerance.max().detach().cpu()):.6g}{hint}"
            )


def trusted_identity_context(
    identity:       torch.Tensor,  # (..., K, K) or (..., H, d, d): an expanded torch.eye, never a computed frame
    block_diagonal: bool,
) -> CanonicalFrameContext:
    r"""A :class:`CanonicalFrameContext` whose factors are both ``identity``, without the value validation.

    The validation multiplies the pair in float64 at the full occurrence shape and checks the residual and finiteness;
    an exact identity passes it by construction, so for ``identity_frame`` it cost float64 products over every token's
    head blocks and no verdict (docs/perf-investigation_2026-10-28.md, rank 1). Only the layout checks the identity can
    fail are kept. The caller guarantees ``identity`` is an expanded ``torch.eye``; any computed frame goes through the
    validating constructor.
    """
    if type(block_diagonal) is not bool:
        raise _FrameFlagTypeError(f"block_diagonal must be a bool, got {type(block_diagonal).__name__}")
    if not identity.is_floating_point() or identity.shape[-1] != identity.shape[-2]:
        raise ValueError("the identity frame must be a floating square matrix (stack)")
    context = object.__new__(CanonicalFrameContext)
    object.__setattr__(context, "forward", identity)
    object.__setattr__(context, "inverse", identity)
    object.__setattr__(context, "block_diagonal", block_diagonal)
    object.__setattr__(context, "require_mutual_inverse", True)
    return context


def trusted_dense_frame_context(
    forward:   torch.Tensor,             # (..., K, K) block-diagonal embedding of validated.forward
    inverse:   torch.Tensor,             # (..., K, K) block-diagonal embedding of validated.inverse
    *,
    validated: CanonicalFrameContext,    # the compact (..., H, d, d) context the pair embeds, already validated
) -> CanonicalFrameContext:
    r"""A dense :class:`CanonicalFrameContext` of a validated compact pair's block-diagonal embedding, not re-validated.

    The embedding has exactly zero off-head blocks, so its mutual-inverse residual, its infinity-norm scales and the
    dimension :math:`K = Hd` of its tolerance are the compact pair's, up to float64 rounding of the on-block
    products; the compact context's verdict, already registered, is therefore the dense pair's. Validating the
    dense pair again multiplied two float64 ``(..., K, K)`` copies at the full occurrence count, about 116 GFLOP per
    forward at the live shape (audit 2026-10-31 A196). Only the layout checks are kept; the caller guarantees the
    two tensors are the embeddings of ``validated``'s blocks (as ``CompactBlockElement.to_dense`` forms them).
    """
    if type(validated) is not CanonicalFrameContext or not validated.block_diagonal:
        raise ValueError("trusted_dense_frame_context needs the validated compact (block_diagonal) context")
    H, d = validated.forward.shape[-3], validated.forward.shape[-1]
    shape = (*validated.forward.shape[:-3], H * d, H * d)
    if tuple(forward.shape) != shape or tuple(inverse.shape) != shape:
        raise ValueError(f"the dense frame pair must have shape {shape}, got {tuple(forward.shape)} and "
                         f"{tuple(inverse.shape)}")
    if (forward.dtype != validated.forward.dtype or inverse.dtype != validated.inverse.dtype
            or forward.device != validated.forward.device or inverse.device != validated.inverse.device):
        raise ValueError("the dense frame pair must keep the validated context's dtype and device")
    context = object.__new__(CanonicalFrameContext)
    object.__setattr__(context, "forward", forward)
    object.__setattr__(context, "inverse", inverse)
    object.__setattr__(context, "block_diagonal", False)
    object.__setattr__(context, "require_mutual_inverse", validated.require_mutual_inverse)
    return context


# Attribute naming the occurrence-to-row index of a gathered frame pair (see mark_gathered_frame_index).
_GATHER_INDEX = "_vfe3_frame_gather_index"


def mark_gathered_frame_index(
    forward: torch.Tensor,  # (..., H, d, d) occurrence rows of a pair recorded by mark_gathered_frame_pair
    inverse: torch.Tensor,  # (..., H, d, d)
    index:   torch.Tensor,  # (T,) long: the unique row each flattened occurrence row copies, T = prod(...)
) -> None:
    r"""Record which unique row each occurrence row of a gathered frame pair copies.

    The producer certifies, beside :func:`mark_gathered_frame_pair`, that ``forward[t]`` and ``inverse[t]`` (occurrences
    flattened) are bitwise copies of row ``index[t]`` of the unique pair. Type-level consumers read it through
    :func:`gathered_frame_rows` (the relational scorer's ``relational_type_moments``; audit 2026-10-31
    relational-operators-1). Like the pair record it holds only for these exact tensors at their current version, and
    no record is kept for inference tensors.
    """
    if any(t.is_inference() for t in (forward, inverse, index)):
        return
    record = (index, forward._version, inverse._version)
    setattr(forward, _GATHER_INDEX, record)
    setattr(inverse, _GATHER_INDEX, record)


def gathered_frame_rows(
    forward: torch.Tensor,
    inverse: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:   # (U, H, d, d), (U, H, d, d), (T,)
    r"""``(unique_forward, unique_inverse, index)`` of a pair gathered from unique rows, if both records still hold.

    The pair record of :func:`mark_gathered_frame_pair` (through :func:`_gathered_source`) and the index record of
    :func:`mark_gathered_frame_index` must both describe these tensors at their current versions; otherwise ``None``.
    """
    source = _gathered_source(forward, inverse)
    record = getattr(forward, _GATHER_INDEX, None)
    if source is None or record is None or getattr(inverse, _GATHER_INDEX, None) is not record:
        return None
    index, forward_version, inverse_version = record
    occurrences = forward[..., 0, 0, 0].numel()                                    # the leading occurrence axes
    if (forward._version != forward_version or inverse._version != inverse_version
            or index.dim() != 1 or index.numel() != occurrences):
        return None
    return source[0], source[1], index


@dataclass(frozen=True)
class BlockMLPBuildMetadata:
    """Immutable executable BlockMLP structure captured when a model is built.

    ``flops_per_token`` is the registry's analytic per-token proxy in local coordinates; for
    ``prototype_agents`` it is the mean-field cost and does not represent ``block_mlp_inference='exact'``
    or ``block_coordinates='reference'``.
    """

    enabled: bool
    mode: str
    covariance: str
    expansion: int
    activation: str
    dropout: float
    covariance_floor: float
    embed_dim: int
    irrep_dims: Tuple[int, ...]
    n_layers: int
    parameter_count: int
    flops_per_token: float
    report_label: str
    covariance_report_label: str
    gauge_class: str
    intertwiner_compatible: bool


@dataclass(frozen=True)
class ExecutableBuildMetadata:
    """Small immutable description of components actually constructed by VFEModel."""

    block_mlp: BlockMLPBuildMetadata


# Model families the shared training loop, finalize and the paper assemblers know. A model or config
# without a ``model_family`` attribute (every VFEModel and VFE3Config) is the VFE family, so the VFE
# paths never read the tag and stay exactly as they were.
VFE_MODEL_FAMILY: str = "vfe"


def model_family_of(obj: object) -> str:
    r"""The model family of a model, a config, or a serialized config mapping (``"vfe"`` when untagged)."""
    if isinstance(obj, Mapping):
        family = obj.get("model_family", VFE_MODEL_FAMILY)
    else:
        family = getattr(obj, "model_family", VFE_MODEL_FAMILY)
    return VFE_MODEL_FAMILY if family is None else str(family)


def is_vfe_model(model: object) -> bool:
    r"""Whether ``model`` is a VFE model (the gate of every VFE-specific call in the shared loop)."""
    return model_family_of(model) == VFE_MODEL_FAMILY


def is_vfe_config(cfg: object) -> bool:
    r"""Whether ``cfg`` (a config object or a serialized mapping) belongs to the VFE family."""
    return model_family_of(cfg) == VFE_MODEL_FAMILY


class MStepCapture(TypedDict, total=False):
    """Mutable intermediates captured for the M-step self-coupling term."""

    # Diagnostic replays only (VFEModel.build_diagnostic_snapshot, the post-hoc passes): the sub-capture that
    # forward_beliefs and vfe_stack fill with the encoded and stack-entry beliefs, the per-layer priors, converged
    # beliefs, outputs, block-MLP seams and routing captures, the first block's E-step trace, the RoPE rotation and the
    # attention log-prior (audit 2026-10-31 A291).
    diagnostic:         Dict[str, object]
    block_mlp_input:    BeliefState
    block_mlp_output:   BeliefState
    converged:          BeliefState
    final_block_prior:  Tuple[torch.Tensor, torch.Tensor]
    prior:              BeliefState
    out:                BeliefState
    canonical_frame:    CanonicalFrameContext
    # gaussian_frame_diagonal only: the realized relational frame U_i, through which the M-step self term reads the
    # reference moments of q* and its prior.
    relational_frame:   CanonicalFrameContext
    relational_capture: dict
    # CG moment-energy participation (PB-13). Present ONLY when cfg.cg_energy_weight>0. Each block
    # appends its D(q_post||q_pre) rows to ``cg_moment_energy_rows``. A capture allocated only for
    # M-step self-coupling never carries the key.
    cg_moment_energy_rows: List[torch.Tensor]
    # Prototype-template EM M-step term. Present ONLY when cfg.block_mlp_em_weight>0 on a prototype_agents
    # block MLP; each block appends its (B, N) rows Q_i (PrototypeAgentBlockMLP.em_objective).
    block_mlp_em_rows: List[torch.Tensor]


class EStepGradientRecord(TypedDict, total=False):
    """Detached gradient norms; None denotes an unavailable predictive gradient.

    Missing keys retain the historical unrecorded zero at the public output boundary.
    Explicit None values become Python NaNs there without allocating device scalars.
    """

    mu:    Optional[torch.Tensor]
    sigma: Optional[torch.Tensor]
    phi:   Optional[torch.Tensor]


class EStepGradientOutput(TypedDict, total=False):
    """Host float-valued E-step gradient norms exposed by the model API."""

    mu:    float
    sigma: float
    phi:   float


class DataStateBuffer(TypedDict, total=False):
    """Load-time buffer populated only when a checkpoint carries iterator state."""

    epoch_start_generator_state: Optional[torch.Tensor]
    batches_consumed:            int
    epoch:                       int
    data_identity:               Dict[str, object]
    window_offset:               int        # per-epoch window origins: the epoch's origin


class DataState(TypedDict):
    """Iterator state written into a resumable checkpoint.

    The first four keys are required. ``window_offset`` (the epoch's window origin under per-epoch window
    origins) is written by ``train()`` on that route and read by ``save_checkpoint`` when present, so it is
    declared but not required (audit 2026-10-17 item 65).
    """

    epoch_start_generator_state: Optional[torch.Tensor]
    batches_consumed:            int
    epoch:                       int
    data_identity:               Dict[str, object]
    window_offset:               NotRequired[int]
