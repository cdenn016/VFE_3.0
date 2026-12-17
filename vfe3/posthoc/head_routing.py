r"""Frozen routing interventions for hypotheses H6 (concentration) and H7 (head specificity).

The kernel readout of a layer mixes the messages of its senders with the routing weights
:math:`\beta^{(h)}_{ij}` of each head :math:`h`,

.. math::
    m_i = U_i \sum_h O'_h \sum_j \beta^{(h)}_{ij} T_h \xi_j ,

and each edit here replaces :math:`\beta` by a function of itself in the layers it names, with everything
else trained and unchanged:

==========  =============================================================================================
edit        replacement of the routing weights
==========  =============================================================================================
``top_k``   every row keeps its ``k`` largest weights and is renormalized to sum to one (H6)
``ablate``  :math:`\beta^{(h)} \to 0` for one head of one layer, so that the head sends nothing (H7)
``swap``    :math:`\beta^{(h_1)} \leftrightarrow \beta^{(h_2)}` in one layer: each head mixes its own messages
            :math:`T_h\xi_j` with the other head's weights (H7)
==========  =============================================================================================

The edit is installed on the layer's :class:`~vfe3.model.relational_operators.RelationalOperators` by shadowing
its ``predictive_content`` and ``predictive_covariance_update`` methods with wrappers that transform the
``beta`` argument and call the original, so the moment-matched covariance, where it is computed, reads the
same edited weights as the mean. The shadows are removed on exit and the model is restored exactly. A model
whose receiver does not route through these methods (the minimal-agent posterior, the full-link receiver) or
whose edge links read the weights before them is refused with
:class:`~vfe3.posthoc.interventions.NotApplicable`.

:func:`evaluate_routing_edits` scores the unedited model and every edit on the same batches and reports, per
edit, the token-weighted change of cross-entropy with a standard error over batches;
:func:`run_checkpoint_h6_h7` loads a trained checkpoint and its cached evaluation stream and runs the whole set.
"""

from __future__ import annotations

import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from vfe3.posthoc.interventions import NotApplicable

EDIT_KINDS: Tuple[str, ...] = ("top_k", "ablate", "swap")
DEFAULT_K_VALUES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)

Weights = Union[torch.Tensor, Sequence[torch.Tensor]]   # (..., H, N, N), or causal row tiles (..., H, I, i1)


# ----------------------------------------------------------------------------------------------
# Edits
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RoutingEdit:
    r"""One replacement of the routing weights.

    ``top_k`` acts on every layer when ``layer`` is None; ``ablate`` and ``swap`` name one layer. ``pair`` is
    stored in increasing order.
    """

    kind:  str
    layer: Optional[int] = None
    k:     Optional[int] = None
    head:  Optional[int] = None
    pair:  Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        if self.kind not in EDIT_KINDS:
            raise ValueError(f"kind must be one of {EDIT_KINDS}, got {self.kind!r}")
        if self.layer is not None and (type(self.layer) is not int or self.layer < 0):
            raise ValueError(f"layer must be a nonnegative int or None, got {self.layer!r}")
        if self.kind == "top_k":
            if type(self.k) is not int or self.k < 1:
                raise ValueError(f"top_k needs an int k >= 1, got {self.k!r}")
            if self.head is not None or self.pair is not None:
                raise ValueError("top_k takes no head or pair")
            return
        if self.layer is None:
            raise ValueError(f"{self.kind} names one layer")
        if self.k is not None:
            raise ValueError(f"{self.kind} takes no k")
        if self.kind == "ablate":
            if type(self.head) is not int or self.head < 0 or self.pair is not None:
                raise ValueError(f"ablate needs one nonnegative int head and no pair, got {self.head!r}")
            return
        if self.head is not None or self.pair is None or len(self.pair) != 2:
            raise ValueError(f"swap needs a pair of two heads and no head, got {self.pair!r}")
        a, b = self.pair
        if type(a) is not int or type(b) is not int or a < 0 or b < 0 or a == b:
            raise ValueError(f"swap needs two distinct nonnegative int heads, got {self.pair!r}")
        object.__setattr__(self, "pair", (min(a, b), max(a, b)))

    @property
    def key(self) -> str:
        r"""A stable name: ``top_k=4``, ``top_k=4_L2``, ``ablate_L1_h3``, ``swap_L0_h1h2``."""
        if self.kind == "top_k":
            return f"top_k={self.k}" + ("" if self.layer is None else f"_L{self.layer}")
        if self.kind == "ablate":
            return f"ablate_L{self.layer}_h{self.head}"
        return f"swap_L{self.layer}_h{self.pair[0]}h{self.pair[1]}"

    def heads_named(self) -> Tuple[int, ...]:
        r"""The head indices the edit refers to (none for ``top_k``)."""
        if self.kind == "ablate":
            return (int(self.head),)
        if self.kind == "swap":
            return tuple(self.pair)
        return ()


def h6_h7_edits(
    n_layers:  int,
    n_heads:   int,
    k_values:  Sequence[int] = DEFAULT_K_VALUES,

    *,
    ablations: bool = True,
    swaps:     bool = True,
) -> List[RoutingEdit]:
    r"""The H6 truncations on every layer, then each head's ablation and each pair's exchange, layer by layer."""
    edits = [RoutingEdit("top_k", k=int(k)) for k in k_values]
    if ablations:
        edits += [RoutingEdit("ablate", layer=l, head=h) for l in range(n_layers) for h in range(n_heads)]
    if swaps:
        edits += [RoutingEdit("swap", layer=l, pair=(a, b))
                  for l in range(n_layers) for a in range(n_heads) for b in range(a + 1, n_heads)]
    return edits


# ----------------------------------------------------------------------------------------------
# The weight transforms
# ----------------------------------------------------------------------------------------------

def top_k_weights(beta: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Keep the ``k`` largest weights of every row and renormalize.

    Returns ``(beta_k, mass)`` with :math:`\mathrm{mass}_i = \sum_{j \in \mathrm{top}_k(i)} \beta_{ij}` the weight
    the row retained before renormalization, shape ``beta.shape[:-1]``. A row with no weight stays zero. With
    ``k`` at least the row length ``beta`` itself is returned.
    """
    n = int(beta.shape[-1])
    if k >= n:
        return beta, beta.sum(-1)
    values, index = beta.topk(int(k), dim=-1)                                # (..., k)
    mass = values.sum(-1)                                                    # (...)
    kept = torch.zeros_like(beta).scatter(-1, index, values)                 # (..., N)
    scale = torch.where(mass > 0, mass, torch.ones_like(mass))
    return kept / scale.unsqueeze(-1), mass


def ablate_head(beta: torch.Tensor, head: int) -> torch.Tensor:
    r""":math:`\beta^{(h)} \to 0` on the head axis ``-3`` of a (..., H, N, N) grid or (..., H, I, i1) tile."""
    index = torch.tensor([int(head)], device=beta.device)
    return beta.index_fill(beta.ndim - 3, index, 0.0)


def swap_heads(beta: torch.Tensor, pair: Tuple[int, int]) -> torch.Tensor:
    r""":math:`\beta^{(h_1)} \leftrightarrow \beta^{(h_2)}` on the head axis ``-3``."""
    order = list(range(int(beta.shape[-3])))
    a, b = int(pair[0]), int(pair[1])
    order[a], order[b] = b, a
    return beta.index_select(beta.ndim - 3, torch.tensor(order, device=beta.device))


def transform_weights(
    beta:     Weights,
    edit:     RoutingEdit,

    *,
    n_heads:  int,
    mass_out: Optional[Dict[str, float]] = None,
) -> Weights:
    r"""Apply ``edit`` to a routing grid or to each of its causal row tiles.

    ``mass_out`` (keys ``sum`` and ``rows``) accumulates, for ``top_k``, the retained mass of every row that
    carries weight. Head edits require the head axis ``-3`` to have length ``n_heads``.
    """
    if not torch.is_tensor(beta):
        return [transform_weights(tile, edit, n_heads=n_heads, mass_out=mass_out) for tile in beta]
    if edit.kind == "top_k":
        out, mass = top_k_weights(beta, int(edit.k))
        if mass_out is not None:
            rows = beta.sum(-1) > 0                                          # (..., N) rows that carry weight
            mass_out["sum"] = mass_out.get("sum", 0.0) + float(mass[rows].double().sum())
            mass_out["rows"] = mass_out.get("rows", 0) + int(rows.sum())
        return out
    if beta.ndim < 3 or int(beta.shape[-3]) != int(n_heads):
        raise RuntimeError(f"routing weights of shape {tuple(beta.shape)} have no head axis of length {n_heads} "
                           "at dimension -3")
    if edit.kind == "ablate":
        return ablate_head(beta, int(edit.head))
    return swap_heads(beta, edit.pair)


# ----------------------------------------------------------------------------------------------
# Installing an edit on a model
# ----------------------------------------------------------------------------------------------

def kernel_operators(model: torch.nn.Module) -> Tuple[Any, ...]:
    r"""The per-layer operators of ``model``, refused unless every layer routes through the kernel readout."""
    operators = tuple(getattr(model, "relational_operators_by_layer", None) or ())
    if not operators or any(op is None for op in operators):
        raise NotApplicable("the model has no relational operators on every layer")
    for op in operators:
        if getattr(op, "predictive_readout", "kernel") != "kernel":
            raise NotApplicable("predictive_readout='minimal_agent': the receiver's label posterior does not route "
                                "through the kernel weights these edits replace")
        if getattr(op, "readout_mode", "predictive_content") != "predictive_content":
            raise NotApplicable(f"readout_mode={op.readout_mode!r}: only the kernel readout is edited")
        if getattr(op, "content_link_edges", "off") != "off":
            raise NotApplicable("content_link_edges: the edge links read the routing weights before the content "
                                "does, so an edit of the content's weights would not reach them")
    return operators


@contextmanager
def _shadow(obj: Any, name: str, value: Any) -> Iterator[None]:
    r"""Shadow ``obj.<name>`` with an instance attribute and restore the exact prior state on exit."""
    had = name in vars(obj)
    previous = vars(obj).get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, previous)
        elif name in vars(obj):
            delattr(obj, name)


def _wrapped(
    original: Callable[..., Any],
    position: int,                     # index of ``beta`` among the positional arguments
    edit:     RoutingEdit,
    n_heads:  int,
    record:   Dict[str, Any],
    mass_out: Optional[Dict[str, float]],
) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        if len(args) > position:
            args = (*args[:position], transform_weights(args[position], edit, n_heads=n_heads, mass_out=mass_out),
                    *args[position + 1:])
        elif "beta" in kwargs:
            kwargs["beta"] = transform_weights(kwargs["beta"], edit, n_heads=n_heads, mass_out=mass_out)
        else:
            raise RuntimeError("routing edit: the call carries no routing weights")
        record["intercepted_calls"] += 1
        return original(*args, **kwargs)

    return call


@contextmanager
def routing_edit(model: torch.nn.Module, edit: RoutingEdit) -> Iterator[Dict[str, Any]]:
    r"""Install ``edit`` on the layers it names for the duration of the block.

    Yields a record with the edit's key, the edited layers, the number of intercepted calls (content plus
    covariance updates), and for ``top_k`` the summed retained mass ``retained_mass_sum`` over
    ``retained_rows`` rows. Raises :class:`ValueError` for a layer or head outside the model and
    :class:`NotApplicable` for a receiver the edit cannot reach, or, on exit, when no call was intercepted.
    """
    operators = kernel_operators(model)
    n_layers = len(operators)
    if edit.layer is not None and edit.layer >= n_layers:
        raise ValueError(f"layer {edit.layer} is outside the model's {n_layers} layers")
    layers = list(range(n_layers)) if edit.layer is None else [int(edit.layer)]
    if edit.layer is not None and sum(op is operators[edit.layer] for op in operators) > 1:
        raise NotApplicable(f"layer {edit.layer} shares its operators with another layer, so an edit of it would "
                            "reach both")
    for layer in layers:
        n_heads = len(operators[layer].irrep_dims)
        outside = [h for h in edit.heads_named() if h >= n_heads]
        if outside:
            raise ValueError(f"heads {outside} are outside layer {layer}'s {n_heads} heads")

    record: Dict[str, Any] = {"edit": edit.key, "layers": layers, "intercepted_calls": 0}
    mass: Optional[Dict[str, float]] = {"sum": 0.0, "rows": 0} if edit.kind == "top_k" else None
    with ExitStack() as stack:
        for layer in layers:
            op = operators[layer]
            n_heads = len(op.irrep_dims)
            stack.enter_context(_shadow(op, "predictive_content", _wrapped(
                op.predictive_content, 1, edit, n_heads, record, mass)))
            # The covariance update reads the same edited weights; its rows are not counted twice.
            stack.enter_context(_shadow(op, "predictive_covariance_update", _wrapped(
                op.predictive_covariance_update, 2, edit, n_heads, record, None)))
        yield record
        if mass is not None:
            record["retained_mass_sum"] = float(mass["sum"])
            record["retained_rows"] = int(mass["rows"])
    if record["intercepted_calls"] == 0:
        raise NotApplicable(f"{edit.key}: no routing weights reached the edited layers")


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------

def _batch_scores(
    model:   torch.nn.Module,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    device:  torch.device,
) -> Tuple[List[float], List[int]]:
    r"""Per-batch summed nats and scored targets by :func:`vfe3.train.evaluate` (the corpus protocol)."""
    from vfe3.cpu_linalg import batched_cpu_lu_guard
    from vfe3.train import evaluate as train_evaluate

    nats: List[float] = []
    counts: List[int] = []
    with (torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
          batched_cpu_lu_guard()):
        for batch in batches:
            metrics = train_evaluate(model, [batch], device=device)
            n = int(metrics["scored_targets"])
            counts.append(n)
            nats.append(float(metrics["ce"]) * n if n else 0.0)
    return nats, counts


def _paired(nats: Sequence[float], base: Sequence[float], counts: Sequence[int]) -> Dict[str, Any]:
    r"""Token-weighted :math:`\Delta\mathrm{CE}` and its standard error over batches.

    :math:`\Delta = \sum_b (n^{\mathrm{edit}}_b - n^{\mathrm{full}}_b) / \sum_b t_b` in nats per token, and the
    standard error is that of the mean of the per-batch differences :math:`d_b = (n^{\mathrm{edit}}_b -
    n^{\mathrm{full}}_b)/t_b` over the ``B`` batches that score a target.
    """
    total = sum(counts)
    diffs = [(e - f) / t for e, f, t in zip(nats, base, counts) if t > 0]
    B = len(diffs)
    if B > 1:
        mean = sum(diffs) / B
        se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (B - 1) / B)
    else:
        se = None
    return {"delta_ce": (sum(nats) - sum(base)) / total if total else None, "se_delta_ce": se, "n_batches": B}


def evaluate_routing_edits(
    model:   torch.nn.Module,
    loader:  Iterable[Tuple[torch.Tensor, torch.Tensor]],
    edits:   Sequence[RoutingEdit],

    *,
    device:  Optional[torch.device] = None,
    log:     Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    r"""Score the unedited model and every edit on the same batches.

    Every pass forks the random state so that all passes see the same stream. The report holds ``full``
    (cross-entropy and scored targets), one entry per edit key under ``edits`` (cross-entropy,
    :math:`\Delta\mathrm{CE}` against ``full`` with its standard error over batches, the retained mass for
    ``top_k``, or ``not_applicable`` with the reason), and the deltas regrouped under ``top_k`` and ``by_layer``.
    """
    resolved = next(model.parameters()).device if device is None else device
    batches = list(loader)
    was_training = model.training
    model.eval()
    try:
        t0 = time.perf_counter()
        base, counts = _batch_scores(model, batches, resolved)
        total = sum(counts)
        full = {"ce": sum(base) / total if total else None, "scored_targets": total,
                "n_batches": len(batches), "seconds": time.perf_counter() - t0}
        if log is not None:
            log(f"[h6-h7] full                 CE={full['ce']:.6f} ({full['seconds']:.1f}s)")
        entries: Dict[str, Dict[str, Any]] = {}
        for edit in edits:
            t0 = time.perf_counter()
            try:
                with routing_edit(model, edit) as record:
                    nats, edit_counts = _batch_scores(model, batches, resolved)
            except NotApplicable as exc:
                entries[edit.key] = {"kind": edit.kind, "not_applicable": True, "reason": str(exc)}
                if log is not None:
                    log(f"[h6-h7] {edit.key:<20} not applicable: {exc}")
                continue
            if edit_counts != counts:
                raise RuntimeError(f"{edit.key}: the edit changed which targets are scored")
            entry: Dict[str, Any] = {"kind": edit.kind, "layer": edit.layer, "not_applicable": False,
                                     "ce": sum(nats) / total if total else None,
                                     **_paired(nats, base, counts),
                                     "intercepted_calls": int(record["intercepted_calls"]),
                                     "seconds": time.perf_counter() - t0}
            if edit.kind == "top_k":
                rows = int(record.get("retained_rows", 0))
                entry.update(k=int(edit.k), retained_rows=rows,
                             retained_mass_mean=(record["retained_mass_sum"] / rows) if rows else None)
            elif edit.kind == "ablate":
                entry["head"] = int(edit.head)
            else:
                entry["pair"] = list(edit.pair)
            entries[edit.key] = entry
            if log is not None:
                se = entry["se_delta_ce"]
                log(f"[h6-h7] {edit.key:<20} dCE={entry['delta_ce']:+.6f}"
                    + ("" if se is None else f" +/- {se:.6f}") + f" ({entry['seconds']:.1f}s)")
    finally:
        if was_training:
            model.train()

    top_k: Dict[str, Any] = {}
    by_layer: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for edit in edits:
        entry = entries[edit.key]
        if entry.get("not_applicable"):
            continue
        if edit.kind == "top_k" and edit.layer is None:
            top_k[str(edit.k)] = {"delta_ce": entry["delta_ce"], "se_delta_ce": entry["se_delta_ce"],
                                  "retained_mass_mean": entry["retained_mass_mean"]}
        elif edit.kind in ("ablate", "swap"):
            layer = by_layer.setdefault(str(edit.layer), {"ablate": {}, "swap": {}})
            name = str(edit.head) if edit.kind == "ablate" else f"h{edit.pair[0]}h{edit.pair[1]}"
            layer[edit.kind][name] = entry["delta_ce"]
    for layer in by_layer.values():
        ablations = list(layer["ablate"].values())
        layer["ablate_range"] = (max(ablations) - min(ablations)) if len(ablations) > 1 else None
    return {"full": full, "edits": entries, "top_k": top_k, "by_layer": by_layer, "device": str(resolved)}


def run_checkpoint_h6_h7(
    run_dir:     Union[str, Path],
    split:       str = "validation",
    max_seq_len: Optional[int] = None,
    eval_stride: Optional[int] = None,
    device:      str = "cpu",

    *,
    checkpoint:  Optional[str] = None,
    k_values:    Sequence[int] = DEFAULT_K_VALUES,
    ablations:   bool = True,
    swaps:       bool = True,
    precision:   str = "run",
    batch_size:  Optional[int] = None,
    max_windows: Optional[int] = None,
    out_path:    Optional[Union[str, Path]] = None,
    save:        bool = True,
    allow_stream_mismatch: bool = False,
    drop_unknown_config_fields: bool = True,
    cache_dir:   Optional[Union[str, Path]] = None,
    log:         Callable[[str], None] = print,
) -> Dict[str, Any]:
    r"""Load a trained checkpoint and its cached evaluation stream, and run the H6 and H7 edits.

    Windows are the evaluation windows of the run's protocol (or ``max_seq_len``/``eval_stride``), of which
    ``max_windows`` are taken evenly spaced when given. Writes the report as JSON to ``out_path`` (default
    ``run_dir/head_routing_<split>.json``) when ``save``.
    """
    from torch.utils.data import DataLoader, Subset

    from vfe3.checkpoint_average import _write_json
    from vfe3.frame_interventions import _resolve_checkpoint_name
    from vfe3.posthoc import evaluate as ev
    from vfe3.posthoc import streams as st
    from vfe3.protocol_rescore import check_protocol, protocol_context

    if split not in ("validation", "test"):
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")
    run_path = Path(run_dir)
    ckpt_name = _resolve_checkpoint_name(run_path, checkpoint)
    info = st.load_run_info(run_path, ckpt_name, drop_unknown_config_fields=drop_unknown_config_fields)
    trained_N, trained_s = int(info.seq_len), int(info.eval_stride)
    N = trained_N if max_seq_len is None else int(max_seq_len)
    s = trained_s if eval_stride is None else int(eval_stride)
    check_protocol(N, s)
    if N > trained_N and getattr(info.cfg, "pos_phi", "none") == "learned":
        raise ValueError(f"{run_path.name}: max_seq_len {N} exceeds the {trained_N} positions of its learned "
                         "positional frame table")

    started = time.perf_counter()
    resolved_device = ev.resolve_device(device)
    loaded = ev.load_model(run_path, ckpt_name, device=resolved_device, precision=precision,
                           drop_unknown_config_fields=drop_unknown_config_fields)
    try:
        operators = kernel_operators(loaded.model)
        head_counts = {len(op.irrep_dims) for op in operators}
        if len(head_counts) != 1:
            raise ValueError(f"layers differ in head count {sorted(head_counts)}")
        n_layers, n_heads = len(operators), head_counts.pop()
        edits = h6_h7_edits(n_layers, n_heads, k_values, ablations=ablations, swaps=swaps)
        bs = int(batch_size or info.cfg.batch_size)
        tokens, stream_record = st.resolve_stream(
            info, split, cache_dir=Path(cache_dir) if cache_dir is not None else None,
            allow_mismatch=allow_stream_mismatch)
        dataset = st.eval_windows(tokens, N, s)
        indices = [int(i) for i in st.evenly_spaced(len(dataset), max_windows)]
        subset = dataset if indices == list(range(len(dataset))) else Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=bs, shuffle=False, drop_last=False)
        log(f"[h6-h7] {run_path.name}: {n_layers} layers x {n_heads} heads, {len(edits)} edits, "
            f"{len(indices)} of {len(dataset)} windows, batch {bs}, device {resolved_device}")
        report = evaluate_routing_edits(loaded.model, loader, edits, device=resolved_device, log=log)
    finally:
        del loaded
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

    report.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": str(run_path),
        "run": run_path.name,
        "checkpoint": ckpt_name,
        "split": split,
        "precision": precision,
        "batch_size": bs,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "k_values": [int(k) for k in k_values],
        "protocol": {"seq_len": N, "eval_stride": s, **protocol_context(N, s), "max_windows": max_windows,
                     "n_windows": len(dataset), "n_scored_windows": len(indices)},
        "trained_protocol": {"seq_len": trained_N, "eval_stride": trained_s},
        "stream": {key: stream_record.get(key) for key in (
            "dataset", "format", "status", "file_sha256", "content_sha256", "n_tokens",
            "tokenizer_provenance_status")},
        "dropped_config_fields": dict(info.dropped_config_fields),
        "seconds": float(time.perf_counter() - started),
    })
    if save:
        dest = Path(out_path) if out_path is not None else run_path / f"head_routing_{split}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_json(dest, report)
        report["out_path"] = str(dest)
        log(f"[h6-h7] wrote {dest}")
    return report
