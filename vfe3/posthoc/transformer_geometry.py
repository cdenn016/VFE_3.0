r"""Float64 geometry of attention value/output maps in standard transformers and of VFE content links.

Every extractor returns, per layer with :math:`H` heads of width :math:`d` on a stream of width :math:`K`, the
column-vector maps ``(W_Q, W_K, W_V, W_O)`` of shapes ``(H, r, K)``, ``(H, r, K)``, ``(H, d, K)``, ``(H, K, d)``:
head :math:`h` reads :math:`q_h = W_Q^h x` and :math:`v_h = W_V^h x`, and writes :math:`W_O^h z_h`. Three
diagnostics follow (:func:`layer_geometry`).

* Real-logarithm obstruction (``prop:lie_charts``). The layer matrix is
  :math:`M = c I_K + \sum_h W_O^h W_V^h` and the head matrix :math:`M_h = c I_d + W_V^h W_O^h`, whose spectrum
  shifted by :math:`c` is the nonzero spectrum of :math:`W_O^h W_V^h`. A real matrix is the exponential of a real
  matrix if and only if it is nonsingular and each Jordan block belonging to a negative eigenvalue occurs an even
  number of times (W. J. Culver, Proc. Amer. Math. Soc. 17 (1966) 1146-1151); the principal logarithm exists if
  and only if no eigenvalue lies on :math:`(-\infty, 0]`.
* Oblique projectors (``thm:routed_transport``). When :math:`Hd = K` the row stack
  :math:`T = [W_V^1; \dots; W_V^H]` is square and :math:`\Pi_h = T^{-1}\Delta_h T`, with :math:`\Delta_h` the
  coordinate projector on head :math:`h`'s rows, has :math:`\|\Pi_h\|_2 = 1/\sin\theta_h`, where
  :math:`\theta_h` is the smallest principal angle between head :math:`h`'s row space and the span of the other
  heads' rows; :math:`\|\Pi_h\|_2 = 1` if and only if those row spaces are orthogonal.
* Gram balance (``thm:interface_balance``): per head the relative differences
  :math:`\|W_Q^h W_Q^{h\top} - W_K^h W_K^{h\top}\|_F / (\|W_Q^h W_Q^{h\top}\|_F + \|W_K^h W_K^{h\top}\|_F)` and the
  same for :math:`W_V^h W_V^{h\top}` against :math:`W_O^{h\top} W_O^h`.

For a standard transformer :math:`c = 1`: :math:`I_K + \sum_h W_O^h W_V^h` is the residual map a layer would apply
if every query attended only to itself. In a trained model the product acts on attended value content and, in a
pre-LN model, after a LayerNorm, so the diagnostics describe the weight products, not the layer's input-output
map. For a VFE content link :math:`c = 0` and :math:`W_O` is the chart's effective receiving map :math:`O'`
(:func:`vfe3.model.relational_operators.chart_receive_map`), so :math:`M = O'T` is the link itself: :math:`OT` in
the affine chart, :math:`I + OT` in the first-order chart and :math:`e^{OT}` in the exponential chart, where it has
the real logarithm :math:`OT` by construction. The balance-charge trajectories of VFE map snapshots are
:func:`vfe3.posthoc.maps.snapshot_curves`; the edge-dependent links are :mod:`vfe3.posthoc.edge_holonomy`.

Negative-eigenvalue multiplicities are algebraic (eigenvalues within ``cluster_tol`` are one cluster), so a
defective cluster, a nontrivial Jordan block, can pass the parity test where Culver's criterion fails. Trained
weights have simple spectra generically; ``max_neg_cluster_size`` reports whether any cluster was not simple.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

LayerMaps = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]   # (H,r,K), (H,r,K), (H,d,K), (H,K,d)

KINDS: Tuple[str, ...] = ("baseline_checkpoint", "hf_gpt2", "hf_gpt_neox", "transformer_lens", "vfe")


def _f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu", torch.float64).numpy()


# ----------------------------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------------------------

def culver_spectrum(M: np.ndarray, imag_tol: float = 1e-7, cluster_tol: float = 1e-5) -> Dict[str, Any]:
    r"""Real-logarithm and principal-logarithm obstruction of a real square matrix, with its spectrum extremes.

    An eigenvalue counts as negative real when :math:`|\operatorname{Im}\lambda| <` ``imag_tol`` and
    :math:`\operatorname{Re}\lambda < 0`; sorted negative real eigenvalues closer than
    ``cluster_tol`` :math:`\max(1, |\lambda|)` form one cluster. ``culver_real_log_obstructed`` is
    :math:`\det M \le 0`, a cluster of odd size, or :math:`\min|\lambda| < 10^{-12}`.
    """
    evals = np.linalg.eigvals(M)
    svals = np.linalg.svd(M, compute_uv=False)
    sign, logabsdet = np.linalg.slogdet(M)
    neg_real = np.sort(evals[(np.abs(evals.imag) < imag_tol) & (evals.real < 0.0)].real)
    clusters: List[List[float]] = []
    for value in neg_real:
        if clusters and abs(value - clusters[-1][-1]) <= cluster_tol * max(1.0, abs(value)):
            clusters[-1].append(float(value))
        else:
            clusters.append([float(value)])
    odd_neg_clusters = sum(1 for c in clusters if len(c) % 2 == 1)
    min_abs_eig = float(np.min(np.abs(evals)))
    return {
        "dim": int(M.shape[0]),
        "det_sign": float(sign),
        "logabsdet": float(logabsdet),
        "n_neg_real_eigs": int(neg_real.size),
        "odd_neg_clusters": int(odd_neg_clusters),
        "max_neg_cluster_size": int(max((len(c) for c in clusters), default=0)),
        "principal_log_obstructed": bool(neg_real.size > 0 or min_abs_eig < 1e-12),
        "culver_real_log_obstructed": bool(sign <= 0 or odd_neg_clusters > 0 or min_abs_eig < 1e-12),
        "min_real_eig": float(np.min(evals.real)),       # over all eigenvalues, complex ones included
        "max_real_eig": float(np.max(evals.real)),
        "min_abs_eig": min_abs_eig,
        "sigma_min": float(svals[-1]),
        "sigma_max": float(svals[0]),
        "cond": float(svals[0] / max(svals[-1], 1e-15)),
    }


def oblique_projector_norms(T: np.ndarray, H: int) -> np.ndarray:
    r"""(H,) :math:`\|\Pi_h\|_2` for :math:`\Pi_h = T^{-1}\Delta_h T`, :math:`T` square with :math:`H` equal row blocks.

    :math:`\Pi_h = A B` with :math:`A = (T^{-1})_{:,h}` (K x d) and :math:`B = T_{h,:}` (d x K); with reduced QR
    factors :math:`A = Q_A R_A`, :math:`B^\top = Q_B R_B`, :math:`\|AB\|_2 = \|R_A R_B^\top\|_2` (d x d).
    """
    K = T.shape[0]
    d = K // H
    s = np.linalg.svd(T, compute_uv=False)
    T_inv = np.linalg.inv(T) if s[0] / max(s[-1], 1e-15) < 1e12 else np.linalg.pinv(T)
    norms = np.empty(H)
    for h in range(H):
        rows = slice(h * d, (h + 1) * d)
        _, R_A = np.linalg.qr(T_inv[:, rows], mode="reduced")             # (d, d)
        _, R_B = np.linalg.qr(T[rows, :].T, mode="reduced")               # (d, d)
        norms[h] = np.linalg.svd(R_A @ R_B.T, compute_uv=False)[0]
    return norms


def layer_geometry(
    W_Q: np.ndarray,                 # (H, r, K) query maps
    W_K: np.ndarray,                 # (H, r, K) key maps
    W_V: np.ndarray,                 # (H, d, K) value (sending) maps
    W_O: np.ndarray,                 # (H, K, d) output (receiving) maps
    *,
    residual_identity: bool = True,  # c = 1 (standard residual layer) or c = 0 (VFE content link O'T)
) -> Dict[str, Any]:
    r"""The three diagnostics of the module docstring for one layer."""
    H, d, K = W_V.shape
    if W_O.shape != (H, K, d):
        raise ValueError(f"W_O has shape {W_O.shape}, expected {(H, K, d)}")
    c = 1.0 if residual_identity else 0.0
    head = [culver_spectrum(c * np.eye(d) + W_V[h] @ W_O[h]) for h in range(H)]       # (d, d) each
    full = culver_spectrum(c * np.eye(K) + np.einsum("hkd,hdm->km", W_O, W_V))         # (K, K)
    projectors: Dict[str, Any] = {}
    if H * d == K:
        T = W_V.reshape(K, K)                                       # row stack [W_V^1; ...; W_V^H]
        O = np.transpose(W_O, (1, 0, 2)).reshape(K, K)              # column stack [W_O^1, ..., W_O^H]
        s_T = np.linalg.svd(T, compute_uv=False)
        s_O = np.linalg.svd(O, compute_uv=False)
        s_TO = np.linalg.svd(T @ O, compute_uv=False)
        norms = oblique_projector_norms(T, H)
        angles = np.degrees(np.arcsin(np.minimum(1.0, 1.0 / np.maximum(norms, 1.0))))
        projectors = {
            "cond_T": float(s_T[0] / max(s_T[-1], 1e-15)),
            "cond_O": float(s_O[0] / max(s_O[-1], 1e-15)),
            "cond_TO": float(s_TO[0] / max(s_TO[-1], 1e-15)),
            "pi_norm_median": float(np.median(norms)),
            "pi_norm_mean": float(np.mean(norms)),
            "pi_norm_max": float(np.max(norms)),
            "min_angle_deg_median": float(np.median(angles)),
            "min_angle_deg_min": float(np.min(angles)),
        }
    qk, vo = [], []
    for h in range(H):
        G_q, G_k = W_Q[h] @ W_Q[h].T, W_K[h] @ W_K[h].T                 # (r, r)
        G_v, G_o = W_V[h] @ W_V[h].T, W_O[h].T @ W_O[h]                 # (d, d)
        qk.append(float(np.linalg.norm(G_q - G_k) / (np.linalg.norm(G_q) + np.linalg.norm(G_k) + 1e-15)))
        vo.append(float(np.linalg.norm(G_v - G_o) / (np.linalg.norm(G_v) + np.linalg.norm(G_o) + 1e-15)))
    return {
        "n_heads": H, "head_dim": d, "embed_dim": K, "residual_identity": bool(residual_identity),
        "full_ov": full,
        "heads_culver_obstructed": sum(1 for x in head if x["culver_real_log_obstructed"]),
        "heads_principal_obstructed": sum(1 for x in head if x["principal_log_obstructed"]),
        "heads_det_neg": sum(1 for x in head if x["det_sign"] < 0),
        "heads_total_neg_real_eigs": sum(x["n_neg_real_eigs"] for x in head),
        "heads_max_neg_cluster_size": max(x["max_neg_cluster_size"] for x in head),
        "head_cond_median": float(np.median([x["cond"] for x in head])),
        "head_cond_max": float(np.max([x["cond"] for x in head])),
        "oblique_projectors": projectors,
        "qk_rel_balance_diff_median": float(np.median(qk)),
        "vo_rel_balance_diff_median": float(np.median(vo)),
    }


def summarize_layers(layers: Sequence[LayerMaps], *, residual_identity: bool = True) -> Dict[str, Any]:
    r"""``{"summary", "layers"}``: per-layer :func:`layer_geometry` and its counts and medians over layers."""
    if not layers:
        raise ValueError("no attention layers to analyze")
    per_layer = [layer_geometry(*maps, residual_identity=residual_identity) for maps in layers]
    proj = [x["oblique_projectors"] for x in per_layer if x["oblique_projectors"]]

    def med(key: str) -> Optional[float]:
        return float(np.median([p[key] for p in proj])) if proj else None

    summary = {
        "n_layers": len(per_layer),
        "total_heads": sum(x["n_heads"] for x in per_layer),
        "residual_identity": bool(residual_identity),
        "full_ov_culver_obstructed_layers": sum(1 for x in per_layer if x["full_ov"]["culver_real_log_obstructed"]),
        "full_ov_principal_obstructed_layers": sum(1 for x in per_layer if x["full_ov"]["principal_log_obstructed"]),
        "full_ov_det_neg_layers": sum(1 for x in per_layer if x["full_ov"]["det_sign"] < 0),
        "full_ov_total_neg_real_eigs": sum(x["full_ov"]["n_neg_real_eigs"] for x in per_layer),
        "full_ov_min_real_eig": min(x["full_ov"]["min_real_eig"] for x in per_layer),
        "full_ov_sigma_max": max(x["full_ov"]["sigma_max"] for x in per_layer),
        "heads_culver_obstructed": sum(x["heads_culver_obstructed"] for x in per_layer),
        "heads_principal_obstructed": sum(x["heads_principal_obstructed"] for x in per_layer),
        "heads_det_neg": sum(x["heads_det_neg"] for x in per_layer),
        "max_neg_cluster_size": max(max(x["heads_max_neg_cluster_size"], x["full_ov"]["max_neg_cluster_size"])
                                    for x in per_layer),
        "cond_T_median": med("cond_T"),
        "cond_T_max": float(max(p["cond_T"] for p in proj)) if proj else None,
        "pi_norm_median": med("pi_norm_median"),
        "pi_norm_max": float(max(p["pi_norm_max"] for p in proj)) if proj else None,
        "min_angle_deg_median": med("min_angle_deg_median"),
        "qk_rel_balance_diff_median": float(np.median([x["qk_rel_balance_diff_median"] for x in per_layer])),
        "vo_rel_balance_diff_median": float(np.median([x["vo_rel_balance_diff_median"] for x in per_layer])),
    }
    return {"summary": summary, "layers": per_layer}


# ----------------------------------------------------------------------------------------------
# Extractors: every one returns per layer (W_Q, W_K, W_V, W_O) as (H,r,K), (H,r,K), (H,d,K), (H,K,d)
# ----------------------------------------------------------------------------------------------

def baseline_layers(state: Mapping[str, torch.Tensor], n_heads: int) -> List[LayerMaps]:
    r"""Layers of a :class:`vfe3.baseline.BaselineAttention` state (``blocks.{l}.attn.w_*``, each (K_out, K_in)).

    Head :math:`h` owns rows :math:`hd:(h+1)d` of ``w_q``, ``w_k``, ``w_v`` (the forward views the
    projection as ``(H, d)``) and columns :math:`hd:(h+1)d` of ``w_o``.
    """
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    ids = sorted({int(k.split(".")[1]) for k in state if k.startswith("blocks.") and k.endswith(".attn.w_q")})
    if not ids:
        raise ValueError("state holds no blocks.{l}.attn.w_q (not a vfe3.baseline model)")
    layers: List[LayerMaps] = []
    for layer in ids:
        w = {n: _f64(state[f"blocks.{layer}.attn.w_{n}"]) for n in "qkvo"}
        K = w["q"].shape[1]
        if K % n_heads:
            raise ValueError(f"embed_dim {K} is not divisible by n_heads {n_heads}")
        d = K // n_heads
        layers.append((w["q"].reshape(n_heads, d, K), w["k"].reshape(n_heads, d, K), w["v"].reshape(n_heads, d, K),
                       w["o"].reshape(K, n_heads, d).transpose(1, 0, 2)))
    return layers


def baseline_checkpoint_layers(path: Union[str, Path]) -> List[LayerMaps]:
    r"""Layers of a baseline ``best_model.pt``/``final_model.pt`` bundle; the head count comes from its config."""
    from vfe3.checkpoint_average import load_model_bundle

    state, config = load_model_bundle(path)
    if "n_heads" not in config:
        raise ValueError(f"{path}: the serialized config has no n_heads")
    return baseline_layers(state, int(config["n_heads"]))


def _hf_base(model: torch.nn.Module) -> torch.nn.Module:
    for attr in ("transformer", "gpt_neox"):            # GPT2LMHeadModel, GPTNeoXForCausalLM
        if hasattr(model, attr):
            return getattr(model, attr)
    return model


def gpt2_layers(model: torch.nn.Module) -> List[LayerMaps]:
    r"""Layers of a Hugging Face GPT-2 model.

    ``c_attn`` is a ``Conv1D`` with weight (K, 3K) and :math:`y = xW`, split contiguously into query, key and
    value columns, each viewed as ``(H, d)``; ``c_proj`` has weight (K, K), so :math:`W_O = W_{proj}^\top`.
    """
    base = _hf_base(model)
    H = int(base.config.n_head)
    layers: List[LayerMaps] = []
    for block in base.h:
        W = _f64(block.attn.c_attn.weight)                                   # (K, 3K)
        K = W.shape[0]
        d = K // H
        wq, wk, wv = (part.T for part in np.split(W, 3, axis=1))             # (K, K) each, column-vector maps
        wo = _f64(block.attn.c_proj.weight).T                                # (K, K)
        layers.append((wq.reshape(H, d, K), wk.reshape(H, d, K), wv.reshape(H, d, K),
                       wo.reshape(K, H, d).transpose(1, 0, 2)))
    return layers


def gpt_neox_layers(model: torch.nn.Module) -> List[LayerMaps]:
    r"""Layers of a Hugging Face GPT-NeoX (Pythia) model.

    ``query_key_value`` is an ``nn.Linear`` with weight (3K, K) whose output the forward views as
    ``(H, 3d)`` and splits into query, key and value per head, so its rows are ``(H, 3, d)``:
    head :math:`h`'s value rows are ``W.reshape(H, 3, d, K)[h, 2]``, not the last third of ``W``.
    """
    base = _hf_base(model)
    H = int(base.config.num_attention_heads)
    layers: List[LayerMaps] = []
    for block in base.layers:
        W = _f64(block.attention.query_key_value.weight)                     # (3K, K)
        K = W.shape[1]
        d = K // H
        qkv = W.reshape(H, 3, d, K)
        wo = _f64(block.attention.dense.weight)                              # (K, K)
        layers.append((qkv[:, 0], qkv[:, 1], qkv[:, 2], wo.reshape(K, H, d).transpose(1, 0, 2)))
    return layers


def transformer_lens_layers(state: Mapping[str, torch.Tensor]) -> List[LayerMaps]:
    r"""Layers of a TransformerLens state: ``W_Q, W_K, W_V`` (H, K, d) with :math:`q = xW_Q`, ``W_O`` (H, d, K)."""
    ids = sorted({int(k.split(".")[1]) for k in state if k.startswith("blocks.") and k.endswith(".attn.W_Q")})
    if not ids:
        raise ValueError("state holds no blocks.{l}.attn.W_Q (not a TransformerLens state)")
    return [tuple(_f64(state[f"blocks.{layer}.attn.W_{n}"]).transpose(0, 2, 1) for n in "QKVO")  # type: ignore[misc]
            for layer in ids]


def load_hf_model(model_id: str) -> torch.nn.Module:
    r"""A Hugging Face model from the local cache only (no download)."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(model_id, local_files_only=True)


def _cached_snapshot(repo_id: str) -> Path:
    r"""The local snapshot directory of a cached Hugging Face model repository (no download).

    ``snapshot_download(local_files_only=True)`` resolves the revision through ``refs/main``; a cache filled
    without refs (files placed in ``snapshots/<hash>/``) is read from its single snapshot directory instead, and
    more than one such directory is refused as ambiguous.
    """
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(repo_id, local_files_only=True))
    except LocalEntryNotFoundError:
        root = Path(constants.HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        snapshots = sorted(p for p in root.glob("*") if p.is_dir()) if root.is_dir() else []
        if len(snapshots) != 1:
            raise ValueError(f"{repo_id}: expected one cached snapshot under {root}, found "
                             f"{[p.name for p in snapshots]}; pass the weights file path instead") from None
        return snapshots[0]


def load_transformer_lens_state(repo_id_or_path: Union[str, Path]) -> Mapping[str, torch.Tensor]:
    r"""A TransformerLens state dict from a ``.pth``/``.pt`` file or a locally cached Hugging Face repository."""
    path = Path(repo_id_or_path)
    if not path.exists():
        path = _cached_snapshot(str(repo_id_or_path))
    if path.is_dir():
        files = sorted(list(path.glob("*.pth")) + list(path.glob("*.pt")))
        if len(files) != 1:
            raise ValueError(f"{path}: expected one .pth/.pt weights file, found {[f.name for f in files]}")
        path = files[0]
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"{path} does not hold a state dict")
    return state


def vfe_layers(
    source:             Union[str, Path],
    content_link_chart: Optional[str] = None,
) -> List[LayerMaps]:
    r"""``(S_Q, S_K, T, O')`` per layer of a VFE checkpoint, map snapshot, or ``map_snapshots`` directory (last step).

    :math:`O'` is the chart's effective receiving map (:func:`vfe3.posthoc.maps.relational_maps`), so analyze
    the result with ``residual_identity=False`` to obtain the link :math:`O'T`. The chart comes from the
    checkpoint's config; a snapshot carries none, so ``content_link_chart`` must then name the run's chart, and
    a value that contradicts a checkpoint's config is refused. Layers without content maps are skipped.
    """
    from vfe3.posthoc.maps import relational_maps, snapshot_files, unwrap_state

    path = Path(source)
    if path.is_dir():
        files = snapshot_files(path)
        if not files:
            raise ValueError(f"{path} holds no step_*.pt snapshots")
        path = files[-1][1]
    loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path} does not hold a mapping")
    config = loaded.get("config")
    chart = config.get("content_link_chart") if isinstance(config, Mapping) else None
    if chart is None:
        if content_link_chart is None:
            raise ValueError(f"{path} carries no config; pass content_link_chart (the run's chart)")
        chart = content_link_chart
    elif content_link_chart is not None and content_link_chart != chart:
        raise ValueError(f"{path}: config content_link_chart={chart!r} contradicts the given {content_link_chart!r}")
    state, _ = unwrap_state(loaded)
    maps = relational_maps(state, SimpleNamespace(content_link_chart=chart))
    layers = [(_f64(m["S_Q"]), _f64(m["S_K"]), _f64(m["T"]), _f64(m["O"])) for m in maps.values()
              if "T" in m and "O" in m]
    if not layers:
        raise ValueError(f"{path}: no layer stores content maps T and O")
    return layers


def analyze_source(kind: str, source: Union[str, Path], **options: Any) -> Dict[str, Any]:
    r"""Extract the layers of one model by ``kind`` (:data:`KINDS`) and summarize them."""
    if kind == "baseline_checkpoint":
        layers, identity = baseline_checkpoint_layers(source), True
    elif kind == "hf_gpt2":
        layers, identity = gpt2_layers(load_hf_model(str(source))), True
    elif kind == "hf_gpt_neox":
        layers, identity = gpt_neox_layers(load_hf_model(str(source))), True
    elif kind == "transformer_lens":
        layers, identity = transformer_lens_layers(load_transformer_lens_state(source)), True
    elif kind == "vfe":
        layers, identity = vfe_layers(source, options.get("content_link_chart")), False
    else:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    out = summarize_layers(layers, residual_identity=identity)
    out["kind"], out["source"] = kind, str(source)
    return out


def format_summary(name: str, summary: Mapping[str, Any]) -> str:
    r"""One line of the counts and medians of :func:`summarize_layers`."""
    L, Ht = summary["n_layers"], summary["total_heads"]

    def fmt(value: Optional[float], spec: str) -> str:
        return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, spec)

    return (f"{name:28s} | L={L:2d} H={Ht:3d} | layer Culver {summary['full_ov_culver_obstructed_layers']:2d}/{L} "
            f"(det<0 {summary['full_ov_det_neg_layers']}, neg eigs {summary['full_ov_total_neg_real_eigs']}, "
            f"min Re {summary['full_ov_min_real_eig']:.3g}, sigma_max {summary['full_ov_sigma_max']:.3g}) | "
            f"head Culver {summary['heads_culver_obstructed']}/{Ht} (det<0 {summary['heads_det_neg']}) | "
            f"cond(T) {fmt(summary['cond_T_median'], '.4g')} | ||Pi|| {fmt(summary['pi_norm_median'], '.4g')} | "
            f"QK {summary['qk_rel_balance_diff_median']:.3f} VO {summary['vo_rel_balance_diff_median']:.3f}")
