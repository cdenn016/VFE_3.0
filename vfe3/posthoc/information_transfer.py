r"""Shannon information passed from one token to later ones in a trained model. No training.

Two measures of what a token passes on, both under the model's own probabilities, and a comparison of two runs by
context length (:func:`context_losses`): the loss of the same target tokens given exactly :math:`k` preceding tokens,
whose drop from one :math:`k` to the next is what that band of distances adds. The substitution measure and the
context losses take the baseline transformer as well as the gauge model; the edge measure takes the gauge model only.

**Attention edge.** In the receiver's reference coordinates the kernel readout is

.. math::
    y_i = \xi_i + O'\sum_k D_{ik}\,T\xi_k, \qquad D_{ik} = \mathrm{diag}(\beta^1_{ik}I_d,\dots,\beta^H_{ik}I_d),

with :math:`\xi_k = U_k^{-1}\mu_k`. The model declares :math:`\xi_k` to have covariance
:math:`C_k = U_k^{-1}\Sigma_k U_k^{-\top}`; the measure takes the :math:`\xi_k` as independent Gaussians and holds
the routing weights at their forward-pass values, which gives, with :math:`A_{ik} = \delta_{ik}I + O'D_{ik}T`,

.. math::
    I(j\to i) = \tfrac12\log\det\sum_k A_{ik}C_kA_{ik}^\top
              - \tfrac12\log\det\sum_{k\ne j} A_{ik}C_kA_{ik}^\top .

The other senders and the receiver's own state are the noise, so no noise parameter enters. It measures the
attention output of one layer; the norm and MLP that follow act token by token and can only lose information.

**Substitution.** The input is the token :math:`X_j` with law :math:`r(b) = p(x_j = b\mid x_{<j})`, and the output at
lag :math:`\ell` is the model's prediction of the token :math:`\ell` places later with the tokens in between held
at their observed values. With :math:`r_\ell(b) \propto r(b)\,p(x_{j+1..j+\ell-1}\mid x_{<j}, b)`,

.. math::
    \mathrm{KL}_\ell = \mathrm{KL}\Big(p(\cdot\mid x_{<j}, a, \ldots)\,\Big\|\,
                     \sum_b r_\ell(b)\,p(\cdot\mid x_{<j}, b, \ldots)\Big)

for the observed token :math:`a`. Averaged over :math:`a \sim r_\ell` it is the conditional mutual information
:math:`I(X_j; X_{j+\ell}\mid x_{<j}, x_{j+1..j+\ell-1})`. ``pmi`` is the pointwise information of the realized
continuation, :math:`\log p(\text{future}\mid a) - \log\sum_b r(b)\,p(\text{future}\mid b) \le -\log r(a)`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

FUNCTION_WORDS = frozenset(
    "a an the of in on at to for from by with and or but nor so yet as is are was were be been being am it its "
    "he she they them his her their this that these those which who whom whose what when where while if then than "
    "not no do does did has have had will would can could shall should may might must also into over under "
    "after before between during about against through there here we you i me my our us your him".split())


# ----------------------------------------------------------------------------------------------
# What the attention layers were given
# ----------------------------------------------------------------------------------------------

@dataclass
class LayerInputs:
    r"""One layer's attention inputs for one sequence, float64, in reference coordinates."""

    factor:        torch.Tensor                    # (N, K, K) F_k with C_k = F_k F_k^T
    beta:          torch.Tensor                    # (H, N, N) routing weights
    send:          torch.Tensor                    # (K, K) T, rows by head
    receive:       torch.Tensor                    # (K, K) O', columns by head
    canonical_in:  torch.Tensor                    # (N, K) xi
    canonical_out: torch.Tensor                    # (N, K) U^{-1} times the attention output
    residual:      bool
    frame_inverse: Optional[torch.Tensor] = None   # (N, K, K) U^{-1}, only with keep_frames
    sigma:         Optional[torch.Tensor] = None   # (N, K), only with keep_frames


def _dense_frames(blocks_or_dense: torch.Tensor, block_diagonal: bool) -> torch.Tensor:   # (N, K, K)
    if not block_diagonal:
        return blocks_or_dense[0].double()
    blocks = blocks_or_dense[0].double()                                                   # (N, H, d, d)
    N, H, d, _ = blocks.shape
    dense = blocks.new_zeros(N, H * d, H * d)
    for h in range(H):
        dense[:, h * d:(h + 1) * d, h * d:(h + 1) * d] = blocks[:, h]
    return dense


def capture_layer_inputs(
    model:  torch.nn.Module,
    tokens: torch.Tensor,            # (N,) one sequence of token ids

    *,
    keep_frames: bool = False,
) -> List[LayerInputs]:
    r"""Run one forward and record what every layer's attention readout read and returned."""
    from vfe3.inference import e_step

    original = e_step.relational_predictive_readout
    calls: List[tuple] = []

    def record(mu: torch.Tensor, sigma: torch.Tensor, frame: Any, operators: Any, **kwargs: Any) -> Any:
        capture = kwargs.get("capture")
        kwargs["capture"] = capture = {} if capture is None else capture
        out = original(mu, sigma, frame, operators, **kwargs)
        value = kwargs.get("value_frame")
        calls.append((mu, sigma, frame if value is None else value, operators, capture["beta_pre"],
                      out[0] if isinstance(out, tuple) else out))
        return out

    e_step.relational_predictive_readout = record
    try:
        with torch.no_grad():
            model.forward_beliefs(tokens[None], return_logits=False)
    finally:
        e_step.relational_predictive_readout = original

    n_layers = int(model.cfg.n_layers)
    if not calls or len(calls) % n_layers:
        raise ValueError(f"{len(calls)} attention readouts recorded for {n_layers} layers")
    per_layer = len(calls) // n_layers
    layers: List[LayerInputs] = []
    for mu, sigma, frame, operators, beta, out in calls[per_layer - 1::per_layer]:
        if operators.predictive_readout != "kernel" or operators.content_link_edges != "off" or operators.mixed_heads:
            raise ValueError("the edge measure covers the kernel readout with equal heads and content_link_edges='off'")
        if sigma.shape != mu.shape:
            raise ValueError("the edge measure covers diagonal stored covariances")
        K = mu.shape[-1]
        T_runs, O_runs = operators.content_factor_runs()
        send = torch.cat([T.double().reshape(-1, K) for T in T_runs], dim=0).detach()
        receive = torch.cat([O.double().permute(1, 0, 2).reshape(K, -1) for O in O_runs], dim=1).detach()
        inverse = _dense_frames(frame.inverse, frame.block_diagonal)                        # (N, K, K)
        variance = sigma[0].double()                                                        # (N, K)
        layers.append(LayerInputs(
            factor=inverse * variance.sqrt().unsqueeze(1), beta=beta[0].double(), send=send, receive=receive,
            canonical_in=torch.einsum("nkl,nl->nk", inverse, mu[0].double()),
            canonical_out=torch.einsum("nkl,nl->nk", inverse, out[0].double()),
            residual=bool(operators.attention_residual),
            frame_inverse=inverse if keep_frames else None, sigma=variance if keep_frames else None))
    return layers


# ----------------------------------------------------------------------------------------------
# Attention edges
# ----------------------------------------------------------------------------------------------

def edge_information(
    factor:  torch.Tensor,           # (N, K, K) F_k with C_k = F_k F_k^T
    beta:    torch.Tensor,           # (H, N, N)
    send:    torch.Tensor,           # (K, K) T, rows by head
    receive: torch.Tensor,           # (K, K) O', columns by head

    *,
    residual:     bool = True,
    max_distance: Optional[int] = None,
) -> torch.Tensor:                   # (N, N) nats, [i, j] = I(j -> i) for j < i, zero elsewhere
    r"""Gaussian mutual information between sender :math:`j` and the attention output at receiver :math:`i`.

    With :math:`W_i = \sum_kA_{ik}C_kA_{ik}^\top = LL^\top` and :math:`Q = O'D_{ij}TF_j`, the determinant lemma
    gives :math:`I = -\tfrac12\log\det(I - X^\top X)`, :math:`X = L^{-1}Q`. The value is ``inf`` when nothing but
    :math:`j` reaches the receiver (possible only without the residual).
    """
    N, K, _ = factor.shape
    H = beta.shape[0]
    per_coordinate = beta.repeat_interleave(K // H, dim=0).permute(1, 2, 0)   # (N, N, K) b[i, k, s]
    sent = send @ factor                                                      # (N, K, K) T F_k
    gamma = sent @ sent.transpose(-1, -2)                                     # (N, K, K) T C_k T^T, once per sender
    eye = torch.eye(K, dtype=factor.dtype, device=factor.device)
    out = factor.new_zeros(N, N)
    for i in range(1, N):
        first = 0 if max_distance is None else max(0, i - max_distance)
        senders = [j for j in range(first, i) if bool(per_coordinate[i, j].any())]
        if not senders:
            continue
        keys = [k for k in range(N) if k != i and bool(per_coordinate[i, k].any())]
        b = per_coordinate[i, keys]                                           # (n, K)
        pooled = (gamma[keys] * b.unsqueeze(-1) * b.unsqueeze(-2)).sum(0)     # (K, K) sum_k D_ik T C_k T^T D_ik
        own = receive @ (per_coordinate[i, i].unsqueeze(-1) * sent[i])        # (K, K) A_ii F_i
        if residual:
            own = own + factor[i]
        total = own @ own.T + receive @ pooled @ receive.T
        lower = torch.linalg.cholesky(0.5 * (total + total.T))
        Q = receive @ (per_coordinate[i, senders].unsqueeze(-1) * sent[senders])   # (J, K, K)
        X = torch.linalg.solve_triangular(lower, Q, upper=False)
        chol, info = torch.linalg.cholesky_ex(eye - X.transpose(-1, -2) @ X)
        nats = -chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)                 # (J,)
        nats = torch.where(info == 0, nats.clamp_min(0.0), torch.full_like(nats, math.inf))
        out[i, senders] = nats
    return out


# ----------------------------------------------------------------------------------------------
# Token substitution
# ----------------------------------------------------------------------------------------------

def _log_probs(
    model:     torch.nn.Module,
    tokens:    torch.Tensor,         # (B, N)
    first_row: int,
) -> torch.Tensor:                   # (B, N - first_row, V) float64 log p(next token), rows first_row..N-1
    r"""The model's predictive log-probabilities on the last rows only (the seam ``forward`` decodes through).

    Takes either family: the gauge model or the baseline transformer.
    """
    from vfe3.contracts import is_vfe_model

    with torch.no_grad():
        if not is_vfe_model(model):
            logits = model.decoder.logits(model.hidden(tokens)[:, first_row:])        # (B, N - first_row, V)
            return torch.log_softmax(logits.double(), dim=-1)
        frame_out: Dict[str, Any] = {}
        encoded_out: Dict[str, Any] = {}
        belief, _ = model.forward_beliefs(tokens, return_logits=False, _decode_frame_out=frame_out,
                                          _encoded_sigma_out=encoded_out)
        rows = torch.zeros(tokens.shape, dtype=torch.bool, device=tokens.device)
        rows[:, first_row:] = True
        logits = model._decode_belief_with_context(
            belief.mu, belief.sigma, canonical_frame=frame_out.get("frame"),
            encoded_sigma=encoded_out.get("sigma"), decode_rows=rows)
    return torch.log_softmax(logits[0].double(), dim=-1).reshape(tokens.shape[0], tokens.shape[1] - first_row, -1)


def token_information(
    model:    torch.nn.Module,
    tokens:   torch.Tensor,          # (L,) a token stream
    position: int,                   # j, the token whose information is measured

    *,
    context:       int,
    horizon:       int,
    n_substitutes: Optional[int],    # None -> every token of the vocabulary (exact)
    generator:     Optional[torch.Generator] = None,
    batch_size:    int = 32,
) -> Dict[str, Any]:
    r"""What token ``tokens[position]`` tells the model about the next ``horizon`` tokens (module docstring).

    Returns, per lag, ``kl``, ``gain`` (the log ratio of the observed token's probability with and without token
    ``position``; ``pmi`` is their sum) and ``nll`` (its loss with the token), plus ``surprisal``
    :math:`-\log r(a)` and the number of distinct substitutes scored. With ``n_substitutes`` draws the mixture is
    :math:`r(a)\,p_a + (1 - r(a))\,\frac1M\sum_m p_{b_m}` with :math:`b_m \sim r` restricted to :math:`b \ne a`.
    """
    if position < context or context < 1 or position + horizon >= int(tokens.numel()):
        raise ValueError("position needs `context` tokens before it and `horizon` tokens after it")
    window = tokens[position - context:position + horizon].clone()            # (context + horizon,)
    observed = tokens[position + 1:position + horizon + 1]                     # (horizon,) x_{j+1..j+horizon}
    base = _log_probs(model, window[None], context - 1)[0]                     # (horizon + 1, V)
    prior, own = base[0].exp(), base[1:]
    a = int(window[context])
    r_a = float(prior[a])
    surprisal = -float(base[0, a])
    rest = prior.clone()
    rest[a] = 0.0
    mass = float(rest.sum())
    nll = [-float(own[lag, int(observed[lag])]) for lag in range(horizon)]
    if mass <= 1e-12:
        return {"kl": [0.0] * horizon, "gain": [0.0] * horizon, "nll": nll, "pmi": 0.0, "surprisal": surprisal,
                "n_candidates": 0}
    if n_substitutes is None:
        candidates = torch.nonzero(rest > 0).squeeze(-1)
        weights = rest[candidates]
    else:
        draws = torch.multinomial(rest / mass, int(n_substitutes), replacement=True, generator=generator)
        candidates, counts = torch.unique(draws, return_counts=True)
        weights = counts.double() * (1.0 - r_a) / int(n_substitutes)
    windows = window.repeat(candidates.numel(), 1)
    windows[:, context] = candidates
    others = torch.cat([_log_probs(model, windows[s:s + batch_size], context)
                        for s in range(0, windows.shape[0], batch_size)], dim=0)   # (M, horizon, V)
    table = torch.cat([own[None], others], dim=0)                                  # (M + 1, horizon, V)
    log_weights = torch.cat([weights.new_tensor([r_a]), weights]).log()            # (M + 1,)
    kl: List[float] = []
    gain: List[float] = []
    seen = torch.zeros_like(log_weights)                                           # log p of the tokens in between
    for lag in range(horizon):
        posterior = torch.log_softmax(log_weights + seen, dim=0)
        mixture = torch.logsumexp(posterior[:, None] + table[:, lag], dim=0)       # (V,)
        p = table[0, lag].exp()
        kl.append(float(torch.where(p > 0, p * (table[0, lag] - mixture), torch.zeros_like(p)).sum()))
        nxt = int(observed[lag])
        gain.append(float(table[0, lag, nxt] - mixture[nxt]))
        seen = seen + table[:, lag, nxt]
    return {"kl": kl, "gain": gain, "nll": nll, "pmi": sum(gain), "surprisal": surprisal,
            "n_candidates": int(candidates.numel())}


# ----------------------------------------------------------------------------------------------
# Loss by context length
# ----------------------------------------------------------------------------------------------

def context_losses(
    model:    torch.nn.Module,
    stream:   torch.Tensor,            # (T,) token ids
    targets:  Sequence[int],           # stream positions t of the predicted tokens
    contexts: Sequence[int],           # numbers of preceding tokens k

    *,
    batch_tokens: int = 4096,
    max_batch:    int = 64,
    progress:     Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:                       # (targets, contexts) -log p(x_t | x_{t-k..t-1})
    r"""The loss of the same target tokens when the model is given exactly :math:`k` preceding tokens.

    The drop from one :math:`k` to the next is what that band of distances adds for those targets:
    :math:`\mathbb E[\mathrm{NLL}(k_1) - \mathrm{NLL}(k_2)]` estimates
    :math:`I(x_t; x_{t-k_2..t-k_1-1}\mid x_{t-k_1..t-1})` when the model is calibrated.
    """
    index = np.asarray(targets, dtype=np.int64)
    if index.min() < max(contexts) or index.max() >= int(stream.numel()) or min(contexts) < 1:
        raise ValueError("every target needs its longest context inside the stream")
    out = np.empty((index.size, len(contexts)))
    for column, k in enumerate(contexts):
        batch = max(1, min(int(max_batch), int(batch_tokens) // int(k)))
        for s in range(0, index.size, batch):
            chunk = index[s:s + batch]
            windows = torch.stack([stream[t - k:t] for t in chunk]).long()         # (B, k)
            log_probs = _log_probs(model, windows, k - 1)[:, 0]                     # (B, V)
            observed = stream[torch.as_tensor(chunk)].long()[:, None]
            out[s:s + batch, column] = -log_probs.gather(-1, observed)[:, 0].numpy()
        if progress is not None:
            progress(column + 1, len(contexts))
    return out


def compare_context_losses(
    first:  np.ndarray,                # (targets, contexts) losses of the first model
    second: np.ndarray,                # the second model's, same targets and contexts

    *,
    contexts:  Sequence[int],
    token_ids: np.ndarray,             # (targets,) the predicted tokens
    decode:    Callable[[int], str],
    pivot:     int,
) -> Dict[str, Any]:
    r"""The loss gap first minus second at every context length, and how much each band of distances adds to it.

    Standard errors are over targets, paired. ``by_class`` splits by the predicted token's class the gap at
    ``pivot``, the gap at the longest context, and their difference.
    """
    contexts = [int(k) for k in contexts]
    if pivot not in contexts:
        raise ValueError(f"pivot {pivot} is not one of the contexts {contexts}")
    gap = np.asarray(first) - np.asarray(second)                           # (T, C)
    added = np.diff(gap, axis=1)                                           # (T, C - 1)
    at = contexts.index(pivot)
    n = gap.shape[0]
    sem = lambda x: (x.std(axis=0, ddof=1) / math.sqrt(n)) if n > 1 else np.full(x.shape[1:], math.nan)
    beyond = gap[:, -1] - gap[:, at]
    return {"targets": int(n), "contexts": contexts, "pivot": int(pivot),
            "loss_first": np.asarray(first).mean(0).tolist(), "loss_second": np.asarray(second).mean(0).tolist(),
            "gap": gap.mean(0).tolist(), "gap_sem": sem(gap).tolist(),
            "gap_added_by_band": added.mean(0).tolist(), "gap_added_by_band_sem": sem(added).tolist(),
            "gap_added_beyond_pivot": float(beyond.mean()), "gap_added_beyond_pivot_sem": float(sem(beyond)),
            "by_class": class_table(token_ids, {"gap_at_pivot": gap[:, at], "gap_at_longest": gap[:, -1],
                                                "gap_added_beyond_pivot": beyond}, decode)}


# ----------------------------------------------------------------------------------------------
# Which tokens
# ----------------------------------------------------------------------------------------------

def token_class(piece: str) -> str:
    r"""A coarse class of a decoded token string."""
    stripped = piece.strip()
    if not stripped:
        return "newline" if "\n" in piece else "whitespace"
    if not any(c.isalnum() for c in stripped):
        return "punctuation"
    if any(c.isdigit() for c in stripped):
        return "number"
    if stripped.lower() in FUNCTION_WORDS:
        return "function word"
    if not piece.startswith(" "):
        return "word piece"
    return "capitalized word" if stripped[0].isupper() else "content word"


def rank_types(token_ids: np.ndarray, values: np.ndarray, *, min_count: int) -> List[Dict[str, Any]]:
    r"""Mean of ``values`` per token type with at least ``min_count`` occurrences, largest first."""
    rows = []
    for token in np.unique(token_ids):
        x = values[token_ids == token]
        if x.size >= max(1, min_count):
            sem = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")
            rows.append({"token_id": int(token), "count": int(x.size), "mean": float(x.mean()), "sem": sem})
    return sorted(rows, key=lambda row: -row["mean"])


def class_table(
    token_ids: np.ndarray,                 # (S,)
    columns:   Dict[str, np.ndarray],      # name -> (S,) per-occurrence values
    decode:    Callable[[int], str],
) -> List[Dict[str, Any]]:
    r"""Occurrence count and the mean (with standard error) of every column per :func:`token_class`."""
    classes = np.array([token_class(decode(int(t))) for t in token_ids])
    rows = []
    for name in sorted(set(classes.tolist())):
        mask = classes == name
        row: Dict[str, Any] = {"class": name, "count": int(mask.sum())}
        for key, values in columns.items():
            x = np.asarray(values)[mask]
            row[key] = float(x.mean())
            row[f"{key}_sem"] = float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------
# One record per token occurrence
# ----------------------------------------------------------------------------------------------

def edge_records(
    model:  torch.nn.Module,
    stream: torch.Tensor,            # (T,) token ids

    *,
    starts:       Sequence[int],
    length:       int,
    max_distance: int,
    progress:     Optional[Callable[[int, int], None]] = None,
) -> Dict[str, np.ndarray]:
    r"""For every sender with ``max_distance`` receivers after it inside its window, what it sends each layer.

    ``info`` (S, layers) is :math:`\sum_{i=j+1}^{j+h} I(j\to i)` in nats and ``weight`` (S, layers) the same sum of
    the head-averaged routing weights. ``by_distance`` (layers, h) is the mean of :math:`I(j\to j+d)`.
    """
    h = int(max_distance)
    n_senders = int(length) - h
    if n_senders < 1:
        raise ValueError("length must exceed max_distance")
    token_id, position, info_rows, weight_rows, profiles = [], [], [], [], []
    for n, start in enumerate(starts):
        window = stream[int(start):int(start) + int(length)].long()
        layers = capture_layer_inputs(model, window)
        sent, weights, profile = [], [], []
        for layer in layers:
            information = edge_information(layer.factor, layer.beta, layer.send, layer.receive,
                                           residual=layer.residual, max_distance=h)        # (N, N)
            mean_beta = layer.beta.mean(0)                                                  # (N, N)
            sent.append(torch.stack([information[j + 1:j + h + 1, j].sum() for j in range(n_senders)]))
            weights.append(torch.stack([mean_beta[j + 1:j + h + 1, j].sum() for j in range(n_senders)]))
            profile.append(torch.stack([information.diagonal(-d).mean() for d in range(1, h + 1)]))
        token_id.append(window[:n_senders].numpy())
        position.append(np.arange(n_senders) + int(start))
        info_rows.append(torch.stack(sent, dim=1).numpy())
        weight_rows.append(torch.stack(weights, dim=1).numpy())
        profiles.append(torch.stack(profile).numpy())
        if progress is not None:
            progress(n + 1, len(starts))
    return {"token_id": np.concatenate(token_id), "position": np.concatenate(position),
            "info": np.concatenate(info_rows), "weight": np.concatenate(weight_rows),
            "by_distance": np.mean(profiles, axis=0)}


def substitution_records(
    model:     torch.nn.Module,
    stream:    torch.Tensor,           # (T,) token ids
    positions: Sequence[int],

    *,
    context:       int,
    horizon:       int,
    n_substitutes: Optional[int],
    seed:          int,
    batch_size:    int = 32,
    progress:      Optional[Callable[[int, int], None]] = None,
) -> Dict[str, np.ndarray]:
    r""":func:`token_information` at each position; the draws of a position depend on ``seed`` and it alone."""
    rows: List[Dict[str, Any]] = []
    for n, position in enumerate(positions):
        generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(position))
        rows.append(token_information(model, stream, int(position), context=context, horizon=horizon,
                                      n_substitutes=n_substitutes, generator=generator, batch_size=batch_size))
        if progress is not None:
            progress(n + 1, len(positions))
    index = np.asarray(positions, dtype=np.int64)
    return {"token_id": stream[torch.as_tensor(index)].long().numpy(), "position": index,
            **{key: np.array([row[key] for row in rows])
               for key in ("kl", "gain", "nll", "pmi", "surprisal", "n_candidates")}}


def compare_substitution(
    first:  Dict[str, np.ndarray],
    second: Dict[str, np.ndarray],
    decode: Callable[[int], str],
) -> Dict[str, Any]:
    r"""Split the loss gap between two models, at the same positions, by what each gets from the measured token.

    For every predicted token, :math:`\mathrm{NLL}_1 - \mathrm{NLL}_2
    = (\mathrm{NLL}^{\setminus j}_1 - \mathrm{NLL}^{\setminus j}_2) + (\mathrm{gain}_2 - \mathrm{gain}_1)`,
    where :math:`\mathrm{NLL}^{\setminus j} = \mathrm{NLL} + \mathrm{gain}` is the loss with token :math:`j`
    unknown: ``gap`` = ``gap_without_token`` + ``extra_from_token``. Positive ``gap`` means the second model
    predicts better. Standard errors are over positions (paired).
    """
    if not np.array_equal(first["position"], second["position"]):
        raise ValueError("the two records must be taken at the same positions")
    gap = np.asarray(first["nll"]) - np.asarray(second["nll"])            # (P, H)
    extra = np.asarray(second["gain"]) - np.asarray(first["gain"])        # (P, H)
    n = gap.shape[0]
    sem = lambda x: (x.std(axis=0, ddof=1) / math.sqrt(n)) if n > 1 else np.full(x.shape[1:], math.nan)
    columns = {"gap": gap.sum(1), "extra": extra.sum(1),
               "gain_first": np.asarray(first["gain"]).sum(1), "gain_second": np.asarray(second["gain"]).sum(1)}
    return {"positions": int(n),
            "gap_by_lag": gap.mean(0).tolist(), "gap_by_lag_sem": sem(gap).tolist(),
            "extra_from_token_by_lag": extra.mean(0).tolist(), "extra_from_token_by_lag_sem": sem(extra).tolist(),
            "gap_without_token_by_lag": (gap - extra).mean(0).tolist(),
            "gap": float(gap.sum(1).mean()), "gap_sem": float(sem(gap.sum(1))),
            "extra_from_token": float(extra.sum(1).mean()), "extra_from_token_sem": float(sem(extra.sum(1))),
            "by_class": class_table(first["token_id"], columns, decode)}


# ----------------------------------------------------------------------------------------------
# A saved run
# ----------------------------------------------------------------------------------------------

def _load_run(run_dir: Path, checkpoint: str, split: str, cache_dir: "Optional[str | Path]",
              drop_unknown_config_fields: bool) -> tuple:
    r"""``(model, stream, stream record, byte decoder, run info)`` of a saved run of either family, on the CPU."""
    from vfe3.data.datasets import get_tiktoken_byte_decoder
    from vfe3.posthoc import streams as st
    from vfe3.posthoc.evaluate import load_model

    info = st.load_run_info(run_dir, checkpoint, drop_unknown_config_fields=drop_unknown_config_fields)
    stream, record = st.resolve_stream(info, split, cache_dir=None if cache_dir is None else Path(cache_dir))
    loaded = load_model(run_dir, checkpoint, device=torch.device("cpu"),
                        drop_unknown_config_fields=drop_unknown_config_fields)
    decoder = get_tiktoken_byte_decoder(info.dataset)
    if decoder is None:
        raise ValueError(f"no byte decoder for dataset {info.dataset!r}")
    return loaded.model, stream.long(), record, decoder, info


def _sample_positions(total: int, positions: int, context: int, horizon: int, seed: int) -> np.ndarray:
    r"""Distinct stream positions, each with ``context`` tokens before it and ``horizon`` after, sorted."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.arange(context, total - horizon - 1), size=positions, replace=False))


def run_checkpoint_comparison(
    first_run:  "str | Path",
    second_run: "str | Path",
    out_dir:    "str | Path",

    *,
    checkpoint:  str = "best_model.pt",
    split:       str = "validation",
    positions:   int = 2000,
    context:     int = 64,
    horizon:     int = 8,
    substitutes: Optional[int] = 32,
    batch_size:  int = 32,
    seed:        int = 0,
    cache_dir:   "Optional[str | Path]" = None,
    drop_unknown_config_fields: bool = True,
    log:         Callable[[str], None] = print,
) -> Dict[str, Any]:
    r"""The substitution measure on two runs at the same positions, and :func:`compare_substitution` of the two."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, names, digests = [], [], []
    for run_dir in (Path(first_run), Path(second_run)):
        model, stream, stream_record, decoder, _ = _load_run(run_dir, checkpoint, split, cache_dir,
                                                             drop_unknown_config_fields)
        digests.append(stream_record["content_sha256"])
        if digests[-1] != digests[0]:
            raise ValueError("the two runs were evaluated on different token streams")
        chosen = _sample_positions(int(stream.numel()), positions, context, horizon, seed)
        started = time.perf_counter()

        def show(done: int, of: int) -> None:
            if done % 100 == 0 or done == of:
                log(f"[information] {run_dir.name} position {done}/{of}  {time.perf_counter() - started:.0f} s")

        records.append(substitution_records(model, stream, chosen.tolist(), context=context, horizon=horizon,
                                            n_substitutes=substitutes, seed=seed, batch_size=batch_size,
                                            progress=show))
        names.append(run_dir.name)
        np.savez_compressed(out_dir / f"{run_dir.name}_{split}_compare.npz", **records[-1])
        del model

    def decode(token: int) -> str:
        return decoder([token]).decode("utf-8", errors="replace")

    report = {"first": names[0], "second": names[1], "split": split,
              "settings": {"positions": positions, "context": context, "horizon": horizon,
                           "substitutes": substitutes, "seed": seed},
              "mean_nll_by_lag": {n: r["nll"].mean(0).tolist() for n, r in zip(names, records)},
              **compare_substitution(records[0], records[1], decode)}
    dest = out_dir / f"compare_{names[0]}__{names[1]}_{split}.json"
    dest.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"[information] wrote {dest}")
    return report


def run_checkpoint_context_comparison(
    first_run:  "str | Path",
    second_run: "str | Path",
    out_dir:    "str | Path",

    *,
    checkpoint:   str = "best_model.pt",
    split:        str = "validation",
    targets:      int = 2000,
    contexts:     Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    pivot:        int = 8,
    batch_tokens: int = 4096,
    seed:         int = 0,
    cache_dir:    "Optional[str | Path]" = None,
    drop_unknown_config_fields: bool = True,
    log:          Callable[[str], None] = print,
) -> Dict[str, Any]:
    r""":func:`context_losses` of two runs on the same target tokens, and :func:`compare_context_losses`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    losses, names, digests = [], [], []
    for run_dir in (Path(first_run), Path(second_run)):
        model, stream, stream_record, decoder, _ = _load_run(run_dir, checkpoint, split, cache_dir,
                                                             drop_unknown_config_fields)
        digests.append(stream_record["content_sha256"])
        if digests[-1] != digests[0]:
            raise ValueError("the two runs were evaluated on different token streams")
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(np.arange(max(contexts), int(stream.numel())), size=targets, replace=False))
        started = time.perf_counter()

        def show(done: int, of: int) -> None:
            log(f"[information] {run_dir.name} context {contexts[done - 1]} ({done}/{of})  "
                f"{time.perf_counter() - started:.0f} s")

        losses.append(context_losses(model, stream, chosen, contexts, batch_tokens=batch_tokens, progress=show))
        names.append(run_dir.name)
        np.savez_compressed(out_dir / f"{run_dir.name}_{split}_context.npz", position=chosen,
                            contexts=np.asarray(contexts), nll=losses[-1])
        token_ids = stream[torch.as_tensor(chosen)].numpy()
        del model

    def decode(token: int) -> str:
        return decoder([token]).decode("utf-8", errors="replace")

    report = {"first": names[0], "second": names[1], "split": split, "seed": seed,
              **compare_context_losses(losses[0], losses[1], contexts=contexts, token_ids=token_ids, decode=decode,
                                       pivot=pivot)}
    dest = out_dir / f"context_{names[0]}__{names[1]}_{split}.json"
    dest.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"[information] wrote {dest}")
    return report


def run_checkpoint_information(
    run_dir: "str | Path",
    out_dir: "str | Path",

    *,
    checkpoint:       str = "best_model.pt",
    split:            str = "validation",
    edge_windows:     int = 16,
    edge_distance:    int = 16,
    positions:        int = 400,
    context:          int = 64,
    horizon:          int = 8,
    substitutes:      Optional[int] = 32,
    batch_size:       int = 32,
    seed:             int = 0,
    min_count:        int = 5,
    cache_dir:        "Optional[str | Path]" = None,
    drop_unknown_config_fields: bool = True,
    log:              Callable[[str], None] = print,
) -> Dict[str, Any]:
    r"""Both measures on a saved run's evaluation stream; writes per-occurrence arrays and a JSON summary."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, stream, stream_record, decoder, info = _load_run(run_dir, checkpoint, split, cache_dir,
                                                            drop_unknown_config_fields)

    def decode(token: int) -> str:
        return decoder([token]).decode("utf-8", errors="replace")

    name = f"{run_dir.name}_{split}"
    length, total = info.seq_len, int(stream.numel())
    report: Dict[str, Any] = {
        "run": run_dir.name, "run_dir": str(run_dir), "checkpoint": checkpoint, "split": split,
        "stream_status": stream_record.get("status"), "routing": model.relational_operators_by_layer[0].routing,
        "settings": {"edge_windows": edge_windows, "edge_distance": edge_distance, "window_length": length,
                     "positions": positions, "context": context, "horizon": horizon, "substitutes": substitutes,
                     "seed": seed, "min_count": min_count}}

    def reporter(what: str, every: int) -> Callable[[int, int], None]:
        started = time.perf_counter()

        def show(done: int, of: int) -> None:
            if done % every == 0 or done == of:
                log(f"[information] {what} {done}/{of}  {time.perf_counter() - started:.0f} s")
        return show

    def types(ids: np.ndarray, values: np.ndarray) -> List[Dict[str, Any]]:
        return [{"token": decode(row["token_id"]), "class": token_class(decode(row["token_id"])), **row}
                for row in rank_types(ids, values, min_count=min_count)]

    def save() -> None:
        (out_dir / f"{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    if edge_windows:
        starts = np.linspace(0, total - length - 1, edge_windows).astype(np.int64)
        edges = edge_records(model, stream, starts=starts, length=length, max_distance=edge_distance,
                             progress=reporter("attention edges, window", 1))
        np.savez_compressed(out_dir / f"{name}_edges.npz", **edges)
        sent, weight = edges["info"].sum(1), edges["weight"].mean(1)
        report["edges"] = {
            "senders": int(sent.size), "mean_sent_nats": float(sent.mean()),
            "mean_sent_nats_by_layer": edges["info"].mean(0).tolist(),
            "mean_nats_by_distance_and_layer": edges["by_distance"].tolist(),
            "correlation_with_routing_weight": float(np.corrcoef(sent, weight)[0, 1]),
            "by_class": class_table(edges["token_id"], {"sent_nats": sent, "routing_weight": weight}, decode),
            "by_type": types(edges["token_id"], sent)}
        save()

    if positions:
        chosen = _sample_positions(total, positions, context, horizon, seed)
        records = substitution_records(model, stream, chosen.tolist(), context=context, horizon=horizon,
                                       n_substitutes=substitutes, seed=seed, batch_size=batch_size,
                                       progress=reporter("substitution, position", 25))
        np.savez_compressed(out_dir / f"{name}_substitution.npz", **records)
        nats, surprisal = records["kl"].sum(1), records["surprisal"]
        report["substitution"] = {
            "positions": int(nats.size), "mean_nats": float(nats.mean()),
            "mean_nats_by_lag": records["kl"].mean(0).tolist(), "mean_pmi": float(records["pmi"].mean()),
            "mean_surprisal": float(surprisal.mean()),
            "by_class": class_table(records["token_id"],
                                    {"nats": nats, "pmi": records["pmi"], "surprisal": surprisal}, decode),
            "by_type": types(records["token_id"], nats),
            "extremes": [{"position": int(records["position"][k]), "token": decode(int(records["token_id"][k])),
                          "before": decoder(stream[int(records["position"][k]) - 12:int(records["position"][k])]
                                            .tolist()).decode("utf-8", errors="replace"),
                          "nats": float(nats[k]), "surprisal": float(surprisal[k])}
                         for k in np.concatenate([np.argsort(-nats)[:15], np.argsort(nats)[:15]])]}
        save()

    log(f"[information] wrote {out_dir / name}.json")
    return report
