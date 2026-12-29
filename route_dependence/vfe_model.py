r"""A same-value reference-mean adapter for the selected VFE3 checkpoint.

The state is ``[xi, log(sigma_local)]``, where ``xi = U^{-1} mu`` and
``sigma_local`` contains the trained family's local diagonal variances.
Mean probes have zero covariance components, but all 2K tangent components
propagate through an intermediate vertex. This retains mean-to-covariance-to-
routing paths without introducing redundant dense reference covariances.
"""

import dataclasses
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from torch import Tensor, nn

from vfe3.belief import BeliefState
from vfe3.free_energy import attention_tau, attention_weights
from vfe3.gradients.relational import clamped_routing_cost, relational_score
from vfe3.model.block import _as_coeff, vfe_block
from vfe3.model.frame_actions import frame_matvec
from vfe3.model.model import VFEModel
from vfe3.model.relational_operators import strictly_causal_routing_prior
from vfe3.posthoc.evaluate import load_model
from vfe3.posthoc.streams import config_from_bundle
from vfe3.relational_scoring import diagonal_moments_kernel, set_diagonal_moments_kernel
from vfe3 import relational_scoring
from vfe3.runtime import ieee_fp32_matmul


def _plain_score_autograd(body: Callable[..., Tensor], *inputs: Tensor) -> Tensor:
    """Keep the native fp32 score formula's complete autograd graph for JVPs."""
    with ieee_fp32_matmul():
        return body(*inputs)


def _plain_pair_kl_autograd(operands: Callable[..., tuple[Tensor, Tensor, Tensor]], r: int, *inputs: Tensor) -> Tensor:
    """The pair-KL grid with its complete autograd graph, in place of the once-differentiable expansion."""
    with ieee_fp32_matmul():
        return relational_scoring._pair_kl_grid(*operands(*inputs[:-1]), inputs[-1], r)


@contextmanager
def _jvp_moments() -> Iterator[None]:
    """Use the differentiable torch formula; restore the process kernel policy.

    The selected checkpoint's fused Triton moment backward is explicitly
    once-differentiable. Reverse-over-reverse JVPs require the torch route.
    This changes reduction arithmetic; native-forward parity must be checked.
    """
    previous = diagonal_moments_kernel()
    previous_score = relational_scoring._ieee_fp32_autograd
    previous_pair_kl = relational_scoring._pair_kl_autograd
    set_diagonal_moments_kernel("torch")
    # The production recomputation and pair-KL wrappers have @once_differentiable backward.
    # functional.jvp can silently return zero through it. Under the experiment's
    # highest-precision policy, plain body autograd has the same fp32 operations.
    relational_scoring._ieee_fp32_autograd = _plain_score_autograd
    relational_scoring._pair_kl_autograd = _plain_pair_kl_autograd
    try:
        yield
    finally:
        set_diagonal_moments_kernel(previous)
        relational_scoring._ieee_fp32_autograd = previous_score
        relational_scoring._pair_kl_autograd = previous_pair_kl


class VFEAdapter:
    """Measure actual local-coordinate blocks in fixed reference mean charts.

    Supported scope matches the author-selected diagonal, predictive-kernel,
    exponential-link checkpoint. Loading and executing a production checkpoint
    belongs to the separately approved GPU run, never a CPU unit test.
    """

    def __init__(
        self, run_dir: Path, device: str, trained: bool, seed: int,
        checkpoint: str = "best_model.pt",
    ) -> None:
        run_dir = Path(run_dir)
        if trained:
            loaded = load_model(run_dir, checkpoint, device=torch.device(device), precision="fp32")
            model = loaded.model
            self.load_notes = loaded.notes
        else:
            source = run_dir / "config.json"
            payload = json.loads(source.read_text(encoding="utf-8"))
            cfg, dropped = config_from_bundle(payload["config"], source=str(source))
            if dropped:
                raise ValueError(f"Unexpected discarded checkpoint configuration: {dropped!r}")
            cfg = dataclasses.replace(cfg, amp_dtype=None, fp32_matmul_precision="highest")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = VFEModel(cfg)
            model.to(torch.device(device)).eval()
            self.load_notes = ["Random initialization from the run's strict config.json."]
        if not isinstance(model, VFEModel):
            raise TypeError("VFEAdapter requires a VFEModel checkpoint.")
        self._configure(model)
        self.checkpoint = str(run_dir / checkpoint) if trained else None
        self.trained = trained
        self.seed = seed

    @classmethod
    def from_model(cls, model: VFEModel) -> "VFEAdapter":
        """Construct around an explicitly tiny model for bounded CPU tests."""
        result = cls.__new__(cls)
        result.load_notes = []
        result.checkpoint = None
        result.trained = False
        result.seed = None
        result._configure(model)
        return result

    def _configure(self, model: VFEModel) -> None:
        cfg = model.cfg
        required = {
            "attention_mode": "projected_predictive", "predictive_readout": "kernel",
            "predictive_covariance": "moment_matched", "family": "gaussian_diagonal",
            "block_coordinates": "local", "block_norm_covariance": "passthrough",
            "block_mlp_covariance": "passthrough", "block_mlp_mode": "coordinate",
            "content_link_edges": "off", "prior_handoff_sigma": 0.0,
            "use_cg_coupling": False, "per_type_hidden_bias": False,
        }
        mismatches = {key: (getattr(cfg, key), value) for key, value in required.items()
                      if getattr(cfg, key) != value}
        if mismatches:
            raise ValueError(f"VFE measurement adapter does not support this config: {mismatches!r}")
        if cfg.amp_dtype is not None:
            raise ValueError("VFE measurement adapter requires autocast off for replay parity.")
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.layers = list(range(cfg.n_layers))
        self.probe_width = cfg.embed_dim
        self.output_width = cfg.embed_dim
        self.state_description = "reference mean xi concatenated with log local diagonal variance"
        self.jvp_moments_kernel = "torch"
        self._context: dict[str, Any] | None = None
        self._factors: dict[int, tuple[list[Tensor], list[Tensor]]] = {}

    def _set_context(self, ids: Tensor, initial: BeliefState) -> None:
        n = ids.shape[0]
        rope = self.model._rope_rotation(n, ids.device)
        _, frame, value_frame = self.model._relational_frames(initial, rope)
        self._context = {
            "initial": initial,
            "frame": frame,
            "value_frame": value_frame,
            "prior": self.model._attention_log_prior(n, ids.device),
            "tau": attention_tau(
                _as_coeff(self.model.cfg.kappa_beta, ids.device), self.model.group.irrep_dims,
                device=ids.device,
            ),
        }

    def _require_context(self) -> dict[str, Any]:
        if self._context is None:
            raise RuntimeError("Call embed(ids) or native_hidden(ids) before evaluating a VFE block.")
        return self._context

    def _pack(self, belief: BeliefState) -> Tensor:
        context = self._require_context()
        frame = context["frame"]
        xi = frame_matvec(frame.inverse, belief.mu, frame.block_diagonal)
        return torch.cat((xi, belief.sigma.log()), dim=-1)[0]

    def _unpack(self, x: Tensor) -> BeliefState:
        context = self._require_context()
        if x.ndim != 2 or x.shape[-1] != 2 * self.probe_width:
            raise ValueError("Expected VFE state [token, 2K] with reference means and log variances.")
        xi, log_sigma = x.unsqueeze(0).split(self.probe_width, dim=-1)
        frame = context["frame"]
        mu = frame_matvec(frame.forward, xi, frame.block_diagonal)
        return context["initial"]._replace(mu=mu, sigma=log_sigma.exp())

    def embed(self, ids: Tensor) -> Tensor:
        """Return the trained first-block state and fix this window's frames."""
        if ids.ndim != 1:
            raise ValueError("Expected one unpadded token window [N].")
        with torch.no_grad():
            initial = self.model.prior_bank.encode(ids.unsqueeze(0))
            initial = initial._replace(
                phi=self.model._apply_pos_phi(initial.phi),
                right_phi=self.model._pos_phi_right(initial.phi),
            )
            self._set_context(ids, initial)
            return self._pack(initial).detach()

    def native_hidden(self, ids: Tensor) -> list[Tensor]:
        """Capture native block inputs/last output with the checkpoint kernel."""
        if ids.ndim != 1:
            raise ValueError("Expected one unpadded token window [N].")
        diagnostic: dict[str, Any] = {}
        with torch.no_grad():
            self.model.forward_beliefs(
                ids.unsqueeze(0), return_logits=False, capture={"diagnostic": diagnostic},
            )
            initial = diagnostic["initial_belief"]
            self._set_context(ids, initial)
            return [self._pack(belief).detach()
                    for belief in [initial, *diagnostic["layer_outputs"]]]

    def native_layer(self, layer: int, x: Tensor) -> Tensor:
        """Replay the ordinary block for native-forward comparison."""
        context = self._require_context()
        initial = context["initial"]
        output = vfe_block(
            self._unpack(x), initial.mu, initial.sigma, self.model.group, self.model.cfg,
            log_prior=context["prior"], block_norm=self.model.block_norm,
            block_mlp=self.model.block_mlps[layer] if self.model.block_mlps else None,
            relational_operators=self.model.relational_operators_by_layer[layer],
            relational_frame=context["frame"], relational_value_frame=context["value_frame"],
            tau=context["tau"],
        )
        return self._pack(output)

    def head_maps(self, layer: int) -> Tensor:
        r"""Return effective M_h = Otilde_h T_h, including the link chart."""
        sending_runs, receiving_runs = self._content_factors(layer)
        dtype = next(self.model.parameters()).dtype
        return torch.cat([
            receiving.to(dtype) @ sending.to(dtype)
            for sending, receiving in zip(sending_runs, receiving_runs)
        ])

    def _content_factors(self, layer: int) -> tuple[list[Tensor], list[Tensor]]:
        """Cache input-independent charts with frozen model parameters."""
        if layer not in self._factors:
            operators = self.model.relational_operators_by_layer[layer]
            with torch.no_grad():
                self._factors[layer] = operators.content_factor_runs()
        return self._factors[layer]

    def evaluate(
        self, layer: int, x: Tensor, freeze_routing: bool = False, bypass_local: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return the same block values with the requested derivative switches.

        Frozen beta is used in both moment outputs. Local bypass substitutes
        the identity derivative for the norm and the residual coordinate MLP,
        retaining their trained values. All covariance tangents remain live.
        """
        context = self._require_context()
        cfg = self.model.cfg
        operators = self.model.relational_operators_by_layer[layer]
        belief = self._unpack(x)
        mu, sigma = belief.mu, belief.sigma
        prior = context["prior"]
        with torch.autocast(device_type=mu.device.type, enabled=False), _jvp_moments():
            auxiliary: dict[str, Tensor] = {}
            raw = relational_score(
                mu, sigma, mu, sigma, context["frame"], operators,
                **({"row_invariant": True} if operators.kl_max_reference == "row_min" else {}),
                routing_aux=auxiliary,
            )
            score = clamped_routing_cost(
                raw, operators, kl_max=cfg.kl_max, log_prior=prior,
                key_log_volume=auxiliary.get("key_log_volume"),
            )
            beta = attention_weights(
                score, tau=operators.routing_temperature(context["tau"], mu.dtype), log_prior=prior,
            )
            if freeze_routing:
                beta = beta.detach()
            _, receive = self._content_factors(layer)
            mean = operators.predictive_content(mu, beta, context["value_frame"], receive)
            if operators.attention_residual:
                mean = mean + mu
            covariance = operators.predictive_covariance_update(
                mu, sigma, beta, context["value_frame"], receive,
                floor_anchor=context["initial"].sigma,
                causal_sources=strictly_causal_routing_prior(prior),
            )
            if self.model.block_norm is not None:
                normalized = self.model.block_norm(mean, covariance)
                mean = normalized.detach() + (mean - mean.detach()) if bypass_local else normalized
            if self.model.block_mlps:
                transformed = self.model.block_mlps[layer].forward_moments(mean, covariance).mu
                mean = transformed.detach() + (mean - mean.detach()) if bypass_local else transformed
            output = belief._replace(mu=mean, sigma=covariance)
            return self._pack(output), beta[0]
