"""Tiny VFE3 replay/JVP checks; production checkpoints never enter CPU tests."""

import torch

from route_dependence.core import jvp, probe_routes
from route_dependence.vfe_model import VFEAdapter
from tests.profiles import reference_k8_config
from vfe3.model.model import VFEModel


def test_vfe_measurement_bypasses_once_differentiable_score_wrapper() -> None:
    """Reverse-over-reverse JVP must traverse the score's recomputation seam."""
    from route_dependence.vfe_model import _jvp_moments
    from vfe3 import relational_scoring

    x = torch.tensor([.3,.7],requires_grad=True)

    def f(z: torch.Tensor) -> torch.Tensor:
        with _jvp_moments():
            return relational_scoring._ieee_fp32_autograd(lambda w:w.square(),z)

    actual = jvp(f,x,torch.ones_like(x))
    torch.testing.assert_close(actual,2*x)


def test_vfe_reference_replay_joint_tangent_and_finite_difference() -> None:
    torch.manual_seed(56)
    cfg = reference_k8_config(
        vocab_size=7, max_seq_len=5, n_layers=2, block_coordinates="local",
        block_norm_covariance="passthrough", block_mlp_covariance="passthrough",
        block_mlp_mode="coordinate", use_cg_coupling=False,
        per_type_hidden_bias=False, prior_handoff_sigma=0., amp_dtype=None,
        relational_diag_moments_kernel="torch", block_mlp_expansion=1,
    )
    adapter = VFEAdapter.from_model(VFEModel(cfg))
    ids = torch.tensor([0, 2, 4, 2, 6])
    hidden = adapter.native_hidden(ids)
    assert len(hidden) == 3 and hidden[0].shape == (5, 16)
    for layer in range(2):
        for frozen in (False, True):
            for bypass in (False, True):
                y, beta = adapter.evaluate(layer, hidden[layer], frozen, bypass)
                torch.testing.assert_close(y, hidden[layer+1], atol=2e-5, rtol=2e-5)
                assert beta.shape == (2, 5, 5)
        assert adapter.head_maps(layer).shape == (2, 8, 8)
    v = torch.zeros_like(hidden[0]); v[0, :8] = torch.arange(8).float().cos()
    f = lambda x: adapter.evaluate(0, x)[0]
    tangent = jvp(f, hidden[0], v)
    native_variable = hidden[0].detach().requires_grad_(True)
    native_output = adapter.native_layer(0,native_variable)
    output_weights = torch.arange(native_output.numel()).reshape_as(native_output).float().sin()
    native_gradient = torch.autograd.grad((native_output*output_weights).sum(),native_variable)[0]
    torch.testing.assert_close((tangent*output_weights).sum(),(native_gradient*v).sum(),atol=2e-4,rtol=2e-4)
    eps = 5e-4
    fd = (f(hidden[0]+eps*v)-f(hidden[0]-eps*v))/(2*eps)
    torch.testing.assert_close(tangent, fd, atol=3e-3, rtol=2e-2)
    assert tangent[:, 8:].norm() > 0
    beta_function = lambda z: adapter.evaluate(0,z)[1]
    beta_tangent = jvp(beta_function,hidden[0],v)
    assert beta_tangent.norm() > 1e-7
    variable = hidden[0].detach().requires_grad_(True)
    beta = beta_function(variable)
    weights = torch.arange(beta.numel()).reshape_as(beta).float().sin()
    gradient = torch.autograd.grad((beta*weights).sum(),variable)[0]
    torch.testing.assert_close((beta_tangent*weights).sum(),(gradient*v).sum(),atol=2e-6,rtol=2e-4)
    routes = probe_routes(f, lambda x: adapter.evaluate(1, x)[0],
                          hidden[0], hidden[1], 0, 4, torch.eye(8)[:2],
                          residual=False, output_width=8)
    torch.testing.assert_close(routes["all"].sum(0), routes["total"], atol=2e-4, rtol=2e-4)
