"""A learning step with an invalid gradient must not change the network."""

import pytest
import torch

from v2v_intersection.tasks.intersection_marl_direct.shared_policy import skip_invalid_steps


def _step(parameter: torch.nn.Parameter, optimizer: torch.optim.Optimizer, gradient: float) -> None:
    parameter.grad = torch.tensor([1.0, gradient])
    optimizer.step()


def test_invalid_step_is_skipped_and_learning_goes_on():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    skip_invalid_steps(optimizer)
    _step(parameter, optimizer, 1.0)
    before = parameter.detach().clone()
    for gradient in (float("nan"), float("inf")):
        _step(parameter, optimizer, gradient)
        assert torch.equal(parameter, before)
    _step(parameter, optimizer, 1.0)
    assert torch.isfinite(parameter).all() and (parameter < before).all()


def test_training_stops_when_gradients_stay_invalid():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    skip_invalid_steps(optimizer, max_in_a_row=3)
    with pytest.raises(RuntimeError, match="stay invalid"):
        for _ in range(3):
            _step(parameter, optimizer, float("nan"))
