"""The exported .onnx networks must drive exactly like the .pt networks they come from."""

from pathlib import Path

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
MODELS = Path(__file__).resolve().parent.parent / "models"

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("name", "network", "inputs"), [("eight_car", "car", 145), ("four_car", "car_0", 81)])
def test_onnx_matches_pytorch(name: str, network: str, inputs: int):
    from onnx.reference import ReferenceEvaluator

    saved = torch.load(MODELS / f"{name}.pt", map_location="cpu", weights_only=True)
    weights, scaler = saved[network]["policy"], saved[network]["observation_preprocessor"]
    observation = torch.randn((50, inputs), generator=torch.Generator().manual_seed(0))
    x = (observation - scaler["running_mean"].float()) / (scaler["running_variance"].float().sqrt() + 1e-8)
    x = x.clamp(-5.0, 5.0)
    for i in (0, 2, 4):
        x = x @ weights[f"net_container.{i}.weight"].T + weights[f"net_container.{i}.bias"]
        x = torch.nn.functional.elu(x) if i < 4 else x.clamp(-1.0, 1.0)

    path = MODELS / (f"{name}.onnx" if len(saved) == 1 else f"{name}_{network}.onnx")
    throttle = ReferenceEvaluator(onnx.load(path)).run(None, {"observation": observation.numpy()})[0]
    assert throttle.shape == (50, 1)
    assert np.abs(throttle - x.numpy()).max() < 1e-4
