"""Export the driving network of a checkpoint for use outside the simulator.

Example:
    python scripts/export_model.py logs/skrl/v2v_intersection_mappo/<RUN>/checkpoints/agent_<STEP>.pt models/eight_car

Writes <OUTPUT>.pt (the driving networks only, usable with evaluate.py and play.py but not for more training) and
one .onnx file per network. The .onnx networks include the normalization of the observation and map observations of
shape (cars, inputs) to throttle in [-1, 1] (cars, 1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator


class Actor(torch.nn.Module):
    def __init__(self, saved: dict):
        super().__init__()
        weights, scaler = saved["policy"], saved["observation_preprocessor"]
        self.register_buffer("mean", scaler["running_mean"].float())
        self.register_buffer("std", scaler["running_variance"].float().sqrt() + 1e-8)
        layers: list[torch.nn.Module] = []
        for i in (0, 2, 4):
            weight = weights[f"net_container.{i}.weight"]
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
            layer.load_state_dict({"weight": weight, "bias": weights[f"net_container.{i}.bias"]})
            layers += [layer, torch.nn.ELU()]
        self.net = torch.nn.Sequential(*layers[:-1])

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((observation - self.mean) / self.std, -5.0, 5.0)
        return torch.clamp(self.net(x), -1.0, 1.0)


def export(actor: Actor, path: Path) -> float:
    """Write the network and return its largest deviation from the original on 10,000 random observations."""
    example = actor.mean.unsqueeze(0).repeat(2, 1)
    torch.onnx.export(
        actor,
        (example,),
        path,
        input_names=["observation"],
        output_names=["throttle"],
        dynamic_shapes={"observation": {0: torch.export.Dim("cars")}},
        dynamo=True,
        external_data=False,
    )
    model = onnx.load(path)
    onnx.checker.check_model(model)
    noise = torch.randn((10000, actor.mean.numel()), generator=torch.Generator().manual_seed(0))
    observation = actor.mean + 2.0 * noise * actor.std
    result = ReferenceEvaluator(model).run(None, {"observation": observation.numpy()})[0]
    return float(np.abs(result - actor(observation).numpy()).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="path without file extension")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    networks = {name: saved for name, saved in checkpoint.items() if "policy" in saved}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    keep = ("policy", "observation_preprocessor")
    torch.save({name: {key: saved[key] for key in keep} for name, saved in networks.items()}, f"{args.output}.pt")
    with torch.inference_mode():
        for name, saved in networks.items():
            path = Path(f"{args.output}.onnx" if len(networks) == 1 else f"{args.output}_{name}.onnx")
            print(f"{path}: largest deviation from the original {export(Actor(saved).eval(), path):.1e}")


if __name__ == "__main__":
    main()
