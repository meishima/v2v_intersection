"""Simulator-free tests for collision geometry, routes and the energy model."""

import math

import pytest
import torch

from v2v_intersection.tasks.intersection_marl_direct.collision import pairwise_obb_clearance
from v2v_intersection.tasks.intersection_marl_direct.eco_metrics import compute_vt_cpem_power_kw
from v2v_intersection.tasks.intersection_marl_direct.road_network import IntersectionRoadNetwork, RoadGeometryCfg

pytestmark = pytest.mark.unit


def _clearance(x: float, y: float, yaw: float) -> float:
    """Clearance between a car at the origin and one at (x, y, yaw), checked for symmetry."""
    c = pairwise_obb_clearance(
        torch.tensor([[0.0, x]]), torch.tensor([[0.0, y]]), torch.tensor([[0.0, yaw]]), half_length=2.0, half_width=0.9
    )
    assert c[0, 0, 1].item() == pytest.approx(c[0, 1, 0].item(), abs=1e-5)
    return c[0, 0, 1].item()


@pytest.mark.parametrize(
    ("pose", "expected"),
    [
        ((5.0, 0.0, 0.0), 1.0),  # nose to tail
        ((0.0, 2.8, 0.0), 1.0),  # side by side
        ((0.0, 3.9, math.pi / 2), 1.0),  # T-bone
        ((2.8, 2.8, math.pi / 2), -0.1),  # corner overlap that a 3-circle model misses
    ],
)
def test_car_clearance(pose, expected):
    assert _clearance(*pose) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("maneuver", [0, 1, 2])
def test_routes_start_centered_and_aligned(maneuver):
    road = IntersectionRoadNetwork(RoadGeometryCfg(), device="cpu")
    approaches = torch.arange(4)
    x, y, yaw = road.get_spawn_pose(approaches)
    proj = road.project(x, y, yaw, approaches, torch.full((4,), maneuver))
    for key in ("progress_s", "cross_track_err", "heading_err"):
        assert torch.allclose(proj[key], torch.zeros(4), atol=1e-4)


def test_energy_model_signs():
    power = compute_vt_cpem_power_kw(torch.tensor([10.0, 10.0, 0.0]), torch.tensor([1.0, -2.0, 0.0]))
    assert power[0] > 0.0  # accelerating draws energy
    assert power[1] < 0.0  # braking regenerates
    assert power[2].item() == pytest.approx(0.7)  # standing still only uses auxiliaries


@pytest.mark.parametrize("maneuver", [0, 1, 2])
def test_pose_at_inverts_project(maneuver):
    road = IntersectionRoadNetwork(RoadGeometryCfg(), device="cpu")
    s = torch.linspace(0.5, 83.5, 60).expand(4, -1)
    approaches = torch.arange(4).unsqueeze(-1).expand_as(s)
    maneuvers = torch.full_like(approaches, maneuver)
    proj = road.project(*road.pose_at(s, approaches, maneuvers), approaches, maneuvers)
    assert torch.allclose(proj["progress_s"], s, atol=1e-2)
    assert torch.allclose(proj["cross_track_err"], torch.zeros_like(s), atol=1e-2)
    assert torch.allclose(proj["heading_err"], torch.zeros_like(s), atol=1e-2)
