"""Simulator-free tests for the traffic light baseline."""

import pytest
import torch

from v2v_intersection.tasks.intersection_marl_direct.eco_metrics import (
    compute_vt_cpem_power_kw,
    petrol_emissions_g_per_s,
    petrol_speed_change_g,
    speed_change_energy_wh,
)
from v2v_intersection.tasks.intersection_marl_direct.traffic_light import (
    GREEN,
    RED,
    YELLOW,
    DriverCfg,
    SignalPlan,
    idm_accel,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("cycle_s", "split", "green_s"), [(60.0, False, 25.0), (80.0, True, 15.0)])
def test_signal_plan_is_safe_and_fair(cycle_s, split, green_s):
    plan = SignalPlan.from_cycle(cycle_s, split)
    step = 0.1
    colors = plan.colors(torch.arange(0.0, cycle_s, step) + step / 2)

    # Crossing roads are never both allowed to drive, and neither are opposite roads in a split plan
    moving = colors != RED
    crossing = [(0, 1), (0, 3), (2, 1), (2, 3)] + ([(0, 2), (1, 3)] if split else [])
    assert not any((moving[:, a] & moving[:, b]).any() for a, b in crossing)
    # Every road gets the same green and yellow time per cycle
    assert ((colors == GREEN).sum(dim=0) * step).tolist() == pytest.approx([green_s] * 4, abs=0.2)
    assert ((colors == YELLOW).sum(dim=0) * step).tolist() == pytest.approx([plan.yellow_s] * 4, abs=0.2)


def test_signal_plan_rejects_too_short_cycles():
    with pytest.raises(ValueError, match="green"):
        SignalPlan.from_cycle(15.0)


@pytest.mark.parametrize("speed", [4.5, 8.0, 13.89])
def test_driver_stops_before_the_line(speed):
    cfg, dt = DriverCfg(), 0.05
    v, gap, hardest = torch.tensor(speed), torch.tensor(35.0), 0.0
    for _ in range(1200):
        accel = idm_accel(v, 13.89, gap, cfg).clamp(-5.0, 0.0)
        hardest = min(hardest, accel.item())
        v_next = torch.clamp(v + accel * dt, min=0.0)
        gap = gap - 0.5 * (v + v_next) * dt
        v = v_next
    assert v.item() < 0.05
    assert 0.5 < gap.item() < 2.0
    assert hardest > -5.0


def test_speed_change_energy_matches_power_model():
    """Accelerating must cost the kinetic energy at drivetrain efficiency, plus rolling, drag and auxiliaries."""
    dt, accel = 0.01, 2.0
    speed = torch.arange(0.0, 10.0, accel * dt) + 0.5 * accel * dt
    full = (compute_vt_cpem_power_kw(speed, torch.full_like(speed, accel)) * dt / 3.6).sum().item()
    kinetic = speed_change_energy_wh(torch.tensor(0.0), 10.0).item()
    assert kinetic < full < 1.15 * kinetic


def test_petrol_car_matches_the_published_functions():
    speed, accel = torch.tensor([0.0, 13.89, 10.0, 10.0]), torch.tensor([0.0, 0.0, 1.0, -2.0])
    co2 = petrol_emissions_g_per_s(speed, accel)["co2"] * 3600.0
    cruising = 9449 - 467.1 * 13.89 + 28.26 * 13.89**2
    speeding_up = 9449 + 938.4 * 10.0 - 467.1 * 10.0 + 28.26 * 100.0
    assert co2.tolist() == pytest.approx([9449.0, cruising, speeding_up, 0.0], rel=1e-4)  # no fuel while braking


def test_petrol_speed_change_does_not_depend_on_how_fast_the_car_speeds_up():
    extra = petrol_speed_change_g(torch.tensor(5.0), 13.89)["co2"].item()
    for accel in (0.5, 2.0):
        steps = round((13.89 - 5.0) / accel / 0.001)
        speed = 5.0 + accel * 0.001 * (torch.arange(steps) + 0.5)
        rate = petrol_emissions_g_per_s(speed, torch.full_like(speed, accel))["co2"]
        base = petrol_emissions_g_per_s(speed, torch.zeros_like(speed))["co2"]
        assert ((rate - base).sum() * 0.001).item() == pytest.approx(extra, rel=1e-3)
