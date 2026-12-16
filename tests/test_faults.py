"""Simulator-free tests for the simulated radio link and the answers to missing messages."""

from types import SimpleNamespace

import pytest
import torch

from v2v_intersection.tasks.intersection_marl_direct.faults import FaultCfg, Faults
from v2v_intersection.tasks.intersection_marl_direct.road_network import IntersectionRoadNetwork, RoadGeometryCfg

pytestmark = pytest.mark.unit


class _Traffic:
    """Cars 0 and 1 on crossing roads and car 2 behind car 0, all driving straight on at constant speed."""

    num_envs, _num_cars, device, dt_ctrl = 2, 3, "cpu", 0.1

    def __init__(self, **cfg):
        options = {"v2v_predict": True, "v2v_silence_rules": True, "lidar_max_range_m": 40.0, "car_half_length": 2.0}
        options["lidar_measures_gap"] = True
        self.cfg = SimpleNamespace(max_speed_mps=13.89, goal_tolerance_m=2.0, **{**options, **cfg})
        self.road = IntersectionRoadNetwork(RoadGeometryCfg(arm_length=207.0), device="cpu")
        self.approach_ids = torch.tensor([[0, 1, 0]]).expand(2, 3)
        self.maneuver_ids = torch.zeros((2, 3), dtype=torch.long)
        self.same_road = self.approach_ids.unsqueeze(1) == self.approach_ids.unsqueeze(2)
        self.progress = torch.tensor([[60.0, 50.0, 40.0]]).repeat(2, 1)
        self._v_long = torch.full((2, 3), 10.0)
        self._accel_long = self.cmd_accel = torch.zeros((2, 3))
        self.finished = torch.zeros((2, 3), dtype=torch.bool)
        self._lidar_norm = torch.ones((2, 3, 16))
        self._lidar_norm[..., 4] = 0.1  # road edge
        for name in Faults.DERIVED:
            setattr(self, name, None)
        self.drive(0.0)

    def drive(self, seconds: float) -> None:
        self.progress = self.progress + self._v_long * seconds
        self._x, self._y, self._yaw = self.road.pose_at(self.progress, self.approach_ids, self.maneuver_ids)
        self._proj = self.road.project(self._x, self._y, self._yaw, self.approach_ids, self.maneuver_ids)

    def _corner_speed_limit(self, progress: torch.Tensor, maneuver_ids: torch.Tensor) -> torch.Tensor:
        return torch.full_like(progress, self.cfg.max_speed_mps)

    def _update_predicted_risk(self) -> None:
        pass


def _run(env: _Traffic, text: str, steps: int) -> Faults:
    faults = Faults(env, FaultCfg.parse(text))
    faults.exchange()
    for _ in range(steps):
        env.drive(env.dt_ctrl)
        faults.exchange()
    return faults


def test_faults_are_read_from_text():
    assert FaultCfg.parse("none") == FaultCfg()
    assert FaultCfg.parse("loss=0.3,silent") == FaultCfg(loss=0.3, silent=True)
    for wrong in ("los=0.3", "loss", "silent=1"):
        with pytest.raises(ValueError):
            FaultCfg.parse(wrong)


def test_late_messages_are_moved_forward_to_the_present():
    for predict, error in ((False, 3.0), (True, 0.0)):  # 0.3 s at 10 m/s
        env = _Traffic(v2v_predict=predict, v2v_silence_rules=False)
        faults = _run(env, "delay=0.3", 10)
        missing = env.progress.unsqueeze(1) - faults._known_progress()
        others = ~torch.eye(3, dtype=torch.bool).expand(2, 3, 3)
        assert torch.allclose(missing[others], torch.full((12,), error), atol=1e-3)
        assert torch.equal(torch.diagonal(missing, dim1=1, dim2=2), torch.zeros(2, 3))  # the own position is exact


def _silence_car_0(env: _Traffic, steps: int) -> Faults:
    faults = Faults(env, FaultCfg.parse("silent"))
    faults.exchange()
    faults._event_start_s[:, 1] = 0.0
    faults._event_car[:, 0] = 0
    for _ in range(steps):
        env.drive(env.dt_ctrl)
        faults.exchange()
    return faults


def test_a_silent_car_learns_that_it_is_not_heard_and_goes_last():
    gives_way, goes = _silence_car_0(_Traffic(), 30).agreed_order()
    assert gives_way[:, 0, 1].all() and goes[:, 1, 0].all()
    assert not gives_way[:, 1, 0].any() and not goes[:, 0, 1].any()
    assert not gives_way[:, 1, 2].any() and not gives_way[:, 2, 1].any()  # cars that hear each other are not affected


def test_cars_that_hear_nobody_give_way_to_everybody():
    faults = _run(_Traffic(), "loss=1", 30)
    gives_way, goes = faults.agreed_order()
    assert gives_way[~torch.eye(3, dtype=torch.bool).expand(2, 3, 3)].all()
    assert not goes.any()


def test_the_lidar_finds_a_silent_car_that_has_stopped():
    env = _Traffic()
    faults = _silence_car_0(env, 5)
    env._v_long = torch.tensor([[0.0, 10.0, 0.0]]).repeat(2, 1)  # both cars on the same road stop
    env._lidar_norm[:, 2, 0] = (env.progress[:, 0] - env.progress[:, 2] - 2.0) / 40.0
    for _ in range(10):
        env.drive(env.dt_ctrl)
        faults.exchange()
    assert torch.allclose(faults._known_progress()[:, 2, 0], env.progress[:, 0], atol=1e-3)
    assert torch.allclose(faults._known[3, :, 2, 0], torch.zeros(2), atol=1e-3)


def test_position_errors_have_the_requested_size_and_change_slowly():
    env = _Traffic(v2v_silence_rules=False)
    faults = Faults(env, FaultCfg.parse("gps=1.5"))
    errors = []
    for _ in range(20000):
        errors.append(faults._drift_position_error(torch.zeros((2, 1), dtype=torch.bool)))
    errors = torch.stack(errors)
    assert errors[2000:].std().item() == pytest.approx(1.5, rel=0.15)
    assert (errors[1:] - errors[:-1]).std().item() < 0.2


def test_every_car_shares_the_same_wrong_position():
    env = _Traffic(v2v_silence_rules=False)
    faults = _run(env, "gps=2", 5)
    x = faults._known[0]  # [e, i, j]: where car i believes car j to be
    assert torch.allclose(x, x[:, :1].expand_as(x))
    assert not torch.allclose(x[:, 0], env._x)


def test_the_lidar_corrects_the_gap_to_the_car_in_front():
    for corrects in (False, True):
        env = _Traffic(v2v_silence_rules=False, lidar_measures_gap=corrects)
        env._lidar_norm[:, 2, 0] = (20.0 - env.cfg.car_half_length) / 40.0  # car 0 is 20 m ahead of car 2
        progress = _run(env, "gps=2", 5)._known_progress()
        gap = progress[:, 2, 0] - progress[:, 2, 2]
        assert torch.allclose(gap, torch.full((2,), 20.0), atol=1e-3) == corrects
