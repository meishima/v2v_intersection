"""Simulator-free tests for the 8-car task: conflict zones, safety rules, queues and the shared network."""

from types import SimpleNamespace

import pytest
import torch

from v2v_intersection.tasks.intersection_marl_direct.collision import obb_clearance
from v2v_intersection.tasks.intersection_marl_direct.fail_safe import FailSafe
from v2v_intersection.tasks.intersection_marl_direct.road_network import IntersectionRoadNetwork, RoadGeometryCfg
from v2v_intersection.tasks.intersection_marl_direct.shared_policy import SHARED_AGENT, SharedPolicyWrapper
from v2v_intersection.tasks.intersection_marl_direct.traffic_light import DriverCfg, idm_accel

pytestmark = pytest.mark.unit


def test_cars_outside_their_conflict_zone_never_touch():
    road = IntersectionRoadNetwork(RoadGeometryCfg(), device="cpu")
    enter, leave = road.conflict_zones(half_length=2.0, half_width=0.9, margin=0.4)
    generator = torch.Generator().manual_seed(0)
    n = 20000
    approach, maneuver = (torch.randint(k, (2, n), generator=generator) for k in (4, 3))
    past_line = torch.rand((2, n), generator=generator) * 40.0 - 12.0
    poses = road.pose_at(road.entry_len + past_line, approach, maneuver)
    touch = obb_clearance(*[tuple(q[i] for q in poses) for i in (0, 1)], 2.0, 0.9) < 0.05

    relative = (approach[1] - approach[0]) % 4
    turn = torch.tensor([0, -1, 1])
    same_exit = (approach[0] + turn[maneuver[0]] - approach[1] - turn[maneuver[1]]) % 4 == 0
    crossing = (relative != 0) & ~same_exit
    zone = relative, maneuver[0], maneuver[1]
    outside = (past_line[0] < enter[zone]) | (past_line[0] > leave[zone])
    assert (touch & crossing).sum() > 100  # the sample contains real crashes
    assert not (touch & crossing & outside).any()


class _Crossing:
    """Two roads that cross, one car on each: simple dynamics and the data that the safety rules read."""

    ENTER, LEAVE = 3.0, 12.0  # conflict zone, in meters past the stop line
    dt_ctrl = 0.1
    cfg = SimpleNamespace(car_half_length=2.0)

    faults = None

    def __init__(self, n: int, generator: torch.Generator):
        self.position = -40.0 - 60.0 * torch.rand((n, 2), generator=generator)
        self._v_long = 8.0 + 6.0 * torch.rand((n, 2), generator=generator)
        self.cmd_accel = torch.zeros((n, 2))
        self.finished = torch.zeros((n, 2), dtype=torch.bool)
        self.same_road = torch.eye(2, dtype=torch.bool).unsqueeze(0)
        self.update()

    def update(self) -> None:
        ahead = self.position.unsqueeze(2)
        self._to_enter = torch.where(self.same_road, -torch.inf, self.ENTER - ahead)
        self._to_leave = torch.where(self.same_road, torch.inf, self.LEAVE - ahead)
        self._proj = {"dist_to_conflict": -self.position, "dist_to_goal": 60.0 - self.position}

    def drive(self, accel: torch.Tensor) -> None:
        self.cmd_accel = accel
        v = torch.clamp(self._v_long + accel * self.dt_ctrl, 0.0, 13.89)
        self.position = self.position + 0.5 * (self._v_long + v) * self.dt_ctrl
        self._v_long = v
        self.update()

    def travel_time(self, distance: torch.Tensor, accel: torch.Tensor) -> torch.Tensor:
        v = self._v_long.clamp(min=0.1).unsqueeze(2)
        return 2.0 * distance / (v + torch.sqrt(v**2 + 2.0 * accel.unsqueeze(2) * distance))

    def car_in_front(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full_like(self.position, 1.0e3), torch.zeros_like(self.position)

    def same_exit(self) -> torch.Tensor:
        return torch.zeros_like(self._to_enter, dtype=torch.bool)

    def _left_scene(self) -> torch.Tensor:
        return self.finished


def test_safety_rules_stop_reckless_drivers_from_crashing():
    generator = torch.Generator().manual_seed(1)
    env = _Crossing(1000, generator)
    rules = FailSafe(env)
    throttle = torch.zeros((1000, 2))
    for _ in range(900):
        new = torch.rand(throttle.shape, generator=generator) * 8.0 - 5.0
        throttle = torch.where(torch.rand(throttle.shape, generator=generator) < 0.1, new, throttle)
        env.drive(rules(throttle)[0])
        inside = (env.position > env.ENTER) & (env.position < env.LEAVE)
        assert not inside.all(dim=1).any()
    assert (env.position > env.LEAVE).all()  # nobody waits forever


def test_safety_rules_leave_safe_drivers_alone():
    env = _Crossing(1, torch.Generator().manual_seed(2))
    env.position = torch.tensor([[-30.0, -80.0]])  # the second car arrives long after the first one left
    env._v_long = torch.full((1, 2), 10.0)
    env.update()
    request = torch.tensor([[0.5, -0.5]])
    safe, braking = FailSafe(env)(request)
    assert torch.equal(safe, request)
    assert not braking.any()


def test_drivers_at_the_light_follow_the_car_in_front():
    cfg, gap, speed = DriverCfg(), torch.tensor(20.0), torch.tensor(10.0)
    standing = idm_accel(speed, 13.89, gap, cfg, lead_speed=0.0)
    moving = idm_accel(speed, 13.89, gap, cfg, lead_speed=10.0)
    assert standing < moving < idm_accel(speed, 13.89, None, cfg)
    assert standing < -1.0


def test_shared_network_controls_each_car_with_its_own_data():
    names = ["car_0", "car_1", "car_2"]

    class Env:
        agent_names = names
        num_envs, device = 2, "cpu"
        finished = torch.tensor([[False, True, False], [False, False, False]])

        @property
        def unwrapped(self):
            return self

        def step(self, actions):
            self.actions = actions
            no = torch.zeros(2, dtype=torch.bool)
            obs = {name: torch.tensor([[10.0 * e + i] for e in range(2)]) for i, name in enumerate(names)}
            rewards = {name: obs[name][:, 0] for name in names}
            timeout = torch.tensor([False, True])  # the second environment ran out of time
            return obs, rewards, {name: no for name in names}, {name: timeout for name in names}, {}

    env = Env()
    wrapper = SharedPolicyWrapper(env)
    assert wrapper.num_envs == 6
    actions = torch.arange(6.0).view(6, 1)
    obs, rewards, terminated, truncated, _ = wrapper.step({SHARED_AGENT: actions})
    assert torch.stack([env.actions[name][:, 0] for name in names], dim=1).tolist() == [[0, 1, 2], [3, 4, 5]]
    assert obs[SHARED_AGENT][:, 0].tolist() == rewards[SHARED_AGENT][:, 0].tolist() == [0, 1, 2, 10, 11, 12]
    assert terminated[SHARED_AGENT][:, 0].tolist() == [False, True, False, True, True, True]
    assert not truncated[SHARED_AGENT].any()
