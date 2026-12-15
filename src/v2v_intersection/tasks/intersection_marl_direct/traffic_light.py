"""Conventional baseline: a fixed-time traffic light with rule-based drivers.

The cars keep the same physics, steering and corner speed limit as with the learned policy; only
the throttle follows fixed rules. Drivers obey the light, accelerate and brake according to the
Intelligent Driver Model (IDM, Treiber et al. 2000) and yield to oncoming traffic when turning left.
With several cars per road they also follow the car in front, so queues form at a red light.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .collision import obb_clearance

if TYPE_CHECKING:
    from .env import IntersectionMarlEnv

RED, YELLOW, GREEN = 0, 1, 2


@dataclass(frozen=True)
class SignalPlan:
    """Fixed-time plan: each phase gives a set of approaches green, then yellow, then red for everyone."""

    phases: tuple[tuple[int, ...], ...]
    green_s: float
    yellow_s: float = 3.0
    all_red_s: float = 2.0

    @classmethod
    def from_cycle(cls, cycle_s: float, split: bool = False) -> SignalPlan:
        """Share the cycle equally between opposite approaches, or between single approaches if split."""
        phases = ((0,), (1,), (2,), (3,)) if split else ((0, 2), (1, 3))
        green_s = cycle_s / len(phases) - cls.yellow_s - cls.all_red_s
        if green_s < 5.0:
            raise ValueError(f"A {cycle_s:g} s cycle leaves only {green_s:g} s of green per phase")
        return cls(phases, green_s)

    @property
    def phase_s(self) -> float:
        return self.green_s + self.yellow_s + self.all_red_s

    @property
    def cycle_s(self) -> float:
        return len(self.phases) * self.phase_s

    def colors(self, time_s: torch.Tensor) -> torch.Tensor:
        """Return the light color of each approach at the given times, (E,) -> (E, 4)."""
        t = time_s % self.cycle_s
        phase = torch.clamp(t // self.phase_s, max=len(self.phases) - 1).long()
        t = t - phase * self.phase_s
        color = torch.full_like(phase, RED)
        color[t < self.green_s + self.yellow_s] = YELLOW
        color[t < self.green_s] = GREEN
        served = torch.tensor([[a in p for a in range(4)] for p in self.phases], device=time_s.device)
        return torch.where(served[phase], color.unsqueeze(-1), RED)


@dataclass(frozen=True)
class DriverCfg:
    accel: float = 2.6  # [m/s^2] default passenger car of the SUMO traffic simulator
    decel: float = 4.5  # [m/s^2] default passenger car of SUMO
    yellow_decel: float = 3.0  # [m/s^2] stop at yellow if this much braking is enough
    headway_s: float = 1.0
    standstill_gap_m: float = 1.0  # distance kept to the stop line
    yield_clearance_m: float = 1.0  # smallest predicted gap to oncoming cars when turning left


def idm_accel(
    speed: torch.Tensor,
    desired_speed: float,
    gap: torch.Tensor | None,
    cfg: DriverCfg,
    lead_speed: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """IDM acceleration [m/s^2] behind something `gap` meters ahead that moves at `lead_speed`, or on a free road."""
    free = 1.0 - (speed / desired_speed) ** 4
    if gap is None:
        return cfg.accel * free
    approach = speed * (speed - lead_speed) / (2.0 * math.sqrt(cfg.accel * cfg.decel))
    wanted = cfg.standstill_gap_m + torch.clamp(speed * cfg.headway_s + approach, min=0.0)
    return cfg.accel * (free - (wanted / gap.clamp(min=0.1)) ** 2)


class TrafficLightController:
    """Throttle for all cars of an IntersectionMarlEnv that uses Stanley steering."""

    def __init__(self, env: IntersectionMarlEnv, plan: SignalPlan, seed: int, driver: DriverCfg = DriverCfg()):
        if not env.cfg.use_stanley_steering:
            raise ValueError("The traffic light only controls the throttle, so it needs Stanley steering")
        self.env, self.plan, self.driver = env, plan, driver
        self.queues = len(env.agent_names) > 4
        # Cars that waited for a gap in oncoming traffic in the previous step
        self.held = torch.zeros_like(env.finished)
        # Cars arrive at a random moment of the cycle. A separate generator keeps the spawns untouched.
        generator = torch.Generator(device=env.device).manual_seed(seed)
        self.time_s = plan.cycle_s * torch.rand(env.num_envs, generator=generator, device=env.device)

    def __call__(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        env, driver = self.env, self.driver
        speed = torch.clamp(env._v_long, min=0.0)
        color = torch.gather(self.plan.colors(self.time_s), 1, env.approach_ids)
        self.time_s = self.time_s + env.dt_ctrl

        gap = env._proj["dist_to_conflict"] - env.cfg.car_half_length  # front bumper to stop line
        entered = gap < 0.0
        needed_decel = speed**2 / (2.0 * gap.clamp(min=0.1))
        stop = (color == RED) & (needed_decel <= env.cfg.max_decel_mps2)
        stop |= (color == YELLOW) & (needed_decel <= driver.yellow_decel)
        blocked = self._left_turn_blocked(color, entered)
        self.held = blocked & ~entered
        if self.queues:
            # A left-turner that is already past the line waits in front of the oncoming lane instead
            facing = (env.approach_ids.unsqueeze(1) - env.approach_ids.unsqueeze(2)) % 4 == 2
            to_oncoming = torch.where(facing & torch.isfinite(env._to_enter), env._to_enter, torch.inf).amin(dim=2)
            waits_inside = blocked & entered & (to_oncoming > 0.0) & torch.isfinite(to_oncoming)
            gap = torch.where(waits_inside, to_oncoming, gap)
            self.held |= waits_inside
        stop = (stop & ~entered) | self.held

        go = idm_accel(speed, env.cfg.max_speed_mps, None, driver)
        # Nobody accelerates toward a red light
        brake = torch.clamp(idm_accel(speed, env.cfg.max_speed_mps, gap, driver), max=0.0)
        accel = torch.where(stop, brake, go)
        if self.queues:
            lead_gap, lead_speed = env.car_in_front()
            accel = torch.minimum(accel, idm_accel(speed, env.cfg.max_speed_mps, lead_gap, driver, lead_speed))
        throttle = torch.where(accel >= 0.0, accel / env.cfg.max_accel_mps2, accel / env.cfg.max_decel_mps2)
        return {name: throttle[:, i : i + 1].clamp(-1.0, 1.0) for i, name in enumerate(env.agent_names)}

    def _left_turn_blocked(self, color: torch.Tensor, entered: torch.Tensor) -> torch.Tensor:
        """Left-turning cars that would cut off an oncoming car if they went now, shape (E, A)."""
        env = self.env
        approach, left = env.approach_ids, env.maneuver_ids == 2
        oncoming = (approach.unsqueeze(1) - approach.unsqueeze(2)) % 4 == 2  # [e, i, j]: j faces i
        # Of two facing left-turners, the one further ahead goes first
        progress = env._proj["progress_s"]
        order = torch.arange(progress.shape[1], device=progress.device)
        ahead = progress.unsqueeze(1) > progress.unsqueeze(2)
        ahead |= (progress.unsqueeze(1) == progress.unsqueeze(2)) & (order.unsqueeze(0) < order.unsqueeze(1))
        has_priority = ~left.unsqueeze(1) | ahead
        coming = ~env.finished & ((color != RED) | entered)
        if self.queues:
            # Cars stuck behind a waiting left-turner are not coming; without this, both roads could block each other
            behind = (approach.unsqueeze(1) == approach.unsqueeze(2)) & (progress.unsqueeze(1) > progress.unsqueeze(2))
            coming &= ~torch.any(behind & self.held.unsqueeze(1), dim=2)
        yields = left.unsqueeze(2) & oncoming & has_priority & coming.unsqueeze(1)
        if not yields.any():
            return torch.zeros_like(left)

        # Compare going now with the oncoming car speeding up or holding its speed
        ego = tuple(q.unsqueeze(2) for q in env._rollout(self.driver.accel))
        conflict = torch.zeros_like(yields)
        for accel in (self.driver.accel, 0.0):
            other = tuple(q.unsqueeze(1) for q in env._rollout(accel))
            clearance = obb_clearance(ego, other, env.cfg.car_half_length, env.cfg.car_half_width)
            conflict |= (clearance < self.driver.yield_clearance_m).any(dim=-1)
        return torch.any(yields & conflict, dim=2)
