"""Last-resort safety rules that can override the throttle of the learned policy.

For every pair of cars whose routes meet, one goes first and the other has to adapt until the first one
has left their conflict zone. The order follows from data that all cars broadcast (position, speed, route
and the acceleration they are about to apply), so every car comes to the same conclusion:
  1. a car inside the zone goes before a car that can no longer stop, which goes before one that can;
  2. otherwise, if one car leaves the zone well before the other arrives, it goes first;
  3. otherwise the car that reaches its stop line first goes first.

The rules only step in when they have to:
  - The second car brakes in time to stop in front of its first conflict zone, unless it will arrive after
    the first car has left anyway.
  - A car that can no longer stop does not slow down on its own, because others count on it leaving.
  - A car that stands still although it may go starts to drive, so that nobody waits forever.
  - Every car keeps enough distance to stop behind the car in front, also while merging into one lane. As in
    the RSS model (Shalev-Shwartz et al. 2017), the car in front may brake harder than the car behind.

Limits: the rules assume that messages are correct; faults.py describes what happens if they are late or
missing. The rules are also no proof of safety.
Each pair of cars is settled on its own, so a car that has to brake for a third one can still surprise the
next. In tests this only happened with drivers that always use full throttle, in about 1 of 2000 episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env_8car import Intersection8CarEnv


@dataclass(frozen=True)
class FailSafeCfg:
    max_decel: float = 5.0  # [m/s^2] on a straight road; also the hardest braking expected from other cars
    planned_decel: float = 3.5  # [m/s^2] the own braking that the rules rely on, also reached in a turn
    response_s: float = 0.25  # decision interval plus the lag of the drivetrain
    stop_buffer_m: float = 1.0  # distance kept to a conflict zone; cars that turn fast drift outward
    leave_buffer_m: float = 0.5  # a car counts as inside until it is this far past the zone
    time_margin_s: float = 0.4  # smallest accepted time between one car leaving a zone and the next one arriving
    standstill_gap_m: float = 1.0  # bumper to bumper, behind a stopped car
    min_speed: float = 2.0  # [m/s] below this speed, a car that may go speeds up by at least `min_accel`
    min_accel: float = 1.0  # [m/s^2]


class FailSafe:
    def __init__(self, env: Intersection8CarEnv, cfg: FailSafeCfg = FailSafeCfg()):
        self.env, self.cfg = env, cfg

    def __call__(
        self, accel: torch.Tensor, gives_way: torch.Tensor | None = None, goes: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the safe acceleration [m/s^2] for each car and whether a rule demands braking, (E, A).

        `gives_way` and `goes` set the order for pairs of cars that miss each other's messages, see faults.py.
        """
        env, cfg = self.env, self.cfg
        speed = env._v_long.clamp(min=0.0)
        go = torch.where(speed < cfg.min_speed, accel.clamp(min=cfg.min_accel), accel)
        speeding_up = go.clamp(min=0.0)
        margin = env.faults.position_margin_m if env.faults else 0.0  # extra distance for inexact positions
        to_leave = env._to_leave + cfg.leave_buffer_m + margin
        # Finite distances mark pairs whose routes meet
        crossing = ~env.same_road & torch.isfinite(to_leave) & (to_leave > 0.0) & (to_leave.transpose(1, 2) > 0.0)
        crossing &= ~(env.finished.unsqueeze(1) | env.finished.unsqueeze(2))
        to_zone = torch.where(crossing, env._to_enter, torch.inf).amin(dim=2)
        rolling = speed * cfg.response_s
        committed = speed**2 / (2.0 * cfg.max_decel) + rolling > to_zone

        # lead[e, i, j]: time between car i leaving the zone and car j arriving if i goes first
        arrive = env.travel_time((env._to_enter - margin).clamp(min=0.0), speeding_up)
        leave = env.travel_time(to_leave.clamp(min=0.0), 0.8 * speeding_up)
        leave = torch.maximum(leave, self._braking_time(to_leave, speed, committed))
        lead = arrive.transpose(1, 2) - leave
        first = self._goes_first(crossing, lead, committed)

        # The second car waits in front of all its zones, or if that is too late in front of this one
        waits = crossing & ~first & (lead.transpose(1, 2) < cfg.time_margin_s)
        if gives_way is not None and goes is not None:
            waits = (waits & ~goes) | (crossing & gives_way & ~committed.unsqueeze(2))
        stop_at = torch.where(committed.unsqueeze(2), env._to_enter, to_zone.unsqueeze(2))
        room = torch.where(waits, stop_at, torch.inf).amin(dim=2) - cfg.stop_buffer_m - margin - rolling
        stop_speed = torch.sqrt(2.0 * cfg.planned_decel * room.clamp(min=0.0))

        limit = (torch.minimum(stop_speed, self._following_speed(margin)) - speed) / env.dt_ctrl
        safe = torch.where(limit > 0.0, go, accel)
        safe = torch.where(committed & torch.isfinite(to_zone), speeding_up, safe)
        safe = torch.minimum(safe, limit).clamp(min=-cfg.max_decel)
        return torch.where(env.finished, accel, safe), (limit < 0.0) & ~env.finished

    def _braking_time(self, distance: torch.Tensor, speed: torch.Tensor, committed: torch.Tensor) -> torch.Tensor:
        """Time [s] for `distance` (E, A, A) if a car inside the intersection keeps braking as it does now, else 0."""
        decel = -self.env.cmd_accel
        braking = (committed & (decel > 0.5)).unsqueeze(2)
        decel, speed = decel.clamp(min=0.5).unsqueeze(2), speed.unsqueeze(2)
        rest = speed**2 - 2.0 * decel * distance.clamp(min=0.0)
        time = torch.where(rest > 0.0, (speed - torch.sqrt(rest.clamp(min=0.0))) / decel, 1.0e3)
        return torch.where(braking, time, 0.0)

    def _goes_first(self, crossing: torch.Tensor, lead: torch.Tensor, committed: torch.Tensor) -> torch.Tensor:
        """Whether car i passes the zone it shares with car j first, (E, A, A)."""
        env = self.env
        index = torch.arange(committed.shape[1], device=committed.device)
        lower_index = index.unsqueeze(1) < index.unsqueeze(0)

        def before(value: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            return (value < other) | ((value == other) & lower_index)

        rank = (crossing & (env._to_enter <= 0.0)).long() + committed.unsqueeze(2).long()
        line_time = env._proj["dist_to_conflict"] / env._v_long.clamp(min=2.0)
        by_arrival = before(line_time.unsqueeze(2), line_time.unsqueeze(1))
        by_lead = before(lead.transpose(1, 2), lead)
        settled = torch.maximum(lead, lead.transpose(1, 2)) >= self.cfg.time_margin_s
        other_rank = rank.transpose(1, 2)
        equal = torch.where(settled | (rank > 0), by_lead, by_arrival)
        return (rank > other_rank) | ((rank == other_rank) & equal)

    def _following_speed(self, margin: float) -> torch.Tensor:
        """Highest speed [m/s] from which each car can stop behind the car in front if that one brakes fully."""
        env, cfg = self.env, self.cfg
        gap, lead_speed = env.car_in_front()
        # Cars merging into the same exit lane: compare the distances left to the common goal
        to_goal = env._proj["dist_to_goal"]
        merging = env.same_exit() & ~env.same_road & (env._to_enter.transpose(1, 2) <= 0.0)
        merging &= (to_goal.unsqueeze(1) < to_goal.unsqueeze(2)) & ~env._left_scene().unsqueeze(1)
        merge_gap = torch.where(merging, to_goal.unsqueeze(2) - to_goal.unsqueeze(1), torch.inf)
        merge_gap = merge_gap - 2.0 * env.cfg.car_half_length

        lag = cfg.planned_decel * cfg.response_s

        def safe_speed(gap: torch.Tensor, lead: torch.Tensor) -> torch.Tensor:
            gap = torch.clamp(gap - cfg.standstill_gap_m - margin, min=0.0)
            room = gap + lead.clamp(min=0.0) ** 2 / (2.0 * cfg.max_decel)
            return torch.sqrt(lag**2 + 2.0 * cfg.planned_decel * room) - lag

        merge_speed = safe_speed(merge_gap, env._v_long.unsqueeze(1)).amin(dim=2)
        return torch.minimum(safe_speed(gap, lead_speed), merge_speed)
