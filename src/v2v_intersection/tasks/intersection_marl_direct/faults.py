"""Faults for testing the 8-car task: bad V2V messages, position errors, a dead LiDAR and sudden braking.

Without faults all cars share one perfect picture of the traffic. With faults every car has its own
picture: its own state is exact (except with `gps`), and each other car is where its last received
message puts it, moved forward along its route by the age of that message (`v2v_predict`).

Receivers know how accurate their position is, and V2V messages include it. The safety rules keep
`v2v_accuracy_margin` times this accuracy as additional distance, and the forward ray of the LiDAR
measures the exact gap to the car in front (`lidar_measures_gap`).

A car that has not been heard for long cannot be predicted any more. For this case the cars follow an
agreed order (`v2v_silence_rules`). Every message also says how long ago the sender heard each other car, so:
  - a car that learns that another one does not hear it gives way to that one;
  - a car that hears nobody gives way to everybody;
  - a car that misses messages from another one first gives way, too, and goes ahead once the silence has
    lasted so long that the other car must have learned about it;
  - the car behind a silent car measures the distance with the forward ray of its LiDAR.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .env_8car import Intersection8CarEnv


@dataclass(frozen=True)
class FaultCfg:
    link: bool = False  # simulate the radio link even if it is perfect
    loss: float = 0.0  # share of the messages that get lost, independently for each receiver
    delay: float = 0.0  # [s] age of a message when it arrives, rounded to whole decision intervals
    outage: float = 0.0  # [s] one period per episode in which no message arrives at all
    gps: float = 0.0  # [m] standard deviation of the position error in x and y, different for every car
    silent: bool = False  # the radio of one car stops sending for good
    lidar: bool = False  # the LiDAR of every car reports free space everywhere
    brake: float = 0.0  # [m/s^2] one car brakes to a standstill without warning, then stands for `hold`
    hold: float = 2.0  # [s]

    @classmethod
    def parse(cls, text: str) -> FaultCfg:
        """Read for example "loss=0.3,delay=0.2" or "brake=8,silent"; "none" means no fault."""
        kinds = {f.name: f.type for f in fields(cls)}
        values: dict[str, float | bool] = {}
        for item in text.split(",") if text != "none" else ():
            name, _, value = item.partition("=")
            if name not in kinds or (kinds[name] == "bool") == bool(value):
                raise ValueError(f"unknown fault '{item}', expected {', '.join(kinds)}")
            values[name] = float(value) if value else True
        return cls(**values)

    @property
    def uses_link(self) -> bool:
        return self.link or self.silent or max(self.loss, self.delay, self.outage, self.gps) > 0.0


class Faults:
    OUTAGE_START_S = (2.0, 14.0)  # cars reach the intersection after about 10 s
    SILENT_START_S = (0.0, 10.0)
    BRAKE_PLACE_M = (-10.0, 60.0)  # distance to the stop line at which the car starts to brake

    GPS_DRIFT_S = 20.0  # time in which a position error changes noticeably

    UNHEARD_S = 1.5  # from this silence on the rules for silent cars apply
    INFORMED_S = 2.5  # after this silence the silent car must know that it is not heard
    MEASURE_S = 0.3  # after this silence the LiDAR measures the car in front
    HOLD_ACCEL_S = 1.0  # a car is expected to keep its last known acceleration this long, then its speed

    MESSAGE = ("_x", "_y", "_yaw", "_v_long", "_accel_long", "cmd_accel", "finished")
    # Everything that the environment derives from the messages
    DERIVED = ("_proj", "_risk", "_in_conflict", "_to_enter", "_to_leave", "_time_lead", "_gap_risk")

    def __init__(self, env: Intersection8CarEnv, cfg: FaultCfg, seed: int = 0):
        self.env, self.cfg = env, cfg
        n_e, n_a, device = env.num_envs, env._num_cars, env.device
        self._generator = torch.Generator(device=device).manual_seed(seed)
        self._delay_steps = round(cfg.delay / env.dt_ctrl)
        self._self = torch.eye(n_a, dtype=torch.bool, device=device)
        self._fresh = torch.ones(n_e, dtype=torch.bool, device=device)
        self._steps = torch.zeros(n_e, dtype=torch.long, device=device)
        self._sent: list[torch.Tensor] = []
        self._requests: list[torch.Tensor] = []
        # [e, i, j]: what car i knows about car j
        self._known = torch.zeros((len(self.MESSAGE), n_e, n_a, n_a), device=device)
        self._known_request = torch.zeros((n_e, n_a, n_a), device=device)
        self.age_steps = torch.zeros((n_e, n_a, n_a), dtype=torch.long, device=device)
        self._received = torch.ones((n_e, n_a, n_a), dtype=torch.bool, device=device)
        self._reports: list[torch.Tensor] = []
        self._unheard_steps = torch.zeros_like(self.age_steps)  # how long ago car j heard car i, as far as i knows
        self._halts = torch.zeros_like(self._received)  # silent cars that will stop at their stop line
        self._front_progress = torch.full((n_e, n_a, n_a), torch.nan, device=device)  # last LiDAR measurement
        self._views: list[dict] = []

        self._event_start_s = torch.zeros((n_e, 2), device=device)  # outage, silent radio
        self._event_car = torch.zeros((n_e, 2), dtype=torch.long, device=device)  # silent car, braking car
        self._position_error = torch.zeros((2, n_e, n_a), device=device)
        self._ahead = torch.zeros((n_e, n_a, n_a), dtype=torch.bool, device=device)
        self._brake_place = torch.zeros(n_e, device=device)
        self._standing_s = torch.zeros(n_e, device=device)
        self._brakes = torch.zeros((n_e, n_a), dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self._fresh[env_ids] = True

    def _uniform(self, low: float, high: float) -> torch.Tensor:
        draw = torch.rand(self._fresh.shape, generator=self._generator, device=self.env.device)
        return low + (high - low) * draw

    def _start_episodes(self) -> None:
        new = self._fresh
        self._steps = torch.where(new, 0, self._steps + 1)
        starts = torch.stack([self._uniform(*self.OUTAGE_START_S), self._uniform(*self.SILENT_START_S)], dim=1)
        n_a = self.env._num_cars
        cars = torch.stack([self._uniform(0, n_a), self._uniform(0, n_a)], dim=1).long().clamp(max=n_a - 1)
        self._event_start_s = torch.where(new.unsqueeze(1), starts, self._event_start_s)
        self._event_car = torch.where(new.unsqueeze(1), cars, self._event_car)
        self._brake_place = torch.where(new, self._uniform(*self.BRAKE_PLACE_M), self._brake_place)
        self._standing_s = torch.where(new, 0.0, self._standing_s)
        self._brakes &= ~new.unsqueeze(1)

    @property
    def position_margin_m(self) -> float:
        return self.env.cfg.v2v_accuracy_margin * self.cfg.gps

    # ------------------------------------------------------------------
    # Radio link
    # ------------------------------------------------------------------
    def exchange(self) -> None:
        """Send the current state of every car and update what each car knows. Call once per decision."""
        env = self.env
        self._start_episodes()
        if not self.cfg.uses_link:
            self._fresh[:] = False
            return
        now = torch.stack([getattr(env, name).float() for name in self.MESSAGE])
        new = self._fresh.view(-1, 1)
        if self.cfg.gps:
            # Each car measures its own position, so it is wrong in the same way for itself and for the others.
            # Only the planning uses it; steering follows the lane itself.
            now[:2] += self._drift_position_error(new)
        self._sent = [torch.where(new, now, old) for old in self._sent[1:]]
        self._requests = [torch.where(new, 0.0, old) for old in self._requests]
        self._sent = [now] * max(0, self._delay_steps - len(self._sent)) + self._sent + [now]
        arriving_age = self._steps.clamp(max=self._delay_steps).view(-1, 1, 1)

        self._received = self._arrivals()
        new = new.unsqueeze(2)
        own = self._self | new  # at the start everyone knows everything
        current = now.unsqueeze(2).expand_as(self._known)
        arrived = self._sent[0].unsqueeze(2).expand_as(self._known)
        if env.cfg.v2v_predict:
            for age in range(self._delay_steps):
                moved = self._predict(arrived, torch.full_like(arriving_age, age))
                arrived = torch.where(arriving_age > age, moved, arrived)
            self._known = self._predict(self._known, self.age_steps)
        self._known = torch.where(own, current, torch.where(self._received, arrived, self._known))
        self.age_steps = torch.where(self._received, arriving_age, self.age_steps + 1).masked_fill(own, 0)
        self._known_request = self._known_request.masked_fill(new, 0.0)
        self._reports = [torch.where(new, 0, old) for old in self._reports[-self._delay_steps :]]
        missing = self._delay_steps + 1 - len(self._reports)
        self._reports = [torch.zeros_like(self.age_steps)] * missing + self._reports
        report = self._reports[0].transpose(1, 2)  # sent with the messages that arrive now
        self._unheard_steps = torch.where(self._received, report, self._unheard_steps).masked_fill(own, 0)
        self._reports = [*self._reports[1:], self.age_steps]
        if self.cfg.gps and env.cfg.lidar_measures_gap:
            self._correct_gap(new)
        if env.cfg.v2v_silence_rules:
            self._measure_car_in_front()
            self._update_halts()
        self._fresh[:] = False
        self._views = [self._make_view(i) for i in range(env._num_cars)]

    def _drift_position_error(self, new: torch.Tensor) -> torch.Tensor:
        """Position errors that change slowly, as satellite positions do (first-order Gauss-Markov process)."""
        noise = torch.randn(self._position_error.shape, generator=self._generator, device=self.env.device)
        keep = math.exp(-self.env.dt_ctrl / self.GPS_DRIFT_S)
        drifted = keep * self._position_error + math.sqrt(1.0 - keep**2) * self.cfg.gps * noise
        self._position_error = torch.where(new, self.cfg.gps * noise, drifted)
        return self._position_error

    def _predict(self, known: torch.Tensor, age_steps: torch.Tensor) -> torch.Tensor:
        """Move all cars forward along their routes by one decision interval."""
        env, dt = self.env, self.env.dt_ctrl
        x, y, yaw, speed, accel, command, finished = known.unbind(0)
        route = [ids.unsqueeze(1).expand_as(x) for ids in (env.approach_ids, env.maneuver_ids)]
        progress = env.road.project(x, y, yaw, *route)["progress_s"]
        hold = age_steps * dt < self.HOLD_ACCEL_S
        accel, command = accel * hold, command * hold
        new_speed = torch.clamp(speed + command * dt, 0.0, env.cfg.max_speed_mps)
        new_speed = torch.minimum(new_speed, env._corner_speed_limit(progress, route[1]))
        room = torch.clamp(env.road.entry_len - progress - 2.0, min=0.0)
        new_speed = torch.where(self._halts, torch.minimum(new_speed, torch.sqrt(7.0 * room)), new_speed)
        # A silent car that has waited and is inside the intersection now clears it
        leaving = (age_steps * dt >= self.UNHEARD_S) & (progress > env.road.entry_len + 6.0)
        new_speed = torch.where(leaving, torch.maximum(new_speed, (speed + dt).clamp(max=3.0)), new_speed)
        progress = progress + 0.5 * (speed + new_speed) * dt
        x, y, yaw = env.road.pose_at(progress, *route)
        to_goal = env.road.project(x, y, yaw, *route)["dist_to_goal"]
        finished = torch.maximum(finished, (to_goal <= env.cfg.goal_tolerance_m).float())
        return torch.stack([x, y, yaw, new_speed, accel, command, finished])

    def _update_halts(self) -> None:
        """Expect a car to stop at its stop line once it is unheard, unless it was too close to stop."""
        env = self.env
        speed = self._known[self.MESSAGE.index("_v_long")]
        to_line = env.road.entry_len - self._known_progress()
        silence_s = self.age_steps * env.dt_ctrl
        can_stop = to_line > speed**2 / 7.0 + 0.5 * speed + 2.0
        begins = (silence_s >= self.UNHEARD_S) & (silence_s < self.UNHEARD_S + env.dt_ctrl) & can_stop
        self._halts = (self._halts | begins) & (silence_s >= self.UNHEARD_S) & (to_line > 0.0)

    def _known_progress(self) -> torch.Tensor:
        env = self.env
        x, y, yaw = self._known[:3]
        route = [ids.unsqueeze(1).expand_as(x) for ids in (env.approach_ids, env.maneuver_ids)]
        return env.road.project(x, y, yaw, *route)["progress_s"]

    def _correct_gap(self, new: torch.Tensor) -> None:
        """Place the car ahead on the own road where the LiDAR sees it instead of where its inexact position says."""
        env, cfg = self.env, self.env.cfg
        progress = self._known_progress()
        own = torch.diagonal(progress, dim1=1, dim2=2).unsqueeze(2)
        # The order on a road never changes; the positions can suggest otherwise when two cars stand close together
        self._ahead = torch.where(new, env.same_road & (progress > own), self._ahead)
        ray = env._lidar_norm[..., :1] * cfg.lidar_max_range_m
        measured = own + ray + cfg.car_half_length
        straight = (env._proj["path_curvature"] == 0.0).unsqueeze(2)  # in a turn the ray leaves the lane
        plausible = (measured - progress).abs() < 4.0 * math.sqrt(2.0) * self.cfg.gps + 1.0  # else it hits another car
        use = self._ahead & straight & (ray < cfg.lidar_max_range_m) & plausible & (not self.cfg.lidar)
        route = [ids.unsqueeze(1).expand_as(progress) for ids in (env.approach_ids, env.maneuver_ids)]
        pose = env.road.pose_at(measured.expand_as(progress), *route)
        self._known[:3] = torch.where(use, torch.stack(pose), self._known[:3])

    def _measure_car_in_front(self) -> None:
        """Replace the predicted position of a silent car ahead on the own road by the LiDAR measurement."""
        env, cfg = self.env, self.env.cfg
        ray = env._lidar_norm[..., :1] * cfg.lidar_max_range_m
        works = ~(env._lidar_norm >= 1.0).all(dim=2, keepdim=True) & (not self.cfg.lidar)
        progress = self._known_progress()
        own = torch.diagonal(progress, dim1=1, dim2=2).unsqueeze(2)
        straight = (env._proj["path_curvature"] == 0.0).unsqueeze(2)  # in a turn the ray leaves the lane
        silent = self.age_steps * env.dt_ctrl >= self.MEASURE_S
        ahead = env.same_road & ~self._self & (progress > own)
        # The road itself never blocks the forward ray, so a hit is a car, wherever the silent one was expected.
        # A free ray means that the car is out of range or has turned off.
        measured = own + ray + cfg.car_half_length
        use = works & straight & silent & ahead & ((ray < cfg.lidar_max_range_m) | (progress < measured))
        rate = (measured - self._front_progress) / env.dt_ctrl
        speed = self._known[self.MESSAGE.index("_v_long")]
        free = ray >= cfg.lidar_max_range_m
        speed = torch.where(torch.isnan(rate) | free, speed, rate.clamp(0.0, cfg.max_speed_mps))
        route = [ids.unsqueeze(1).expand_as(progress) for ids in (env.approach_ids, env.maneuver_ids)]
        pose = env.road.pose_at(measured.expand_as(progress), *route)
        for name, value in zip(("_x", "_y", "_yaw", "_v_long"), (*pose, speed), strict=True):
            k = self.MESSAGE.index(name)
            self._known[k] = torch.where(use, value, self._known[k])
        k = self.MESSAGE.index("finished")
        self._known[k] = self._known[k].masked_fill(use, 0.0)
        self._front_progress = torch.where(use & ~free, measured, torch.nan)

    def agreed_order(self) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Pairs in which car i gives way to car j, or goes ahead of it, because of missing messages, (E, A, A)."""
        if not self.env.cfg.v2v_silence_rules:
            return None, None
        dt = self.env.dt_ctrl
        silence_s = (self.age_steps * dt).masked_fill(self._self, torch.inf)
        hears_nobody = silence_s.amin(dim=2, keepdim=True) >= self.UNHEARD_S
        waiting = (silence_s >= self.UNHEARD_S) & (silence_s < self.INFORMED_S)
        gives_way = hears_nobody | waiting | (self._unheard_steps * dt >= self.UNHEARD_S)
        goes = (silence_s >= self.INFORMED_S) & self._halts & ~gives_way
        return gives_way, goes

    def _arrivals(self) -> torch.Tensor:
        """Which messages arrive now: [e, i, j] is the one from car j to car i."""
        cfg = self.cfg
        arrives = torch.rand(self._received.shape, generator=self._generator, device=self.env.device) >= cfg.loss
        time = self._steps * self.env.dt_ctrl
        outage_s = time - self._event_start_s[:, 0]
        arrives &= ~((outage_s >= 0.0) & (outage_s < cfg.outage)).view(-1, 1, 1)
        if cfg.silent:
            stopped = time - cfg.delay >= self._event_start_s[:, 1]
            cars = torch.arange(self.env._num_cars, device=self.env.device)
            silent = stopped.unsqueeze(1) & (cars == self._event_car[:, :1])
            arrives &= ~silent.unsqueeze(1)
        return arrives

    def _make_view(self, i: int) -> dict:
        """The traffic as car i knows it, with everything the environment derives from it."""
        env = self.env
        view = dict(zip(self.MESSAGE, self._known[:, :, i].unbind(0), strict=True))
        view["finished"] = view["finished"] > 0.5
        with self._swapped(view):
            env._proj = env.road.project(env._x, env._y, env._yaw, env.approach_ids, env.maneuver_ids)
            env._update_predicted_risk()
            view.update({name: getattr(env, name) for name in self.DERIVED})
        return view

    @contextlib.contextmanager
    def _swapped(self, view: dict) -> Iterator[None]:
        names = self.MESSAGE + self.DERIVED
        truth = {name: getattr(self.env, name) for name in names}
        try:
            for name, value in view.items():
                setattr(self.env, name, value)
            yield
        finally:
            for name, value in truth.items():
                setattr(self.env, name, value)

    def views(self) -> Iterator[int]:
        """Let the environment see the traffic through the eyes of one car after the other."""
        for i, view in enumerate(self._views):
            with self._swapped(view):
                yield i

    def known_requests(self, accel: torch.Tensor) -> torch.Tensor:
        """Requested acceleration of car j as far as car i knows it, (E, A, A). Call once per decision."""
        missing = self._delay_steps - len(self._requests)
        self._requests = [torch.zeros_like(accel)] * max(0, missing) + self._requests + [accel]
        arrived = self._requests[0].unsqueeze(1).expand_as(self._known_request)
        self._requests = self._requests[1:]
        self._known_request = torch.where(self._received, arrived, self._known_request)
        self._known_request = torch.where(self._self, accel.unsqueeze(1), self._known_request)
        return self._known_request

    # ------------------------------------------------------------------
    # Sudden braking
    # ------------------------------------------------------------------
    def sudden_braking(self) -> torch.Tensor:
        """Cars that brake without warning in the coming decision interval, (E, A)."""
        env = self.env
        if self.cfg.brake <= 0.0:
            return self._brakes
        cars = torch.arange(env._num_cars, device=env.device)
        chosen = cars == self._event_car[:, 1:]
        reached = env._proj["dist_to_conflict"] <= self._brake_place.unsqueeze(1)
        standing = (chosen & self._brakes & (env._v_long < 0.3)).any(dim=1)
        self._standing_s = self._standing_s + standing * env.dt_ctrl
        self._brakes = chosen & reached & ~env.finished & (self._standing_s <= self.cfg.hold).unsqueeze(1)
        return self._brakes
