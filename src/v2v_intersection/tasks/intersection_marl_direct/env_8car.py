"""Eight cars, two per road, that arrive at city speed on long roads.

Physics, steering, crash checks and crash prediction come from IntersectionMarlEnv. This class adds
the traffic pattern, the crossing order at every conflict zone, and observations, critic state and
rewards that look the same from every road, so all cars can run copies of one network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .eco_metrics import speed_change_energy_wh
from .env import IntersectionMarlEnv
from .fail_safe import FailSafe
from .faults import FaultCfg, Faults

if TYPE_CHECKING:
    from .env_cfg import Intersection8CarEnvCfg


class Intersection8CarEnv(IntersectionMarlEnv):
    cfg: Intersection8CarEnvCfg

    def __init__(self, cfg: Intersection8CarEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n_e, n_a = self.num_envs, self._num_cars

        # Order in which a car sees all cars: itself, same road, from the right, oncoming, from the left
        index = torch.arange(n_a, device=self.device)
        relative_road = (index.unsqueeze(0) - index.unsqueeze(1)) % 4
        key = relative_road * n_a + index // 4  # front row first
        self._order = torch.argsort(key.fill_diagonal_(-1), dim=1)

        self._zone_enter, self._zone_leave = self.road.conflict_zones(
            cfg.car_half_length, cfg.car_half_width, cfg.conflict_margin_m
        )
        pairs = (n_e, n_a, n_a)
        self._in_conflict = torch.zeros(pairs, dtype=torch.bool, device=self.device)
        self._to_enter = torch.zeros(pairs, device=self.device)
        self._to_leave = torch.zeros(pairs, device=self.device)
        self._time_lead = torch.zeros(pairs, device=self.device)
        self.same_road = (relative_road == 0).unsqueeze(0)
        self._gap_risk = torch.zeros((n_e, n_a), device=self.device)
        self._fail_safe = FailSafe(self)
        self.overridden = torch.zeros((n_e, n_a), dtype=torch.bool, device=self.device)
        self._action_excess = torch.zeros((n_e, n_a), device=self.device)
        self.faults = None
        self._obs = torch.zeros((n_e, n_a, cfg.observation_spaces[self.agent_names[0]]), device=self.device)

    def set_faults(self, cfg: FaultCfg, seed: int = 0) -> None:
        """Choose the faults for the following episodes; call before reset()."""
        self.faults = Faults(self, cfg, seed) if cfg != FaultCfg() else None

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if self.faults:
            self.faults.reset(slice(None) if env_ids is None else env_ids)

    def _sample_start(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg, n_a = self.cfg, self._num_cars
        probs = torch.tensor(cfg.maneuver_probs, device=self.device)
        maneuvers = torch.multinomial(probs, n * n_a, replacement=True).view(n, n_a)
        rows = [self._uniform(*cfg.first_car_distance_range, n, 4)]
        while len(rows) < n_a // 4:
            rows.append(rows[-1] + self._uniform(*cfg.next_car_gap_range, n, 4))
        return maneuvers, self.road.entry_len - torch.cat(rows, dim=1), self._uniform(*cfg.init_speed_range, n, n_a)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        throttle = torch.stack([actions[name][:, 0] for name in self.agent_names], dim=1)
        self._action_excess = torch.clamp(throttle.abs() - 1.0, 0.0, 5.0)
        super()._pre_physics_step(actions)

    def _override_accel(self, accel: torch.Tensor) -> torch.Tensor:
        safe, braking = accel, torch.zeros_like(self.finished)
        if self.cfg.fail_safe:
            safe, braking = self._apply_fail_safe(accel)
            if self.cfg.fail_safe_share < 1.0:
                uses_rules = torch.arange(self.num_envs, device=self.device) < self.cfg.fail_safe_share * self.num_envs
                safe = torch.where(uses_rules.unsqueeze(1), safe, accel)
                braking = braking & uses_rules.unsqueeze(1)
        self.overridden = (safe - accel).abs() > 1e-3
        if self.faults:
            sudden = self.faults.sudden_braking()
            safe = torch.where(sudden, -self.faults.cfg.brake, safe)
            braking = braking | sudden
        # Brake from the real speed at once: in a turn the target speed is higher and would have to come down first
        real_speed = self._v_long.clamp(min=0.0)
        self.target_speed = torch.where(braking, torch.minimum(self.target_speed, real_speed), self.target_speed)
        return safe

    def _apply_fail_safe(self, accel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not (self.faults and self.faults.cfg.uses_link):
            return self._fail_safe(accel)
        # Every car applies the rules to the traffic as it knows it
        requests = self.faults.known_requests(accel)
        gives_way, goes = self.faults.agreed_order()
        safe, braking = torch.empty_like(accel), torch.empty_like(self.finished)
        for i in self.faults.views():
            own_safe, own_braking = self._fail_safe(requests[:, i], gives_way, goes)
            safe[:, i], braking[:, i] = own_safe[:, i], own_braking[:, i]
        return safe, braking

    # ------------------------------------------------------------------
    # Crossing order
    # ------------------------------------------------------------------
    def _update_predicted_risk(self) -> None:
        super()._update_predicted_risk()
        self._update_time_gaps()

    def travel_time(self, distance: torch.Tensor, accel: torch.Tensor) -> torch.Tensor:
        """Time [s] for `distance` (E, A, A) if each car speeds up by `accel` >= 0 (E, A) and slows for its turn."""
        v = self._v_long.clamp(min=0.1).unsqueeze(2)
        speeding_up = 2.0 * distance / (v + torch.sqrt(v**2 + 2.0 * accel.unsqueeze(2) * distance))
        speed = torch.clamp(self._v_long + accel, max=self.cfg.max_speed_mps)  # after one second
        return torch.maximum(speeding_up, self._time_to_travel(distance, speed))

    def _time_to_travel(self, distance: torch.Tensor, speed: torch.Tensor | None = None) -> torch.Tensor:
        """Time [s] for `distance` (E, A, A) if each car holds `speed` (default: its own) and slows for its turn."""
        cfg = self.cfg
        v = (self._v_long if speed is None else speed).clamp(min=0.5)
        turn_speed = torch.sqrt(cfg.corner_lat_accel * self._turn_radius[self.maneuver_ids])
        turn_done = -self._proj["dist_to_conflict"] > self.road.mid_len[self.maneuver_ids]
        v_turn = torch.where(turn_done, v, torch.minimum(v, turn_speed))
        slowing = (v**2 - v_turn**2) / (2.0 * cfg.corner_brake_decel)
        cruise = torch.clamp(self._proj["dist_to_conflict"] - cfg.corner_brake_margin_m - slowing, min=0.0)

        v, v_turn, slowing, cruise = (q.unsqueeze(2) for q in (v, v_turn, slowing, cruise))
        after_cruise = torch.clamp(distance - cruise, min=0.0)
        v_now = torch.sqrt(v**2 - 2.0 * cfg.corner_brake_decel * torch.minimum(after_cruise, slowing))
        return (
            torch.minimum(distance, cruise) / v
            + (v - v_now) / cfg.corner_brake_decel
            + torch.clamp(after_cruise - slowing, min=0.0) / v_turn
        )

    def _update_time_gaps(self) -> None:
        """Predict for each pair of cars who passes their conflict zone first, and by how many seconds.

        _time_lead[e, i, j] is the time between car i leaving the zone and car j arriving, if i goes first.
        On the same road it is the time headway of the car behind.
        """
        past_line = -self._proj["dist_to_conflict"]
        road = (self.approach_ids.unsqueeze(1) - self.approach_ids.unsqueeze(2)) % 4
        own, other = self.maneuver_ids.unsqueeze(2).expand_as(road), self.maneuver_ids.unsqueeze(1).expand_as(road)
        self._to_enter = self._zone_enter[road, own, other] - past_line.unsqueeze(2)
        self._to_leave = self._zone_leave[road, own, other] - past_line.unsqueeze(2)

        enter_time = self._time_to_travel(self._to_enter.clamp(min=0.0))
        lead = enter_time.transpose(1, 2) - self._time_to_travel(self._to_leave.clamp(min=0.0))
        ahead = past_line.unsqueeze(2) - past_line.unsqueeze(1)
        headway = (ahead - 2.0 * self.cfg.car_half_length) / self._v_long.clamp(min=1.0).unsqueeze(1)
        same_road = road == 0
        lead = torch.where(same_road, torch.where(ahead > 0.0, headway, -torch.inf), lead)

        self._in_conflict = (
            (self._to_leave > 0.0)
            & (self._to_leave.transpose(1, 2) > 0.0)
            & ~self._ignored_pairs()
            & (self._distance() < self.cfg.v2v_range_m)
        )
        self._time_lead = lead.clamp(-5.0, 5.0)
        # Too small a gap counts more the closer the conflict is
        best = torch.maximum(self._time_lead, self._time_lead.transpose(1, 2))
        missing = torch.clamp(1.0 - best / self.cfg.desired_time_gap_s, 0.0, 1.0)
        arrival = torch.minimum(enter_time, enter_time.transpose(1, 2))
        urgency = torch.clamp(1.0 - arrival / self.cfg.time_gap_horizon_s, 0.0, 1.0)
        self._gap_risk = (missing * urgency * self._in_conflict).amax(dim=2)

    def same_exit(self) -> torch.Tensor:
        """Pairs of cars whose routes end in the same lane, (E, A, A)."""
        turn = torch.tensor([0, -1, 1], device=self.device)  # change of direction in quarter turns
        direction = (self.approach_ids + turn[self.maneuver_ids]) % 4
        return direction.unsqueeze(1) == direction.unsqueeze(2)

    def _distance(self) -> torch.Tensor:
        dx = self._x.unsqueeze(1) - self._x.unsqueeze(2)
        dy = self._y.unsqueeze(1) - self._y.unsqueeze(2)
        return torch.sqrt(dx * dx + dy * dy)

    # ------------------------------------------------------------------
    # Observations, critic state and rewards
    # ------------------------------------------------------------------
    def _seen(self, value: torch.Tensor) -> torch.Tensor:
        """Arrange a per-car (E, A) or per-pair (E, A, A) value in each car's own order, (E, A, A)."""
        if value.dim() == 2:
            return value[:, self._order]
        return torch.gather(value, 2, self._order.expand(value.shape[0], -1, -1))

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if self.faults:
            self.faults.exchange()
        if self.faults and self.faults.cfg.uses_link:
            self._obs = torch.stack([self._observe()[:, i] for i in self.faults.views()], dim=1)
        else:
            self._obs = self._observe()
        self.extras["log"] = (
            {f"Episode/{k}": torch.tensor(v) for k, v in self._ema_metrics.items()} if self._ema_initialized else {}
        )
        return {name: self._obs[:, i] for i, name in enumerate(self.agent_names)}

    def _observe(self) -> torch.Tensor:
        cfg, proj = self.cfg, self._proj
        v_max = cfg.max_speed_mps
        maneuver = torch.nn.functional.one_hot(self.maneuver_ids, num_classes=3).float()
        ahead_s = proj["progress_s"] + 2.0 * self._v_long
        own = torch.stack(
            [
                self._v_long / v_max,
                self._accel_long / 5.0,
                (self.target_speed - self._v_long) / 2.0,
                self.cmd_accel / 5.0,
                proj["dist_to_conflict"] / 100.0,
                proj["dist_to_goal"] / 100.0,
                proj["in_conflict"].float(),
                self._corner_speed_limit(proj["progress_s"], self.maneuver_ids).clamp(max=v_max) / v_max,
                self._corner_speed_limit(ahead_s, self.maneuver_ids).clamp(max=v_max) / v_max,
                self.finished.float(),
            ],
            dim=-1,
        )

        dx, dy = self._seen(self._x) - self._x.unsqueeze(2), self._seen(self._y) - self._y.unsqueeze(2)
        cos, sin = torch.cos(self._yaw).unsqueeze(2), torch.sin(self._yaw).unsqueeze(2)
        visible = (~self._seen(self._left_scene()) & (self._seen(self._distance()) < cfg.v2v_range_m)).float()
        conflict = self._seen(self._in_conflict).float() * visible
        others = torch.stack(
            [
                visible,
                visible * (cos * dx + sin * dy) / 50.0,
                visible * (cos * dy - sin * dx) / 50.0,
                visible * self._seen(self._v_long) / v_max,
                visible * self._seen(self._accel_long) / 5.0,
                *(visible * self._seen(maneuver[..., m]) for m in range(3)),
                visible * self._seen(proj["dist_to_conflict"]) / 100.0,
                conflict,
                conflict * self._seen(self._to_enter).clamp(-50.0, 150.0) / 50.0,
                conflict * self._seen(self._to_leave).clamp(-50.0, 150.0) / 50.0,
                conflict * self._seen(self._to_enter.transpose(1, 2)).clamp(-50.0, 150.0) / 50.0,
                conflict * self._seen(self._to_leave.transpose(1, 2)).clamp(-50.0, 150.0) / 50.0,
                conflict * self._seen(self._time_lead) / 5.0,
                conflict * self._seen(self._time_lead.transpose(1, 2)) / 5.0,
            ],
            dim=-1,
        )[:, :, 1:]  # the first entry is the car itself
        lidar = self._lidar_norm
        if self.faults and self.faults.cfg.lidar:
            lidar = torch.ones_like(lidar)
        if cfg.lidar_backup:
            # A working LiDAR always sees the road edges. If it does not, use what it should see instead.
            broken = (lidar >= 1.0).all(dim=2, keepdim=True)
            if broken.any():
                lidar = torch.where(broken, self.lidar.scan(self._x, self._y, self._yaw, self._left_scene()), lidar)
        return torch.cat([own, maneuver, lidar, self._risk, others.flatten(2)], dim=-1)

    def car_states(self) -> torch.Tensor:
        """Critic input per car, (E, A, state_space): its observation plus the progress of all cars."""
        extra = [
            self.finished.float(),
            self._proj["dist_to_goal"] / 100.0,
            (self.target_speed - self._v_long) / 2.0,
            self._gap_risk,
        ]
        return torch.cat([self._obs, *(self._seen(value) for value in extra)], dim=-1)

    def _get_states(self) -> torch.Tensor:
        return self.car_states()[:, 0]

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        driving = (~self.finished | self.just_finished).float()
        progress = torch.clamp(self._proj["progress_s"] - self.prev_progress, -1.0, 2.0)
        # Energy used up for good: battery energy minus what is stored as additional speed
        energy = self.step_energy_wh - speed_change_energy_wh(self.prev_v_long, self._v_long, self.eco_cfg)
        comfort = ((self.cmd_accel - self.prev_cmd_accel) / 5.0) ** 2
        near_miss = torch.clamp(1.0 - self._min_clearance / cfg.safe_clearance_m, 0.0, 1.0)
        per_second = (
            cfg.rew_time
            + cfg.rew_risk * self._risk[..., self._hold_idx]
            + cfg.rew_time_gap * self._gap_risk
            + cfg.rew_near_miss * near_miss
            + cfg.rew_override * self.overridden
        )
        timed_out = self.time_out_dict[self.agent_names[0]].unsqueeze(1) & ~self.finished
        reward = (
            driving
            * (
                cfg.rew_progress * progress
                + per_second * self.dt_ctrl
                + cfg.rew_energy * energy.clamp(-2.0, 5.0)
                + cfg.rew_comfort * comfort
                + cfg.rew_saturation * self._action_excess**2
            )
            + cfg.rew_goal * self.just_finished
            + cfg.rew_collision * self._collided
            + cfg.rew_timeout * timed_out
        )

        self.prev_progress.copy_(self._proj["progress_s"])
        self.prev_v_long.copy_(self._v_long)
        self.prev_accel.copy_(self._accel_long)
        return {name: reward[:, i] for i, name in enumerate(self.agent_names)}
