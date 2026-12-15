"""GPU-vectorized DirectMARLEnv for V2V-MARL Unsignalized Intersections."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectMARLEnv
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from .collision import obb_clearance, pairwise_obb_clearance
from .eco_metrics import EcoModelCfg, compute_vt_cpem_power_kw
from .lidar import VectorizedLidar2D
from .road_network import IntersectionRoadNetwork, RoadGeometryCfg, wrap_angle

if TYPE_CHECKING:
    from .env_cfg import IntersectionMarlEnvCfg


def _read_root_pose(car) -> torch.Tensor:
    """Read pose[N,7] across Isaac Lab 3.0 backend data wrappers."""
    data = car.data
    if hasattr(data, "root_pose_w"):
        return data.root_pose_w.torch
    if hasattr(data, "root_link_pose_w"):
        return data.root_link_pose_w.torch
    return torch.cat([data.root_pos_w.torch, data.root_quat_w.torch], dim=-1)


def _read_root_pose_vel(car) -> tuple[torch.Tensor, torch.Tensor]:
    """Read (pose[N,7], vel[N,6]) across Isaac Lab 3.0 backend data wrappers."""
    data = car.data
    pose = _read_root_pose(car)
    if hasattr(data, "root_vel_w"):
        vel = data.root_vel_w.torch
    elif hasattr(data, "root_link_vel_w"):
        vel = data.root_link_vel_w.torch
    else:
        vel = torch.cat([data.root_lin_vel_w.torch, data.root_ang_vel_w.torch], dim=-1)
    return pose, vel


class IntersectionMarlEnv(DirectMARLEnv):
    """Multi-agent Ackermann eco-driving environment at an unsignalized 4-way intersection."""

    cfg: IntersectionMarlEnvCfg

    def __init__(self, cfg: IntersectionMarlEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.agent_names: list[str] = list(self.cfg.possible_agents)
        self._num_cars: int = len(self.agent_names)
        self.dt_ctrl: float = self.cfg.sim.dt * self.cfg.decimation

        self.cars = [self.scene[name] for name in self.agent_names]
        self.road = IntersectionRoadNetwork(
            RoadGeometryCfg(arm_length=self.cfg.arm_length_m, exit_arm_length=self.cfg.exit_arm_length_m),
            device=self.device,
        )
        self.eco_cfg = EcoModelCfg()
        self._hold_idx = list(self.cfg.predict_accels).index(0.0)
        self._predict_accels = torch.tensor(self.cfg.predict_accels, device=self.device).view(-1, 1, 1)
        # Turn radius per maneuver (straight, right, left)
        self._turn_radius = torch.tensor(
            [1.0e6, self.road.cfg.right_radius, self.road.cfg.left_radius], device=self.device
        )

        self.lidar = VectorizedLidar2D(
            num_rays=self.cfg.num_lidar_rays,
            max_range=self.cfg.lidar_max_range_m,
            arm_extent=max(self.cfg.arm_length_m, self.cfg.exit_arm_length_m) + 10.0,
            device=self.device,
        )

        # Resolve joint indices once from car_0 (all vehicles share the same USD schema)
        self._steer_fl_idx, _ = self.cars[0].find_joints("steer_fl_joint")
        self._steer_fr_idx, _ = self.cars[0].find_joints("steer_fr_joint")
        self._wheel_fl_idx, _ = self.cars[0].find_joints("wheel_fl_joint")
        self._wheel_fr_idx, _ = self.cars[0].find_joints("wheel_fr_joint")
        self._wheel_rl_idx, _ = self.cars[0].find_joints("wheel_rl_joint")
        self._wheel_rr_idx, _ = self.cars[0].find_joints("wheel_rr_joint")
        self._steer_ids = [self._steer_fl_idx[0], self._steer_fr_idx[0]]
        self._wheel_ids = [
            self._wheel_fl_idx[0],
            self._wheel_fr_idx[0],
            self._wheel_rl_idx[0],
            self._wheel_rr_idx[0],
        ]

        # Per-car state buffers: shape (num_envs, num_agents)
        n_e, n_a = self.num_envs, self._num_cars
        self.approach_ids = torch.zeros((n_e, n_a), dtype=torch.long, device=self.device)
        self.maneuver_ids = torch.zeros((n_e, n_a), dtype=torch.long, device=self.device)
        self.target_speed = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.cmd_steer = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.prev_cmd_steer = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.cmd_accel = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.prev_cmd_accel = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.ctrl_jerk = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)

        # Running EMA metrics logged every step for reliable TensorBoard curves
        self._ema_metrics = {
            "success_rate": 0.0,        # share of individual cars that cross
            "all_cross_rate": 0.0,      # share of episodes where every car crosses
            "collision_rate": 0.0,
            "offroad_rate": 0.0,
            "mean_energy_wh": 0.0,
            "mean_cte_m": 0.0,
            "mean_speed_mps": 0.0,
        }
        self._ema_initialized = False
        self._man_done = torch.zeros(3, dtype=torch.long, device=self.device)
        self._man_succ = torch.zeros(3, dtype=torch.long, device=self.device)
        self._ep_report_count = 0
        self.prev_v_long = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.prev_accel = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.prev_progress = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.finished = torch.zeros((n_e, n_a), dtype=torch.bool, device=self.device)
        self.just_finished = torch.zeros((n_e, n_a), dtype=torch.bool, device=self.device)

        # Telemetry accumulators (per episode)
        self.episode_energy_wh = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.step_energy_wh = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.step_power_kw = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)
        self.step_jerk = torch.zeros((n_e, n_a), dtype=torch.float32, device=self.device)

        self._lidar_norm = torch.ones((n_e, n_a, self.cfg.num_lidar_rays), device=self.device)
        # Predicted crash risk per car for each entry of cfg.predict_accels
        self._risk = torch.zeros((n_e, n_a, len(self.cfg.predict_accels)), device=self.device)
        self.ep_cte_sum = torch.zeros((n_e, n_a), device=self.device)
        self.ep_speed_sum = torch.zeros((n_e, n_a), device=self.device)
        self.ep_steps = torch.zeros(n_e, device=self.device)
        self.ep_active_steps = torch.zeros((n_e, n_a), device=self.device)

        # Cached kinematics updated each step
        self._x = torch.zeros((n_e, n_a), device=self.device)
        self._y = torch.zeros((n_e, n_a), device=self.device)
        self._yaw = torch.zeros((n_e, n_a), device=self.device)
        self._v_long = torch.zeros((n_e, n_a), device=self.device)
        self._v_lat = torch.zeros((n_e, n_a), device=self.device)
        self._yaw_rate = torch.zeros((n_e, n_a), device=self.device)
        self._accel_long = torch.zeros((n_e, n_a), device=self.device)
        self._vx_w = torch.zeros((n_e, n_a), device=self.device)
        self._vy_w = torch.zeros((n_e, n_a), device=self.device)
        self._min_clearance = torch.full((n_e, n_a), 999.0, device=self.device)
        self._collided = torch.zeros((n_e, n_a), dtype=torch.bool, device=self.device)
        # Car poses at each physics step since the last control step, see _touched_between_steps
        self._substep_poses: list[torch.Tensor] = []
        self._substep = 0
        self._offroad = torch.zeros((n_e, n_a), dtype=torch.bool, device=self.device)
        self._proj: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Control: Ackermann steering + differential wheel velocities
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self.prev_cmd_steer.copy_(self.cmd_steer)
        self.prev_cmd_accel.copy_(self.cmd_accel)
        self._substep_poses.clear()
        self._substep = 0

        act = torch.clamp(torch.stack([actions[name] for name in self.agent_names], dim=1), -1.0, 1.0)
        throttle = act[..., 0]
        accel = torch.where(throttle >= 0.0, throttle * self.cfg.max_accel_mps2, throttle * self.cfg.max_decel_mps2)
        after_goal = 1.5 if self.cfg.finished_cars_leave else -3.0
        accel = self._override_accel(accel)
        self.cmd_accel = torch.where(self.finished, torch.full_like(accel, after_goal), accel)
        if not self.cfg.use_stanley_steering:
            self._set_steering(act[..., 1])
        self.ctrl_jerk = (self.cmd_accel - self.prev_cmd_accel) / self.dt_ctrl

    def _override_accel(self, accel: torch.Tensor) -> torch.Tensor:
        """Hook for safety rules that may change the requested acceleration, (E, A)."""
        return accel

    def _set_steering(self, steer: torch.Tensor) -> None:
        stopping = self.finished & (not self.cfg.finished_cars_leave)
        self.cmd_steer = torch.where(stopping, torch.zeros_like(steer), steer)

    def _update_low_level_targets(self) -> None:
        """Advance the target speed by the commanded acceleration and steer along the route."""
        proj = self._proj
        if self._substep > 0:  # later in a long control step: use the current poses
            poses = self._substep_poses[-1]
            xy = poses[..., :2] - self.scene.env_origins[:, None, :2]
            yaw = euler_xyz_from_quat(poses[..., 3:7].reshape(-1, 4))[2].view(self.finished.shape)
            proj = self.road.project(xy[..., 0], xy[..., 1], wrap_angle(yaw), self.approach_ids, self.maneuver_ids)

        dt = self.cfg.sim.dt * self.cfg.steer_interval
        self.target_speed = torch.clamp(self.target_speed + self.cmd_accel * dt, 0.0, self.cfg.max_speed_mps)
        if self.cfg.use_stanley_steering:
            limit = self._corner_speed_limit(proj["progress_s"], self.maneuver_ids)
            self.target_speed = torch.minimum(self.target_speed, limit)
            delta_ff = torch.atan(self.cfg.wheelbase * proj["path_curvature"])
            delta_fb = -1.2 * proj["heading_err"] - torch.atan2(
                1.8 * proj["cross_track_err"], self._v_long.clamp(min=1.5)
            )
            self._set_steering(torch.clamp((delta_ff + delta_fb) / self.cfg.max_steer_rad, -1.0, 1.0))

    def _corner_speed_limit(self, progress_s: torch.Tensor, maneuver_ids: torch.Tensor) -> torch.Tensor:
        """Highest speed [m/s] from which a car can still brake to a safe turning speed."""
        v_turn_sq = self.cfg.corner_lat_accel * self._turn_radius[maneuver_ids]
        dist = torch.clamp(self.road.entry_len - progress_s - self.cfg.corner_brake_margin_m, min=0.0)
        limit = torch.sqrt(v_turn_sq + 2.0 * self.cfg.corner_brake_decel * dist)
        past_turn = progress_s > self.road.entry_len + self.road.mid_len[maneuver_ids]
        return torch.where(past_turn, torch.full_like(limit, self.cfg.max_speed_mps), limit)

    def _rollout_progress(self, accel: float | torch.Tensor, steps: int) -> torch.Tensor:
        """Predict progress along the route at constant acceleration, shape (..., E, A, steps).

        `accel` is one value for all cars or a tensor that broadcasts to (..., E, A).
        """
        s = self._proj["progress_s"]
        v = torch.clamp(self._v_long, min=0.0)
        dt = self.cfg.predict_dt_s
        progress = []
        for _ in range(steps):
            v_next = torch.clamp(v + accel * dt, 0.0, self.cfg.max_speed_mps)
            if self.cfg.use_stanley_steering:
                v_next = torch.minimum(v_next, self._corner_speed_limit(s, self.maneuver_ids))
            s = s + 0.5 * (v + v_next) * dt
            v = v_next
            progress.append(s)
        return torch.stack(progress, dim=-1)

    def _rollout(self, accel: float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict every car's pose (x, y, yaw) along its route, see _rollout_progress."""
        progress = self._rollout_progress(accel, self.cfg.predict_steps)
        return self.road.pose_at(progress, self.approach_ids.unsqueeze(-1), self.maneuver_ids.unsqueeze(-1))

    def _ignored_pairs(self) -> torch.Tensor:
        """Pairs of cars that cannot crash any more (and each car with itself), shape (E, A, A)."""
        same = torch.eye(self._num_cars, dtype=torch.bool, device=self.device)
        left = self._left_scene()
        ignored = same | left.unsqueeze(2) | left.unsqueeze(1)
        return ignored | (self.finished.unsqueeze(2) & self.finished.unsqueeze(1))

    def _left_scene(self) -> torch.Tensor:
        """Finished cars that no longer matter to the others, shape (E, A)."""
        if not self.cfg.finished_cars_leave:
            return self.finished
        return self._proj["dist_to_goal"] < -self.cfg.leave_distance_m

    def _update_predicted_risk(self) -> None:
        """Crash risk in [0, 1] per car for each acceleration option while the others hold their speed.

        Uses only data the cars broadcast (position, speed, maneuver). Sooner conflicts count more.
        """
        if self._num_cars == 1:
            return
        ego = self._rollout(self._predict_accels)  # (P, E, A, T)
        clearance = obb_clearance(
            tuple(q.unsqueeze(3) for q in ego),
            tuple(q[self._hold_idx].unsqueeze(1) for q in ego),
            self.cfg.car_half_length,
            self.cfg.car_half_width,
        )  # (P, E, A, A, T)
        steps = torch.arange(1, self.cfg.predict_steps + 1, device=self.device)
        urgency = 1.0 - (steps - 1) / self.cfg.predict_steps
        risk = torch.clamp(1.0 - clearance / self.cfg.safe_clearance_m, 0.0, 1.0) * urgency
        self._risk = risk.amax(dim=-1).masked_fill(self._ignored_pairs(), 0.0).amax(dim=-1).permute(1, 2, 0)

    def car_in_front(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Bumper-to-bumper gap [m] to the next car on each car's own route (1000 if none) and its speed, (E, A)."""
        shape = (self.num_envs, self._num_cars, self._num_cars)  # [e, i, j]: car j seen from the route of car i
        other = [q.unsqueeze(1).expand(shape) for q in (self._x, self._y, self._yaw)]
        route = [q.unsqueeze(2).expand(shape) for q in (self.approach_ids, self.maneuver_ids)]
        seen = self.road.project(*other, *route)
        ahead = seen["progress_s"] - self._proj["progress_s"].unsqueeze(2)
        # A turning car blocks the lane until its tail is out; crossing traffic is not "in front"
        heading = seen["heading_err"]
        half_l, half_w = self.cfg.car_half_length, self.cfg.car_half_width
        reach = half_l * torch.sin(heading).abs() + half_w * torch.cos(heading).abs()
        in_lane = seen["cross_track_err"].abs() < half_w + reach + 0.2
        in_lane &= (heading.abs() < 0.8) | (self.approach_ids.unsqueeze(1) == self.approach_ids.unsqueeze(2))
        in_front = in_lane & (ahead > 0.0) & ~self._left_scene().unsqueeze(1)
        gap, index = torch.where(in_front, ahead - 2.0 * self.cfg.car_half_length, 1.0e3).min(dim=2)
        return gap, torch.gather(self._v_long, 1, index)

    def _car_clearance(self, x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Distance [m] from each car to its closest neighbor that still matters (999 if there is none).

        Inputs and output have shape (..., E, A); leading dimensions can hold several points in time.
        """
        clearance = pairwise_obb_clearance(x, y, yaw, self.cfg.car_half_length, self.cfg.car_half_width)
        return clearance.masked_fill(self._ignored_pairs(), 999.0).amin(dim=-1)

    def _touched_between_steps(self) -> torch.Tensor:
        """Which cars touched another one at a physics step since the last control step, shape (E, A).

        Fast cars can touch and bounce apart within one control step, so checking only the pose at
        the end of it misses crashes.
        """
        if len(self._substep_poses) < 2:
            return torch.zeros_like(self._collided)
        # The first pose was already checked at the previous control step (or is the spawn pose)
        poses = torch.stack(self._substep_poses[1:])  # (T, E, A, 7)
        yaw = euler_xyz_from_quat(poses[..., 3:7].reshape(-1, 4))[2].view(poses.shape[:-1])
        # World coordinates are fine here: cars are only compared within their own environment
        clearance = self._car_clearance(poses[..., 0], poses[..., 1], yaw)
        return torch.any(clearance < self.cfg.collision_margin_m, dim=0)

    def _apply_action(self) -> None:
        if self._num_cars > 1:
            self._substep_poses.append(torch.stack([_read_root_pose(car) for car in self.cars], dim=1))
        if self._substep % self.cfg.steer_interval == 0:
            self._update_low_level_targets()
            self._write_targets()
        self._substep += 1

    def _write_targets(self) -> None:
        l_wb = self.cfg.wheelbase
        l_tw = self.cfg.track_width
        tan_d = torch.tan(self.cmd_steer * self.cfg.max_steer_rad)

        # Exact branch-free Ackermann front-wheel angles
        delta_fl = torch.atan2(l_wb * tan_d, l_wb - 0.5 * l_tw * tan_d)
        delta_fr = torch.atan2(l_wb * tan_d, l_wb + 0.5 * l_tw * tan_d)
        steer_targets = torch.stack([delta_fl, delta_fr], dim=-1)

        # Differential angular velocities matching each wheel's ICR path radius
        kappa = tan_d / l_wb
        scale_rl = 1.0 - 0.5 * l_tw * kappa
        scale_rr = 1.0 + 0.5 * l_tw * kappa
        scale_fl = torch.sqrt(scale_rl * scale_rl + (l_wb * kappa) ** 2)
        scale_fr = torch.sqrt(scale_rr * scale_rr + (l_wb * kappa) ** 2)
        wheel_speed = (self.target_speed / self.cfg.wheel_radius).unsqueeze(-1)
        wheel_targets = wheel_speed * torch.stack([scale_fl, scale_fr, scale_rl, scale_rr], dim=-1)

        for i, car in enumerate(self.cars):
            car.set_joint_position_target_index(target=steer_targets[:, i], joint_ids=self._steer_ids)
            car.set_joint_velocity_target_index(target=wheel_targets[:, i], joint_ids=self._wheel_ids)

    # ------------------------------------------------------------------
    # State Extraction, Route Projection & Collision Check
    # ------------------------------------------------------------------
    def _update_state_cache(self) -> None:
        env_origins = self.scene.env_origins[:, :2]

        for i, car in enumerate(self.cars):
            pose, vel = _read_root_pose_vel(car)
            pos_local = pose[:, :2] - env_origins
            _, _, yaw = euler_xyz_from_quat(pose[:, 3:7])
            yaw = wrap_angle(yaw)

            vx = vel[:, 0]
            vy = vel[:, 1]
            c = torch.cos(yaw)
            s = torch.sin(yaw)

            self._x[:, i] = pos_local[:, 0]
            self._y[:, i] = pos_local[:, 1]
            self._yaw[:, i] = yaw
            self._vx_w[:, i] = vx
            self._vy_w[:, i] = vy
            self._v_long[:, i] = c * vx + s * vy
            self._v_lat[:, i] = -s * vx + c * vy
            self._yaw_rate[:, i] = vel[:, 5]

        # Finite-difference acceleration, jerk, and VT-CPEM energy
        raw_accel = torch.clamp((self._v_long - self.prev_v_long) / self.dt_ctrl, -10.0, 10.0)
        self._accel_long = 0.35 * raw_accel + 0.65 * self.prev_accel
        self.step_jerk = (self._accel_long - self.prev_accel) / self.dt_ctrl
        self.step_power_kw = compute_vt_cpem_power_kw(self._v_long, self._accel_long, self.eco_cfg)
        # Net battery energy: regenerative braking counts as recovered energy. Uses the real speed change
        # of the step, because the smoothed acceleration above overstates the energy of jerky driving.
        mean_speed = 0.5 * (self.prev_v_long + self._v_long)
        power_kw = compute_vt_cpem_power_kw(mean_speed, raw_accel, self.eco_cfg)
        self.step_energy_wh = power_kw * (self.dt_ctrl / 3.6)
        self.episode_energy_wh += self.step_energy_wh * (~self.finished).float()

        # Analytical route projection
        self._proj = self.road.project(self._x, self._y, self._yaw, self.approach_ids, self.maneuver_ids)
        self._offroad = (~self.finished) & (torch.abs(self._proj["cross_track_err"]) > self.cfg.max_cross_track_err)

        newly_done = (~self.finished) & (self._proj["dist_to_goal"] <= self.cfg.goal_tolerance_m)
        self.just_finished = newly_done
        self.finished = self.finished | newly_done

        # Vehicle-to-vehicle clearance & collision detection on exact car rectangles
        self._min_clearance = self._car_clearance(self._x, self._y, self._yaw)
        self._collided = self._touched_between_steps() | (self._min_clearance < self.cfg.collision_margin_m)

        self._lidar_norm = self.lidar.scan(self._x, self._y, self._yaw, self._left_scene())
        self._update_predicted_risk()
        self.ep_cte_sum += torch.abs(self._proj["cross_track_err"]) * (~self.finished).float()
        self.ep_speed_sum += self._v_long * (~self.finished).float()
        self.ep_steps += 1.0
        self.ep_active_steps += (~self.finished).float()

    # ------------------------------------------------------------------
    # RL Interface: Dones, Observations, Global State, Rewards, Resets
    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        self._update_state_cache()

        any_collision = torch.any(self._collided, dim=1)
        any_offroad = torch.any(self._offroad, dim=1)
        all_finished = torch.all(self.finished, dim=1)
        env_terminated = any_collision | any_offroad | all_finished
        env_timeout = self.episode_length_buf >= self.max_episode_length - 1

        terminated = {name: env_terminated for name in self.agent_names}
        time_outs = {name: env_timeout for name in self.agent_names}
        return terminated, time_outs

    def _get_observations(self) -> dict[str, torch.Tensor]:
        proj = self._proj
        v_max = self.cfg.max_speed_mps
        v2v_r = self.cfg.v2v_range_m
        k = self.cfg.k_neighbors

        obs_dict: dict[str, torch.Tensor] = {}
        maneuver_oh = torch.nn.functional.one_hot(self.maneuver_ids, num_classes=3).float()
        curv_4m = self.road.curvature_at(proj["progress_s"] + 4.0, self.maneuver_ids)
        curv_10m = self.road.curvature_at(proj["progress_s"] + 10.0, self.maneuver_ids)
        curv_18m = self.road.curvature_at(proj["progress_s"] + 18.0, self.maneuver_ids)

        for i, name in enumerate(self.agent_names):
            ego = torch.stack(
                [
                    self._v_long[:, i] / v_max,
                    self._v_lat[:, i] / v_max,
                    self._yaw_rate[:, i] / 2.0,
                    self._accel_long[:, i] / 5.0,
                    self.cmd_steer[:, i],
                    torch.clamp(proj["cross_track_err"][:, i] / 3.5, -2.0, 2.0),
                    torch.sin(proj["heading_err"][:, i]),
                    torch.cos(proj["heading_err"][:, i]),
                    torch.clamp(proj["dist_to_conflict"][:, i] / 45.0, -1.0, 1.0),
                    torch.clamp(proj["dist_to_goal"][:, i] / 90.0, 0.0, 1.2),
                    proj["path_curvature"][:, i] * 10.0,
                    proj["in_conflict"][:, i].float(),
                    curv_4m[:, i] * 10.0,
                    curv_10m[:, i] * 10.0,
                    curv_18m[:, i] * 10.0,
                ],
                dim=-1,
            )

            # Nearest-K V2V neighbors in ego-local coordinate frame
            neighbor_intent = torch.zeros((self.num_envs, k, 3), device=self.device, dtype=torch.float32)
            neighbor_feats = torch.zeros((self.num_envs, k, 8), device=self.device, dtype=torch.float32)
            if self._num_cars > 1:
                dx_w = self._x - self._x[:, i : i + 1]
                dy_w = self._y - self._y[:, i : i + 1]
                dist = torch.sqrt(dx_w * dx_w + dy_w * dy_w + 1e-8)

                invalid = self.finished | (dist > v2v_r)
                invalid[:, i] = True
                sort_dist = dist.masked_fill(invalid, 1e6)

                n_take = min(k, self._num_cars - 1)
                top_dists, top_idx = torch.topk(sort_dist, k=n_take, dim=1, largest=False)
                valid_mask = (top_dists < v2v_r).float()

                c_i = torch.cos(self._yaw[:, i]).unsqueeze(-1)
                s_i = torch.sin(self._yaw[:, i]).unsqueeze(-1)

                nx = torch.gather(dx_w, 1, top_idx)
                ny = torch.gather(dy_w, 1, top_idx)
                dvx_w = torch.gather(self._vx_w, 1, top_idx) - self._vx_w[:, i : i + 1]
                dvy_w = torch.gather(self._vy_w, 1, top_idx) - self._vy_w[:, i : i + 1]
                dyaw = wrap_angle(torch.gather(self._yaw, 1, top_idx) - self._yaw[:, i : i + 1])
                nd_conf = torch.gather(proj["dist_to_conflict"], 1, top_idx)

                dx_ego = c_i * nx + s_i * ny
                dy_ego = -s_i * nx + c_i * ny
                dvx_ego = c_i * dvx_w + s_i * dvy_w
                dvy_ego = -s_i * dvx_w + c_i * dvy_w

                packed = torch.stack(
                    [
                        valid_mask,
                        (dx_ego / v2v_r) * valid_mask,
                        (dy_ego / v2v_r) * valid_mask,
                        (dvx_ego / 15.0) * valid_mask,
                        (dvy_ego / 15.0) * valid_mask,
                        torch.sin(dyaw) * valid_mask,
                        torch.cos(dyaw) * valid_mask,
                        torch.clamp(nd_conf / 45.0, -1.0, 1.0) * valid_mask,
                    ],
                    dim=-1,
                )
                neighbor_feats[:, :n_take, :] = packed
                intent = maneuver_oh[torch.arange(self.num_envs, device=self.device).unsqueeze(-1), top_idx]
                neighbor_intent[:, :n_take, :] = intent * valid_mask.unsqueeze(-1)

            parts = [ego, maneuver_oh[:, i, :], self._lidar_norm[:, i, :], neighbor_feats.reshape(self.num_envs, -1)]
            if self.cfg.v2v_share_intent:
                # Appended last so the first 66 entries match the single-car observation
                parts.append(neighbor_intent.reshape(self.num_envs, -1))
            if self.cfg.observe_predicted_risk:
                parts.append(self._risk[:, i, :])
            obs_dict[name] = torch.cat(parts, dim=-1)
        # skrl only logs single-element tensors; plain floats are silently dropped
        self.extras["log"] = (
            {f"Episode/{k}": torch.tensor(v) for k, v in self._ema_metrics.items()} if self._ema_initialized else {}
        )
        return obs_dict

    def _get_states(self) -> torch.Tensor:
        """Centralized global state for the MAPPO critic (13 dims per car)."""
        proj = self._proj
        per_car = torch.stack(
            [
                self._x / 50.0,
                self._y / 50.0,
                torch.cos(self._yaw),
                torch.sin(self._yaw),
                self._v_long / self.cfg.max_speed_mps,
                self._accel_long / 5.0,
                torch.clamp(proj["cross_track_err"] / 3.5, -2.0, 2.0),
                torch.sin(proj["heading_err"]),
                torch.cos(proj["heading_err"]),
                torch.clamp(proj["dist_to_conflict"] / 45.0, -1.0, 1.0),
                torch.clamp(proj["dist_to_goal"] / 90.0, 0.0, 1.2),
                self.maneuver_ids.float() / 2.0,
                self.finished.float(),
            ],
            dim=-1,
        )
        return per_car.reshape(self.num_envs, -1)

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        proj = self._proj
        progress_delta = torch.clamp(proj["progress_s"] - self.prev_progress, -1.0, 2.0)

        active = (~self.finished).float()
        near_miss = torch.clamp(self.cfg.safe_clearance_m - self._min_clearance, min=0.0) / self.cfg.safe_clearance_m
        stalled = ((self._v_long < 0.8) & (self._min_clearance > 10.0) & (~self.finished)).float()
        steer_rate = torch.abs(self.cmd_steer - self.prev_cmd_steer)

        heading_align = torch.clamp(torch.cos(proj["heading_err"]), min=0.0)
        speed_gate = torch.clamp(self._v_long / 4.0, 0.0, 1.0)
        lane_track = (
            speed_gate
            * torch.exp(-((proj["cross_track_err"] / 0.8) ** 2))
            * torch.exp(-((proj["heading_err"] / 0.45) ** 2))
        )

        all_just_finished = torch.all(self.finished, dim=1) & torch.any(self.just_finished, dim=1)
        all_just_finished = all_just_finished.float().unsqueeze(-1)
        rew_events = (
            self.cfg.rew_goal_bonus * self.just_finished.float()
            + self.cfg.rew_team_finish_bonus * all_just_finished
            + self.cfg.rew_collision_penalty * self._collided.float()
            + self.cfg.rew_offroad_penalty * self._offroad.float()
        )

        curv_ahead = torch.maximum(
            torch.abs(proj["path_curvature"]),
            torch.maximum(
                torch.abs(self.road.curvature_at(proj["progress_s"] + 6.0, self.maneuver_ids)),
                torch.abs(self.road.curvature_at(proj["progress_s"] + 14.0, self.maneuver_ids)),
            ),
        )
        excess_lat_accel = torch.clamp(
            self._v_long * self._v_long * curv_ahead - self.cfg.max_comfort_lat_accel,
            min=0.0,
            max=8.0,
        )

        rew_dense = active * (
            self.cfg.rew_progress * progress_delta * heading_align
            + self.cfg.rew_lane_track * lane_track
            + self.cfg.rew_cte_penalty * torch.abs(proj["cross_track_err"])
            + self.cfg.rew_heading_penalty * torch.abs(proj["heading_err"])
            + self.cfg.rew_lat_accel_penalty * excess_lat_accel
            + self.cfg.rew_energy_penalty * torch.clamp(self.step_power_kw, min=0.0)
            + self.cfg.rew_jerk_penalty * torch.clamp(torch.abs(self.ctrl_jerk), max=15.0)
            + self.cfg.rew_steer_rate_penalty * steer_rate
            + self.cfg.rew_time_penalty
            + self.cfg.rew_stall_penalty * stalled
            + self.cfg.rew_near_miss_penalty * near_miss
            + self.cfg.rew_predicted_risk_penalty * self._risk[..., self._hold_idx]
        )
        total = rew_dense + rew_events

        # Update step-to-step history buffers
        self.prev_progress.copy_(proj["progress_s"])
        self.prev_v_long.copy_(self._v_long)
        self.prev_accel.copy_(self._accel_long)

        return {name: total[:, i] for i, name in enumerate(self.agent_names)}

    def _uniform(self, low: float, high: float, *shape: int) -> torch.Tensor:
        return torch.empty(shape, device=self.device).uniform_(low, high)

    def _sample_start(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw maneuver (0=straight, 1=right, 2=left), start position on the approach lane and speed, each (n, A)."""
        maneuvers = torch.randint(0, 3, (n, self._num_cars), device=self.device)
        s_offsets = self._uniform(*self.cfg.spawn_offset_range, n, self._num_cars)
        return maneuvers, s_offsets, self._uniform(*self.cfg.init_speed_range, n, self._num_cars)

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.cars[0]._ALL_INDICES

        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        completed = self.ep_steps[env_ids_t] > 0
        if torch.any(completed):
            c_ids = env_ids_t[completed]
            steps = self.ep_active_steps[c_ids].clamp(min=1.0)
            crashed = torch.any(self._collided[c_ids], dim=1)
            batch = {
                "success_rate": self.finished[c_ids].float().mean().item(),
                "all_cross_rate": (torch.all(self.finished[c_ids], dim=1) & ~crashed).float().mean().item(),
                "collision_rate": crashed.float().mean().item(),
                "offroad_rate": torch.any(self._offroad[c_ids], dim=1).float().mean().item(),
                "mean_energy_wh": self.episode_energy_wh[c_ids].mean().item(),
                "mean_cte_m": (self.ep_cte_sum[c_ids] / steps).mean().item(),
                "mean_speed_mps": (self.ep_speed_sum[c_ids] / steps).mean().item(),
            }
            # Weight by finished episodes (~200-episode window) so small batches do not dominate
            alpha = 1.0 if not self._ema_initialized else 1.0 - 0.995 ** len(c_ids)
            for k, v in batch.items():
                self._ema_metrics[k] = (1.0 - alpha) * self._ema_metrics[k] + alpha * v
            self._ema_initialized = True
            for m in range(3):
                mask = self.maneuver_ids[c_ids] == m
                self._man_done[m] += mask.sum()
                self._man_succ[m] += (self.finished[c_ids] & mask).sum()
            self._ep_report_count += int(len(c_ids))
            report_every = 16 if self.num_envs <= 8 else 1500
            if self._ep_report_count >= report_every:
                rates = [
                    (self._man_succ[m].item() / max(1, self._man_done[m].item())) * 100.0
                    for m in range(3)
                ]
                print(
                    f"\n[Metrics] Straight={rates[0]:5.1f}% | Right={rates[1]:5.1f}% | Left={rates[2]:5.1f}% | "
                    f"Coll={self._ema_metrics['collision_rate']*100:4.1f}% | "
                    f"Off={self._ema_metrics['offroad_rate']*100:4.1f}% | "
                    f"E={self._ema_metrics['mean_energy_wh']:5.1f}Wh | "
                    f"CTE={self._ema_metrics['mean_cte_m']:.2f}m"
                )
                self._man_done.zero_()
                self._man_succ.zero_()
                self._ep_report_count = 0
        super()._reset_idx(env_ids)

        n_reset = len(env_ids_t)
        env_origins = self.scene.env_origins[env_ids_t]

        # Cars are spread over the approaches (0..3); see _sample_start for the rest
        self.approach_ids[env_ids_t] = torch.arange(self._num_cars, device=self.device) % 4
        self.maneuver_ids[env_ids_t], s_offsets, init_speeds = self._sample_start(n_reset)

        spawn_x, spawn_y, spawn_yaw = self.road.get_spawn_pose(self.approach_ids[env_ids_t], s_offsets)
        zeros = torch.zeros(n_reset, device=self.device)

        for i, car in enumerate(self.cars):
            root_pose = car.data.default_root_pose.torch[env_ids_t].clone()
            root_pose[:, 0] = env_origins[:, 0] + spawn_x[:, i]
            root_pose[:, 1] = env_origins[:, 1] + spawn_y[:, i]
            root_pose[:, 2] = env_origins[:, 2] + self.cfg.chassis_z
            root_pose[:, 3:7] = quat_from_euler_xyz(zeros, zeros, spawn_yaw[:, i])

            root_vel = torch.zeros((n_reset, 6), device=self.device)
            root_vel[:, 0] = init_speeds[:, i] * torch.cos(spawn_yaw[:, i])
            root_vel[:, 1] = init_speeds[:, i] * torch.sin(spawn_yaw[:, i])

            joint_pos = car.data.default_joint_pos.torch[env_ids_t].clone()
            joint_vel = torch.zeros_like(joint_pos)
            joint_vel[:, self._wheel_ids] = (init_speeds[:, i] / self.cfg.wheel_radius).unsqueeze(-1)

            car.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            car.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
            car.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            car.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        self.target_speed[env_ids_t] = init_speeds
        self.cmd_steer[env_ids_t] = 0.0
        self.prev_cmd_steer[env_ids_t] = 0.0
        self.cmd_accel[env_ids_t] = 0.0
        self.prev_cmd_accel[env_ids_t] = 0.0
        self.ctrl_jerk[env_ids_t] = 0.0
        self.prev_v_long[env_ids_t] = init_speeds
        self.prev_accel[env_ids_t] = 0.0
        self.finished[env_ids_t] = False
        self.just_finished[env_ids_t] = False
        self.episode_energy_wh[env_ids_t] = 0.0

        # Sync cached state and route projections immediately for post-reset observations
        self._x[env_ids_t] = spawn_x
        self._y[env_ids_t] = spawn_y
        self._yaw[env_ids_t] = spawn_yaw
        self._vx_w[env_ids_t] = init_speeds * torch.cos(spawn_yaw)
        self._vy_w[env_ids_t] = init_speeds * torch.sin(spawn_yaw)
        self._v_long[env_ids_t] = init_speeds
        self._v_lat[env_ids_t] = 0.0
        self._yaw_rate[env_ids_t] = 0.0
        self._accel_long[env_ids_t] = 0.0
        self.step_jerk[env_ids_t] = 0.0
        self.step_power_kw[env_ids_t] = 0.0
        self._min_clearance[env_ids_t] = 999.0
        self._collided[env_ids_t] = False
        self._offroad[env_ids_t] = False

        self._proj = self.road.project(self._x, self._y, self._yaw, self.approach_ids, self.maneuver_ids)
        self.prev_progress[env_ids_t] = self._proj["progress_s"][env_ids_t]
        self.ep_cte_sum[env_ids_t] = 0.0
        self.ep_speed_sum[env_ids_t] = 0.0
        self.ep_steps[env_ids_t] = 0.0
        self.ep_active_steps[env_ids_t] = 0.0
        self._lidar_norm = self.lidar.scan(self._x, self._y, self._yaw, self._left_scene())
        self._update_predicted_risk()
