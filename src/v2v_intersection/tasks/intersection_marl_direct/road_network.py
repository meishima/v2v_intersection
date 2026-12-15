"""Analytical GPU-vectorized 4-way intersection road network (right-hand traffic).

Coordinate frame:
  +X = East, +Y = North, +Z = Up

Approaches (0..3, 90-deg CCW rotational symmetry):
  0: South -> North (entering on x = +1.75, heading +pi/2)
  1: East  -> West  (entering on y = +1.75, heading +pi)
  2: North -> South (entering on x = -1.75, heading -pi/2)
  3: West  -> East  (entering on y = -1.75, heading  0)

Maneuvers (0..2):
  0: Straight
  1: Right turn (R = conflict_boundary - lane_offset = 5.25 m)
  2: Left turn  (R = conflict_boundary + lane_offset = 8.75 m)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .collision import obb_clearance


@dataclass(frozen=True)
class RoadGeometryCfg:
    lane_width: float = 3.5          # [m]
    arm_length: float = 45.0         # [m] start of the approach lanes, distance from center
    exit_arm_length: float = 45.0    # [m] end of the exit lanes, distance from center
    conflict_boundary: float = 7.0   # [m] stop-line distance from center

    @property
    def lane_offset(self) -> float:
        return self.lane_width * 0.5  # 1.75 m

    @property
    def right_radius(self) -> float:
        return self.conflict_boundary - self.lane_offset  # 5.25 m

    @property
    def left_radius(self) -> float:
        return self.conflict_boundary + self.lane_offset  # 8.75 m


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class IntersectionRoadNetwork:
    """Batched PyTorch lane/turn geometry for arbitrary (num_envs, num_agents) tensors."""

    def __init__(self, cfg: RoadGeometryCfg, device: str | torch.device):
        self.cfg = cfg
        self.device = torch.device(device)

        # Approach rotations phi = [0, pi/2, pi, 3*pi/2]
        self.approach_phi = torch.tensor(
            [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=self.device, dtype=torch.float32
        )
        self.cos_phi = torch.cos(self.approach_phi)
        self.sin_phi = torch.sin(self.approach_phi)

        # Segment lengths in canonical (South->North) frame
        self.entry_len = cfg.arm_length - cfg.conflict_boundary          # 38.0 m
        self.exit_len = cfg.exit_arm_length - cfg.conflict_boundary      # 38.0 m

        self.mid_len = torch.tensor(
            [
                2.0 * cfg.conflict_boundary,             # Straight: 14.0 m
                0.5 * math.pi * cfg.right_radius,        # Right arc: ~8.25 m
                0.5 * math.pi * cfg.left_radius,         # Left arc:  ~13.74 m
            ],
            device=self.device,
            dtype=torch.float32,
        )
        self.total_len = self.entry_len + self.mid_len + self.exit_len

    def get_spawn_pose(
        self,
        approach_ids: torch.Tensor,
        s_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return world-local (x, y, yaw) for vehicles on their entry lane.

        Args:
            approach_ids: int64 tensor of shape (...) with values in {0, 1, 2, 3}.
            s_offset: optional forward offset along the entry lane from -arm_length [m].
        """
        d = self.cfg.lane_offset
        if s_offset is None:
            y_loc = torch.full_like(approach_ids, -self.cfg.arm_length, dtype=torch.float32)
        else:
            y_loc = -self.cfg.arm_length + s_offset
        x_loc = torch.full_like(y_loc, d)

        c = self.cos_phi[approach_ids]
        s = self.sin_phi[approach_ids]
        x = c * x_loc - s * y_loc
        y = s * x_loc + c * y_loc
        yaw = wrap_angle(0.5 * math.pi + self.approach_phi[approach_ids])
        return x, y, yaw

    def project(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        yaw: torch.Tensor,
        approach_ids: torch.Tensor,
        maneuver_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Project vehicles onto their assigned routes.

        Returns dict with:
          - progress_s: arc-length traveled from spawn [m]
          - total_length: total route length [m]
          - dist_to_goal: remaining arc-length to route exit [m]
          - dist_to_conflict: signed distance to conflict entry (>0 before, <=0 inside/past) [m]
          - in_conflict: bool tensor, True while inside the intersection box
          - cross_track_err: signed lateral error (+ left of centerline, - right) [m]
          - heading_err: wrapped (car_yaw - path_yaw) [rad]
          - path_curvature: target curvature 1/R (+ left turn, - right turn, 0 straight) [1/m]
        """
        d = self.cfg.lane_offset
        b = self.cfg.conflict_boundary
        r_right = self.cfg.right_radius
        r_left = self.cfg.left_radius
        arm = self.cfg.arm_length

        # Rotate into canonical South->North approach frame (rotate by -phi)
        c = self.cos_phi[approach_ids]
        s = self.sin_phi[approach_ids]
        xl = c * x + s * y
        yl = -s * x + c * y
        yawl = wrap_angle(yaw - self.approach_phi[approach_ids])

        # --- Maneuver 0: Straight (x = +d, y in [-arm, +arm], path yaw = +pi/2) ---
        s_str = yl + arm
        cte_str = d - xl
        yaw_str = torch.full_like(yawl, 0.5 * math.pi)
        curv_str = torch.zeros_like(yawl)

        # --- Maneuver 1: Right turn (entry y<=-b -> CW arc around (+b, -b) -> exit x>=+b) ---
        in_r_entry = yl <= -b
        in_r_exit = (xl >= b) & (~in_r_entry)
        # Arc angle theta in [pi/2, pi], traveling from pi -> pi/2 (CW)
        dx_r = xl - b
        dy_r = yl + b
        dist_r = torch.sqrt(dx_r * dx_r + dy_r * dy_r + 1e-8)
        theta_r = torch.atan2(dy_r, dx_r).clamp(0.5 * math.pi, math.pi)
        arc_s_r = (math.pi - theta_r) * r_right

        s_right = torch.where(
            in_r_entry,
            yl + arm,
            torch.where(in_r_exit, self.entry_len + self.mid_len[1] + (xl - b), self.entry_len + arc_s_r),
        )
        cte_right = torch.where(
            in_r_entry,
            d - xl,
            torch.where(in_r_exit, yl - (-d), dist_r - r_right),
        )
        yaw_right = torch.where(
            in_r_entry,
            torch.full_like(yawl, 0.5 * math.pi),
            torch.where(in_r_exit, torch.zeros_like(yawl), theta_r - 0.5 * math.pi),
        )
        curv_right = torch.where(
            (~in_r_entry) & (~in_r_exit),
            torch.full_like(yawl, -1.0 / r_right),
            torch.zeros_like(yawl),
        )

        # --- Maneuver 2: Left turn (entry y<=-b -> CCW arc around (-b, -b) -> exit x<=-b) ---
        in_l_entry = yl <= -b
        in_l_exit = (xl <= -b) & (~in_l_entry)
        # Arc angle theta in [0, pi/2], traveling from 0 -> pi/2 (CCW)
        dx_l = xl + b
        dy_l = yl + b
        dist_l = torch.sqrt(dx_l * dx_l + dy_l * dy_l + 1e-8)
        theta_l = torch.atan2(dy_l, dx_l).clamp(0.0, 0.5 * math.pi)
        arc_s_l = theta_l * r_left

        s_left = torch.where(
            in_l_entry,
            yl + arm,
            torch.where(in_l_exit, self.entry_len + self.mid_len[2] + (-b - xl), self.entry_len + arc_s_l),
        )
        cte_left = torch.where(
            in_l_entry,
            d - xl,
            torch.where(in_l_exit, d - yl, r_left - dist_l),
        )
        yaw_left = torch.where(
            in_l_entry,
            torch.full_like(yawl, 0.5 * math.pi),
            torch.where(in_l_exit, torch.full_like(yawl, math.pi), theta_l + 0.5 * math.pi),
        )
        curv_left = torch.where(
            (~in_l_entry) & (~in_l_exit),
            torch.full_like(yawl, +1.0 / r_left),
            torch.zeros_like(yawl),
        )

        # Select by maneuver_ids
        is_right = maneuver_ids == 1
        is_left = maneuver_ids == 2
        progress_s = torch.where(is_right, s_right, torch.where(is_left, s_left, s_str))
        cte = torch.where(is_right, cte_right, torch.where(is_left, cte_left, cte_str))
        path_yaw = torch.where(is_right, yaw_right, torch.where(is_left, yaw_left, yaw_str))
        curvature = torch.where(is_right, curv_right, torch.where(is_left, curv_left, curv_str))

        total_len = self.total_len[maneuver_ids]
        mid_len = self.mid_len[maneuver_ids]
        dist_to_conflict = self.entry_len - progress_s
        in_conflict = (progress_s >= self.entry_len) & (progress_s <= (self.entry_len + mid_len))

        return {
            "progress_s": progress_s,
            "total_length": total_len,
            "dist_to_goal": total_len - progress_s,
            "dist_to_conflict": dist_to_conflict,
            "in_conflict": in_conflict,
            "cross_track_err": cte,
            "heading_err": wrap_angle(yawl - path_yaw),
            "path_curvature": curvature,
        }
    
    def pose_at(
        self, s: torch.Tensor, approach_ids: torch.Tensor, maneuver_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x, y, yaw) on the route centerline at arc-length s (inverse of project)."""
        d, b = self.cfg.lane_offset, self.cfg.conflict_boundary
        r_right, r_left = self.cfg.right_radius, self.cfg.left_radius
        in_arc = torch.minimum(torch.clamp(s - self.entry_len, min=0.0), self.mid_len[maneuver_ids])
        after = torch.clamp(s - self.entry_len - self.mid_len[maneuver_ids], min=0.0)
        before = torch.clamp(s, max=self.entry_len) - self.cfg.arm_length
        is_right, is_left = maneuver_ids == 1, maneuver_ids == 2

        ang_r, ang_l = in_arc / r_right, in_arc / r_left
        x_right = b - r_right * torch.cos(ang_r) + after
        y_right = before + r_right * torch.sin(ang_r)
        x_left = -b + r_left * torch.cos(ang_l) - after
        y_left = before + r_left * torch.sin(ang_l)
        xl = torch.where(is_right, x_right, torch.where(is_left, x_left, torch.full_like(s, d)))
        yl = torch.where(is_right, y_right, torch.where(is_left, y_left, before + in_arc + after))
        turn = torch.where(is_right, -ang_r, torch.where(is_left, ang_l, torch.zeros_like(s)))

        c, sn = self.cos_phi[approach_ids], self.sin_phi[approach_ids]
        yaw = wrap_angle(0.5 * math.pi + turn + self.approach_phi[approach_ids])
        return c * xl - sn * yl, sn * xl + c * yl, yaw

    def curvature_at(self, s: torch.Tensor, maneuver_ids: torch.Tensor) -> torch.Tensor:
        """Return analytical route curvature [1/m] at arbitrary arc-length s."""
        in_arc = (s >= self.entry_len) & (s <= (self.entry_len + self.mid_len[maneuver_ids]))
        curv_right = torch.full_like(s, -1.0 / self.cfg.right_radius)
        curv_left = torch.full_like(s, +1.0 / self.cfg.left_radius)
        turn_curv = torch.where(
            maneuver_ids == 1,
            curv_right,
            torch.where(maneuver_ids == 2, curv_left, torch.zeros_like(s)),
        )
        return torch.where(in_arc, turn_curv, torch.zeros_like(s))

    def conflict_zones(
        self, half_length: float, half_width: float, margin: float, step: float = 0.25
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find the stretch of each route where a car can touch a car on another route.

        Returns (enter, leave) in meters past the own stop line, each of shape (4, 3, 3). The first index is
        the other car's approach relative to the own one (0 same road, 1 from the right, 2 oncoming, 3 from
        the left), then the own maneuver, then the maneuver of the other car.
          - Crossing routes: a car blocks the other route between enter and leave.
          - Routes that end in the same lane: leave is the point from which the other car can follow.
          - Same road: enter is -inf; leave is where the routes separate (inf for the same maneuver).
          - Routes that never touch: enter is inf and leave is -inf.
        """
        past_line = torch.arange(-12.0, float(self.mid_len.max()) + self.exit_len, step, device=self.device)
        maneuver = torch.arange(3, device=self.device)
        s = (self.entry_len + past_line).expand(4, 3, -1)
        poses = self.pose_at(s, torch.arange(4, device=self.device).view(4, 1, 1), maneuver.view(1, 3, 1))
        own = tuple(q[:1].view(1, 3, 1, -1, 1) for q in poses)
        other = tuple(q.view(4, 1, 3, 1, -1) for q in poses)
        touch = obb_clearance(own, other, half_length, half_width) < margin  # (4, 3, 3, own, other)

        def first(mask: torch.Tensor) -> torch.Tensor:
            return torch.where(mask, past_line, torch.inf).amin(dim=-1)

        def last(mask: torch.Tensor) -> torch.Tensor:
            return torch.where(mask, past_line, -torch.inf).amax(dim=-1)

        enter, leave = first(touch.any(dim=-1)), last(touch.any(dim=-1))
        # Same exit lane: the first car only has to clear the spot where the second one joins
        other_joins = first(touch.any(dim=-2))
        blocks_joining = (touch & (past_line <= other_joins[..., None, None] + 1.0)).any(dim=-1)
        turn = torch.tensor([0, -1, 1], device=self.device)  # change of direction in quarter turns
        approach = torch.arange(4, device=self.device).view(4, 1, 1)
        same_exit = (turn.view(1, 3, 1) - turn.view(1, 1, 3) - approach) % 4 == 0
        leave = torch.where(same_exit, last(blocks_joining), leave)
        enter[0] = -torch.inf
        leave[0].fill_diagonal_(torch.inf)
        return enter, leave


if __name__ == "__main__":
    net = IntersectionRoadNetwork(RoadGeometryCfg(), device="cpu")
    apps = torch.arange(4)
    x, y, yaw = net.get_spawn_pose(apps)
    for m, name in enumerate(("Straight", "Right", "Left")):
        proj = net.project(x, y, yaw, apps, torch.full((4,), m, dtype=torch.long))
        assert torch.allclose(proj["progress_s"], torch.zeros(4), atol=1e-4)
        assert torch.allclose(proj["cross_track_err"], torch.zeros(4), atol=1e-4)
        assert torch.allclose(proj["heading_err"], torch.zeros(4), atol=1e-4)
        total, conflict = proj["total_length"][0], proj["dist_to_conflict"][0]
        print(f"{name:8s} OK | total_len={total:.2f} m | conflict_dist={conflict:.2f} m")
