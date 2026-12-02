"""GPU-vectorized 2D LiDAR raycaster for road curbs and moving vehicle OBBs."""

from __future__ import annotations

import math

import torch


def _ray_aabb_intersect(
    ox: torch.Tensor,
    oy: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    xmin: torch.Tensor,
    xmax: torch.Tensor,
    ymin: torch.Tensor,
    ymax: torch.Tensor,
    max_range: float,
) -> torch.Tensor:
    """Slab-method ray vs. axis-aligned bounding box intersection (broadcastable)."""
    eps = 1e-6
    dx_safe = torch.where(torch.abs(dx) < eps, torch.where(dx >= 0.0, eps, -eps), dx)
    dy_safe = torch.where(torch.abs(dy) < eps, torch.where(dy >= 0.0, eps, -eps), dy)
    inv_dx = 1.0 / dx_safe
    inv_dy = 1.0 / dy_safe

    tx1 = (xmin - ox) * inv_dx
    tx2 = (xmax - ox) * inv_dx
    ty1 = (ymin - oy) * inv_dy
    ty2 = (ymax - oy) * inv_dy

    t_enter = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
    t_exit = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))

    hit = (t_exit >= torch.clamp(t_enter, min=0.0)) & (t_enter <= max_range)
    dist = torch.clamp(t_enter, min=0.0)
    return torch.where(hit, dist, torch.full_like(dist, max_range))


class VectorizedLidar2D:
    """360-degree 2D LiDAR detecting intersection curbs and other vehicles."""

    def __init__(
        self,
        num_rays: int = 16,
        max_range: float = 40.0,
        car_half_length: float = 2.0,
        car_half_width: float = 0.9,
        road_half_width: float = 3.5,
        conflict_boundary: float = 7.0,
        arm_extent: float = 55.0,
        device: str | torch.device = "cuda",
    ):
        self.num_rays = num_rays
        self.max_range = max_range
        self.half_l = car_half_length
        self.half_w = car_half_width
        self.device = torch.device(device)

        # Ray angles relative to ego +X forward heading: [0, 2*pi)
        self.rel_angles = torch.linspace(
            0.0, 2.0 * math.pi, num_rays + 1, device=self.device, dtype=torch.float32
        )[:-1]

        # 8 static road-edge curb AABBs matching intersection_4way.usda:
        # leaves [-3.5, 3.5] arms and [-7.0, 7.0]^2 central pad open
        w = road_half_width
        b = conflict_boundary
        e = arm_extent
        boxes = [
            # N/S arm curbs (|y| in [7, 55], |x| in [3.5, 55])
            (w, e, b, e),
            (-e, -w, b, e),
            (w, e, -e, -b),
            (-e, -w, -e, -b),
            # E/W arm curbs (|x| in [7, 55], |y| in [3.5, 55])
            (b, e, w, e),
            (b, e, -e, -w),
            (-e, -b, w, e),
            (-e, -b, -e, -w),
        ]
        t_boxes = torch.tensor(boxes, device=self.device, dtype=torch.float32)
        self.curb_xmin = t_boxes[:, 0].view(1, 1, 1, -1)
        self.curb_xmax = t_boxes[:, 1].view(1, 1, 1, -1)
        self.curb_ymin = t_boxes[:, 2].view(1, 1, 1, -1)
        self.curb_ymax = t_boxes[:, 3].view(1, 1, 1, -1)

    def scan(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        yaw: torch.Tensor,
        finished: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized LiDAR distances in [0, 1] of shape (E, A, num_rays)."""
        num_envs, num_agents = x.shape

        # World-frame ray directions: (E, A, R)
        angles = yaw.unsqueeze(-1) + self.rel_angles.view(1, 1, -1)
        dx = torch.cos(angles)
        dy = torch.sin(angles)

        # 1. Static intersection curbs: (E, A, R, 8) -> min over 8 boxes
        curb_dists = _ray_aabb_intersect(
            ox=x.unsqueeze(-1).unsqueeze(-1),
            oy=y.unsqueeze(-1).unsqueeze(-1),
            dx=dx.unsqueeze(-1),
            dy=dy.unsqueeze(-1),
            xmin=self.curb_xmin,
            xmax=self.curb_xmax,
            ymin=self.curb_ymin,
            ymax=self.curb_ymax,
            max_range=self.max_range,
        ).amin(dim=-1)

        if num_agents == 1:
            return curb_dists / self.max_range

        # 2. Moving neighbor vehicle OBBs: transform agent i's rays into agent j's local frame
        # Shapes broadcast to (E, A_src, A_tgt, R)
        rel_ox = x.unsqueeze(2) - x.unsqueeze(1)  # (E, A, A)
        rel_oy = y.unsqueeze(2) - y.unsqueeze(1)
        cj = torch.cos(yaw).unsqueeze(1)          # (E, 1, A)
        sj = torch.sin(yaw).unsqueeze(1)

        ox_loc = (cj * rel_ox + sj * rel_oy).unsqueeze(-1)
        oy_loc = (-sj * rel_ox + cj * rel_oy).unsqueeze(-1)

        dx_src = dx.unsqueeze(2)                  # (E, A, 1, R)
        dy_src = dy.unsqueeze(2)
        cj_r = cj.unsqueeze(-1)
        sj_r = sj.unsqueeze(-1)
        dx_loc = cj_r * dx_src + sj_r * dy_src
        dy_loc = -sj_r * dx_src + cj_r * dy_src

        hl = torch.tensor(self.half_l, device=self.device)
        hw = torch.tensor(self.half_w, device=self.device)
        car_dists = _ray_aabb_intersect(
            ox=ox_loc,
            oy=oy_loc,
            dx=dx_loc,
            dy=dy_loc,
            xmin=-hl,
            xmax=hl,
            ymin=-hw,
            ymax=hw,
            max_range=self.max_range,
        )

        # Ignore self-hits and already-finished vehicles
        eye = torch.eye(num_agents, dtype=torch.bool, device=self.device).view(1, num_agents, num_agents, 1)
        tgt_done = finished.view(num_envs, 1, num_agents, 1)
        car_dists = car_dists.masked_fill(eye | tgt_done, self.max_range)
        min_car_dist = car_dists.amin(dim=2)

        return torch.minimum(curb_dists, min_car_dist) / self.max_range