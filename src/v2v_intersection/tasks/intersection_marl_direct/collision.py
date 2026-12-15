"""Batched oriented-bounding-box clearance between vehicles (separating-axis test)."""

from __future__ import annotations

import torch

Pose = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def obb_clearance(a: Pose, b: Pose, half_length: float, half_width: float) -> torch.Tensor:
    """Return the signed clearance [m] between equally sized cars at poses a and b (broadcastable).

    Negative values mean the rectangles overlap. Positive values are the largest gap along any
    box axis, which never exceeds the true distance (so the measure errs on the safe side).
    """
    dx, dy = a[0] - b[0], a[1] - b[1]
    cos_rel = torch.abs(torch.cos(a[2] - b[2]))
    sin_rel = torch.abs(torch.sin(a[2] - b[2]))
    # Extent of both cars projected on one car's longitudinal / lateral axis
    reach_long = half_length + half_length * cos_rel + half_width * sin_rel
    reach_lat = half_width + half_length * sin_rel + half_width * cos_rel

    gaps = []
    for yaw in (a[2], b[2]):
        c, s = torch.cos(yaw), torch.sin(yaw)
        gaps.append(torch.maximum(torch.abs(c * dx + s * dy) - reach_long, torch.abs(c * dy - s * dx) - reach_lat))
    return torch.maximum(gaps[0], gaps[1])


def pairwise_obb_clearance(
    x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor, half_length: float, half_width: float
) -> torch.Tensor:
    """Return the clearance between every pair of cars; inputs (..., A), output (..., A, A)."""
    a = (x.unsqueeze(-1), y.unsqueeze(-1), yaw.unsqueeze(-1))
    b = (x.unsqueeze(-2), y.unsqueeze(-2), yaw.unsqueeze(-2))
    return obb_clearance(a, b, half_length, half_width)
