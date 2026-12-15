"""Batched oriented-bounding-box clearance between vehicles (separating-axis test)."""

from __future__ import annotations

import torch


def pairwise_obb_clearance(
    x: torch.Tensor,
    y: torch.Tensor,
    yaw: torch.Tensor,
    half_length: float,
    half_width: float,
) -> torch.Tensor:
    """Return the signed clearance [m] between every pair of equally sized cars, shape (E, A, A).

    Negative values mean the rectangles overlap. Positive values are the largest gap along any
    box axis, which never exceeds the true distance (so the measure errs on the safe side).
    """
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx = x.unsqueeze(2) - x.unsqueeze(1)
    dy = y.unsqueeze(2) - y.unsqueeze(1)
    cos_rel = torch.abs(torch.cos(yaw.unsqueeze(2) - yaw.unsqueeze(1)))
    sin_rel = torch.abs(torch.sin(yaw.unsqueeze(2) - yaw.unsqueeze(1)))

    # Extent of the other car projected on this car's longitudinal / lateral axis
    reach_long = half_length + half_length * cos_rel + half_width * sin_rel
    reach_lat = half_width + half_length * sin_rel + half_width * cos_rel

    c_i, s_i = c.unsqueeze(2), s.unsqueeze(2)
    gap_long = torch.abs(c_i * dx + s_i * dy) - reach_long
    gap_lat = torch.abs(-s_i * dx + c_i * dy) - reach_lat
    gap = torch.maximum(gap_long, gap_lat)
    # The other car's two axes are the transposed entries
    return torch.maximum(gap, gap.transpose(1, 2))
