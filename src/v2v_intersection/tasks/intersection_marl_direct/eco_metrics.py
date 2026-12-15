"""Physics-based eco-driving metrics (VT-CPEM EV energy & EPA MOVES VSP)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EcoModelCfg:
    mass_kg: float = 1400.0
    gravity: float = 9.81
    # Rolling resistance (Fiori et al., 2016)
    cr: float = 1.75
    c1: float = 0.0328
    c2: float = 4.575
    # Aerodynamic drag
    air_density: float = 1.2256
    frontal_area_m2: float = 2.33
    drag_coeff: float = 0.28
    # Driveline / motor / battery efficiencies & auxiliary load
    eta_driveline: float = 0.92
    eta_motor: float = 0.91
    eta_battery: float = 0.90
    regen_alpha: float = 0.0411
    aux_power_w: float = 700.0


def compute_vt_cpem_power_kw(
    speed_mps: torch.Tensor,
    accel_mps2: torch.Tensor,
    cfg: EcoModelCfg = EcoModelCfg(),
) -> torch.Tensor:
    """Compute instantaneous EV battery power [kW] using VT-CPEM.

    Positive values draw energy from the battery; negative values regenerate.
    """
    v = torch.clamp(speed_mps, min=0.0)
    a = accel_mps2

    f_inertia = cfg.mass_kg * a
    f_roll = cfg.mass_kg * cfg.gravity * (cfg.cr / 1000.0) * (cfg.c1 * v + cfg.c2)
    f_aero = 0.5 * cfg.air_density * cfg.frontal_area_m2 * cfg.drag_coeff * (v * v)

    p_wheels_w = (f_inertia + f_roll + f_aero) * v
    eta_total = cfg.eta_driveline * cfg.eta_motor * cfg.eta_battery

    # Regenerative braking efficiency drops sharply at tiny decelerations
    abs_a = torch.clamp(torch.abs(a), min=1e-3)
    eta_regen = torch.exp(-cfg.regen_alpha / abs_a)

    p_batt_pos = p_wheels_w / eta_total + cfg.aux_power_w
    p_batt_neg = p_wheels_w * eta_total * eta_regen + cfg.aux_power_w
    p_batt_w = torch.where(p_wheels_w >= 0.0, p_batt_pos, p_batt_neg)
    return p_batt_w * 1e-3  # [kW]


def speed_change_energy_wh(
    from_mps: torch.Tensor, to_mps: float, cfg: EcoModelCfg = EcoModelCfg()
) -> torch.Tensor:
    """Battery energy [Wh] needed to speed up, counting only the kinetic energy and drivetrain losses."""
    eta_total = cfg.eta_driveline * cfg.eta_motor * cfg.eta_battery
    return 0.5 * cfg.mass_kg * (to_mps**2 - from_mps**2) / eta_total / 3600.0


def compute_vsp_kw_per_ton(speed_mps: torch.Tensor, accel_mps2: torch.Tensor) -> torch.Tensor:
    """Compute EPA MOVES Vehicle Specific Power [kW/ton] for ICE emissions benchmarking."""
    v = torch.clamp(speed_mps, min=0.0)
    # Standard light-duty road-load coefficients (Jimenez-Palacios / MOVES)
    a_c, b_c, c_c, m_ton = 0.1565, 2.002e-3, 4.926e-4, 1.479
    return (a_c * v + b_c * (v * v) + c_c * (v * v * v) + m_ton * v * accel_mps2) / m_ton
