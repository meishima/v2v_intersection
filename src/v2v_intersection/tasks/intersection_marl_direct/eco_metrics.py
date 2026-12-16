"""Eco-driving metrics: battery energy (VT-CPEM), petrol car emissions (HBEFA 3.1) and specific power (VSP)."""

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


# Petrol car of class Euro 4, the default of the SUMO traffic simulator, which fitted these functions to HBEFA 3.1
# (class PC_G_EU4 in HelpersHBEFA3.cpp, SUMO 1.20). Per hour: c0 + c1 * a * v + c2 * v + c3 * v^2, in g.
PETROL_CAR = {
    "co2": (9449.0, 938.4, -467.1, 28.26),
    "fuel": (3014.0, 299.3, -149.0, 9.014),
    "nox": (4.336, 0.4428, -0.3204, 0.01371),
    "pm": (0.2375, 0.0245, -0.03251, 0.001325),
}


def petrol_emissions_g_per_s(speed_mps: torch.Tensor, accel_mps2: torch.Tensor) -> dict[str, torch.Tensor]:
    """Emissions and fuel use [g/s] of a petrol car, including idling. A car that rolls in gear burns no fuel."""
    v = torch.clamp(speed_mps, min=0.0)
    # SUMO's coasting deceleration for its default car (1500 kg, 1.8 m x 1.5 m), interpolated below 10 km/h
    low = 10.0 / 3.6
    coasting = (-0.01298 * v.clamp(min=low) - 0.1079) * (v / low).clamp(max=1.0)
    burns = (v <= 0.5) | (accel_mps2 >= coasting)
    return {
        name: torch.clamp(c0 + c1 * accel_mps2 * v + c2 * v + c3 * v * v, min=0.0) * burns / 3600.0
        for name, (c0, c1, c2, c3) in PETROL_CAR.items()
    }


def petrol_speed_change_g(from_mps: torch.Tensor, to_mps: float) -> dict[str, torch.Tensor]:
    """Extra emissions [g] for speeding up, counting only the part that depends on the acceleration."""
    return {name: 0.5 * c1 * (to_mps**2 - from_mps**2) / 3600.0 for name, (_, c1, _, _) in PETROL_CAR.items()}


def compute_vsp_kw_per_ton(speed_mps: torch.Tensor, accel_mps2: torch.Tensor) -> torch.Tensor:
    """Compute EPA MOVES Vehicle Specific Power [kW/ton] for ICE emissions benchmarking."""
    v = torch.clamp(speed_mps, min=0.0)
    # Standard light-duty road-load coefficients (Jimenez-Palacios / MOVES)
    a_c, b_c, c_c, m_ton = 0.1565, 2.002e-3, 4.926e-4, 1.479
    return (a_c * v + b_c * (v * v) + c_c * (v * v * v) + m_ton * v * accel_mps2) / m_ton
