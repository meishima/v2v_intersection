"""Isaac Lab ArticulationCfg & static scene configs for the V2V intersection."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg

from .build_assets import CHASSIS_Z

ASSET_DATA_DIR = Path(__file__).resolve().parent / "data"
ACKERMANN_CAR_USD = str(ASSET_DATA_DIR / "ackermann_car.usda")
INTERSECTION_4WAY_USD = str(ASSET_DATA_DIR / "intersection_4way.usda")
INTERSECTION_4WAY_LONG_USD = str(ASSET_DATA_DIR / "intersection_4way_long.usda")


def make_ackermann_car_cfg(
    prim_path: str, init_pos: tuple[float, float, float] = (0.0, 0.0, CHASSIS_Z)
) -> ArticulationCfg:
    """Create a GPU-native articulated Ackermann EV config."""
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=ACKERMANN_CAR_USD),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=init_pos,
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            # Front steering knuckles: stiff position servo
            "steering": ImplicitActuatorCfg(
                joint_names_expr=["steer_.*_joint"],
                stiffness=1500.0,
                damping=120.0,
                joint_effort_limit=400.0,
                joint_velocity_limit=6.0,
            ),
            # 4 driven wheels: smooth velocity servo (effort comes from tire friction)
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["wheel_.*_joint"],
                stiffness=0.0,
                damping=250.0,
                joint_effort_limit=800.0,
                joint_velocity_limit=80.0,
            ),
        },
    )


def make_intersection_visual_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Intersection", usd_path: str = INTERSECTION_4WAY_USD
) -> AssetBaseCfg:
    return AssetBaseCfg(prim_path=prim_path, spawn=sim_utils.UsdFileCfg(usd_path=usd_path))
