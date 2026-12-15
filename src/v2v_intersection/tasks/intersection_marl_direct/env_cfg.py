"""Configurations for V2V-MARL Unsignalized Intersection environments."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab_tasks.utils import PresetCfg

from v2v_intersection.assets.ackermann_car_cfg import (
    make_ackermann_car_cfg,
    make_intersection_visual_cfg,
)
from v2v_intersection.assets.build_assets import (
    CHASSIS_LENGTH,
    CHASSIS_WIDTH,
    CHASSIS_Z,
    TRACK_WIDTH,
    WHEEL_RADIUS,
    WHEELBASE,
)


def _make_physics_preset(nconmax: int, njmax: int) -> PresetCfg:
    @configclass
    class _PhysicsCfg(PresetCfg):
        isaacsim_physx: PhysxCfg = PhysxCfg()
        ovphysx: OvPhysxCfg = OvPhysxCfg()
        physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
        newton_mjwarp: NewtonCfg = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=njmax,
                nconmax=nconmax,
                cone="pyramidal",
                impratio=1,
                integrator="implicitfast",
            ),
            num_substeps=1,
            debug_mode=False,
            use_cuda_graph=True,
        )
        default: NewtonCfg = newton_mjwarp

    return _PhysicsCfg()


@configclass
class IntersectionBaseSceneCfg(InteractiveSceneCfg):
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.1,
                dynamic_friction=0.95,
                restitution=0.0,
            )
        ),
    )
    intersection: AssetBaseCfg = make_intersection_visual_cfg()
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
    )


@configclass
class Intersection1CarSceneCfg(IntersectionBaseSceneCfg):
    car_0: ArticulationCfg = make_ackermann_car_cfg("{ENV_REGEX_NS}/Car_0", (1.75, -45.0, CHASSIS_Z))


@configclass
class Intersection4CarSceneCfg(IntersectionBaseSceneCfg):
    car_0: ArticulationCfg = make_ackermann_car_cfg("{ENV_REGEX_NS}/Car_0", (1.75, -45.0, CHASSIS_Z))
    car_1: ArticulationCfg = make_ackermann_car_cfg("{ENV_REGEX_NS}/Car_1", (45.0, 1.75, CHASSIS_Z))
    car_2: ArticulationCfg = make_ackermann_car_cfg("{ENV_REGEX_NS}/Car_2", (-1.75, 45.0, CHASSIS_Z))
    car_3: ArticulationCfg = make_ackermann_car_cfg("{ENV_REGEX_NS}/Car_3", (-45.0, -1.75, CHASSIS_Z))


# Fixed observation dimension (curriculum-compatible across 1, 2, 4, and 8 cars):
# 15 ego (incl. 3 lookahead curvatures) + 3 maneuver + 16 LiDAR + 4 V2V * 8 = 66
NUM_LIDAR_RAYS = 16
K_NEIGHBORS = 4
SINGLE_AGENT_OBS_DIM = 15 + 3 + NUM_LIDAR_RAYS + K_NEIGHBORS * 8  # 66
V2V_INTENT_DIM = K_NEIGHBORS * 3
MULTI_AGENT_OBS_DIM = SINGLE_AGENT_OBS_DIM + V2V_INTENT_DIM + 3  # 81 (last 3: predicted crash risk)
PER_CAR_GLOBAL_STATE_DIM = 13


@configclass
class IntersectionMarlEnvCfg(DirectMARLEnvCfg):
    """Base configuration for unsignalized intersection MARL."""

    # Simulation timing: 100 Hz physics, 20 Hz control (dt_ctrl = 0.05 s)
    decimation: int = 5
    episode_length_s: float = 25.0

    # Vehicle geometry & limits
    wheelbase: float = WHEELBASE
    track_width: float = TRACK_WIDTH
    wheel_radius: float = WHEEL_RADIUS
    chassis_z: float = CHASSIS_Z
    max_steer_rad: float = math.radians(32.0)
    max_speed_mps: float = 13.89      # 50 km/h urban limit
    max_accel_mps2: float = 3.0
    max_decel_mps2: float = 5.0

    # V2V & safety parameters
    k_neighbors: int = K_NEIGHBORS
    v2v_range_m: float = 60.0
    car_half_length: float = 0.5 * CHASSIS_LENGTH
    car_half_width: float = 0.5 * CHASSIS_WIDTH
    collision_margin_m: float = 0.05       # a smaller gap counts as a crash, checked at every physics step
    # Crash prediction along planned routes (multi-car tasks only)
    predict_steps: int = 16                # 16 * 0.25 s = 4 s horizon
    predict_dt_s: float = 0.25
    predict_accels: tuple[float, ...] = (-4.0, 0.0, 3.0)  # ego options; must contain 0.0
    observe_predicted_risk: bool = False   # adds one input per option
    v2v_share_intent: bool = False         # broadcast each neighbor's maneuver (adds K_NEIGHBORS * 3 inputs)
    safe_clearance_m: float = 1.5
    max_cross_track_err: float = 3.8
    goal_tolerance_m: float = 2.0

    # Stage 1: 12–28 m before stop line -> reaches turns quickly with full braking margin
    spawn_offset_range: tuple[float, float] = (10.0, 26.0)
    init_speed_range: tuple[float, float] = (4.5, 8.0)
    num_lidar_rays: int = NUM_LIDAR_RAYS
    lidar_max_range_m: float = 40.0

    # Multi-objective eco-driving reward scales (positive dense baseline prevents suicide)
    max_comfort_lat_accel: float = 5.5     # [m/s^2]
    rew_progress: float = 1.5
    rew_lane_track: float = 0.35           # Speed-gated centerline + heading bonus
    rew_goal_bonus: float = 40.0
    rew_team_finish_bonus: float = 20.0    # Shared bonus when all cars clear the intersection
    rew_cte_penalty: float = -0.10
    rew_heading_penalty: float = -0.10
    rew_lat_accel_penalty: float = -0.06
    rew_energy_penalty: float = -0.002     # VT-CPEM kW draw
    rew_jerk_penalty: float = -0.005       # Command jerk
    rew_steer_rate_penalty: float = -0.03
    rew_time_penalty: float = 0.0
    rew_stall_penalty: float = -0.10       # Only when stopped & clear of other cars
    rew_near_miss_penalty: float = -1.5
    rew_predicted_risk_penalty: float = 0.0
    rew_collision_penalty: float = -60.0
    rew_offroad_penalty: float = -15.0
    use_stanley_steering: bool = False

    # Corner speed limiter, active only together with Stanley steering
    corner_lat_accel: float = 4.5          # [m/s^2] -> 4.9 m/s right, 6.3 m/s left
    corner_brake_decel: float = 3.0        # [m/s^2]
    corner_brake_margin_m: float = 1.0

    # Default (1-car İP2 setup)
    possible_agents: list[str] = ["car_0"]
    action_spaces: dict[str, int] = {"car_0": 2}
    observation_spaces: dict[str, int] = {"car_0": SINGLE_AGENT_OBS_DIM}
    state_space: int = 1 * PER_CAR_GLOBAL_STATE_DIM

    sim: SimulationCfg = SimulationCfg(
        dt=0.01,
        render_interval=decimation,
        physics=_make_physics_preset(nconmax=32, njmax=128),
    )
    scene: InteractiveSceneCfg = Intersection1CarSceneCfg(num_envs=64, env_spacing=110.0)


@configclass
class Intersection4CarEnvCfg(IntersectionMarlEnvCfg):
    """4-vehicle unsignalized intersection (one car per approach)."""

    possible_agents: list[str] = ["car_0", "car_1", "car_2", "car_3"]
    use_stanley_steering: bool = True
    v2v_share_intent: bool = True
    observe_predicted_risk: bool = True
    rew_predicted_risk_penalty: float = -1.0
    action_spaces: dict[str, int] = {f"car_{i}": 1 for i in range(4)}
    observation_spaces: dict[str, int] = {f"car_{i}": MULTI_AGENT_OBS_DIM for i in range(4)}
    state_space: int = 4 * PER_CAR_GLOBAL_STATE_DIM

    spawn_offset_range: tuple[float, float] = (0.0, 10.0)
    safe_clearance_m: float = 1.2
    rew_offroad_penalty: float = -35.0
    rew_steer_rate_penalty: float = 0.0

    sim: SimulationCfg = SimulationCfg(
        dt=0.01,
        render_interval=5,
        physics=_make_physics_preset(nconmax=96, njmax=384),
    )
    scene: InteractiveSceneCfg = Intersection4CarSceneCfg(num_envs=512, env_spacing=110.0)