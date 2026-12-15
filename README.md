# V2V-MARL: unsignalized intersection

Multi-agent reinforcement learning (MAPPO) for autonomous cars that cross a 4-way intersection without traffic
lights, sharing state over V2V. Built on Isaac Lab; the default physics backend is Newton (MuJoCo Warp).

## Tasks

| Task | Cars | Policy controls | Observation |
|---|---|---|---|
| `V2vIntersection-Single-Direct` | 1 | throttle and steering | 66 |
| `V2vIntersection-FourCar-Direct` | 4, one per approach | throttle | 81 |

`V2vIntersection-Balance-Marl-Cartpole-Direct` is the Isaac Lab template example, kept as an installation check.

In the 4-car task a Stanley controller steers, and a limiter caps speed before turns (`corner_lat_accel` in
`env_cfg.py`). The policy learns when to go and when to yield. Each car observes its own state, 16 LiDAR rays and up to
four neighbors: position, velocity, heading, distance to the intersection and intended maneuver. It also sees the crash
risk predicted over the next 4 s if it brakes, holds speed or accelerates (`_update_predicted_risk` in `env.py`).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and an Isaac Lab checkout at `../../IsaacLab` relative to this folder (see
`[tool.uv.sources]` in `pyproject.toml`).

```bash
uv sync
```

## Train and evaluate

```bash
# 512 environments use about 5 GB of GPU memory
uv run isaaclab train --rl_library skrl --algorithm MAPPO \
    --task V2vIntersection-FourCar-Direct --num_envs 512 --max_iterations 600

# Curves: see Episode/all_cross_rate and Episode/collision_rate
uv run tensorboard --logdir logs/skrl

# Success, collision and energy numbers; const:<throttle> adds a constant-throttle baseline
uv run python scripts/evaluate.py --checkpoint logs/skrl/v2v_intersection_mappo/<RUN>/checkpoints/best_agent.pt const:1.0
```

`logs/` is ignored by git, so back up important checkpoints separately.

Four-car checkpoints with 66 inputs (6 December 2026) or 78 inputs (run `2026-12-15_19-11-51`) do not load in the current
task; check out the matching commit to use them.

## Layout

- `src/v2v_intersection/assets`: car and intersection USD files, and the script that generates them
- `src/v2v_intersection/tasks/intersection_marl_direct`
  - `env.py`, `env_cfg.py`: environment, rewards and settings
  - `road_network.py`: routes; `collision.py`: car-to-car clearance; `lidar.py`: ray casting
  - `eco_metrics.py`: EV battery power (VT-CPEM) and vehicle specific power
  - `agents/skrl_mappo_cfg.yaml`: MAPPO hyperparameters
- `scripts/evaluate.py`: evaluation; `scripts/test_ackermann_controller.py`: steering check;
  `scripts/transfer_stage1_to_4car.py`: initialize 4-car actors from the single-car model

## Checks

```bash
uv run pytest
uv run ruff check src scripts tests
```
