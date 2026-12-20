# V2V-MARL: unsignalized intersection

Multi-agent reinforcement learning (MAPPO) for autonomous cars that cross a 4-way intersection without traffic
lights, sharing state over V2V. Built on Isaac Lab; the default physics backend is Newton (MuJoCo Warp).

## Tasks

| Task | Cars | Policy controls | Observation |
|---|---|---|---|
| `V2vIntersection-Single-Direct` | 1 | throttle and steering | 66 |
| `V2vIntersection-FourCar-Direct` | 4, one per approach | throttle | 81 |
| `V2vIntersection-EightCar-Direct` | 8, two per approach, arriving at 40 to 50 km/h | throttle | 145 |

`V2vIntersection-Balance-Marl-Cartpole-Direct` is the Isaac Lab template example, kept as an installation check.

In the 4-car task a Stanley controller steers, and a limiter caps speed before turns (`corner_lat_accel` in
`env_cfg.py`). The policy learns when to go and when to yield. Each car observes its own state, 16 LiDAR rays and up to
four neighbors: position, velocity, heading, distance to the intersection and intended maneuver. It also sees the crash
risk predicted over the next 4 s if it brakes, holds speed or accelerates (`_update_predicted_risk` in `env.py`).

### Eight cars

The first car on each road starts 140 to 160 m before the stop line, the second one 20 to 35 m behind it. 60% of the
cars drive straight, 20% turn right and 20% turn left. The task differs from the 4-car task in three ways:

- **One shared network.** Every car runs its own copy of the same network on its own observation, 10 times per second.
  A car sees the others in a fixed order (same road, from the right, oncoming, from the left), so all roads look alike.
- **Crossing order.** For every other car, the observation holds the distance to their shared conflict zone and the
  predicted time between one car leaving it and the other arriving (`_update_time_gaps` in `env_8car.py`).
- **Safety rules.** `fail_safe.py` can override the throttle at the last moment: give way at a conflict zone, keep a safe
  distance, do not stop inside the intersection, and do not wait without a reason. They are off by default
  (`env.fail_safe=True` turns them on). For late or missing messages see [Faults](#faults-and-fail-safe-limits). They
  assume that received messages are correct, and they are not a guarantee: drivers that
  always use full throttle still crashed in about 1 of 2000 test episodes.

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

# Success, collisions, waiting time, travel time and energy
uv run python scripts/evaluate.py --checkpoint logs/skrl/v2v_intersection_mappo/<RUN>/checkpoints/agent_<STEP>.pt
```

The 8-car task has its own training script, because `isaaclab train` cannot share one network between cars. The second
command continues a finished run with more weight on energy and with the safety rules in half of the environments:

```bash
uv run python scripts/train_shared.py --num_envs 512 --max_iterations 600
uv run python scripts/train_shared.py --num_envs 512 --max_iterations 600 --checkpoint <CHECKPOINT> --noise 0.12 \
    env.fail_safe=True env.fail_safe_share=0.5 env.rew_energy=-0.6 env.rew_time=-0.1 \
    agent.agent.learning_rate_scheduler_kwargs.kl_threshold=0.005
```

`best_agent.pt` is the checkpoint with the highest reward, which is not always the one with the fewest crashes. Compare a
few checkpoints of a run, then confirm the chosen one with a different `--seed`.

## Watch it

```bash
uv run python scripts/play.py --checkpoint safe:<CHECKPOINT>
```

This opens a 3D window and plays one run after another in real time until the window is closed. Cars turn orange while a
safety rule corrects their speed, and green once they have crossed. `--checkpoint` also accepts the baselines below, and
`--speed 2` plays twice as fast.

To film two drivers side by side on the same episode, or to write the interactive telemetry page `results/dashboard.html`
(opens in any browser, works offline, Turkish and English):

```bash
uv run python scripts/record_video.py --checkpoint safe:models/eight_car.pt light:60 --output results/ai_and_light.mp4
uv run python scripts/dashboard.py --checkpoint safe:models/eight_car.pt light:60
```

## Trained models

`models/` holds the driving networks of the best models: `eight_car` (one network for all cars) and `four_car` (one per
car). The `.pt` files work as `<CHECKPOINT>` in all scripts except training. The `.onnx` files run without PyTorch: they
map the observations, shape (cars, inputs), to the throttle in [-1, 1]. Steering, the safety rules and the calculation
of the observation are not part of them. `scripts/export_model.py` creates both from a training checkpoint.

## Compare with a traffic light

```bash
uv run python scripts/evaluate.py --seed 2001 2002 --checkpoint light:40 light:60 split:80 <CHECKPOINT> --output results.json
```

`light:<cycle>` is a fixed-time traffic light that serves opposite roads together, `split:<cycle>` serves one road at a
time; the cycle length is in seconds. Both use 3 s of yellow and 2 s of red for everyone between phases. All controllers
get identical episodes, and the comparison only uses episodes that both sides completed. Each seed adds 512 episodes
(`--num_envs`), and all seeds are pooled. `results/traffic_light_benchmark.json` holds the results of the best 4-car model.

For the 8-car task, add `--task V2vIntersection-EightCar-Direct`. There, `safe:<CHECKPOINT>` evaluates a checkpoint with
the safety rules switched on, and `safe:random` tests the rules with reckless drivers. `results/eight_car_benchmark.json`
holds the results of the best 8-car model. [`results/benchmark_raporu.md`](results/benchmark_raporu.md) is the benchmark
report in Turkish, with charts; `scripts/benchmark_report.py` writes it from the result files.

- **Drivers at the light** follow the Intelligent Driver Model with the default acceleration and braking of the SUMO
  traffic simulator (2.6 and 4.5 m/s²). They do not accelerate toward a red light, and left-turners wait for a gap in
  oncoming traffic. Physics, steering and corner speeds are the same as for the learned policy.
- **Waiting** is time spent below 0.5 m/s.
- **Energy** is net battery energy up to the goal, plus the energy to get back to 50 km/h. Without that addition, a car
  that leaves slowly would look more efficient than it is.
- **CO2** assumes electric cars charged from the Turkish distribution grid: 0.474 kg per kWh in 2022 (Ministry of Energy
  and Natural Resources, form ETKB-EVÇED-FRM-042). It is proportional to the energy, so it saves the same share.
- **Petrol cars** (`petrol_*`): CO2, fuel, NOx and exhaust particles of the same trip with a Euro 4 petrol car, from the
  functions that the SUMO traffic simulator fitted to HBEFA 3.1 (class `PC_G_EU4`). They give about 2.6 g of CO2 per
  second for a standing car, which is high and favors the learned policy. `petrol_co2_stop_start_g` is the cautious
  number: the engine switches off while the car stands.
- **Flow** is the number of cars divided by the time until the last one has crossed, including the drive to the
  intersection. It compares drivers on the same task and is not the capacity of the intersection.
- **Lane deviation** is the largest distance of a car's center from its route. Up to 0.85 m the car stays in its lane.
- **Limits of the 4-car comparison:** one car per road, so there are no queues, and cars start 28 to 38 m before the stop
  line at 4.5 to 8 m/s. Most of the energy is then spent on speeding up, which no controller can avoid.
- **In the 8-car comparison** cars also follow the car in front, and left-turners that have passed the stop line wait in
  front of the oncoming lane.

### Repeated training

The 8-car training was repeated twice from scratch with new random seeds (43 and 44). The last checkpoint of each run was
evaluated, as decided beforehand, on the same 1,024 episodes (seeds 4001 and 4002):

| Training | Episodes with a crash, AI alone | Crashes, AI + rules | Waiting, AI + rules | Energy vs `light:40` | Energy vs `light:60` |
|---|---|---|---|---|---|
| original | 2.1% | 0 | 0.0 s | -20.0% | -20.4% |
| seed 43 | 0.6% | 0 | 0.0 s | -21.1% | -21.5% |
| seed 44 | 1.8% (and 0.4% unfinished) | 0 | 0.0 s | -20.0% | -20.4% |

Energy is with the rules. On average the three save 20.4% against `light:40`, with a standard deviation of 0.7 percentage
points. Two of them are right at 20% (19.98% before rounding, 95% interval about 19.6 to 20.3%), so the saving is about 20%,
not clearly more. The repeats differ from the original in one setting besides the seed: in stage two, the safety rules
kept a stop buffer of 1.0 m instead of 0.5 m. Full numbers: `results/eight_car_repeats.json`.

### Check in PhysX

The model was trained in Newton. The same 1,024 episodes, driven in PhysX without retraining:

| Engine | Driver | Episodes with a crash | Waiting | Energy | Energy vs `light:40` |
|---|---|---|---|---|---|
| Newton | AI + rules | 0 | 0.0 s | 33.5 Wh | -20.0% |
| PhysX | AI + rules | 0 | 0.0 s | 33.3 Wh | -20.2% |
| Newton | AI alone | 2.1% | 0.0 s | 32.9 Wh | -21.4% |
| PhysX | AI alone | 2.2% | 0.0 s | 32.7 Wh | -21.7% |

To repeat it, install `ovphysx` (NVIDIA asks you to accept its license) and add
`physics=ovphysx env.scene.intersection=null` to the command. PhysX cannot copy the road overlay, which is only a
picture. It also needs the motor drives in `ackermann_car.usda`: without them it ignores steering and wheel targets.
The fault tests were done in Newton only. Full numbers: `results/physx_check.json`.

### Training settings

`scripts/settings_study.sh` repeats stage one of the 8-car training with one setting changed at a time. The last checkpoint
of each run was evaluated on the same 1,024 episodes (seeds 4001 and 4002). Energy is with the rules, against `light:40`;
it is lower than that of the final model, which had a second stage with more weight on energy.

| Training | Episodes with a crash, AI alone | Crashes, AI + rules | Energy |
|---|---|---|---|
| normal settings, seeds 42 / 43 / 44 | 2.1 / 10.7 / 6.7% | 0 | -16.9 / -15.0 / -12.6% |
| layers of 128 instead of 256 | 1.8% | 0 | -16.1% |
| KL threshold 0.02 instead of 0.01 | 6.3% | 0 | -13.3% |
| 128 environments instead of 512 | 20.5% | 0 | -11.4% |
| discount factor 0.99 instead of 0.995 | 4.6% | 0 | -9.6% |
| no time gap reward | 33.4% | 0 | +1.1% |

No change is clearly better than the normal settings, so they stay. The time gap reward is needed. The run with 128
environments saw a quarter of the experience. Each change was trained only once (seed 42), so this is a limited
comparison, not a full hyperparameter optimization. Full numbers: `results/settings_study.json`.

The first run with discount factor 0.99 was ruined by a learning step that produced NaN; the table shows a repeat. The
cause is unknown. `train_shared.py` now skips such steps (`skip_invalid_steps`) and stops if they keep coming.

## Faults and fail-safe limits

`--fault` repeats an evaluation of the 8-car task under faults (`FaultCfg` in `faults.py`); a comma combines them:

```bash
uv run python scripts/evaluate.py --task V2vIntersection-EightCar-Direct --seed 6001 6002 \
    --checkpoint safe:<CHECKPOINT> --fault none loss=0.7 delay=0.5 outage=4 gps=2 silent lidar brake=8 loss=0.3,delay=0.1,brake=8
```

With faults, every car has its own picture of the traffic, built from the messages it received. The system answers
faults in four ways, with switches in `env_cfg.py`:

- `v2v_predict`: other cars are moved forward along their routes by the age of their last message.
- `v2v_silence_rules`: an agreed order for cars that have not been heard for 1.5 s. A car that learns from the others
  that it is not heard gives way to them, and a car that hears nobody gives way to everybody. The car behind a silent car
  measures the distance with its LiDAR.
- `lidar_measures_gap` and `v2v_accuracy_margin`: with inexact positions, the LiDAR measures the distance to the car in
  front, and the safety rules keep the known position error as additional distance.
- `lidar_backup`: a LiDAR that sees no road edge is broken; the expected view from map and V2V data replaces it.

Best 8-car model with safety rules, 1024 new episodes per row (`results/eight_car_faults.json`). "Before" means without
these answers.

| Fault | Crashes before | Crashes now | Not finished before | Not finished now |
|---|---|---|---|---|
| none | 0% | 0% | 0% | 0% |
| 70% of the messages lost | 0.2% | 0% | 0% | 0% |
| 80% lost | 1.9% | 0% | 0% | 0% |
| 90% lost | 7.9% | **1.8%** | 0% | **18%** |
| messages 0.2 s late | 1.4% | 0% | 0% | 0% |
| messages 0.5 s late | 13.9% | 0% | 0% | 0% |
| no messages at all for 4 s | 4.7% | 0% | 0% | 0% |
| no messages at all for 8 s | 28.3% | **0.4%** | 0% | 0% |
| radio of one car stops sending | 1.6% | 0% | 1.6% | 0% |
| LiDAR of all cars dead | 0% | 0% | 10.5% | 0% |
| silent radio and dead LiDARs | 10.7% | **6.2%** | 21.5% | **50%** |
| position errors of 1 m | 0.2% | 0% | 0% | 0% |
| position errors of 2 m | 1.8% | **0.5%** | 0% | 0% |
| position errors of 3 m | 8.7% | **2.1%** | 0% | **0.3%** |
| one car brakes to a stop at 6.5 m/s² | 0% | 0% | 0% | 0% |
| the same, 30% lost, 0.1 s late | 0% | **0.2%** | 0% | 0% |

Without the safety rules, the sudden braking ends in a crash in 36% of the episodes; at the 60 s traffic light it is 0.6%.

Limits:

- 0 crashes in 1024 episodes means a rate below about 0.3% (95% confidence), not zero.
- The system needs some radio contact: it copes with 80% lost messages, but not with 90%.
- A silent car is only safe while the LiDAR of the car behind it works.
- `brake=8` asks for 8 m/s², but the simulated car only reaches 6.5. It stands for 2 s and then drives on.
- Position errors (`gps=2`) are the standard deviation in x and y. They change slowly and differ for every car, which is
  the hard case: errors that all cars share would cancel out. They affect planning only; steering still follows the lane
  exactly. Up to 1 m there were no crashes.
- Not tested: false messages, faulty steering or brakes, two silent cars and wet roads. Speeds in messages are exact,
  and the LiDAR failure is always total.

`logs/` is ignored by git, so back up important checkpoints separately.

Four-car checkpoints with 66 inputs (6 December 2026) or 78 inputs (run `2026-12-15_19-11-51`) do not load in the current
task; check out the matching commit to use them.

## Layout

- `src/v2v_intersection/assets`: car and intersection USD files, and the script that generates them
- `src/v2v_intersection/tasks/intersection_marl_direct`
  - `env.py`, `env_cfg.py`: environment, rewards and settings
  - `env_8car.py`, `fail_safe.py`, `shared_policy.py`: 8-car task, its safety rules, and training with one shared network
  - `faults.py`: simulated radio link, position errors, dead sensors and sudden braking, and the rules for silent cars
  - `road_network.py`: routes and conflict zones; `collision.py`: car-to-car clearance; `lidar.py`: ray casting
  - `traffic_light.py`: traffic light and rule-based drivers for the comparison
  - `eco_metrics.py`: EV battery power (VT-CPEM), petrol car emissions (HBEFA 3.1) and vehicle specific power
  - `agents/skrl_mappo_cfg.yaml`, `agents/skrl_mappo_shared_cfg.yaml`: MAPPO hyperparameters for 1 and 4 cars, for 8 cars
- `scripts/evaluate.py`: evaluation; `scripts/play.py`: 3D window; `scripts/record_video.py`: video;
  `scripts/dashboard.py`: telemetry page; `scripts/export_model.py`: `.onnx` export; `scripts/train_shared.py`: training for the 8-car task;
  `scripts/benchmark_report.py`: benchmark report; `scripts/settings_study.sh`: comparison of training settings;
  `scripts/test_ackermann_controller.py`: steering check;
  `scripts/transfer_stage1_to_4car.py`: initialize 4-car actors from the single-car model

## Checks

```bash
uv run pytest
uv run ruff check src scripts tests
```
