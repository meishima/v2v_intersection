"""Measure trained checkpoints and baselines on identical episodes, and compare them with a traffic light.

Examples:
    python scripts/evaluate.py --checkpoint logs/skrl/v2v_intersection_mappo/<RUN>/checkpoints/agent_<STEP>.pt
    python scripts/evaluate.py --checkpoint light:60 <CHECKPT> --output results.json
    python scripts/evaluate.py --task V2vIntersection-EightCar-Direct --checkpoint light:60 <CHECKPT> safe:<CHECKPT>

Besides checkpoint paths, --checkpoint accepts:
    light:<cycle>   fixed-time traffic light, opposite roads green together, cycle length in seconds
    split:<cycle>   fixed-time traffic light, one road green at a time
    const:<value>   constant throttle between -1 and 1
    random          reckless drivers with random throttle, to test the fail-safe
    safe:<any>      any of the above with the fail-safe switched on (8-car task only)

--fault tests everything under one or more faults, for example --fault none loss=0.3,delay=0.1 brake=8
(8-car task only, see FaultCfg in faults.py).

Counts exactly one episode per environment and seed, so short failed episodes are not over-represented.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import sys
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401
from v2v_intersection.tasks.intersection_marl_direct.eco_metrics import (
    PETROL_CAR,
    petrol_emissions_g_per_s,
    petrol_speed_change_g,
    speed_change_energy_wh,
)
from v2v_intersection.tasks.intersection_marl_direct.faults import FaultCfg
from v2v_intersection.tasks.intersection_marl_direct.shared_policy import SHARED_AGENT
from v2v_intersection.tasks.intersection_marl_direct.traffic_light import SignalPlan, TrafficLightController

WAITING_SPEED_MPS = 0.5  # slower cars count as waiting

# CO2 of electricity from the Turkish distribution grid in 2022 (Ministry of Energy and Natural Resources)
GRID_CO2_G_PER_WH = 0.474

Controller = Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]


class LearnedPolicy:
    """Deterministic (mean-action) actors rebuilt from a skrl MAPPO checkpoint."""

    def __init__(self, path: str, env):
        self.actors = {}
        checkpoint = torch.load(path, map_location=env.device, weights_only=True)
        for name in env.agent_names:
            # Cars trained with train_shared.py all run copies of one network
            saved = checkpoint.get(name) or checkpoint.get(SHARED_AGENT)
            if saved is None:
                raise SystemExit(f"{path}: contains no network for {name}")
            weights = saved["policy"]
            layers = [(weights[f"net_container.{i}.weight"], weights[f"net_container.{i}.bias"]) for i in (0, 2, 4)]
            expected = (env.cfg.observation_spaces[name], env.cfg.action_spaces[name])
            found = (layers[0][0].shape[1], layers[-1][0].shape[0])
            if found != expected:
                raise SystemExit(f"{path}: (observation, action) sizes {found} do not match the task's {expected}")
            scaler = saved["observation_preprocessor"]
            self.actors[name] = (layers, scaler["running_mean"].float(), scaler["running_variance"].float())

    def __call__(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self._act(name, obs[name]) for name in self.actors}

    def _act(self, name: str, obs: torch.Tensor) -> torch.Tensor:
        layers, mean, variance = self.actors[name]
        x = torch.clamp((obs - mean) / (variance.sqrt() + 1e-8), -5.0, 5.0)
        for i, (weight, bias) in enumerate(layers):
            x = x @ weight.T + bias
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def constant_throttle(value: float, env) -> Controller:
    actions = {n: torch.zeros((env.num_envs, env.cfg.action_spaces[n]), device=env.device) for n in env.agent_names}
    for action in actions.values():
        action[:, 0] = value
    return lambda obs: actions


def random_throttle(env, seed: int) -> Controller:
    """Reckless drivers to test the fail-safe: each car picks a new random throttle about once per second."""
    generator = torch.Generator(device=env.device).manual_seed(seed)
    throttle = torch.zeros((env.num_envs, len(env.agent_names)), device=env.device)

    def act(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        draw = torch.rand((3, *throttle.shape), generator=generator, device=env.device)
        # Twice as much throttle as brake, otherwise nobody ever arrives
        new = torch.where(draw[1] < 0.67, draw[2], -draw[2])
        throttle.copy_(torch.where(draw[0] < env.dt_ctrl, new, throttle))
        return {name: throttle[:, i : i + 1] for i, name in enumerate(env.agent_names)}

    return act


def signal_plan(source: str) -> SignalPlan | None:
    """Parse light:<cycle> or split:<cycle>; None for every other source."""
    kind, _, cycle = source.partition(":")
    if kind not in ("light", "split"):
        return None
    try:
        return SignalPlan.from_cycle(float(cycle), split=kind == "split")
    except ValueError as error:
        raise SystemExit(f"{source}: {error}") from error


def make_controller(source: str, env, seed: int) -> Controller:
    plan = signal_plan(source)
    if plan is not None:
        return TrafficLightController(env, plan, seed)
    if source.startswith("const:"):
        return constant_throttle(float(source.removeprefix("const:")), env)
    if source == "random":
        return random_throttle(env, seed)
    return LearnedPolicy(source, env)


def evaluate(env, controller: Controller, seed: int) -> dict[str, torch.Tensor]:
    """Run one episode per environment; return results per episode (E,) and per car (E, A)."""
    n_e, n_a, dt = env.num_envs, len(env.agent_names), env.dt_ctrl

    def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=env.device)

    raw = {key: zeros(n_e, dtype=torch.bool) for key in ("done", "collided", "offroad", "timeout")}
    raw["crossed"] = zeros(n_e, n_a, dtype=torch.bool)
    raw.update({key: zeros(n_e, n_a) for key in ("travel_s", "wait_s", "energy_wh", "jerk", "override_s", "lane_m")})
    raw.update({f"petrol_{key}_g": zeros(n_e, n_a) for key in (*PETROL_CAR, "co2_stop_start")})
    raw["clear_s"] = zeros(n_e)
    original = env._get_dones

    def record():
        # Runs before the environment auto-resets, so the final state is still available
        terminated, time_outs = original()
        term, out = terminated[env.agent_names[0]], time_outs[env.agent_names[0]]
        # Cars still on their way, including those that arrive in this step
        driving = (~env.finished | env.just_finished) & ~raw["done"].unsqueeze(1)
        raw["travel_s"] += dt * driving
        raw["wait_s"] += dt * (driving & (env._v_long.abs() < WAITING_SPEED_MPS))
        raw["jerk"] += dt * driving * env.step_jerk.abs()
        raw["lane_m"] = torch.maximum(raw["lane_m"], env._proj["cross_track_err"].abs() * driving)
        raw["clear_s"] += dt * driving.any(dim=1)
        if hasattr(env, "overridden"):
            raw["override_s"] += dt * (driving & env.overridden)
        # Cars leave at different speeds, so charge everyone for getting back to the speed limit
        energy = env.episode_energy_wh + speed_change_energy_wh(env._v_long, env.cfg.max_speed_mps, env.eco_cfg)
        raw["energy_wh"] = torch.where(driving & env.just_finished, energy, raw["energy_wh"])

        # The same trip with a petrol car, from the real speed change of the step like the battery energy
        accel = torch.clamp((env._v_long - env.prev_v_long) / dt, -10.0, 10.0)
        speed = 0.5 * (env.prev_v_long + env._v_long)
        rates = petrol_emissions_g_per_s(speed, accel)
        rest = petrol_speed_change_g(env._v_long, env.cfg.max_speed_mps)
        # The formulas are generous for idling, so also count a car that switches its engine off at the light
        rates["co2_stop_start"] = rates["co2"] * (speed >= WAITING_SPEED_MPS)
        rest["co2_stop_start"] = rest["co2"]
        for key, rate in rates.items():
            raw[f"petrol_{key}_g"] += driving * (dt * rate + env.just_finished * rest[key])

        new = (term | out) & ~raw["done"]
        raw["crossed"][new] = env.finished[new]
        raw["collided"][new] = env._collided[new].any(dim=1)
        raw["offroad"][new] = env._offroad[new].any(dim=1)
        raw["timeout"][new] = (out & ~term)[new]
        raw["done"] |= new
        return terminated, time_outs

    env._get_dones = record
    try:
        with torch.inference_mode():
            torch.manual_seed(seed)
            obs, _ = env.reset()
            raw["start"] = torch.cat([env.maneuver_ids, env._proj["progress_s"], env._v_long], dim=1)
            for _ in range(env.max_episode_length + 5):
                obs, *_ = env.step(controller(obs))
                if raw["done"].all():
                    break
    finally:
        env._get_dones = original

    raw["jerk"] /= raw["travel_s"].clamp(min=dt)
    raw["success"] = raw["crossed"].all(dim=1) & ~raw["collided"]
    return {key: value.cpu() for key, value in raw.items()}


def summarize(raw: dict[str, torch.Tensor]) -> dict[str, float | None]:
    success = raw["success"]

    def mean(values: torch.Tensor) -> float | None:
        # Failed episodes end early, so the averages below only cover successful ones
        return values[success].float().mean().item() if success.any() else None

    summary = {
        "episodes": int(raw["done"].sum()),
        "all_cross_rate": success.float().mean().item(),
        "car_cross_rate": raw["crossed"].float().mean().item(),
        "collision_rate": raw["collided"].float().mean().item(),
        "offroad_rate": raw["offroad"].float().mean().item(),
        "timeout_rate": raw["timeout"].float().mean().item(),
        "cars_that_stop_rate": mean(raw["wait_s"] > 0.0),
        "waiting_s_per_car": mean(raw["wait_s"]),
        "travel_s_per_car": mean(raw["travel_s"]),
        "energy_wh_per_car": mean(raw["energy_wh"]),
        "co2_g_per_car": mean(raw["energy_wh"] * GRID_CO2_G_PER_WH),
        **{f"{key}_per_car": mean(raw[key]) for key in raw if key.startswith("petrol_")},
        "mean_abs_jerk_mps3": mean(raw["jerk"]),
        "time_until_all_crossed_s": mean(raw["clear_s"]),
        "flow_cars_per_h": mean(3600.0 * raw["crossed"].shape[1] / raw["clear_s"]),
        "lane_deviation_mean_of_max_m": mean(raw["lane_m"]),
        "lane_deviation_max_m": raw["lane_m"].max().item(),
    }
    if raw["override_s"].any():
        summary["overridden_time_rate"] = (raw["override_s"].sum() / raw["travel_s"].sum()).item()
        summary["cars_overridden_rate"] = (raw["override_s"] > 0.0).float().mean().item()
    return summary


def compare(raw: dict[str, torch.Tensor], reference: dict[str, torch.Tensor], samples: int = 2000) -> dict:
    """Relative change versus the reference on the episodes both completed, with 95% bootstrap intervals."""
    if not torch.allclose(raw["start"], reference["start"], atol=1e-4):
        raise RuntimeError("The compared runs did not start from identical episodes")
    both = raw["success"] & reference["success"]
    result: dict = {"episodes": int(both.sum())}
    if not both.any():
        return result
    pick = torch.randint(result["episodes"], (samples, result["episodes"]), generator=torch.Generator().manual_seed(0))
    for key in ("wait_s", "travel_s", "energy_wh", *(key for key in raw if key.startswith("petrol_"))):
        ours, theirs = raw[key][both].mean(dim=1), reference[key][both].mean(dim=1)
        change = ours[pick].mean(dim=1) / theirs[pick].mean(dim=1) - 1.0
        low, high = torch.quantile(change, torch.tensor([0.025, 0.975])).tolist()
        result[key] = {"change": (ours.mean() / theirs.mean() - 1.0).item(), "low": low, "high": high}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="V2vIntersection-FourCar-Direct")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="checkpoint paths and/or baselines, see above")
    parser.add_argument("--num_envs", type=int, default=512, help="number of evaluated episodes per seed")
    parser.add_argument("--seed", type=int, nargs="+", default=[123], help="one or more seeds; results are pooled")
    parser.add_argument("--fault", nargs="+", default=["none"], help="faults to test, see above")
    parser.add_argument("--output", type=Path, help="optional JSON file for the results")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed[0]
    if args.device is not None:
        env_cfg.sim.device = args.device
    try:
        faults = {text: FaultCfg.parse(text) for text in args.fault}
    except ValueError as error:
        raise SystemExit(f"--fault: {error}") from error
    if not hasattr(env_cfg, "fail_safe") and any(cfg != FaultCfg() for cfg in faults.values()):
        raise SystemExit(f"--fault: {args.task} has no faults")
    plans = {source: plan for source in args.checkpoint if (plan := signal_plan(source)) is not None}
    for plan in plans.values():
        # Leave enough time for a car that misses a green phase
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, 2.0 * plan.cycle_s + 40.0)

    raw = {}
    output: dict = {"seeds": args.seed, "episodes_per_seed": args.num_envs, "results": {}, "comparisons": []}
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        for fault, source in itertools.product(args.fault, args.checkpoint):
            driver = source.removeprefix("safe:")
            if hasattr(env_cfg, "fail_safe"):
                env.unwrapped.cfg.fail_safe = driver != source
            elif driver != source:
                raise SystemExit(f"{source}: {args.task} has no fail-safe")
            runs = []
            for seed in args.seed:
                if hasattr(env.unwrapped, "set_faults"):
                    env.unwrapped.set_faults(faults[fault], seed)
                runs.append(evaluate(env.unwrapped, make_controller(driver, env.unwrapped, seed), seed))
            name = source if fault == "none" else f"{source} [{fault}]"
            raw[fault, source] = {key: torch.cat([run[key] for run in runs]) for key in runs[0]}
            output["results"][name] = summarize(raw[fault, source])
            print(f"\n{name}")
            for key, value in output["results"][name].items():
                is_rate = key.endswith("_rate")
                print(f"  {key:26s} {'n/a' if value is None else f'{value:.1%}' if is_rate else f'{value:.4g}'}")

        for (fault, source), reference in itertools.product(raw, plans):
            if source in plans:
                continue
            result = compare(raw[fault, source], raw[fault, reference])
            entry = {"source": source, "reference": reference, **({} if fault == "none" else {"fault": fault})}
            output["comparisons"].append({**entry, **result})
            title = "" if fault == "none" else f" [{fault}]"
            print(f"\n{source}{title}\n  versus {reference}, on the {result['episodes']} episodes both completed")
            for key in (k for k in result if k != "episodes"):
                c = result[key]
                print(f"  {key:26s} {c['change']:+.1%} (95% interval {c['low']:+.1%} to {c['high']:+.1%})")
        if args.output:
            args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
