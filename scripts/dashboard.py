"""Record the telemetry of one episode per driver and write it into an interactive page that works offline.

Example:
    python scripts/dashboard.py --checkpoint safe:models/eight_car.pt light:60 --output results/dashboard.html

--checkpoint accepts the same drivers as scripts/evaluate.py. The first two are shown side by side and start from
identical positions and speeds. The benchmark and fault tables come from the files in results/.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
from evaluate import make_controller, signal_plan

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401
from v2v_intersection.tasks.intersection_marl_direct.eco_metrics import speed_change_energy_wh

ROOT = Path(__file__).resolve().parent.parent


def record(env, source: str, seed: int) -> dict:
    """Drive one episode and return its telemetry, one entry per decision and car."""
    driver = source.removeprefix("safe:")
    env.cfg.fail_safe = driver != source
    controller = make_controller(driver, env, seed)
    plan = signal_plan(driver)
    run: dict = {"source": source, "is_light": plan is not None, "dt": env.dt_ctrl}
    series: dict[str, list] = {k: [] for k in ("x", "y", "yaw", "v", "a", "kw", "wh", "fix", "done", "hit", "light")}
    original, ended = env._get_dones, False

    def snapshot() -> None:
        energy = env.episode_energy_wh + env.finished * speed_change_energy_wh(
            env._v_long, env.cfg.max_speed_mps, env.eco_cfg
        )
        if series["wh"]:  # the extra energy is charged once, on arrival
            before = torch.tensor(series["done"][-1], device=env.device, dtype=torch.bool)
            energy = torch.where(before, torch.tensor(series["wh"][-1], device=env.device), energy[0]).unsqueeze(0)
        values = {"x": env._x, "y": env._y, "yaw": env._yaw, "v": env._v_long, "a": env._accel_long, "wh": energy}
        values["kw"] = env.step_power_kw
        for key, value in values.items():
            series[key].append([round(v, 3) for v in value[0].tolist()])
        for key, value in {"fix": env.overridden, "done": env.finished, "hit": env._collided}.items():
            series[key].append([int(v) for v in value[0].tolist()])
        if plan is not None:
            series["light"].append(plan.colors(controller.time_s)[0].tolist())

    def get_dones():
        nonlocal ended
        terminated, time_outs = original()
        if not ended:
            snapshot()
        name = env.agent_names[0]
        ended = ended or bool(terminated[name][0] | time_outs[name][0])
        return terminated, time_outs

    with torch.inference_mode():
        torch.manual_seed(seed)
        obs, _ = env.reset()
        run["maneuver"] = env.maneuver_ids[0].tolist()
        env.overridden = torch.zeros_like(env.finished)
        snapshot()
        env._get_dones = get_dones
        try:
            while not ended:
                obs, *_ = env.step(controller(obs))
        finally:
            env._get_dones = original
    return {**run, **series}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", nargs=2, required=True, help="two drivers to compare, see scripts/evaluate.py")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results/dashboard.html")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    task = "V2vIntersection-EightCar-Direct"
    env_cfg, _ = resolve_task_config(task, "")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    for plan in filter(None, (signal_plan(source) for source in args.checkpoint)):
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, 2.0 * plan.cycle_s + 40.0)

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        runs = [record(env.unwrapped, source, args.seed) for source in args.checkpoint]

    data = {"seed": args.seed, "runs": runs}
    for key, name in (("benchmark", "eight_car_benchmark.json"), ("faults", "eight_car_faults.json")):
        data[key] = json.loads((ROOT / "results" / name).read_text())
    template = (ROOT / "scripts/dashboard_template.html").read_text()
    args.output.write_text(template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    for run in runs:
        seconds = (len(run["x"]) - 1) * run["dt"]
        print(f"{run['source']}: {seconds:.1f} s, {sum(run['done'][-1])} of {len(run['maneuver'])} cars crossed")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
