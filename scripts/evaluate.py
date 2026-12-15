"""Measure crossing, collision and energy rates of trained checkpoints or constant-throttle baselines.

Examples:
    python scripts/evaluate.py --checkpoint logs/skrl/v2v_intersection_mappo/<RUN>/checkpoints/best_agent.pt
    python scripts/evaluate.py --checkpoint const:0.0 const:1.0 --output results.json

Counts exactly one episode per environment, so short failed episodes are not over-represented.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401


class Policy:
    """Deterministic (mean-action) actors rebuilt from a skrl MAPPO checkpoint."""

    def __init__(self, source: str, env):
        self.constant = float(source.removeprefix("const:")) if source.startswith("const:") else None
        self.actors = {}
        if self.constant is not None:
            return
        checkpoint = torch.load(source, map_location=env.device, weights_only=True)
        for name in env.agent_names:
            weights = checkpoint[name]["policy"]
            layers = [(weights[f"net_container.{i}.weight"], weights[f"net_container.{i}.bias"]) for i in (0, 2, 4)]
            expected = (env.cfg.observation_spaces[name], env.cfg.action_spaces[name])
            found = (layers[0][0].shape[1], layers[-1][0].shape[0])
            if found != expected:
                raise SystemExit(f"{source}: (observation, action) sizes {found} do not match the task's {expected}")
            scaler = checkpoint[name]["observation_preprocessor"]
            self.actors[name] = (layers, scaler["running_mean"].float(), scaler["running_variance"].float())

    def __call__(self, name: str, obs: torch.Tensor, action_dim: int) -> torch.Tensor:
        if self.constant is not None:
            action = torch.zeros((obs.shape[0], action_dim), device=obs.device)
            action[:, 0] = self.constant
            return action
        layers, mean, variance = self.actors[name]
        x = torch.clamp((obs - mean) / (variance.sqrt() + 1e-8), -5.0, 5.0)
        for i, (weight, bias) in enumerate(layers):
            x = x @ weight.T + bias
            if i < len(layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def evaluate(env, policy: Policy, seed: int) -> dict[str, float]:
    torch.manual_seed(seed)
    n_e, n_a = env.num_envs, len(env.agent_names)
    done = torch.zeros(n_e, dtype=torch.bool, device=env.device)
    crossed = torch.zeros((n_e, n_a), dtype=torch.bool, device=env.device)
    collided, offroad, timeout = done.clone(), done.clone(), done.clone()
    energy = torch.zeros((n_e, n_a), device=env.device)
    duration = torch.zeros(n_e, device=env.device)
    original = env._get_dones

    def record():
        # Runs before the environment auto-resets, so the final state is still available
        terminated, time_outs = original()
        term, out = terminated[env.agent_names[0]], time_outs[env.agent_names[0]]
        new = (term | out) & ~done
        crossed[new] = env.finished[new]
        collided[new] = env._collided[new].any(dim=1)
        offroad[new] = env._offroad[new].any(dim=1)
        timeout[new] = (out & ~term)[new]
        energy[new] = env.episode_energy_wh[new]
        duration[new] = env.ep_steps[new] * env.dt_ctrl
        done.logical_or_(new)
        return terminated, time_outs

    env._get_dones = record
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(env.max_episode_length + 5):
                obs, *_ = env.step({n: policy(n, obs[n], env.cfg.action_spaces[n]) for n in env.agent_names})
                if done.all():
                    break
    finally:
        env._get_dones = original

    success = crossed.all(dim=1) & ~collided
    return {
        "episodes": int(done.sum()),
        "all_cross_rate": success.float().mean().item(),
        "car_cross_rate": crossed.float().mean().item(),
        "collision_rate": collided.float().mean().item(),
        "offroad_rate": offroad.float().mean().item(),
        "timeout_rate": timeout.float().mean().item(),
        # Failed episodes end early, so time and energy are only meaningful for successful ones
        "success_duration_s": duration[success].mean().item() if success.any() else None,
        "success_energy_wh_per_car": energy[success].mean().item() if success.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="V2vIntersection-FourCar-Direct")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="checkpoint paths and/or const:<throttle>")
    parser.add_argument("--num_envs", type=int, default=512, help="number of evaluated episodes")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, help="optional JSON file for the results")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device

    results = {}
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        for source in args.checkpoint:
            results[source] = evaluate(env.unwrapped, Policy(source, env.unwrapped), args.seed)
            print(f"\n{source}")
            for key, value in results[source].items():
                is_rate = key.endswith("_rate")
                print(f"  {key:26s} {'n/a' if value is None else f'{value:.1%}' if is_rate else f'{value:.4g}'}")
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
