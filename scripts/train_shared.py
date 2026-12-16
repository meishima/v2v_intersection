"""Train one network for all cars with skrl's MAPPO (parameter sharing).

Example:
    python scripts/train_shared.py --num_envs 512 --max_iterations 600
    python scripts/train_shared.py --checkpoint <CHECKPOINT> --noise 0.12 env.fail_safe=True env.fail_safe_share=0.5

Logs and checkpoints go to logs/skrl/<directory>/<RUN>, like those of `isaaclab train`.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
from skrl.utils.runner.torch import Runner

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env, dump_train_configs

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401
from v2v_intersection.tasks.intersection_marl_direct.shared_policy import (
    SHARED_AGENT,
    SharedPolicyWrapper,
    skip_invalid_steps,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="V2vIntersection-EightCar-Direct")
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--max_iterations", type=int, default=600, help="policy updates")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, help="continue from this shared checkpoint")
    parser.add_argument("--noise", type=float, help="exploration noise to continue a checkpoint with")
    parser.add_argument("--hidden", type=int, nargs="+", help="sizes of the hidden layers, for example 128 128")
    parser.add_argument("--run_name", default="", help="added to the name of the run folder")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, agent_cfg = resolve_task_config(args.task, "skrl_mappo_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg["seed"] = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    agent_cfg["trainer"]["timesteps"] = args.max_iterations * agent_cfg["agent"]["rollouts"]
    if args.hidden:
        for model in ("policy", "value"):
            agent_cfg["models"][model]["network"][0]["layers"] = args.hidden
    agent_cfg["trainer"]["close_environment_at_exit"] = False

    experiment = agent_cfg["agent"]["experiment"]
    log_root = Path("logs", "skrl", experiment["directory"]).resolve()
    parts = [datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), "mappo_torch", experiment["experiment_name"], args.run_name]
    run_name = "_".join(part for part in parts if part)
    experiment["directory"], experiment["experiment_name"] = str(log_root), run_name
    dump_train_configs(str(log_root / run_name), env_cfg, agent_cfg)

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        runner = Runner(SharedPolicyWrapper(env), agent_cfg)
        skip_invalid_steps(runner.agent.optimizers[SHARED_AGENT])
        if args.checkpoint:
            runner.agent.load(str(args.checkpoint))
        if args.noise:
            with torch.no_grad():
                runner.agent.policies[SHARED_AGENT].log_std_parameter.fill_(math.log(args.noise))
        start = time.time()
        with contextlib.suppress(KeyboardInterrupt):
            runner.run()
        print(f"Run folder: {log_root / run_name}\nTraining time: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
