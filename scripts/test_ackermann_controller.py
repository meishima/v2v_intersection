"""Verify physical Ackermann steering & tire grip on Straight / Right / Left routes."""

from __future__ import annotations

import argparse
import contextlib
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401  (registers V2vIntersection-* tasks)

MANEUVER_NAMES = ("Straight", "Right   ", "Left    ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="V2vIntersection-Single-Direct")
    parser.add_argument("--num_envs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=350)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args_cli, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        env.reset()

        u = env.unwrapped
        # Force deterministic maneuvers: env 0=Straight, 1=Right, 2=Left
        fixed_maneuvers = torch.arange(u.num_envs, device=u.device, dtype=torch.long) % 3
        u.maneuver_ids[:, 0] = fixed_maneuvers
        u._proj = u.road.project(u._x, u._y, u._yaw, u.approach_ids, u.maneuver_ids)
        u.prev_progress.copy_(u._proj["progress_s"])

        max_cte = torch.zeros(u.num_envs, device=u.device)
        steer_fl_idx = u._steer_fl_idx[0]

        for step in range(1, args_cli.max_steps + 1):
            if not u.sim.is_running():
                break

            proj = u._proj
            v = u._v_long[:, 0]
            cte = proj["cross_track_err"][:, 0]
            herr = proj["heading_err"][:, 0]
            curv = proj["path_curvature"][:, 0]
            d_conf = proj["dist_to_conflict"][:, 0]
            man = u.maneuver_ids[:, 0]

            # Slow down before tight turns (5.5 m/s right, 6.5 m/s left, 10 m/s straight)
            near_turn = (d_conf < 16.0) & (d_conf > -14.0)
            turn_v = torch.where(man == 1, 5.5, 6.5)
            v_ref = torch.where((man != 0) & near_turn, turn_v, torch.full_like(v, 10.0))
            a_norm = torch.clamp((v_ref - v) / 3.0, -1.0, 1.0)

            # Ackermann curvature feedforward + Stanley cross-track/heading feedback
            delta_ff = torch.atan(u.cfg.wheelbase * curv)
            delta_fb = -1.2 * herr - torch.atan2(1.8 * cte, v.clamp(min=1.5))
            s_norm = torch.clamp((delta_ff + delta_fb) / u.cfg.max_steer_rad, -1.0, 1.0)

            actions = {"car_0": torch.stack([a_norm, s_norm], dim=-1)}
            with torch.inference_mode():
                env.step(actions)

            max_cte = torch.maximum(max_cte, torch.abs(u._proj["cross_track_err"][:, 0]))

            if step % 35 == 0:
                actual_fl = u.cars[0].data.joint_pos.torch[:, steer_fl_idx]
                print(f"\n--- Step {step} (t={step * u.dt_ctrl:.2f}s) ---")
                for e in range(min(3, u.num_envs)):
                    m_id = int(fixed_maneuvers[e].item())
                    print(
                        f"env {e} [{MANEUVER_NAMES[m_id]}] | "
                        f"s={u._proj['progress_s'][e, 0]:5.1f}m | "
                        f"v={u._v_long[e, 0]:4.1f}m/s | "
                        f"cte={u._proj['cross_track_err'][e, 0]:+5.2f}m (max {max_cte[e]:4.2f}) | "
                        f"cmd_s={s_norm[e]:+5.2f} act_fl={actual_fl[e]:+5.2f}rad | "
                        f"done={bool(u.finished[e, 0])} off={bool(u._offroad[e, 0])}"
                    )

            if torch.all(u.finished[:, 0]):
                print("\nAll vehicles finished their routes!")
                break


if __name__ == "__main__":
    main()