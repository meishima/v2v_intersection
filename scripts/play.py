"""Watch a driver control all cars in a 3D window, in real time.

Examples:
    python scripts/play.py --checkpoint safe:<CHECKPOINT>
    python scripts/play.py --checkpoint light:60 --speed 2

--checkpoint accepts the same drivers as scripts/evaluate.py. New runs start until the window is closed.
Blue cars are on their way, orange ones are being corrected by a safety rule, green ones have crossed, red
ones have crashed.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time

import gymnasium as gym
import torch
from evaluate import make_controller, signal_plan
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401

GRASS = (0.33, 0.42, 0.30)
BLUE, ORANGE, GREEN, RED = (0.14, 0.45, 0.78), (1.0, 0.5, 0.0), (0.2, 0.7, 0.3), (0.85, 0.1, 0.1)
END_PAUSE_S = 1.5  # time to look at the end of a run


def view_cfg() -> VisualizerCfg:
    return VisualizerCfg(
        backend=NewtonGLBackendCfg(),
        eye=(-30.0, -42.0, 40.0),
        lookat=(0.0, 0.0, 0.0),
        window=WindowCfg(size=(1600, 1000), fps=60.0),
        background_color=GRASS,
    )


class RealTime:
    """Wraps the render function so that simulated time passes as fast as real time (times `speed`)."""

    def __init__(self, render, frame_s: float):
        self.render, self.frame_s, self.due = render, frame_s, 0.0

    def __call__(self, *args, **kwargs) -> None:
        self.render(*args, **kwargs)
        now = time.monotonic()
        self.due = max(self.due + self.frame_s, now - 0.1)  # do not rush after a break
        time.sleep(max(0.0, self.due - now))


class Display:
    """Colors the cars by what they are doing and shows a small panel with the score."""

    def __init__(self, env, viewer, driver: str):
        self.env, self.viewer, self.driver = env, viewer, driver
        self.model = viewer.backend.model
        self.runs = self.good_runs = self.crossed = 0
        window = viewer._viewer
        window.camera.near = 1.0  # otherwise the depth is too coarse for the thin road markings, and they flicker
        window.renderer.exposure = 0.9
        labels = self.model.shape_label
        # The body is the largest part of each car; cabin, nose and wheels keep their colors
        self.bodies = [self._body(labels, i) for i in range(len(env.agent_names))]
        self.colors = self.model.shape_color.numpy()
        self.original_get_dones, env._get_dones = env._get_dones, self._get_dones
        viewer.register_ui_callback(self._panel, position="free")

    def _body(self, labels: list[str], car: int) -> int:
        name = self.env.cars[car].cfg.prim_path.split("/")[-1]
        parts = [i for i, label in enumerate(labels) if f"/{name}/" in label and "body" in label.split("/")[-1].lower()]
        if not parts:
            raise RuntimeError(f"No body found for {name}")
        return parts[0]

    def _get_dones(self):
        # Runs before the environment resets itself, so the end of the run is still visible
        terminated, time_outs = self.original_get_dones()
        env, name = self.env, self.env.agent_names[0]
        crashed, finished = self._color_cars()
        if terminated[name][0] or time_outs[name][0]:
            self.runs += 1
            self.good_runs += all(finished) and not any(crashed)
            end = time.monotonic() + END_PAUSE_S
            while time.monotonic() < end and env.sim.is_running():
                env.sim.render()
            print(f"Run {self.runs}: {self.crossed} of {len(finished)} cars crossed, {sum(crashed)} crashed")
        return terminated, time_outs

    def _color_cars(self) -> tuple[list[bool], list[bool]]:
        env = self.env
        crashed, finished = env._collided[0].tolist(), env.finished[0].tolist()
        corrected = env.overridden[0].tolist() if hasattr(env, "overridden") else [False] * len(finished)
        for i, body in enumerate(self.bodies):
            self.colors[body] = RED if crashed[i] else GREEN if finished[i] else ORANGE if corrected[i] else BLUE
        self.model.shape_color.assign(self.colors)
        self.crossed = sum(finished)
        return crashed, finished

    def _panel(self, imgui) -> None:
        imgui.set_next_window_pos(imgui.ImVec2(1190, 300), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(400, 0), imgui.Cond_.first_use_ever)
        imgui.begin("Intersection without traffic light")
        imgui.text(f"Driver: {self.driver}")
        imgui.text(f"This run: {self.crossed} of {len(self.bodies)} cars crossed")
        imgui.text(f"Finished runs: {self.runs}, all crossed without a crash: {self.good_runs}")
        imgui.separator()
        for color, text in (
            ((0.35, 0.65, 1.0), "Blue: on its way"),
            (ORANGE, "Orange: a safety rule corrects the speed"),
            ((0.3, 0.85, 0.4), "Green: has crossed"),
            ((1.0, 0.3, 0.3), "Red: crashed"),
        ):
            imgui.text_colored(imgui.ImVec4(*color, 1.0), text)
        imgui.end()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="V2vIntersection-EightCar-Direct")
    parser.add_argument("--checkpoint", required=True, help="checkpoint path or baseline, see scripts/evaluate.py")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0, help="2 plays twice as fast as real time")
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args

    driver = args.checkpoint.removeprefix("safe:")
    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    if hasattr(env_cfg, "fail_safe"):
        env_cfg.fail_safe = driver != args.checkpoint
    if (plan := signal_plan(driver)) is not None:
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, 2.0 * plan.cycle_s + 40.0)
    env_cfg.scene.ground.spawn.visible = False  # only 100 m wide; the background color stands in for it
    env_cfg.sim.render_interval = 2  # 50 pictures per second
    env_cfg.sim.visualizer_cfgs = view_cfg()

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        env = env.unwrapped
        controller = make_controller(driver, env, args.seed)
        with torch.inference_mode():
            obs, _ = env.reset()
            name = "AI" if driver.endswith(".pt") else driver
            Display(env, env.sim.visualizers[0], f"{name} with safety rules" if driver != args.checkpoint else name)
            env.sim.render = RealTime(env.sim.render, env_cfg.sim.dt * env_cfg.sim.render_interval / args.speed)
            while env.sim.is_running():
                obs, *_ = env.step(controller(obs))


if __name__ == "__main__":
    main()
