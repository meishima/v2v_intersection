"""Film one or two drivers on the same episode and save the pictures side by side as a video. Needs ffmpeg.

Example:
    python scripts/record_video.py --checkpoint safe:models/eight_car.pt light:60 --output videos/ai_and_light.mp4

--checkpoint accepts the same drivers as scripts/evaluate.py. The colors of the cars are explained in play.py.
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import matplotlib
import torch
from evaluate import WAITING_SPEED_MPS, make_controller, signal_plan
from PIL import Image, ImageDraw, ImageFont
from play import Display, view_cfg

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import v2v_intersection.tasks  # noqa: F401

FPS = 25
END_S = 2.0  # how long the last picture stays
TITLES = {
    "tr": ("Yapay zekâ (V2V)", "Yapay zekâ + güvenlik kuralları", "Trafik ışığı", "geçen araç", "ortalama bekleme"),
    "en": ("AI (V2V)", "AI + safety rules", "Traffic light", "cars crossed", "average waiting"),
}


class Film:
    """Draws the scene during the physics steps and pipes the pictures to ffmpeg."""

    def __init__(self, env, viewer, title: str, words: tuple[str, str], path: Path, size: tuple[int, int]):
        self.env, self.viewer, self.title, self.words = env, viewer, title, words
        self.every = round(1.0 / (FPS * env.cfg.sim.dt))
        self.steps = 0
        self.waiting_s = 0.0
        self.controller = None
        self.ended = False
        self.frame: Image.Image | None = None
        # The default font of PIL has no Turkish letters
        self.font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 24)
        options = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-"]
        encode = ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(path)]
        command = ["ffmpeg", "-y", "-loglevel", "error", *options, *encode]
        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE)

    def step(self) -> None:
        """Call before each physics step."""
        if self.steps % self.every == 0 and not self.ended:
            self._draw()
            self._write(1)
        self.steps += 1

    def _draw(self) -> None:
        env = self.env
        image = Image.fromarray(self.viewer.render_rgb_array()).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 84), fill=(18, 23, 28))
        draw.text((20, 8), self.title, font=self.font, fill=(255, 255, 255))
        crossed = f"{int(env.finished[0].sum())}/{env.finished.shape[1]} {self.words[0]}"
        text = f"{self.steps * env.cfg.sim.dt:4.1f} s    {crossed}    {self.waiting_s:.1f} s {self.words[1]}"
        draw.text((20, 44), text, font=self.font, fill=(200, 210, 218))
        if hasattr(self.controller, "plan"):
            # One lamp per road, placed like the roads in the picture
            colors = self.controller.plan.colors(self.controller.time_s)[0].tolist()
            for road, (x, y) in enumerate(((30, 14), (30, -14), (-30, -14), (-30, 14))):
                center = (image.width - 70 + x, 42 + y)
                lamp = ((211, 47, 47), (242, 176, 53), (46, 158, 84))[colors[road]]
                draw.ellipse((center[0] - 10, center[1] - 10, center[0] + 10, center[1] + 10), fill=lamp)
        self.frame = image

    def _write(self, times: int) -> None:
        for _ in range(times):
            self.pipe.stdin.write(self.frame.tobytes())

    def count_waiting(self) -> None:
        env = self.env
        waiting = (env._v_long[0].abs() < WAITING_SPEED_MPS) & ~env.finished[0]
        self.waiting_s += env.dt_ctrl * waiting.float().mean().item()

    def finish(self) -> None:
        self._draw()
        self._write(round(END_S * FPS))
        self.ended = True
        self.pipe.stdin.close()
        if self.pipe.wait() != 0:
            raise SystemExit("ffmpeg could not write the video")


class FilmDisplay(Display):
    """Colors the cars and ends the film before the environment resets itself."""

    film: Film

    def _get_dones(self):
        terminated, time_outs = self.original_get_dones()
        if not self.film.ended:
            self._color_cars()
            self.film.count_waiting()
            name = self.env.agent_names[0]
            if terminated[name][0] or time_outs[name][0]:
                self.film.finish()
        return terminated, time_outs


def film(env, source: str, seed: int, language: str, path: Path, size: tuple[int, int]) -> float:
    driver = source.removeprefix("safe:")
    env.cfg.fail_safe = driver != source
    ai, rules, light, *words = TITLES[language]
    plan = signal_plan(driver)
    title = f"{light} ({plan.cycle_s:g} s)" if plan else (rules if env.cfg.fail_safe else ai)
    with torch.inference_mode():
        torch.manual_seed(seed)
        obs, _ = env.reset()
        controller = make_controller(driver, env, seed)
        display = FilmDisplay(env, env.sim.visualizers[0], title)
        display.film = reel = Film(env, env.sim.visualizers[0], title, tuple(words), path, size)
        reel.controller = controller
        display._color_cars()
        apply_action = env._apply_action

        def apply_and_draw() -> None:
            reel.step()
            apply_action()

        env._apply_action = apply_and_draw
        try:
            while not reel.ended:
                obs, *_ = env.step(controller(obs))
        finally:
            env._apply_action, env._get_dones = apply_action, display.original_get_dones
    return reel.steps * env.cfg.sim.dt + END_S


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="V2vIntersection-EightCar-Direct")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="one or two drivers")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--language", choices=sorted(TITLES), default="tr")
    parser.add_argument("--output", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args, hydra_args = setup_preset_cli(parser)
    sys.argv = [sys.argv[0]] + hydra_args
    if len(args.checkpoint) > 2:
        raise SystemExit("--checkpoint: at most two drivers")

    size = (960, 1080) if len(args.checkpoint) == 2 else (1920, 1080)
    env_cfg, _ = resolve_task_config(args.task, "")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = args.device
    for plan in filter(None, (signal_plan(source.removeprefix("safe:")) for source in args.checkpoint)):
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, 2.0 * plan.cycle_s + 40.0)
    env_cfg.scene.ground.spawn.visible = False
    view = view_cfg()
    view.headless = True
    view.window.size = size
    env_cfg.sim.visualizer_cfgs = view

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        parts = [Path(folder) / f"{i}.mp4" for i in range(len(args.checkpoint))]
        with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
            env = gym.make(args.task, cfg=env_cfg)
            cleanup.callback(lambda: close_env(env))
            lengths = [
                film(env.unwrapped, source, args.seed, args.language, part, size)
                for source, part in zip(args.checkpoint, parts, strict=True)
            ]
        # The shorter film keeps showing its last picture
        inputs = [item for part in parts for item in ("-i", str(part))]
        held = [f"[{i}]tpad=stop_mode=clone:stop_duration={max(lengths) - s:.2f}[p{i}]" for i, s in enumerate(lengths)]
        labels = "".join(f"[p{i}]" for i in range(len(parts)))
        join = f"{labels}hstack=inputs={len(parts)}[v]" if len(parts) > 1 else "[p0]null[v]"
        options = ["-filter_complex", ";".join([*held, join]), "-map", "[v]", "-c:v", "libx264", "-crf", "21"]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *inputs, *options, "-pix_fmt", "yuv420p", str(args.output)],
            check=True,
        )
    print(f"Wrote {args.output}, {max(lengths):.0f} s")


if __name__ == "__main__":
    main()
