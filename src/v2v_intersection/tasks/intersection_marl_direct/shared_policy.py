"""Lets skrl's MAPPO train one network on the experience of all cars (parameter sharing)."""

from __future__ import annotations

from typing import Any

import torch
from skrl.envs.wrappers.torch.base import MultiAgentEnvWrapper

SHARED_AGENT = "car"


def skip_invalid_steps(optimizer: torch.optim.Optimizer, max_in_a_row: int = 40) -> None:
    """Leave the network as it is when a gradient is infinite or NaN: one such step would ruin it for good.

    Training stops after `max_in_a_row` of them (one whole policy update by default), since it no longer learns.
    """
    in_a_row = 0

    def check(optimizer: torch.optim.Optimizer, *_: Any) -> None:
        nonlocal in_a_row
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if torch.stack([torch.isfinite(p.grad).all() for p in parameters]).all():
            in_a_row = 0
            return
        in_a_row += 1
        print(f"Skipped a learning step with an invalid gradient ({in_a_row} in a row)")
        if in_a_row >= max_in_a_row:
            raise RuntimeError("Training stopped: the gradients stay invalid")
        for p in parameters:
            p.grad = None  # the optimizer leaves parameters without a gradient alone

    optimizer.register_step_pre_hook(check)


class SharedPolicyWrapper(MultiAgentEnvWrapper):
    """Presents each car of each environment as one instance of a single agent.

    Every car still acts on its own observation only, so driving stays decentralized; the cars just run
    copies of the same network. A car's episode ends when it reaches its goal, crashes or runs out of time.
    """

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self._cars: list[str] = self._unwrapped.agent_names

    @property
    def num_envs(self) -> int:
        return self._unwrapped.num_envs * len(self._cars)

    @property
    def num_agents(self) -> int:
        return 1

    @property
    def max_num_agents(self) -> int:
        return 1

    @property
    def agents(self) -> list[str]:
        return [SHARED_AGENT]

    @property
    def possible_agents(self) -> list[str]:
        return [SHARED_AGENT]

    @property
    def observation_spaces(self) -> dict[str, Any]:
        return {SHARED_AGENT: self._unwrapped.observation_spaces[self._cars[0]]}

    @property
    def action_spaces(self) -> dict[str, Any]:
        return {SHARED_AGENT: self._unwrapped.action_spaces[self._cars[0]]}

    @property
    def state_spaces(self) -> dict[str, Any]:
        return {SHARED_AGENT: self._unwrapped.state_space}

    def _merge(self, per_car: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([per_car[name] for name in self._cars], dim=1).flatten(0, 1)

    def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        observations, info = self._env.reset()
        return {SHARED_AGENT: self._merge(observations)}, info

    def step(self, actions: dict[str, torch.Tensor]):
        per_car = actions[SHARED_AGENT].view(self._unwrapped.num_envs, len(self._cars), -1)
        with torch.no_grad():
            observations, rewards, terminated, time_outs, info = self._env.step(
                {name: per_car[:, i] for i, name in enumerate(self._cars)}
            )
        # Running out of time is a failure here (a deadlock), so it ends the episode like a crash does.
        # `finished` is already cleared in environments that were just reset; those are done anyway.
        done = self._merge(terminated) | self._merge(time_outs) | self._unwrapped.finished.flatten()
        return (
            {SHARED_AGENT: self._merge(observations)},
            {SHARED_AGENT: self._merge(rewards).view(-1, 1)},
            {SHARED_AGENT: done.view(-1, 1)},
            {SHARED_AGENT: torch.zeros_like(done).view(-1, 1)},
            info,
        )

    def state(self) -> dict[str, torch.Tensor]:
        return {SHARED_AGENT: self._unwrapped.car_states().flatten(0, 1)}

    def render(self, *args, **kwargs) -> None:
        return None

    def close(self) -> None:
        self._env.close()
