"""Lets skrl's MAPPO train one network on the experience of all cars (parameter sharing)."""

from __future__ import annotations

from typing import Any

import torch
from skrl.envs.wrappers.torch.base import MultiAgentEnvWrapper

SHARED_AGENT = "car"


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
