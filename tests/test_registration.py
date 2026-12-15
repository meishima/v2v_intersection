# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import v2v_intersection.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "V2vIntersection-Balance-Marl-Cartpole-Direct": {
            "entry_point": "v2v_intersection.tasks.balance_marl_direct.config.cartpole.env:BalanceMarlEnv",
            "env_cfg_entry_point": (
                "v2v_intersection.tasks.balance_marl_direct.config.cartpole.env_cfg:BalanceMarlEnvCfg"
            ),
            "default_agent": "skrl",
        },
        "V2vIntersection-Single-Direct": {
            "entry_point": "v2v_intersection.tasks.intersection_marl_direct.env:IntersectionMarlEnv",
            "env_cfg_entry_point": "v2v_intersection.tasks.intersection_marl_direct.env_cfg:IntersectionMarlEnvCfg",
            "default_agent": "skrl",
        },
        "V2vIntersection-FourCar-Direct": {
            "entry_point": "v2v_intersection.tasks.intersection_marl_direct.env:IntersectionMarlEnv",
            "env_cfg_entry_point": "v2v_intersection.tasks.intersection_marl_direct.env_cfg:Intersection4CarEnvCfg",
            "default_agent": "skrl",
        },
        "V2vIntersection-EightCar-Direct": {
            "entry_point": "v2v_intersection.tasks.intersection_marl_direct.env_8car:Intersection8CarEnv",
            "env_cfg_entry_point": "v2v_intersection.tasks.intersection_marl_direct.env_cfg:Intersection8CarEnvCfg",
            "default_agent": "skrl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
