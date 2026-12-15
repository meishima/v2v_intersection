"""Transfer Stage 1 (1-car) actor to 4-car MAPPO without V2V distribution shock."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

STAGE1_CKPT = Path(
    "logs/skrl/v2v_intersection_mappo/2026-12-02_18-11-40_mappo_torch/checkpoints/best_agent.pt"
)
STAGE2_TEMPLATE = Path(
    "logs/skrl/v2v_intersection_mappo/2026-12-06_18-04-37_mappo_torch/checkpoints/best_agent.pt"
)
OUT_CKPT = Path("logs/skrl/v2v_intersection_mappo/stage2_4car_init.pt")

V2V_START_IDX = 34  # 15 ego + 3 maneuver + 16 LiDAR = 34; indices 34..65 are V2V neighbors


def main() -> None:
    s1 = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
    s2 = torch.load(STAGE2_TEMPLATE, map_location="cpu", weights_only=False)

    src_agent = s1["car_0"]

    # Find first linear layer weight key (shape [hidden_dim, 66])
    first_w_key = next(
        k for k, v in src_agent["policy"].items() if v.ndim == 2 and v.shape[1] == 66
    )
    print(f"Zeroing untrained V2V columns [{V2V_START_IDX}:] in policy['{first_w_key}']")

    for name in ("car_0", "car_1", "car_2", "car_3"):
        policy_sd = copy.deepcopy(src_agent["policy"])
        policy_sd[first_w_key][:, V2V_START_IDX:] = 0.0
        if "log_std_parameter" in policy_sd:
            # Moderate exploration: std ~0.37 (enough to explore braking/yielding without swerving off-road)
            policy_sd["log_std_parameter"] = torch.full_like(policy_sd["log_std_parameter"], -1.0)
        s2[name]["policy"] = policy_sd

        obs_pre = copy.deepcopy(src_agent["observation_preprocessor"])
        if "running_mean" in obs_pre:
            obs_pre["running_mean"][V2V_START_IDX:] = 0.0
        if "running_variance" in obs_pre:
            obs_pre["running_variance"][V2V_START_IDX:] = 1.0
        s2[name]["observation_preprocessor"] = obs_pre

        if "optimizer" in s2[name]:
            del s2[name]["optimizer"]

    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(s2, OUT_CKPT)
    print(f"Saved clean 4-car checkpoint to: {OUT_CKPT}")


if __name__ == "__main__":
    main()