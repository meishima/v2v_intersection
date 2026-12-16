#!/bin/bash
# Compare training settings: change one at a time and repeat stage one of the 8-car training (about 35 min each).
# Finished trainings are skipped. Usage: scripts/settings_study.sh [iterations] [prefix of the run names]
set -eu
cd "$(dirname "$0")/.."
iterations=${1:-600} prefix=${2:-study}

train() {
    local name=$prefix"_"$1; shift
    local last="agent_$((iterations * 64)).pt"
    if compgen -G "logs/skrl/v2v_intersection_mappo/*_8car_$name/checkpoints/$last" > /dev/null; then
        echo "$name: already finished"; return
    fi
    echo "$name: $*"
    .venv/bin/python scripts/train_shared.py --max_iterations "$iterations" --run_name "$name" "$@"
}

train gamma99 agent.agent.discount_factor=0.99
train bigsteps agent.agent.learning_rate_scheduler_kwargs.kl_threshold=0.02
train smallnet --hidden 128 128
train no_gap_reward env.rew_time_gap=0.0
train envs128 --num_envs 128
