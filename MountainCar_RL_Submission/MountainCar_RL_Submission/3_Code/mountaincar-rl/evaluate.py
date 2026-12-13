"""Evaluate all trained agents with exploration switched off (greedy policy).

Compares:
  * Q-learning (baseline, every seed)
  * DQN (bonus, every seed)
  * Rule-based controller (push in the direction of motion) - our safe fallback
  * Random policy - lower bound

Also tests robustness to engine wear (weaker motor force) and stores example
trajectories for the figures.

Outputs:
    results/evaluation_per_seed.csv
    results/evaluation_summary.csv
    results/robustness.csv
    results/example_trajectories.npz
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import torch

import config
from src.common import (evaluate_policy, heuristic_policy, make_env, make_random_policy,
                        run_episode)
from src.dqn import DQNAgent
from src.q_learning import QLearningAgent

FORCES = [0.0007, 0.00075, 0.0008, 0.00085, 0.0009, 0.00095, 0.001]


def load_agents():
    agents = []
    for path in sorted(glob.glob("models/q_learning_seed*.pt")):
        seed = int(re.search(r"seed(\d+)", path).group(1))
        agents.append(("Q-learning", seed, QLearningAgent.load(path, seed=seed).greedy_action))
    for path in sorted(glob.glob("models/dqn_seed*.pt")):
        seed = int(re.search(r"seed(\d+)", path).group(1))
        agents.append(("DQN", seed, DQNAgent.load(path).greedy_action))
    agents.append(("Rule-based", 0, heuristic_policy))
    agents.append(("Random", 0, make_random_policy(0)))
    return agents


def main():
    torch.set_num_threads(1)
    os.makedirs("results", exist_ok=True)
    agents = load_agents()

    # 1) Nominal evaluation ------------------------------------------------------
    rows = []
    for method, seed, policy in agents:
        m = evaluate_policy(policy, config.EVAL_EPISODES, config.EVAL_SEED_OFFSET)
        rows.append({"method": method, "seed": seed, **m})
        print(f"{method:11s} seed {seed}: success {m['success_rate']:.2f} | "
              f"reward {m['mean_reward']:7.1f} | steps {m['mean_length']:6.1f}")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv("results/evaluation_per_seed.csv", index=False)

    summary = (per_seed.groupby("method", sort=False)
               .agg(seeds=("seed", "count"),
                    success_rate_mean=("success_rate", "mean"),
                    success_rate_std=("success_rate", "std"),
                    mean_reward_mean=("mean_reward", "mean"),
                    mean_reward_std=("mean_reward", "std"),
                    mean_length_mean=("mean_length", "mean"),
                    mean_length_std=("mean_length", "std"))
               .reset_index().fillna(0.0))
    summary.to_csv("results/evaluation_summary.csv", index=False)
    print("\n", summary.round(3).to_string(index=False))

    # 2) Robustness to engine wear -----------------------------------------------
    rob = []
    for method, seed, policy in agents:
        if method == "Random":
            continue
        for force in FORCES:
            m = evaluate_policy(policy, config.EVAL_EPISODES, config.EVAL_SEED_OFFSET, force=force)
            rob.append({"method": method, "seed": seed, "force": force, **m})
    pd.DataFrame(rob).to_csv("results/robustness.csv", index=False)

    # 3) Example trajectories (same start state for every controller) -------------
    env = make_env()
    trajectories = {}
    for method, seed, policy in agents:
        if seed != 0:
            continue
        ep = run_episode(env, policy, seed=config.EVAL_SEED_OFFSET, record_trajectory=True)
        key = method.replace("-", "_").replace(" ", "_")
        trajectories[f"{key}_states"] = ep["trajectory"]
        trajectories[f"{key}_actions"] = ep["actions"]
    env.close()
    np.savez("results/example_trajectories.npz", **trajectories)
    print("\nSaved results/evaluation_*.csv, robustness.csv, example_trajectories.npz")


if __name__ == "__main__":
    main()
