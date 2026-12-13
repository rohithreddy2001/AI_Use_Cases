"""Train the baseline tabular Q-learning agent on MountainCar-v0 for several seeds.

Usage:
    python train_q_learning.py                # all seeds from config.SEEDS
    python train_q_learning.py --seeds 0 1    # selected seeds
    python train_q_learning.py --episodes 2000 --seeds 0   # quick test

Outputs:
    models/q_learning_seed{N}.pt          trained Q-table (+ visit counts)
    results/q_learning_train_seed{N}.csv  reward / length / success per training episode
    results/q_learning_eval_seed{N}.csv   periodic greedy evaluation during training
"""

import argparse
import json
import os

import torch

import config
from src.common import write_csv
from src.q_learning import train_q_learning


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--episodes", type=int, default=config.Q_LEARNING["episodes"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    hp = dict(config.Q_LEARNING, episodes=args.episodes)
    with open("results/q_learning_config.json", "w") as f:
        json.dump(hp, f, indent=2)

    for seed in args.seeds:
        agent, train_log, eval_log = train_q_learning(seed, hp=hp, keep_best=True)
        agent.save(f"models/q_learning_seed{seed}.pt")
        write_csv(f"results/q_learning_train_seed{seed}.csv", train_log)
        write_csv(f"results/q_learning_eval_seed{seed}.csv", eval_log)
        print(f"[Q seed {seed}] saved model and logs", flush=True)


if __name__ == "__main__":
    main()
