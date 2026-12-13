"""Train the bonus DQN agent on MountainCar-v0 for several seeds.

Usage:
    python train_dqn.py                 # all seeds from config.SEEDS
    python train_dqn.py --seeds 0       # one seed
    python train_dqn.py --steps 30000   # quick test

Outputs:
    models/dqn_seed{N}.pt           best validated network weights
    results/dqn_train_seed{N}.csv   reward / length / success per training episode
    results/dqn_eval_seed{N}.csv    periodic greedy evaluation during training
"""

import argparse
import json
import os

import torch

import config
from src.common import write_csv
from src.dqn import train_dqn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    parser.add_argument("--steps", type=int, default=config.DQN["total_steps"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    hp = dict(config.DQN, total_steps=args.steps)
    with open("results/dqn_config.json", "w") as f:
        json.dump(hp, f, indent=2)

    for seed in args.seeds:
        agent, train_log, eval_log = train_dqn(seed, hp=hp)
        agent.save(f"models/dqn_seed{seed}.pt")
        write_csv(f"results/dqn_train_seed{seed}.csv", train_log)
        write_csv(f"results/dqn_eval_seed{seed}.csv", eval_log)
        print(f"[DQN seed {seed}] saved model and logs", flush=True)


if __name__ == "__main__":
    main()
