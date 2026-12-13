"""Create every figure used in the report and slides (run after training + evaluate.py).

Outputs go to figures/.
"""

import numpy as np
import torch

import config
from src.common import heuristic_policy
from src.dqn import DQNAgent
from src.figures import (plot_architecture, plot_dqn_curve, plot_filmstrip, plot_final_evaluation,
                         plot_policy_maps, plot_q_learning_curve, plot_robustness,
                         plot_sample_efficiency, plot_trajectories, record_frames, save_gif)
from src.q_learning import QLearningAgent


def main():
    torch.set_num_threads(1)
    hp = config.Q_LEARNING
    paths = [
        plot_q_learning_curve(epsilon_end_episode=int(hp["episodes"] * hp["epsilon_decay_fraction"])),
        plot_dqn_curve(),
        plot_sample_efficiency(),
        plot_final_evaluation(),
        plot_robustness(),
        plot_architecture(),
    ]

    q = QLearningAgent.load("models/q_learning_seed0.pt", seed=0)
    d = DQNAgent.load("models/dqn_seed0.pt")
    tr = np.load("results/example_trajectories.npz")
    trajectories = {"Q-learning": tr["Q_learning_states"], "DQN": tr["DQN_states"],
                    "Rule-based": tr["Rule_based_states"]}
    q_map = lambda obs: q.greedy_action(obs) if q.is_known_state(obs) else -1  # white = never visited
    paths.append(plot_policy_maps({"Q-learning": q_map, "DQN": d.greedy_action,
                                   "Rule-based": heuristic_policy}, trajectories))
    paths.append(plot_trajectories(trajectories))

    frames = record_frames(d.greedy_action, seed=config.EVAL_SEED_OFFSET)
    paths.append(save_gif(frames))
    paths.append(plot_filmstrip(frames))
    print("\n".join(paths))


if __name__ == "__main__":
    main()
