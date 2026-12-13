"""Baseline agent: tabular Q-learning with a discretised state space.

The Q-table is a PyTorch tensor of shape (position_bins, velocity_bins, n_actions).
Each cell holds the agent's current estimate of "how good is this action in this state".
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch

import config
from src.common import evaluate_policy, linear_schedule, make_env, set_global_seed


class Discretizer:
    """Turns the continuous (position, velocity) into a pair of bucket indices."""

    def __init__(self, low: np.ndarray, high: np.ndarray, bins: Tuple[int, int]):
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.bins = np.asarray(bins)

    def __call__(self, obs: np.ndarray) -> Tuple[int, int]:
        ratio = (np.asarray(obs, dtype=np.float64) - self.low) / (self.high - self.low)
        idx = np.clip((ratio * self.bins).astype(int), 0, self.bins - 1)
        return int(idx[0]), int(idx[1])


class QLearningAgent:
    def __init__(self, obs_low, obs_high, n_actions: int = 3, bins=(20, 20),
                 learning_rate: float = 0.1, discount: float = 0.99, seed: int = 0):
        self.discretize = Discretizer(obs_low, obs_high, bins)
        self.n_actions = n_actions
        self.alpha = learning_rate
        self.gamma = discount
        self.rng = np.random.default_rng(seed)
        # Q-values start at 0. Every step costs -1, so untried actions look attractive
        # ("optimism in the face of uncertainty"), which helps exploration.
        self.q_table = torch.zeros((*bins, n_actions), dtype=torch.float32)
        # How often each discrete state was visited during training. Used later in
        # deployment to detect states the agent has (almost) never seen.
        self.visit_counts = torch.zeros(bins, dtype=torch.int64)

    # -- acting --------------------------------------------------------------
    def greedy_action(self, obs: np.ndarray) -> int:
        i, j = self.discretize(obs)
        values = self.q_table[i, j].tolist()
        best = max(values)
        candidates = [a for a, v in enumerate(values) if v == best]
        return candidates[0] if len(candidates) == 1 else int(self.rng.choice(candidates))

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy: explore with probability epsilon, otherwise exploit."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # -- learning ------------------------------------------------------------
    def update(self, obs, action, reward, next_obs, terminated: bool) -> None:
        i, j = self.discretize(obs)
        ni, nj = self.discretize(next_obs)
        self.visit_counts[i, j] += 1
        old = self.q_table[i, j, action].item()
        # If the goal was reached there is no future; otherwise add the discounted
        # value of the best next action. (Time-limit truncation is NOT treated as
        # the end of the world, so we still bootstrap in that case.)
        future = 0.0 if terminated else self.gamma * self.q_table[ni, nj].max().item()
        target = reward + future
        self.q_table[i, j, action] = old + self.alpha * (target - old)

    def is_known_state(self, obs: np.ndarray, min_visits: int = 1) -> bool:
        i, j = self.discretize(obs)
        return bool(self.visit_counts[i, j].item() >= min_visits)

    # -- persistence ---------------------------------------------------------
    def save(self, path: str) -> None:
        torch.save({
            "q_table": self.q_table,
            "visit_counts": self.visit_counts,
            "low": self.discretize.low,
            "high": self.discretize.high,
            "bins": tuple(int(b) for b in self.discretize.bins),
            "alpha": self.alpha,
            "gamma": self.gamma,
        }, path)

    @classmethod
    def load(cls, path: str, seed: int = 0) -> "QLearningAgent":
        data = torch.load(path, weights_only=False)
        agent = cls(data["low"], data["high"], bins=data["bins"],
                    learning_rate=data["alpha"], discount=data["gamma"], seed=seed)
        agent.q_table = data["q_table"]
        agent.visit_counts = data["visit_counts"]
        return agent


def train_q_learning(seed: int, hp: Dict = None, force: float | None = None,
                     agent: QLearningAgent | None = None, verbose: bool = True,
                     keep_best: bool = False, eval_seed_offset: int | None = None,
                     env_fn=None) -> Tuple[QLearningAgent, List[Dict], List[Dict]]:
    """Train (or fine-tune, if `agent` is given) a Q-learning agent.

    If `keep_best` is True the Q-table with the best periodic greedy evaluation is
    returned instead of the last one (the "model registry" keeps the best validated
    checkpoint). Returns the agent, a per-episode training log and a periodic
    greedy-evaluation log.
    """
    hp = dict(config.Q_LEARNING, **(hp or {}))
    set_global_seed(seed)
    env = env_fn() if env_fn is not None else make_env(force=force)
    if agent is None:
        agent = QLearningAgent(env.observation_space.low, env.observation_space.high,
                               n_actions=env.action_space.n, bins=hp["bins"],
                               learning_rate=hp["learning_rate"], discount=hp["discount"],
                               seed=seed)
    episodes = hp["episodes"]
    train_log, eval_log = [], []
    best_score, best_q = None, None
    if eval_seed_offset is None:
        eval_seed_offset = 50_000 + seed * 1_000
    start = time.time()

    for ep in range(episodes):
        epsilon = linear_schedule(hp["epsilon_start"], hp["epsilon_end"],
                                  hp["epsilon_decay_fraction"], ep / episodes)
        obs, _ = env.reset(seed=seed * 100_000 + ep)
        total_reward, steps, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            action = agent.act(obs, epsilon)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)
            obs = next_obs
            total_reward += reward
            steps += 1
        train_log.append({"episode": ep + 1, "reward": total_reward, "length": steps,
                          "success": int(terminated), "epsilon": round(epsilon, 4)})

        if (ep + 1) % hp["eval_every"] == 0:
            metrics = evaluate_policy(agent.greedy_action, hp["eval_episodes"],
                                      seed_offset=eval_seed_offset, force=force, env_fn=env_fn)
            eval_log.append({"episode": ep + 1, **metrics})
            score = (metrics["success_rate"], metrics["mean_reward"])
            if keep_best and (best_score is None or score > best_score):
                best_score, best_q = score, agent.q_table.clone()
            if verbose and (ep + 1) % hp.get("log_every", hp["eval_every"]) == 0:
                recent = train_log[-hp["eval_every"]:]
                print(f"[Q seed {seed}] ep {ep + 1:5d} | eps {epsilon:.3f} | "
                      f"train reward {np.mean([r['reward'] for r in recent]):7.1f} | "
                      f"greedy success {metrics['success_rate']:.2f} | "
                      f"greedy reward {metrics['mean_reward']:7.1f} | {time.time() - start:5.0f}s",
                      flush=True)
    env.close()
    if keep_best and best_q is not None:
        agent.q_table = best_q
    return agent, train_log, eval_log
