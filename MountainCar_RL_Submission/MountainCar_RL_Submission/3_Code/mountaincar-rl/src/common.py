"""Shared helpers: environment creation, seeding, baselines, evaluation, logging."""

from __future__ import annotations

import csv
import os
import random
from typing import Callable, Dict, List

import gymnasium as gym
import numpy as np
import torch

import config

# Action meanings in MountainCar-v0
PUSH_LEFT, NO_PUSH, PUSH_RIGHT = 0, 1, 2
ACTION_NAMES = {PUSH_LEFT: "push left", NO_PUSH: "no push", PUSH_RIGHT: "push right"}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(force: float | None = None, render_mode: str | None = None) -> gym.Env:
    """Create MountainCar-v0. `force` lets us simulate a weaker/stronger engine."""
    env = gym.make(config.ENV_ID, render_mode=render_mode)
    if force is not None:
        env.unwrapped.force = force
    return env


# ---------------------------------------------------------------------------
# Reference controllers (not learned) used as baselines and as the safe fallback
# ---------------------------------------------------------------------------
def heuristic_policy(obs: np.ndarray) -> int:
    """Hand-written rule: always push in the direction the car is already moving.
    This is the 'expert' controller we use as a safe fallback in deployment."""
    velocity = obs[1]
    return PUSH_RIGHT if velocity >= 0 else PUSH_LEFT


def make_random_policy(seed: int = 0) -> Callable[[np.ndarray], int]:
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(3))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def run_episode(env: gym.Env, policy: Callable[[np.ndarray], int], seed: int | None = None,
                record_trajectory: bool = False) -> Dict:
    obs, _ = env.reset(seed=seed)
    total_reward, steps, terminated, truncated = 0.0, 0, False, False
    trajectory = [obs.copy()] if record_trajectory else None
    actions = [] if record_trajectory else None
    while not (terminated or truncated):
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps += 1
        if record_trajectory:
            trajectory.append(obs.copy())
            actions.append(action)
    result = {"reward": total_reward, "length": steps, "success": bool(terminated)}
    if record_trajectory:
        result["trajectory"] = np.array(trajectory)
        result["actions"] = np.array(actions)
    return result


def evaluate_policy(policy: Callable[[np.ndarray], int], n_episodes: int, seed_offset: int,
                    force: float | None = None,
                    env_fn: Callable[[], gym.Env] | None = None) -> Dict[str, float]:
    """Run the policy greedily (no exploration) and summarise the production metrics.
    `env_fn` can supply a modified environment (e.g. with a drifted sensor)."""
    env = env_fn() if env_fn is not None else make_env(force=force)
    results = [run_episode(env, policy, seed=seed_offset + i) for i in range(n_episodes)]
    env.close()
    rewards = np.array([r["reward"] for r in results])
    lengths = np.array([r["length"] for r in results])
    successes = np.array([r["success"] for r in results])
    return {
        "success_rate": float(successes.mean()),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "mean_length": float(lengths.mean()),
        "n_episodes": n_episodes,
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def write_csv(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def linear_schedule(start: float, end: float, fraction: float, progress: float) -> float:
    """Linearly move from `start` to `end` during the first `fraction` of training."""
    if progress >= fraction:
        return end
    return start + (end - start) * (progress / fraction)
