"""Bonus agent: Deep Q-Network (DQN) with experience replay and a target network.

Instead of a table, a small neural network maps (position, velocity) -> 3 Q-values.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from src.common import evaluate_policy, linear_schedule, make_env, set_global_seed


class QNetwork(nn.Module):
    """Simple MLP: 2 inputs -> 128 -> 128 -> 3 outputs (one Q-value per action)."""

    def __init__(self, obs_low, obs_high, n_actions: int = 3, hidden_sizes=(128, 128)):
        super().__init__()
        # Store the observation range so inputs can be scaled to [-1, 1] inside the model
        self.register_buffer("obs_low", torch.as_tensor(obs_low, dtype=torch.float32))
        self.register_buffer("obs_high", torch.as_tensor(obs_high, dtype=torch.float32))
        layers, in_dim = [], len(obs_low)
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = 2.0 * (obs - self.obs_low) / (self.obs_high - self.obs_low) - 1.0
        return self.net(x)


class ReplayBuffer:
    """Fixed-size memory of past transitions; sampling at random breaks the
    correlation between consecutive steps and stabilises learning."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_obs[self.pos] = next_obs
        self.terminated[self.pos] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.rewards[idx]), torch.from_numpy(self.next_obs[idx]),
                torch.from_numpy(self.terminated[idx]))


class DQNAgent:
    def __init__(self, obs_low, obs_high, n_actions=3, hidden_sizes=(128, 128),
                 learning_rate=4e-3, discount=0.98, seed=0):
        self.n_actions = n_actions
        self.gamma = discount
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(obs_low, obs_high, n_actions, hidden_sizes)
        self.target = copy.deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.hidden_sizes = hidden_sizes

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray) -> int:
        q = self.online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    def start_episode(self):
        self._explore_steps_left = 0
        self._explore_action = 0

    def act_extended(self, obs: np.ndarray, epsilon: float, max_duration: int) -> int:
        """Temporally-extended epsilon-greedy ("ez-greedy").

        When the agent decides to explore, it commits to ONE random action for a random
        number of steps (1..max_duration) instead of changing action every step.
        Random jitter almost never builds enough momentum to reach the hilltop
        (0% in our test); long random pushes reach it in ~14% of episodes, which gives
        the network its first rewarding experiences.
        """
        if self._explore_steps_left > 0:
            self._explore_steps_left -= 1
            return self._explore_action
        if self.rng.random() < epsilon:
            self._explore_action = int(self.rng.integers(self.n_actions))
            self._explore_steps_left = int(self.rng.integers(1, max_duration + 1)) - 1
            return self._explore_action
        return self.greedy_action(obs)

    def train_step(self, batch) -> float:
        obs, actions, rewards, next_obs, terminated = batch
        q_values = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_obs).max(dim=1).values
            targets = rewards + self.gamma * (1.0 - terminated) * next_q
        loss = F.smooth_l1_loss(q_values, targets)  # Huber loss: robust to large errors
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: str):
        torch.save({"state_dict": self.online.state_dict(),
                    "obs_low": self.online.obs_low.numpy(),
                    "obs_high": self.online.obs_high.numpy(),
                    "hidden_sizes": self.hidden_sizes}, path)

    @classmethod
    def load(cls, path: str) -> "DQNAgent":
        data = torch.load(path, weights_only=False)
        agent = cls(data["obs_low"], data["obs_high"], hidden_sizes=data["hidden_sizes"])
        agent.online.load_state_dict(data["state_dict"])
        agent.sync_target()
        agent.online.eval()
        return agent


def train_dqn(seed: int, hp: Dict = None, verbose: bool = True
              ) -> Tuple[DQNAgent, List[Dict], List[Dict]]:
    """Train a DQN agent. Returns the best validated agent, the per-episode training log
    and the periodic greedy-evaluation log."""
    hp = dict(config.DQN, **(hp or {}))
    set_global_seed(seed)
    env = make_env()
    agent = DQNAgent(env.observation_space.low, env.observation_space.high,
                     n_actions=env.action_space.n, hidden_sizes=hp["hidden_sizes"],
                     learning_rate=hp["learning_rate"], discount=hp["discount"], seed=seed)
    buffer = ReplayBuffer(hp["buffer_size"], env.observation_space.shape[0], seed=seed)

    train_log, eval_log = [], []
    episode, ep_reward, ep_len = 0, 0.0, 0
    obs, _ = env.reset(seed=seed * 100_000)
    agent.start_episode()
    best_score, best_state = None, None
    start = time.time()

    for step in range(1, hp["total_steps"] + 1):
        epsilon = linear_schedule(hp["epsilon_start"], hp["epsilon_end"],
                                  hp["epsilon_decay_fraction"], step / hp["total_steps"])
        # Before learning starts we behave like epsilon = 1 (pure exploration)
        action = agent.act_extended(obs, 1.0 if step <= hp["learning_starts"] else epsilon,
                                    hp["explore_max_duration"])
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Only true goal-reaching ends the future; the 200-step time limit does not.
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
        ep_reward += reward
        ep_len += 1

        if step > hp["learning_starts"] and step % hp["train_freq"] == 0:
            for _ in range(hp["gradient_steps"]):
                agent.train_step(buffer.sample(hp["batch_size"]))
        if step % hp["target_update_interval"] == 0:
            agent.sync_target()

        if terminated or truncated:
            episode += 1
            train_log.append({"episode": episode, "step": step, "reward": ep_reward,
                              "length": ep_len, "success": int(terminated),
                              "epsilon": round(epsilon, 4)})
            ep_reward, ep_len = 0.0, 0
            obs, _ = env.reset(seed=seed * 100_000 + episode)
            agent.start_episode()

        if step % hp["eval_every_steps"] == 0:
            metrics = evaluate_policy(agent.greedy_action, hp["eval_episodes"],
                                      seed_offset=50_000 + seed * 1_000)
            eval_log.append({"step": step, "episode": episode, **metrics})
            # Keep the best checkpoint seen on the validation episodes ("model registry")
            score = (metrics["success_rate"], metrics["mean_reward"])
            if best_score is None or score > best_score:
                best_score = score
                best_state = copy.deepcopy(agent.online.state_dict())
            if verbose and step % hp.get("log_every_steps", hp["eval_every_steps"]) == 0:
                recent = train_log[-20:] or [{"reward": float("nan")}]
                print(f"[DQN seed {seed}] step {step:6d} | ep {episode:4d} | eps {epsilon:.3f} | "
                      f"train reward {np.mean([r['reward'] for r in recent]):7.1f} | "
                      f"greedy success {metrics['success_rate']:.2f} | "
                      f"greedy reward {metrics['mean_reward']:7.1f} | {time.time() - start:5.0f}s",
                      flush=True)
    env.close()
    # Deploy the best validated checkpoint, not simply the last one: DQN can get
    # worse late in training ("catastrophic forgetting"), see report section 8.
    if best_state is not None:
        agent.online.load_state_dict(best_state)
        agent.sync_target()
    return agent, train_log, eval_log
