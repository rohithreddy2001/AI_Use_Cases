"""Deployment-side components: the safety layer around the learned policy and the
production monitor that watches it.

These are deliberately simple so they can run on an edge controller.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np

# Who chose the action (logged for every step so incidents can be audited)
SOURCE_POLICY, SOURCE_FALLBACK, SOURCE_WATCHDOG, SOURCE_OOD, SOURCE_HUMAN = (
    "policy", "fallback", "watchdog", "unknown_state", "human")


class SafeController:
    """Wraps the learned policy with guard rails.

    Priority of control (highest first):
      1. Human override      - an operator can take control at any time
      2. Safe mode           - the monitor switched the whole system to the fallback
      3. Unknown-state guard - the policy is in a state it (almost) never saw in training
      4. Watchdog            - the climb is taking too long, hand over to the fallback
      5. Learned policy      - normal operation
    """

    def __init__(self, policy: Callable[[np.ndarray], int],
                 fallback: Callable[[np.ndarray], int],
                 is_known_state: Optional[Callable[[np.ndarray], bool]] = None,
                 watchdog_step: int = 170):
        self.policy = policy
        self.fallback = fallback
        self.is_known_state = is_known_state
        self.watchdog_step = watchdog_step
        self.safe_mode = False
        self.human_action: Optional[int] = None

    def set_human_override(self, action: Optional[int]) -> None:
        """Operator command. Pass None to release control back to the system."""
        self.human_action = action

    def act(self, obs: np.ndarray, step_in_episode: int):
        if self.human_action is not None:
            return self.human_action, SOURCE_HUMAN
        if self.safe_mode:
            return self.fallback(obs), SOURCE_FALLBACK
        if self.is_known_state is not None and not self.is_known_state(obs):
            return self.fallback(obs), SOURCE_OOD
        if step_in_episode >= self.watchdog_step:
            return self.fallback(obs), SOURCE_WATCHDOG
        return self.policy(obs), SOURCE_POLICY


class ProductionMonitor:
    """Rolling production metrics + simple alert rules.

    Metrics: success rate, average episode length, average reward and the share of
    steps where the safety layer had to step in (intervention rate).
    """

    def __init__(self, window: int = 50, min_success_rate: float = 0.9,
                 baseline_length: Optional[float] = None, max_length_increase: float = 0.25):
        self.window = window
        self.min_success_rate = min_success_rate
        self.baseline_length = baseline_length
        self.max_length_increase = max_length_increase
        self.success = deque(maxlen=window)
        self.length = deque(maxlen=window)
        self.reward = deque(maxlen=window)
        self.interventions = deque(maxlen=window)

    def reset_window(self) -> None:
        """Start a fresh window, e.g. after a new model version is deployed."""
        for d in (self.success, self.length, self.reward, self.interventions):
            d.clear()

    def record(self, success: bool, length: int, reward: float, intervention_share: float) -> None:
        self.success.append(float(success))
        self.length.append(length)
        self.reward.append(reward)
        self.interventions.append(intervention_share)

    def metrics(self) -> Dict[str, float]:
        if not self.success:
            return {}
        return {
            "rolling_success_rate": float(np.mean(self.success)),
            "rolling_avg_length": float(np.mean(self.length)),
            "rolling_avg_reward": float(np.mean(self.reward)),
            "rolling_intervention_rate": float(np.mean(self.interventions)),
        }

    def check_alerts(self) -> List[str]:
        """Only judge once the window is full, so a single bad episode cannot trigger."""
        if len(self.success) < self.window:
            return []
        m, alerts = self.metrics(), []
        if m["rolling_success_rate"] < self.min_success_rate:
            alerts.append(f"success rate {m['rolling_success_rate']:.2f} < {self.min_success_rate:.2f}")
        if self.baseline_length is not None:
            limit = self.baseline_length * (1 + self.max_length_increase)
            if m["rolling_avg_length"] > limit:
                alerts.append(f"avg episode length {m['rolling_avg_length']:.1f} > {limit:.1f} "
                              f"(baseline +{self.max_length_increase:.0%})")
        return alerts


class SensorDrift(gym.ObservationWrapper):
    """Simulates a mis-calibrated position sensor: the controller sees position + offset.
    (The physics are unchanged - only what the controller *observes* is wrong.)"""

    def __init__(self, env: gym.Env, offset: float = 0.0):
        super().__init__(env)
        self.offset = offset

    def observation(self, obs):
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[0] += self.offset
        return obs


def calibrated(policy: Callable[[np.ndarray], int], offset: float) -> Callable[[np.ndarray], int]:
    """Pre-processing patch: remove a known sensor offset before the policy sees the state."""
    correction = np.array([offset, 0.0], dtype=np.float32)
    return lambda obs: policy(np.asarray(obs, dtype=np.float32) - correction)


def diagnose_drift(transitions: List[Dict], gravity: float = 0.0025, max_offset: float = 0.3):
    """Root-cause analysis from production telemetry (system identification).

    MountainCar physics:  v_next - v = push * force - gravity * cos(3 * true_position)
    with push = action - 1 and true_position = observed_position - sensor_offset.

    For every candidate sensor offset we fit the engine force by least squares and keep
    the pair with the smallest error. Result tells us WHICH part changed:
      * force differs from nominal  -> the machine itself changed  -> retrain in a recalibrated simulator
      * offset differs from 0       -> the sensor drifted          -> recalibrate the sensor / input pipeline
    Steps where the velocity was clipped or the car hit the left wall are skipped.
    """
    rows = [t for t in transitions if not t["clipped"]]
    p = np.array([t["position"] for t in rows])
    dv = np.array([t["next_velocity"] - t["velocity"] for t in rows])
    push = np.array([t["action"] - 1 for t in rows], dtype=float)
    best = None
    for offset in np.arange(-max_offset, max_offset + 1e-9, 0.0005):
        y = dv + gravity * np.cos(3 * (p - offset))       # = push * force
        force = float((push @ y) / (push @ push))
        sse = float(np.sum((y - push * force) ** 2))
        if best is None or sse < best[2]:
            best = (float(offset), force, sse)
    return {"sensor_offset": round(best[0], 4), "engine_force": best[1]}
