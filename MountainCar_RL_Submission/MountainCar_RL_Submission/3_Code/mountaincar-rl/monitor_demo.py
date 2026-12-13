"""Simulated production run of the deployed controller (monitoring + maintenance loop).

Scenario (numbers in config.MONITORING):
  1. The trained Q-learning policy (v1) is deployed behind the SafeController.
  2. Normal operation: the ProductionMonitor tracks rolling success rate, episode length
     and how often the safety layer had to intervene.
  3. At `drift_episode` the position sensor loses calibration (reads 0.10 too low).
     The physics do not change - only what the controller sees.
  4. The monitor raises an alert -> SAFE MODE: the rule-based fallback takes over
     (it only uses velocity, so the faulty position sensor does not affect it).
  5. Root-cause analysis on the logged telemetry (system identification) estimates both
     the engine force and the sensor offset, so we know WHAT changed.
  6. Two candidate fixes are built and tested in the simulator with the diagnosed fault:
       A) recalibrate: subtract the estimated offset before the policy sees the state
       B) retrain: fine-tune the Q-table on the drifted observations
     Only a candidate that passes the validation gate can be deployed. The diagnosis decides:
     a sensor fault is fixed at its root (A); changed physics are handled by retraining (B).
  7. After the fix is deployed, metrics recover.

A "shadow" copy of v1 runs on the same episodes WITHOUT monitoring or safety layer,
to show what would have happened without this loop.

Outputs:
    results/monitoring_log.csv      one row per deployment episode
    results/monitoring_events.csv   drift, alert, diagnosis, validation, deploy
"""

import copy
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch

import config
from src.common import evaluate_policy, heuristic_policy, make_env, run_episode, set_global_seed
from src.deployment import (SOURCE_POLICY, ProductionMonitor, SafeController, SensorDrift,
                            calibrated, diagnose_drift)
from src.q_learning import QLearningAgent, train_q_learning

MC = config.MONITORING
VALIDATION_OFFSET = 70_000     # validation start states (separate from training and test seeds)
PRODUCTION_OFFSET = 200_000    # start states seen "in production"
MAX_SPEED = 0.07
NOMINAL_FORCE = 0.001           # MountainCar-v0 engine force the simulator was calibrated with


def drifted_env_fn(offset):
    return lambda: SensorDrift(make_env(), offset)


def served_episode(env, controller, seed):
    """Run one production episode through the safety layer, logging every step."""
    obs, _ = env.reset(seed=seed)
    sources, transitions = Counter(), []
    total_reward, t, terminated, truncated = 0.0, 0, False, False
    while not (terminated or truncated):
        action, source = controller.act(obs, t)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        hit_wall = next_obs[1] == 0.0 and obs[1] < 0
        clipped = bool(abs(next_obs[1]) >= MAX_SPEED - 1e-7 or hit_wall)
        transitions.append({"position": float(obs[0]), "velocity": float(obs[1]),
                            "action": int(action), "next_velocity": float(next_obs[1]),
                            "clipped": clipped})
        sources[source] += 1
        total_reward += reward
        obs, t = next_obs, t + 1
    return {"reward": total_reward, "length": t, "success": bool(terminated),
            "sources": sources, "transitions": transitions}


def build_candidates(v1, offset_estimate):
    """Candidate fixes, each tested in the simulator that reproduces the diagnosed fault."""
    env_fn = drifted_env_fn(offset_estimate)
    candidates = {}

    # A) Recalibrate the input pipeline, keep the trained policy unchanged
    pol_a = calibrated(v1.greedy_action, offset_estimate)
    known_a = calibrated(lambda o: int(v1.is_known_state(o)), offset_estimate)
    candidates["A: recalibrate sensor (v1 + calibration)"] = (pol_a, lambda o: bool(known_a(o)))

    # B) Retrain on the drifted observations (offline, in simulation only)
    v2 = copy.deepcopy(v1)
    hp = dict(episodes=MC["retrain_episodes"], epsilon_start=0.5, epsilon_end=0.01,
              epsilon_decay_fraction=0.5, eval_every=100, eval_episodes=20)
    v2, _, _ = train_q_learning(123, hp=hp, agent=v2, verbose=False, keep_best=True,
                                eval_seed_offset=VALIDATION_OFFSET + 500, env_fn=env_fn)
    candidates["B: retrain on drifted data (v2)"] = (v2.greedy_action, v2.is_known_state)

    results = {}
    for name, (policy, known) in candidates.items():
        results[name] = evaluate_policy(policy, 100, VALIDATION_OFFSET, env_fn=env_fn)
    return candidates, results


def main():
    torch.set_num_threads(1)
    set_global_seed(0)
    os.makedirs("results", exist_ok=True)

    v1 = QLearningAgent.load("models/q_learning_seed0.pt", seed=0)
    v1_validation = evaluate_policy(v1.greedy_action, 100, VALIDATION_OFFSET)
    print(f"v1 validation: success {v1_validation['success_rate']:.2f}, "
          f"avg steps {v1_validation['mean_length']:.1f}")

    controller = SafeController(v1.greedy_action, heuristic_policy, v1.is_known_state,
                                watchdog_step=MC["watchdog_step"])
    monitor = ProductionMonitor(MC["window"], MC["min_success_rate"],
                                baseline_length=v1_validation["mean_length"],
                                max_length_increase=MC["max_length_increase"])
    env = SensorDrift(make_env(), 0.0)
    shadow_env = SensorDrift(make_env(), 0.0)
    shadow_monitor = ProductionMonitor(MC["window"])

    state, version, deploy_at, pending = "normal", "v1", None, None
    recent_transitions, rows, events = [], [], []

    for ep in range(MC["total_episodes"]):
        if ep == MC["drift_episode"]:
            env.offset = shadow_env.offset = MC["sensor_offset"]
            events.append({"episode": ep, "event": "drift",
                           "detail": f"position sensor offset {MC['sensor_offset']:+.2f} "
                                     f"(unknown to the system)"})

        if deploy_at is not None and ep == deploy_at:
            name, (policy, known), val = pending
            controller = SafeController(policy, heuristic_policy, known,
                                        watchdog_step=MC["watchdog_step"])
            monitor.reset_window()
            monitor.baseline_length = val["mean_length"]
            state, version, deploy_at = "normal", name.split(":")[0].strip(), None
            events.append({"episode": ep, "event": "deploy_fix",
                           "detail": f"{name} deployed after canary; monitor window reset"})

        seed = PRODUCTION_OFFSET + ep
        res = served_episode(env, controller, seed)
        shadow = run_episode(shadow_env, v1.greedy_action, seed=seed)
        recent_transitions = (recent_transitions + [res["transitions"]])[-10:]

        intervention = 1.0 - res["sources"][SOURCE_POLICY] / res["length"]
        monitor.record(res["success"], res["length"], res["reward"], intervention)
        shadow_monitor.record(shadow["success"], shadow["length"], shadow["reward"], 0.0)

        if state == "normal":
            alerts = monitor.check_alerts()
            if alerts:
                state = "safe_mode"
                controller.safe_mode = True
                events.append({"episode": ep, "event": "alert", "detail": "; ".join(alerts)})
                events.append({"episode": ep, "event": "safe_mode",
                               "detail": "rule-based fallback takes over; on-call engineer paged"})
                diag = diagnose_drift([t for e in recent_transitions for t in e])
                events.append({"episode": ep, "event": "diagnosis",
                               "detail": f"engine force {diag['engine_force']:.6f} "
                                         f"(nominal 0.001000), sensor offset {diag['sensor_offset']:+.3f}"})
                print(f"[ep {ep}] ALERT {alerts} -> safe mode | diagnosis {diag}")
                candidates, val = build_candidates(v1, diag["sensor_offset"])
                for name, m in val.items():
                    ok = m["success_rate"] >= MC["min_success_rate"]
                    events.append({"episode": ep, "event": "validation_gate",
                                   "detail": f"{name}: success {m['success_rate']:.2f}, "
                                             f"avg steps {m['mean_length']:.1f} -> {'PASS' if ok else 'FAIL'}"})
                    print(f"   {name}: {m}")
                # Decide from the DIAGNOSIS, not only from the validation scores:
                #  - sensor fault  -> fix the root cause (recalibrate, candidate A). A model retrained on
                #    faulty readings (B) bakes the fault in and breaks again once the sensor is repaired.
                #  - physics changed (engine force off by >5%) -> retrain in the recalibrated simulator (B).
                passing = [n for n, m in val.items() if m["success_rate"] >= MC["min_success_rate"]]
                names = list(val.keys())
                sensor_fault = abs(diag["sensor_offset"]) >= 0.01
                physics_changed = abs(diag["engine_force"] - NOMINAL_FORCE) / NOMINAL_FORCE >= 0.05
                preferred = names[0] if sensor_fault and not physics_changed else names[1]
                if passing:
                    best = preferred if preferred in passing else passing[0]
                    if best == names[0]:
                        reason = "sensor fault diagnosed -> fix the root cause"
                    elif physics_changed:
                        reason = "physics changed -> retrain in the recalibrated simulator"
                    else:
                        reason = "no hardware change found -> policy problem, retrain"
                    events.append({"episode": ep, "event": "decision",
                                   "detail": f"chosen fix: {best} ({reason})"})
                    pending = (best, candidates[best], val[best])
                    deploy_at = ep + MC["fix_delay_episodes"]
                else:
                    events.append({"episode": ep, "event": "escalate",
                                   "detail": "no candidate passed: stay in safe mode, human review"})

        m, sm = monitor.metrics(), shadow_monitor.metrics()
        rows.append({
            "episode": ep, "sensor_offset": env.offset, "state": state, "version": version,
            "success": int(res["success"]), "length": res["length"], "reward": res["reward"],
            "steps_policy": res["sources"]["policy"], "steps_fallback": res["sources"]["fallback"],
            "steps_watchdog": res["sources"]["watchdog"],
            "steps_unknown_state": res["sources"]["unknown_state"],
            "intervention_share": round(intervention, 4),
            "rolling_success_rate": m["rolling_success_rate"],
            "rolling_avg_length": m["rolling_avg_length"],
            "rolling_intervention_rate": m["rolling_intervention_rate"],
            "shadow_success": int(shadow["success"]), "shadow_length": shadow["length"],
            "shadow_rolling_success_rate": sm["rolling_success_rate"],
            "shadow_rolling_avg_length": sm["rolling_avg_length"],
        })

    log = pd.DataFrame(rows)
    log.to_csv("results/monitoring_log.csv", index=False)
    pd.DataFrame(events).to_csv("results/monitoring_events.csv", index=False)

    drift = MC["drift_episode"]
    print("\nPhase summary (served system)")
    for name, df in [("before drift", log[log.episode < drift]),
                     ("drift, before alert", log[(log.episode >= drift) & (log.state == "normal") & (log.version == "v1")]),
                     ("safe mode (fallback)", log[log.state == "safe_mode"]),
                     ("after fix deployed", log[(log.version != "v1")])]:
        if len(df):
            print(f"  {name:24s} episodes {len(df):4d} | success {df.success.mean():.2f} | "
                  f"steps {df.length.mean():6.1f} | intervention {df.intervention_share.mean():.2f}")
    after = log[log.episode >= drift]
    print(f"  shadow v1 after drift    episodes {len(after):4d} | success {after.shadow_success.mean():.2f} | "
          f"steps {after.shadow_length.mean():6.1f}")
    print("\nEvents")
    print(pd.DataFrame(events).to_string(index=False))


if __name__ == "__main__":
    main()
