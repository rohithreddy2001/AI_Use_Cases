# Autonomous Energy Control with Reinforcement Learning (MountainCar-v0)

Project 1 – Reinforcement Learning

An RL controller learns to drive an under-powered car up a steep hill. It has to swing away from
the goal first to build momentum, which makes this a **delayed-reward** problem. The project covers the
whole system, not only the model: simulator → training → policy registry → deployment with a safety layer
→ production monitoring, plus drift detection and diagnosis.

| | |
|---|---|
| Environment | Gymnasium `MountainCar-v0` |
| Baseline agent | Tabular Q-learning, 20 × 20 state grid, Q-table stored as a PyTorch tensor |
| Bonus agent | DQN (PyTorch MLP 2 → 128 → 128 → 3, replay buffer, target network) |
| Reference | Rule-based controller ("push in the direction of motion"), also the safe fallback |
| Seeds | 5 per agent, results reported as mean ± std |

## Quick start (Google Colab, recommended)

1. Open `MountainCar_RL_Project.ipynb` in Google Colab (File → Upload notebook).
2. `Runtime → Run all`. A CPU runtime is enough. The full run takes about 15–20 minutes
   (set `QUICK_RUN = True` in the config cell for a ~5 minute test).
3. The last cell downloads a zip with all results, figures and trained models.

The notebook is self-contained: it holds the same code as the `src/` modules below.

## Run locally (scripts)

```bash
pip install -r requirements.txt
python train_q_learning.py     # ~6 min, models/ + results/
python train_dqn.py            # ~8 min
python evaluate.py             # final test on 100 unseen start states + engine-wear robustness
python make_figures.py         # all plots in figures/
python monitor_demo.py         # deployment simulation: drift -> alert -> safe mode -> diagnosis -> fix
```

Or run everything with `bash run_all.sh`.

## Repository layout

```
config.py                 all hyperparameters (one place, used by code, report and slides)
src/common.py             environment, rule-based controller, evaluation, logging
src/q_learning.py         tabular Q-learning agent (baseline)
src/dqn.py                DQN agent with temporally-extended epsilon-greedy exploration (bonus)
src/deployment.py         SafeController (human override, safe mode, unknown-state guard, watchdog),
                          ProductionMonitor (rolling metrics + alert rules), sensor-drift simulation,
                          drift diagnosis (system identification)
src/figures.py            all plots
train_q_learning.py       train baseline for all seeds
train_dqn.py              train bonus agent for all seeds
evaluate.py               final evaluation + robustness to engine wear
make_figures.py           create figures/
monitor_demo.py           simulated production run with monitoring and maintenance loop
MountainCar_RL_Project.ipynb   Colab notebook with everything above, already executed
results/                  CSV logs, evaluation tables, monitoring log and events
figures/                  learning curves, policy maps, architecture diagram, monitoring timeline, GIF
models/                   trained Q-tables and DQN weights
```

## Results

Greedy policies on 100 start states never used in training or checkpoint selection
(learned agents: mean ± std over 5 seeds; full numbers in `results/evaluation_summary.csv`):

| Controller | Success rate | Avg. steps per climb |
|---|---|---|
| DQN (bonus) | 100% ± 0 | 104.8 ± 3.1 |
| Rule-based controller | 100% | 119.5 |
| Q-learning (baseline) | 99.4% ± 0.9 | 127.7 ± 5.4 |
| Random | 0% | 200 |

Monitoring demo (`results/monitoring_events.csv`): a −0.10 position-sensor drift at episode 300 is caught
by the episode-length rule at episode 333, the rule-based fallback takes over, diagnosis finds the exact
offset from telemetry, and the recalibrated policy is back at baseline (128 steps) from episode 433.

## Reproducibility

All randomness is seeded (`config.SEEDS`), and training, validation, test and "production" start states
use separate seed ranges. Numbers can differ slightly across library versions.
