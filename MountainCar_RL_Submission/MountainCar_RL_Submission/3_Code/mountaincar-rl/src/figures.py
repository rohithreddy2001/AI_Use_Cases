"""All figures for the report and slides (static PNGs, consistent style)."""

from __future__ import annotations

import glob
import os
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

# ---- style ------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"Q-learning": "#257de0", "DQN": "#f47230", "Rule-based": "#00b894", "Random": "#9c9c9c"}
ACTION_COLORS = ["#2370cd", "#c2c2c2", "#ec4647"]       # push left / no push / push right
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}

matplotlib.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
    "font.family": "DejaVu Sans", "figure.dpi": 110, "savefig.dpi": 160,
})


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _load_runs(results_dir, pattern):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, pattern))):
        seed = int(re.search(r"seed(\d+)", path).group(1))
        runs[seed] = pd.read_csv(path)
    return runs


def _band(ax, x, values, color, label):
    mean, std = values.mean(axis=0), values.std(axis=0)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=color, label=label)
    return mean


def _summary(results_dir):
    return pd.read_csv(os.path.join(results_dir, "evaluation_summary.csv")).set_index("method")


# ---- 1. Q-learning learning curve (the required plot) -------------------------
def plot_q_learning_curve(results_dir="results", out="figures/learning_curve_q_learning.png",
                          window=100, epsilon_end_episode=None):
    train = _load_runs(results_dir, "q_learning_train_seed*.csv")
    evals = _load_runs(results_dir, "q_learning_eval_seed*.csv")
    summary = _summary(results_dir)
    n = min(len(df) for df in train.values())
    ma = np.stack([df["reward"].rolling(window, min_periods=1).mean().values[:n] for df in train.values()])
    x = np.arange(1, n + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    _band(ax1, x, ma, COLORS["Q-learning"], f"Q-learning, training reward ({window}-episode average)")
    rb = summary.loc["Rule-based", "mean_reward_mean"]
    ax1.axhline(rb, color=COLORS["Rule-based"], linestyle="--", linewidth=1.2)
    ax1.text(n, rb + 2, f"rule-based controller ({rb:.0f})", ha="right", va="bottom",
             color=INK2, fontsize=9)
    ax1.axhline(-200, color=COLORS["Random"], linestyle=":", linewidth=1.2)
    ax1.text(n, -198.5, "random / never reaches goal (-200)", ha="right", va="bottom", color=INK2, fontsize=9)
    ax1.set_ylabel("Reward per episode\n(= minus steps used)")
    ax1.set_ylim(-205, -100)
    ax1.set_title(f"Q-learning learns to climb the hill (mean ± std over {len(train)} seeds)")
    ax1.legend(loc="upper left")

    ex = evals[next(iter(evals))]["episode"].values
    sr = np.stack([df["success_rate"].values for df in evals.values()]) * 100
    _band(ax2, ex, sr, COLORS["Q-learning"], "greedy policy (no exploration), 20 test runs")
    ax2.set_ylabel("Success rate (%)")
    ax2.set_xlabel("Training episode")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="upper left")
    if epsilon_end_episode:
        for ax in (ax1, ax2):
            ax.axvline(epsilon_end_episode, color=INK2, linestyle=":", linewidth=1)
        ax2.text(epsilon_end_episode - 60, 12, "exploration ε reaches\nits minimum (0.01) →",
                 color=INK2, fontsize=8.5, va="center", ha="right")
    return _save(fig, out)


# ---- 2. DQN learning curve ---------------------------------------------------
def plot_dqn_curve(results_dir="results", out="figures/learning_curve_dqn.png"):
    evals = _load_runs(results_dir, "dqn_eval_seed*.csv")
    summary = _summary(results_dir)
    steps = evals[next(iter(evals))]["step"].values / 1000
    rew = np.stack([df["mean_reward"].values for df in evals.values()])
    sr = np.stack([df["success_rate"].values for df in evals.values()]) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.0), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    _band(ax1, steps, rew, COLORS["DQN"], "DQN, greedy policy reward (20 test runs)")
    rb = summary.loc["Rule-based", "mean_reward_mean"]
    ax1.axhline(rb, color=COLORS["Rule-based"], linestyle="--", linewidth=1.2)
    ax1.text(steps[-1], rb + 2, f"rule-based controller ({rb:.0f})", ha="right", va="bottom",
             color=INK2, fontsize=9)
    ax1.set_ylim(-205, -90)
    ax1.set_ylabel("Reward per episode")
    ax1.set_title(f"DQN (bonus): learning progress (mean ± std over {len(evals)} seeds)")
    ax1.legend(loc="upper left")
    _band(ax2, steps, sr, COLORS["DQN"], "success rate")
    ax2.set_ylim(-5, 105)
    ax2.set_ylabel("Success rate (%)")
    ax2.set_xlabel("Environment steps (thousands)")
    return _save(fig, out)


# ---- 3. Sample efficiency: both agents on one step axis ------------------------
def plot_sample_efficiency(results_dir="results", out="figures/sample_efficiency.png"):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for method, prefix in [("Q-learning", "q_learning"), ("DQN", "dqn")]:
        train = _load_runs(results_dir, f"{prefix}_train_seed*.csv")
        evals = _load_runs(results_dir, f"{prefix}_eval_seed*.csv")
        curves = []
        for seed, ev in evals.items():
            if "step" in ev:
                s = ev["step"].values
            else:
                cum = train[seed]["length"].cumsum().values
                s = cum[ev["episode"].values - 1]
            curves.append((s, ev["success_rate"].values * 100))
        grid = np.logspace(3.5, np.log10(min(c[0][-1] for c in curves)), 60)
        vals = np.stack([np.interp(grid, s, v) for s, v in curves])
        _band(ax, grid, vals, COLORS[method], method)
        ax.text(grid[-1] * 1.05, vals.mean(axis=0)[-1], method, color=INK, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Environment steps used for training (log scale)")
    ax.set_ylabel("Greedy success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Sample efficiency: DQN needs far fewer interactions than tabular Q-learning")
    ax.legend(loc="upper left")
    return _save(fig, out)


# ---- 4. Final evaluation comparison --------------------------------------------
def plot_final_evaluation(results_dir="results", out="figures/final_evaluation.png"):
    s = _summary(results_dir)
    order = [m for m in ["Random", "Q-learning", "DQN", "Rule-based"] if m in s.index]
    colors = [COLORS[m] for m in order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    sr = s.loc[order, "success_rate_mean"] * 100
    ax1.bar(order, sr, yerr=s.loc[order, "success_rate_std"] * 100, color=colors, width=0.6,
            capsize=3, error_kw={"ecolor": INK2, "elinewidth": 1})
    for i, v in enumerate(sr):
        ax1.text(i, v + 3, f"{v:.0f}%", ha="center", color=INK, fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Success rate (%)")
    ax1.set_title("Reaches the hilltop")
    ln = s.loc[order, "mean_length_mean"]
    ax2.bar(order, ln, yerr=s.loc[order, "mean_length_std"], color=colors, width=0.6,
            capsize=3, error_kw={"ecolor": INK2, "elinewidth": 1})
    for i, v in enumerate(ln):
        ax2.text(i, v + 5, f"{v:.0f}", ha="center", color=INK, fontsize=9)
    ax2.set_ylim(0, 225)
    ax2.set_ylabel("Average steps per episode\n(lower = more efficient)")
    ax2.set_title("Time / energy needed")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    fig.suptitle("Final evaluation: greedy policies on 100 unseen start states "
                 "(error bars = std over seeds)", x=0.01, ha="left", fontsize=10, color=INK2, y=1.02)
    fig.tight_layout()
    return _save(fig, out)


# ---- 5. Policy maps ------------------------------------------------------------
def plot_policy_maps(policies: dict, trajectories: dict, out="figures/policy_maps.png", res=120):
    """policies: {name: greedy_action_fn}; trajectories: {name: states array}."""
    """A policy may return -1 for states it never visited during training (shown white)."""
    from matplotlib.colors import ListedColormap
    pos = np.linspace(-1.2, 0.6, res)
    vel = np.linspace(-0.07, 0.07, res)
    cmap = ListedColormap(["#ffffff"] + ACTION_COLORS)
    fig, axes = plt.subplots(1, len(policies), figsize=(5.2 * len(policies), 4.4), squeeze=False)
    for ax, (name, policy) in zip(axes[0], policies.items()):
        grid = np.array([[policy(np.array([p, v], dtype=np.float32)) for p in pos] for v in vel])
        ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=-1, vmax=2,
                  extent=[pos[0], pos[-1], vel[0], vel[-1]], interpolation="nearest")
        if name in trajectories:
            t = trajectories[name]
            ax.plot(t[:, 0], t[:, 1], color=INK, linewidth=1.3)
            ax.plot(t[0, 0], t[0, 1], "o", color="white", markeredgecolor=INK, markersize=7)
            ax.plot(t[-1, 0], t[-1, 1], "*", color="white", markeredgecolor=INK, markersize=12)
        ax.axvline(0.5, color=INK, linestyle="--", linewidth=1)
        ax.text(0.49, 0.064, "goal", ha="right", color=INK, fontsize=9)
        ax.set_title(f"{name}: chosen action per state")
        ax.set_xlabel("Position")
        ax.set_ylabel("Velocity")
        ax.grid(False)
    handles = [Patch(color=c, label=l) for c, l in zip(ACTION_COLORS, ["push left", "no push", "push right"])]
    handles += [Patch(facecolor="white", edgecolor=AXIS, label="never visited in training")]
    handles += [Line2D([], [], color=INK, label="one greedy episode"),
                Line2D([], [], marker="o", color="white", markeredgecolor=INK, linestyle="", label="start"),
                Line2D([], [], marker="*", color="white", markeredgecolor=INK, markersize=11,
                       linestyle="", label="goal reached")]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return _save(fig, out)


# ---- 6. Trajectories over time ---------------------------------------------------
def plot_trajectories(trajectories: dict, out="figures/trajectories.png"):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for name, t in trajectories.items():
        ax.plot(np.arange(len(t)), t[:, 0], color=COLORS[name], label=f"{name} ({len(t) - 1} steps)")
    ax.axhline(0.5, color=INK, linestyle="--", linewidth=1)
    ax.text(1, 0.52, "goal (hilltop)", color=INK, fontsize=9, va="bottom")
    ax.axhline(-np.pi / 6, color=INK2, linestyle=":", linewidth=1)
    ax.text(1, -np.pi / 6 - 0.03, "valley bottom", color=INK2, fontsize=9, va="top")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Car position")
    ax.set_title("Same start state: every controller first swings away from the goal to build momentum")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92))
    return _save(fig, out)


# ---- 7. Robustness to engine wear -------------------------------------------------
def plot_robustness(results_dir="results", out="figures/robustness_engine_wear.png"):
    df = pd.read_csv(os.path.join(results_dir, "robustness.csv"))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for method in ["Q-learning", "DQN", "Rule-based"]:
        d = df[df.method == method].groupby("force")["success_rate"].agg(["mean", "std"]).fillna(0)
        x = (1 - d.index.values / 0.001) * 100
        ax.fill_between(x, (d["mean"] - d["std"]) * 100, (d["mean"] + d["std"]) * 100,
                        color=COLORS[method], alpha=0.12, linewidth=0)
        ax.plot(x, d["mean"] * 100, marker="o", markersize=5, color=COLORS[method], label=method)
    ax.set_xlabel("Engine wear: motor force reduction vs. training (%)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Robustness: every controller degrades once the motor loses more than ~15% of its force")
    ax.legend(loc="lower left")
    return _save(fig, out)


# ---- 8. Monitoring timeline ----------------------------------------------------------
def plot_monitoring(results_dir="results", out="figures/monitoring_timeline.png", min_success=0.9):
    log = pd.read_csv(os.path.join(results_dir, "monitoring_log.csv"))
    ev = pd.read_csv(os.path.join(results_dir, "monitoring_events.csv"))
    first = lambda name: int(ev[ev.event == name].episode.iloc[0]) if (ev.event == name).any() else None
    drift, alert, deploy = first("drift"), first("alert"), first("deploy_fix")
    m = re.search(r"length [\d.]+ > ([\d.]+)", " ".join(ev.detail.astype(str)))
    length_limit = float(m.group(1)) if m else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                   gridspec_kw={"hspace": 0.12, "height_ratios": [3, 2]})
    ax1.plot(log.episode, log.shadow_rolling_avg_length, color=COLORS["DQN"],
             label="same policy without monitoring (shadow)")
    ax1.plot(log.episode, log.rolling_avg_length, color=COLORS["Q-learning"],
             label="deployed system with monitoring + safety layer")
    if length_limit:
        ax1.axhline(length_limit, color=STATUS["critical"], linestyle=":", linewidth=1)
        ax1.text(log.episode.max(), length_limit + 1.5, "alert threshold: validated baseline +25%",
                 color=STATUS["critical"], fontsize=8.5, ha="right", va="bottom")
    ax1.set_ylabel("Rolling avg. steps per episode\n(last 50 episodes)")
    ax1.legend(loc="lower right", bbox_to_anchor=(1, 0.27))

    ax2.plot(log.episode, log.shadow_rolling_success_rate * 100, color=COLORS["DQN"])
    ax2.plot(log.episode, log.rolling_success_rate * 100, color=COLORS["Q-learning"])
    ax2.axhline(min_success * 100, color=STATUS["critical"], linestyle=":", linewidth=1)
    ax2.text(log.episode.max(), min_success * 100 + 0.6, f"alert threshold {min_success:.0%}",
             color=STATUS["critical"], fontsize=8.5, ha="right", va="bottom")
    low = min(log.rolling_success_rate.min(), log.shadow_rolling_success_rate.min()) * 100
    ax2.set_ylim(max(0, min(85, low - 8)), 102)
    ax2.set_ylabel("Rolling success\nrate (%)")
    ax2.set_xlabel("Deployment episode")

    for ax in (ax1, ax2):
        if alert is not None:
            end = deploy if deploy is not None else log.episode.max()
            ax.axvspan(alert, end, color=STATUS["warning"], alpha=0.15, linewidth=0)
        for x, color, style in [(drift, INK2, "--"), (alert, STATUS["critical"], "-"),
                                (deploy, STATUS["good"], "-")]:
            if x is not None:
                ax.axvline(x, color=color, linestyle=style, linewidth=1.1)
    labels = [(drift, -4, "right", "① sensor drift\nstarts", INK2),
              (alert, 4, "left", "② alert:\nsafe mode", STATUS["critical"]),
              (deploy, 4, "left", "③ validated fix\ndeployed", STATUS["good"])]
    for x, dx, ha, text, color in labels:
        if x is not None:
            ax1.text(x + dx, 1.01, text, color=color, fontsize=8.5, va="bottom", ha=ha,
                     linespacing=1.1, transform=ax1.get_xaxis_transform())
    fig.suptitle("Production monitoring: drift caught by the episode-length rule, safe fallback, root-cause fix",
                 x=0.07, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.0)
    return _save(fig, out)


# ---- 9. System architecture diagram ------------------------------------------------
def plot_architecture(out="figures/system_architecture.png"):
    fig, ax = plt.subplots(figsize=(13, 7.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    def zone(x, y, w, h, title, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor=color, edgecolor="none", alpha=0.35))
        ax.text(x + 0.15, y + h - 0.15, title, fontsize=10, fontweight="bold", color=INK2, va="top")

    def box(x, y, w, h, title, sub, edge, title_size=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="white", edgecolor=edge, linewidth=1.6))
        if sub:
            ax.text(x + w / 2, y + h * 0.7, title, ha="center", va="center", fontsize=title_size,
                    fontweight="bold", color=INK)
            ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=8.3,
                    color=INK2, linespacing=1.25)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.8,
                    color=INK, linespacing=1.2)

    def arrow(p, q, color=INK2, ls="-", both=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>",
                                     mutation_scale=13, color=color, linewidth=1.4, linestyle=ls))

    def label(x, y, text, color=INK2, ha="center"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=8.3, color=color, linespacing=1.2)

    blue, aqua, orange = COLORS["Q-learning"], COLORS["Rule-based"], COLORS["DQN"]
    ax.text(6.5, 6.88, "End-to-end system: Simulator → Training → Policy → Deployment, closed by monitoring",
            ha="center", va="top", fontsize=12.5, fontweight="bold", color=INK)

    zone(0.2, 2.85, 7.7, 3.6, "OFFLINE  ·  cloud / training server", "#cce3fd")
    zone(8.1, 2.85, 4.7, 3.6, "ONLINE  ·  edge controller at the machine", "#d9f2ea")
    zone(0.2, 0.2, 12.6, 2.4, "MONITORING & MAINTENANCE LOOP", "#fde9d9")

    box(0.5, 3.95, 2.1, 1.6, "Simulator", "MountainCar-v0\n(digital twin,\ncalibrated physics)", blue)
    box(3.0, 3.95, 2.1, 1.6, "Training", "Q-learning / DQN\nε-greedy, 5 seeds\nruns offline", blue)
    box(5.5, 3.95, 2.1, 1.6, "Policy registry", "versioned models\nvalidation gate\n(success ≥ 90%)", blue)
    box(8.5, 3.95, 2.0, 1.6, "Deployment", "greedy policy\ninference < 1 ms\nno online learning", aqua)
    box(8.5, 3.05, 2.0, 0.75, "Safety layer\nhuman override · watchdog\nunknown-state guard · fallback", None, aqua)
    box(10.75, 3.95, 1.85, 1.6, "Machine", "sensors → state\nactuator ← action", aqua)

    arrow((2.6, 4.75), (3.0, 4.75))
    arrow((5.1, 4.75), (5.5, 4.75))
    arrow((7.6, 4.75), (8.5, 4.75))
    label(8.05, 5.15, "canary\nrollout")
    arrow((10.5, 4.95), (10.75, 4.95))
    arrow((10.75, 4.55), (10.5, 4.55))

    box(0.5, 0.55, 2.9, 1.5, "Humans", "on-call engineer, audit log,\napprove every new policy\nversion, can override", orange)
    box(4.6, 0.55, 3.0, 1.5, "Diagnosis & retraining", "system identification →\nrecalibrate sensor, or retrain\nin the updated simulator", orange)
    box(9.0, 0.55, 3.6, 1.5, "Production monitor", "rolling success rate · avg steps ·\nreward trend · intervention rate\n→ alert rules", orange)

    arrow((11.7, 3.95), (11.7, 2.05))
    label(11.8, 2.75, "telemetry\n(every step)", ha="left")
    arrow((9.5, 2.05), (9.5, 3.05), color=STATUS["critical"], ls="--")
    label(9.4, 2.75, "switch to\nsafe mode", color=STATUS["critical"], ha="right")
    arrow((9.0, 1.3), (7.6, 1.3), color=STATUS["critical"])
    label(8.3, 1.55, "alert", color=STATUS["critical"])
    arrow((3.4, 1.3), (4.6, 1.3), both=True)
    label(4.0, 1.7, "review &\napprove")
    arrow((6.55, 2.05), (6.55, 3.95))
    label(6.65, 2.75, "validated\ncandidate", ha="left")
    arrow((4.9, 2.05), (1.55, 3.95))
    label(2.75, 2.75, "recalibrate /\nupdate simulator", ha="right")
    return _save(fig, out)


# ---- 10. Animation + filmstrip of a trained agent ------------------------------------
def record_frames(policy, seed=10_000):
    """Play one greedy episode and return the rendered RGB frames."""
    from src.common import make_env  # noqa: F811
    env = make_env(render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, done = [env.render()], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        frames.append(env.render())
        done = terminated or truncated
    env.close()
    return frames


def save_gif(frames, out="figures/trained_agent.gif", every=2, ms_per_frame=40):
    import imageio.v3 as iio
    os.makedirs(os.path.dirname(out), exist_ok=True)
    small = [f[::2, ::2] for f in frames[::every]]       # half resolution keeps the file small
    iio.imwrite(out, small, duration=ms_per_frame, loop=0)
    return out


def plot_filmstrip(frames, out="figures/filmstrip.png", n=6):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.1))
    for ax, i in zip(axes, idx):
        ax.imshow(frames[i][40:330])
        ax.set_title(f"step {i}", fontsize=9, fontweight="normal", loc="center", color=INK2)
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, out)
