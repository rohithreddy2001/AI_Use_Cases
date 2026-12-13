"""
All hyperparameters in one place, so the code, the report and the slides
always use the same numbers.
"""

ENV_ID = "MountainCar-v0"
MAX_EPISODE_STEPS = 200          # Gymnasium's built-in time limit for MountainCar-v0

# Seeds used for every experiment (results are reported as mean +/- std over seeds)
SEEDS = [0, 1, 2, 3, 4]

# ---------------------------------------------------------------------------
# Baseline agent: tabular Q-learning (Q-table stored as a PyTorch tensor)
# ---------------------------------------------------------------------------
Q_LEARNING = dict(
    episodes=10_000,
    bins=(20, 20),               # number of buckets for (position, velocity)
    learning_rate=0.1,           # alpha: how far each update moves the old estimate
    discount=0.99,               # gamma: how much future reward counts (close to 1 = long-sighted)
    epsilon_start=1.0,           # start fully random ...
    epsilon_end=0.01,            # ... end almost fully greedy
    epsilon_decay_fraction=0.5,  # epsilon reaches its minimum after 50% of the episodes
    eval_every=100,              # run a greedy check every N training episodes
    eval_episodes=20,
    log_every=1000,              # print progress every N episodes
)

# ---------------------------------------------------------------------------
# Bonus agent: Deep Q-Network (small 2-layer MLP in PyTorch)
# ---------------------------------------------------------------------------
DQN = dict(
    total_steps=120_000,
    hidden_sizes=(128, 128),
    learning_rate=4e-3,
    discount=0.98,
    batch_size=128,
    buffer_size=10_000,
    learning_starts=1_000,       # collect this many random steps before learning
    train_freq=16,               # do a training round every N environment steps ...
    gradient_steps=8,            # ... consisting of N gradient updates
    target_update_interval=600,  # copy online network -> target network every N steps
    epsilon_start=1.0,
    epsilon_end=0.07,
    epsilon_decay_fraction=0.2,  # epsilon reaches its minimum after 20% of the steps
    explore_max_duration=40,     # when exploring, hold one random action for 1..40 steps
    eval_every_steps=5_000,
    eval_episodes=20,
    log_every_steps=20_000,      # print progress every N steps
)

# ---------------------------------------------------------------------------
# Final evaluation of the trained (greedy) policies
# ---------------------------------------------------------------------------
EVAL_EPISODES = 100
EVAL_SEED_OFFSET = 10_000        # evaluation episodes never reuse training seeds

# ---------------------------------------------------------------------------
# Deployment / monitoring simulation (monitor_demo.py)
# ---------------------------------------------------------------------------
MONITORING = dict(
    window=50,                   # rolling window (episodes) for production metrics
    min_success_rate=0.90,       # alert if rolling success rate drops below this
    max_length_increase=0.25,    # alert if rolling avg. episode length grows >25% over baseline
    watchdog_step=170,           # safety layer hands control to the fallback after this many steps
    sensor_offset=-0.10,         # simulated position-sensor calibration drift
    drift_episode=300,           # deployment episode at which the drift starts
    total_episodes=900,
    fix_delay_episodes=100,      # episodes the diagnosis + validation + canary take
    retrain_episodes=2000,       # fine-tuning episodes for the "retrain" candidate fix
)
