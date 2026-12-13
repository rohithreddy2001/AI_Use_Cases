#!/usr/bin/env bash
# Reproduce every result, figure and the monitoring demo from scratch.
set -e
export SDL_VIDEODRIVER=dummy
python train_q_learning.py
python train_dqn.py
python evaluate.py
python make_figures.py
python monitor_demo.py
python -c "from src.figures import plot_monitoring; plot_monitoring()"
echo "Done: see results/ and figures/"
