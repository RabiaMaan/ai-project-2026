"""Step 2: choose each agent's best checkpoint and check it can drive.

Explaining an agent that crashes all the time says little, and DQN can get
worse as well as better during training. So for every seed we
  1. drive every saved checkpoint on validation episodes at each density,
  2. keep the checkpoint with the lowest crash rate averaged over densities
     (ordinary model selection / early stopping),
  3. apply the quality bar: at most MAX_CRASH_RATE_LOW crashes at low density.
Only agents that pass are explained later.

Validation episodes use their own seeds, never reused for the recorded data.
Because the best of several checkpoints is picked on these episodes, its
validation crash rate is slightly optimistic; the crash rate in the recorded
data (results/agent_driving_stats.csv) is the unbiased figure.

Usage:  python src/evaluate_agent.py
"""
import re
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from common import make_env
from config import (DENSITIES, EVAL_EPISODES, MAX_CRASH_RATE_LOW, MODELS_DIR,
                    RESULTS_DIR, SEEDS)

EVAL_SEED_BASE = 9_000_000


def drive(model, density: float, episodes: int) -> dict:
    env = make_env(density)
    crashes, returns, lengths = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        done, total, steps, crashed = False, 0.0, 0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total, steps = total + float(reward), steps + 1
            crashed = bool(info.get("crashed", False))
            done = terminated or truncated
        crashes.append(crashed)
        returns.append(total)
        lengths.append(steps)
    env.close()
    return {"crash_rate": float(np.mean(crashes)), "mean_return": float(np.mean(returns)),
            "mean_steps": float(np.mean(lengths))}


def checkpoints_for(seed: int) -> list[tuple[int, object]]:
    """(training steps, path) for every checkpoint of one seed, in order."""
    found = []
    for path in (MODELS_DIR / "checkpoints").glob(f"dqn_seed{seed}_*_steps.zip"):
        found.append((int(re.search(r"_(\d+)_steps", path.name).group(1)), path))
    return sorted(found)


def evaluate_seed(seed: int) -> list[dict]:
    torch.set_num_threads(1)  # one process per seed runs in parallel
    rows = []
    for steps, path in checkpoints_for(seed):
        model = DQN.load(path)
        for label, density in DENSITIES.items():
            rows.append({"seed": seed, "steps_trained": steps, "density": label,
                         **drive(model, density, EVAL_EPISODES)})
    return rows


def main():
    # Validation is deterministic (fixed seeds, greedy agent), so agents that
    # were already measured are read back from the saved file, not re-driven.
    saved_file = RESULTS_DIR / "agent_quality.csv"
    saved = pd.read_csv(saved_file) if saved_file.exists() else pd.DataFrame()
    done = set(saved["seed"]) if len(saved) else set()
    todo = [seed for seed in SEEDS if seed not in done and checkpoints_for(seed)]
    rows = []
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(todo), 5)) as pool:
            rows = [row for seed_rows in pool.map(evaluate_seed, todo) for row in seed_rows]
    keep = ["seed", "steps_trained", "density", "crash_rate", "mean_return", "mean_steps"]
    quality = pd.concat([saved[keep] if len(saved) else saved, pd.DataFrame(rows)],
                        ignore_index=True)
    if quality.empty:
        raise SystemExit("No checkpoints found. Run src/train_agent.py first.")
    print(f"measured now: {todo}; read from the saved file: {sorted(done)}")

    # One row per (seed, checkpoint): crash rate at each density and their mean.
    table = (quality.pivot_table(index=["seed", "steps_trained"], columns="density",
                                 values="crash_rate")[list(DENSITIES)])
    table["mean_crash_rate"] = table.mean(axis=1)
    table = table.reset_index()

    # Lowest mean crash rate wins; ties go to the lower low-density crash
    # rate, then to the earlier checkpoint.
    ranked = table.sort_values(["seed", "mean_crash_rate", "low", "steps_trained"])
    selected = ranked.groupby("seed").head(1).copy()
    selected["passes_bar"] = selected["low"] <= MAX_CRASH_RATE_LOW

    chosen = dict(zip(selected["seed"], selected["steps_trained"]))
    passed = dict(zip(selected["seed"], selected["passes_bar"]))
    quality["selected"] = quality["steps_trained"] == quality["seed"].map(chosen)
    quality["passes_bar"] = quality["seed"].map(passed)

    RESULTS_DIR.mkdir(exist_ok=True)
    quality.to_csv(RESULTS_DIR / "agent_quality.csv", index=False)
    selected.to_csv(RESULTS_DIR / "selected_agents.csv", index=False)
    for seed, steps in chosen.items():
        source = MODELS_DIR / "checkpoints" / f"dqn_seed{seed}_{steps}_steps.zip"
        shutil.copyfile(source, MODELS_DIR / f"dqn_seed{seed}.zip")

    pd.set_option("display.width", 200)
    print("validation crash rate of every checkpoint:")
    print(table.round(2).to_string(index=False))
    print(f"\nselected checkpoint per seed (quality bar: low density <= {MAX_CRASH_RATE_LOW:.0%}):")
    print(selected.round(2).to_string(index=False))
    print(f"\n{int(selected['passes_bar'].sum())} of {len(selected)} agents pass the bar")


if __name__ == "__main__":
    main()
