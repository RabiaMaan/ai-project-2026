"""Step 2: watch the trained agent drive and record what it does.

There is no external dataset: the simulator generates the data. For every
step we save
  * the 25 numbers the agent observed (the explainer gets exactly the same),
  * the action the agent chose (greedy, so the agent is deterministic and
    "agreement with the agent" is well defined),
  * the agent's five Q-values (used later to weight important states),
  * time-to-collision and gap to the car ahead, measured BEFORE the action,
  * whether the episode ended in a crash.

Usage:  python src/collect_data.py --seed 0
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN

from common import front_ttc, make_env
from config import (DATA_DIR, DENSITIES, EPISODES_PER_DENSITY, FEATURE_NAMES,
                    MODELS_DIR)


def q_values(model, obs) -> np.ndarray:
    """Q(s, a) for all five actions in state `obs`."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        return model.q_net(obs_tensor).cpu().numpy()[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=EPISODES_PER_DENSITY)
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = DQN.load(MODELS_DIR / f"dqn_seed{args.seed}")
    rows = []
    start = time.time()

    for d_index, (label, density) in enumerate(DENSITIES.items()):
        env = make_env(density=density)
        for ep in range(args.episodes):
            # A distinct, fixed seed per (agent, density, episode): the same
            # command always reproduces the same traffic.
            obs, _ = env.reset(seed=100_000 * (args.seed + 1) + 10_000 * d_index + ep)
            done, t = False, 0
            while not done:
                ttc, gap = front_ttc(env)
                speed = float(env.unwrapped.vehicle.speed)  # before the action, like TTC
                q = q_values(model, obs)
                action = int(np.argmax(q))  # greedy action, same as model.predict
                flat = np.asarray(obs, dtype=np.float32).reshape(-1)
                next_obs, reward, terminated, truncated, info = env.step(action)
                rows.append([args.seed, label, density, ep, t, action, ttc, gap,
                             float(reward), bool(info.get("crashed", False)),
                             speed, *q, *flat])
                obs, done, t = next_obs, terminated or truncated, t + 1
        env.close()
        print(f"seed {args.seed} density {label}: {args.episodes} episodes done "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)

    columns = (["seed", "density", "density_value", "episode", "t", "action",
                "ttc", "gap", "reward", "crashed", "speed"]
               + [f"q{i}" for i in range(5)] + FEATURE_NAMES)
    df = pd.DataFrame(rows, columns=columns)
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"rollouts_seed{args.seed}.csv"
    df.to_csv(out, index=False)
    print(f"saved {len(df)} steps -> {out}")


if __name__ == "__main__":
    main()
