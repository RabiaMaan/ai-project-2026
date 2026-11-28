"""Step 1: train the driving agent (the black box we will explain).

Method: Deep Q-Network (DQN) = Q-learning with a neural network in place of
the Q-table. The highway task is a Markov decision process with a continuous
state (positions and speeds), so a table is impossible; the update rule is the
same Q-learning rule from the course:

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Hyperparameters follow the DQN example in the highway-env documentation.

Usage:  python src/train_agent.py --seed 0
"""
import argparse
import time

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.utils import set_random_seed

from common import make_env
from config import MODELS_DIR, TRAIN_TIMESTEPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=TRAIN_TIMESTEPS)
    args = parser.parse_args()

    torch.set_num_threads(2)  # several seeds train side by side on one laptop
    set_random_seed(args.seed)
    env = make_env(density=1.0)
    env.reset(seed=args.seed)

    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=[256, 256]),
        learning_rate=5e-4,
        buffer_size=15_000,
        learning_starts=200,
        batch_size=32,
        gamma=0.8,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=50,
        exploration_fraction=0.7,
        seed=args.seed,
        verbose=0,
    )
    start = time.time()
    model.learn(total_timesteps=args.timesteps, log_interval=50)
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"dqn_seed{args.seed}"
    model.save(path)
    print(f"seed {args.seed}: trained {args.timesteps} steps in "
          f"{(time.time() - start) / 60:.1f} min -> {path}.zip")


if __name__ == "__main__":
    main()
