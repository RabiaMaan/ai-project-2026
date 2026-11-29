"""Step 1: train the driving agent (the black box we will explain).

Method: Deep Q-Network (DQN) = Q-learning with a neural network in place of
the Q-table. The highway task is a Markov decision process with a continuous
state (positions and speeds), so a table is impossible; the update rule is the
same Q-learning rule from the course:

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Hyperparameters follow the DQN example in the highway-env documentation.
Each training episode uses a traffic density drawn at random from the three
levels the agent is later observed at. The agent is saved every few thousand
steps, because DQN can get worse as well as better during training.

Usage:  python src/train_agent.py --seed 0
"""
import argparse
import time

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

from common import RandomDensity, make_env
from config import CHECKPOINT_EVERY, DENSITIES, MODELS_DIR, TRAIN_TIMESTEPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=TRAIN_TIMESTEPS)
    args = parser.parse_args()

    torch.set_num_threads(2)  # several seeds train side by side on one laptop
    set_random_seed(args.seed)
    env = RandomDensity(make_env(), DENSITIES.values(), seed=args.seed)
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
        exploration_fraction=0.5,   # explore for the first half, then exploit
        seed=args.seed,
        verbose=0,
    )
    MODELS_DIR.mkdir(exist_ok=True)
    checkpoints = CheckpointCallback(save_freq=CHECKPOINT_EVERY,
                                     save_path=str(MODELS_DIR / "checkpoints"),
                                     name_prefix=f"dqn_seed{args.seed}")
    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=checkpoints)
    # No "final" model is saved here: evaluate_agent.py picks the best
    # checkpoint on validation episodes and stores it as dqn_seed<seed>.zip.
    print(f"seed {args.seed}: trained {args.timesteps} steps in "
          f"{(time.time() - start) / 60:.1f} min, checkpoints in {MODELS_DIR / 'checkpoints'}")


if __name__ == "__main__":
    main()
