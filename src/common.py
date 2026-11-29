"""Simulator helpers shared by training and data collection."""
import math

import gymnasium as gym
import highway_env  # noqa: F401  (importing registers the highway environments)
import numpy as np

from config import ENV_ID


def make_env(density: float = 1.0, render_mode=None):
    """Create the highway environment at a given traffic density."""
    env = gym.make(ENV_ID, render_mode=render_mode)
    env.unwrapped.config.update({"vehicles_density": density})
    return env


class RandomDensity(gym.Wrapper):
    """Pick a new traffic density at the start of every episode.

    Used for training only. An agent trained at one density meets unfamiliar
    situations at the others; mixing densities removes that mismatch.
    """

    def __init__(self, env, densities, seed: int):
        super().__init__(env)
        self.densities = [float(d) for d in densities]
        self.rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        self.env.unwrapped.config["vehicles_density"] = float(self.rng.choice(self.densities))
        return self.env.reset(**kwargs)


def front_ttc(env) -> tuple[float, float]:
    """Time-to-collision (seconds) and gap (metres) to the car ahead.

    TTC = gap / closing speed. It is the standard surrogate safety measure in
    traffic research: small TTC means a crash is close unless someone reacts.
    It is infinite when there is no car ahead or the ego car is not closing in.

    We read the simulator's internal state instead of the normalised
    observation, so the measure is exact and independent of what the agent sees.
    """
    base = env.unwrapped
    ego = base.vehicle
    front, _rear = base.road.neighbour_vehicles(ego)
    if front is None:
        return math.inf, math.inf
    gap = ego.lane_distance_to(front) - ego.LENGTH  # centre distance -> bumper gap
    gap = max(float(gap), 0.0)
    closing = float(ego.speed - front.speed)
    if closing <= 1e-6:
        return math.inf, gap
    return gap / closing, gap
