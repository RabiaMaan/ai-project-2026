"""Tests that need the simulator (and, for some, the trained agents).

    python -m unittest discover tests

Tests that need files from earlier steps are skipped when the files are missing.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import RandomDensity, front_ttc, make_env
from config import DATA_DIR, FEATURE_NAMES, MODELS_DIR

MODEL_PATH = MODELS_DIR / "dqn_seed1.zip"
DATA_PATH = DATA_DIR / "rollouts_seed1.csv"


def x_spread(env):
    xs = [v.position[0] for v in env.unwrapped.road.vehicles]
    return max(xs) - min(xs)


class EnvironmentTest(unittest.TestCase):
    def test_observation_and_actions(self):
        env = make_env(1.0)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs.shape, (5, 5))
        self.assertEqual(env.action_space.n, 5)
        self.assertEqual(obs.size, len(FEATURE_NAMES))
        env.close()

    def test_density_setting_takes_effect(self):
        low, high = make_env(1.0), make_env(2.0)
        low.reset(seed=0)
        high.reset(seed=0)
        # Same number of cars packed into less road.
        self.assertLess(x_spread(high), 0.7 * x_spread(low))
        low.close()
        high.close()

    def test_training_wrapper_mixes_densities(self):
        env = RandomDensity(make_env(), [1.0, 1.5, 2.0], seed=0)
        seen = set()
        for _ in range(30):
            env.reset()
            seen.add(env.unwrapped.config["vehicles_density"])
        env.close()
        self.assertEqual(seen, {1.0, 1.5, 2.0})

    def test_same_seed_gives_same_traffic(self):
        runs = []
        for _ in range(2):
            env = make_env(1.5)
            obs, _ = env.reset(seed=123)
            trace = [obs.copy()]
            for action in [1, 3, 3, 0, 4, 2, 1, 1]:
                obs, _, term, trunc, _ = env.step(action)
                trace.append(obs.copy())
                if term or trunc:
                    break
            runs.append(np.array(trace))
            env.close()
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_different_seed_gives_different_traffic(self):
        a, b = make_env(1.0), make_env(1.0)
        obs_a, _ = a.reset(seed=1)
        obs_b, _ = b.reset(seed=2)
        self.assertFalse(np.array_equal(obs_a, obs_b))
        a.close()
        b.close()


class TimeToCollisionTest(unittest.TestCase):
    def test_values_are_consistent_with_the_formula(self):
        env = make_env(2.0)
        finite = 0
        for seed in range(5):
            env.reset(seed=seed)
            done = False
            while not done:
                ttc, gap = front_ttc(env)
                self.assertGreaterEqual(ttc, 0.0)
                base = env.unwrapped
                front, _ = base.road.neighbour_vehicles(base.vehicle)
                if front is None:
                    self.assertEqual((ttc, gap), (math.inf, math.inf))
                else:
                    self.assertGreaterEqual(gap, 0.0)
                    closing = base.vehicle.speed - front.speed
                    if math.isfinite(ttc):
                        finite += 1
                        self.assertGreater(closing, 0.0)
                        self.assertAlmostEqual(ttc * closing, gap, places=6)
                    else:
                        self.assertLessEqual(closing, 1e-6)
                _, _, term, trunc, _ = env.step(3)  # keep accelerating
                done = term or trunc
        env.close()
        self.assertGreater(finite, 0, "test never saw a closing situation")

    def test_ttc_shrinks_before_a_rear_end_crash(self):
        # Accelerating blindly must produce small TTC before the crash.
        env = make_env(2.0)
        smallest = math.inf
        for seed in range(5):
            env.reset(seed=seed)
            done = False
            while not done:
                smallest = min(smallest, front_ttc(env)[0])
                _, _, term, trunc, info = env.step(3)
                done = term or trunc
        env.close()
        self.assertLess(smallest, 3.0)


@unittest.skipUnless(MODEL_PATH.exists(), "trained agent not found")
class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from stable_baselines3 import DQN
        cls.model = DQN.load(MODEL_PATH)

    def test_recorded_action_is_the_agents_greedy_action(self):
        from collect_data import q_values
        env = make_env(1.0)
        obs, _ = env.reset(seed=7)
        for _ in range(60):
            q = q_values(self.model, obs)
            self.assertEqual(q.shape, (5,))
            predicted, _ = self.model.predict(obs, deterministic=True)
            self.assertEqual(int(np.argmax(q)), int(predicted))
            obs, _, term, trunc, _ = env.step(int(predicted))
            if term or trunc:
                obs, _ = env.reset()
        env.close()

    @unittest.skipUnless(DATA_PATH.exists(), "recorded data not found")
    def test_saved_data_can_be_reproduced(self):
        """Re-drive the first episodes and compare with the saved file."""
        from collect_data import q_values
        saved = pd.read_csv(DATA_PATH)
        saved = saved[saved["density"] == "low"]
        env = make_env(1.0)
        for ep in range(3):
            expected = saved[saved["episode"] == ep].sort_values("t")
            obs, _ = env.reset(seed=100_000 * (1 + 1) + ep)  # seed 1, density index 0
            done, t = False, 0
            while not done:
                row = expected.iloc[t]
                ttc, _ = front_ttc(env)
                action = int(np.argmax(q_values(self.model, obs)))
                self.assertEqual(action, int(row["action"]), f"episode {ep} step {t}")
                np.testing.assert_allclose(np.asarray(obs).reshape(-1),
                                           row[FEATURE_NAMES].values.astype(float),
                                           atol=1e-5)
                if math.isfinite(ttc):
                    self.assertAlmostEqual(ttc, row["ttc"], places=4)
                else:
                    self.assertTrue(math.isinf(row["ttc"]))
                obs, _, term, trunc, _ = env.step(action)
                done, t = term or trunc, t + 1
            self.assertEqual(t, len(expected), f"episode {ep} length")
        env.close()


if __name__ == "__main__":
    unittest.main()
