"""Unit tests for the event rules and the fidelity measures.

These need no simulator and run in a few seconds:
    python -m unittest discover tests
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analyze
from config import FEATURE_NAMES, MIN_SAMPLES_LEAF, TREE_DEPTHS
from events import critical_steps, find_events

T, F = True, False
INF = math.inf


class FindEventsTest(unittest.TestCase):
    def check(self, critical, pad, expected):
        self.assertEqual(find_events(np.array(critical, dtype=bool), pad), expected)

    def test_no_steps(self):
        self.check([], 1, [])

    def test_no_critical_steps(self):
        self.check([F, F, F], 1, [])

    def test_single_run_is_padded(self):
        self.check([F, T, T, F, F], 1, [(1, 3)])

    def test_pad_stops_at_episode_end(self):
        self.check([F, F, T], 1, [(2, 2)])
        self.check([T], 1, [(0, 0)])

    def test_two_separate_events(self):
        self.check([T, F, T, F], 1, [(0, 1), (2, 3)])

    def test_no_padding(self):
        self.check([T, F, T, F], 0, [(0, 0), (2, 2)])

    def test_pad_swallows_next_run(self):
        # The second critical step falls inside the padding of the first event.
        self.check([T, T, F, T], 2, [(0, 3)])

    def test_events_never_overlap(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            critical = rng.random(30) < 0.3
            events = find_events(critical, 1)
            covered = np.zeros(30, dtype=int)
            for start, end in events:
                self.assertLessEqual(start, end)
                covered[start:end + 1] += 1
            self.assertTrue((covered <= 1).all())
            # Every critical step belongs to some event.
            self.assertTrue(covered[critical].all())


def episode(name, ttc, actions, crashed_at_end=False):
    n = len(ttc)
    crashed = [False] * n
    crashed[-1] = crashed_at_end
    return pd.DataFrame({"episode_id": name, "t": range(n), "ttc": ttc,
                         "action": actions, "crashed": crashed})


def toy_episodes():
    """Episode A has one event (steps 1-3 after padding); episode B has none."""
    a = episode("A", [INF, 2.0, 2.0, INF, INF, INF], [1, 1, 4, 0, 1, 1])
    b = episode("B", [INF] * 4, [3, 3, 3, 3])
    return pd.concat([a, b], ignore_index=True)


class CriticalStepsTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.concat([
            episode("safe", [INF, 2.0, INF, INF, INF], [1] * 5),
            episode("side_crash", [INF, INF, INF, INF, INF], [1, 1, 1, 0, 0], crashed_at_end=True),
        ], ignore_index=True)

    def test_ttc_rule(self):
        self.assertEqual(list(critical_steps(self.df, 3.0, "ttc")),
                         [F, T, F, F, F, F, F, F, F, F])

    def test_ttc_rule_misses_a_side_crash(self):
        crash_episode = (self.df["episode_id"] == "side_crash").values
        self.assertFalse(critical_steps(self.df, 3.0, "ttc")[crash_episode].any())

    def test_precrash_rule_marks_last_steps_of_crashed_episodes_only(self):
        self.assertEqual(list(critical_steps(self.df, 3.0, "ttc_or_precrash", 2)),
                         [F, T, F, F, F, F, F, F, T, T])

    def test_precrash_window_length(self):
        marked = critical_steps(self.df, 3.0, "ttc_or_precrash", 3)
        self.assertEqual(int(marked[5:].sum()), 3)

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            critical_steps(self.df, 3.0, "nonsense")


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.df = toy_episodes()
        self.critical = critical_steps(self.df, 3.0)

    def test_perfect_explainer_scores_one(self):
        r = analyze.evaluate(self.df, np.ones(10, dtype=bool), self.critical)
        for key in ["step_fid_all", "step_fid_ordinary", "step_fid_in_event",
                    "event_fid", "event_fid_chance", "ordinary_window_fid"]:
            self.assertEqual(r[key], 1.0, key)

    def test_useless_explainer_scores_zero(self):
        r = analyze.evaluate(self.df, np.zeros(10, dtype=bool), self.critical)
        for key in ["step_fid_all", "event_fid", "event_fid_chance", "ordinary_window_fid"]:
            self.assertEqual(r[key], 0.0, key)

    def test_hand_computed_case(self):
        # One miss, inside the event (episode A, step 2).
        match = np.ones(10, dtype=bool)
        match[2] = False
        r = analyze.evaluate(self.df, match, self.critical)
        self.assertEqual(r["n_steps"], 10)
        self.assertEqual(r["n_critical_steps"], 2)
        self.assertAlmostEqual(r["share_critical"], 0.2)
        self.assertEqual(r["n_events"], 1)
        self.assertEqual(r["mean_event_len"], 3)
        self.assertAlmostEqual(r["step_fid_all"], 0.9)
        self.assertAlmostEqual(r["step_fid_in_event"], 2 / 3)
        self.assertAlmostEqual(r["step_fid_ordinary"], 1.0)
        self.assertEqual(r["event_fid"], 0.0)               # event not fully matched
        self.assertAlmostEqual(r["event_fid_chance"], 0.9 ** 3)
        self.assertAlmostEqual(r["ordinary_window_fid"], 1.0)  # windows only in B

    def test_action_switch_rates(self):
        r = analyze.evaluate(self.df, np.ones(10, dtype=bool), self.critical)
        # Inside the event the agent goes 1 -> 4 -> 0: two changes in two pairs.
        self.assertAlmostEqual(r["switch_rate_in_event"], 1.0)
        # Outside: (1,1) in A and three (3,3) pairs in B: no change.
        self.assertAlmostEqual(r["switch_rate_ordinary"], 0.0)

    def test_event_without_comparable_windows_is_left_out(self):
        # The event has two action changes; no ordinary window does.
        r = analyze.evaluate(self.df, np.ones(10, dtype=bool), self.critical)
        self.assertEqual(r["switch_matched_coverage"], 0.0)
        self.assertTrue(math.isnan(r["ordinary_fid_switch_matched"]))

    def test_switch_matched_comparison(self):
        # One event of length 2 with no action change; eight ordinary windows
        # of length 2 with no action change, two of which contain the one miss.
        df = episode("D", [INF, 2.0] + [INF] * 10, [1] * 12)
        match = np.ones(12, dtype=bool)
        match[6] = False
        r = analyze.evaluate(df, match, critical_steps(df, 3.0))
        self.assertEqual(r["n_events"], 1)
        self.assertEqual(r["switch_matched_coverage"], 1.0)
        self.assertEqual(r["event_fid_on_matched"], 1.0)
        self.assertAlmostEqual(r["ordinary_fid_switch_matched"], 6 / 8)
        self.assertAlmostEqual(r["ordinary_window_fid"], 6 / 8)

    def test_threshold_changes_events(self):
        r = analyze.evaluate(self.df, np.ones(10, dtype=bool), critical_steps(self.df, 1.0))
        self.assertEqual(r["n_events"], 0)
        self.assertTrue(math.isnan(r["event_fid"]))

    def test_row_order_does_not_matter(self):
        match = np.ones(10, dtype=bool)
        match[2] = False
        shuffled = self.df.assign(match=match, critical=self.critical).sample(frac=1, random_state=1)
        r = analyze.evaluate(shuffled.drop(columns=["match", "critical"]),
                             shuffled["match"].values, shuffled["critical"].values)
        self.assertEqual(r["event_fid"], 0.0)
        self.assertAlmostEqual(r["step_fid_in_event"], 2 / 3)


def toy_dataset(n_episodes=60, steps=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ep in range(n_episodes):
        for t in range(steps):
            obs = rng.normal(size=25)
            action = 3 if obs[6] > 0 else 4  # the "agent" follows one simple rule
            rows.append([f"low_{ep}", t, action, *rng.normal(size=5), *obs])
    cols = ["episode_id", "t", "action"] + analyze.Q_COLS + FEATURE_NAMES
    return analyze.add_previous_action(pd.DataFrame(rows, columns=cols))


class SplitAndExplainerTest(unittest.TestCase):
    def setUp(self):
        self.df = toy_dataset()
        self.train, self.test = analyze.split_by_episode(self.df, seed=0)

    def test_no_episode_in_both_sets(self):
        shared = set(self.train["episode_id"]) & set(self.test["episode_id"])
        self.assertEqual(shared, set())
        self.assertEqual(len(self.train) + len(self.test), len(self.df))

    def test_split_is_reproducible(self):
        train2, _ = analyze.split_by_episode(self.df, seed=0)
        self.assertEqual(list(train2.index), list(self.train.index))

    def test_trees_recover_a_simple_rule(self):
        y = self.test["action"].values
        for method in analyze.TREE_METHODS:
            model = analyze.fit_explainer(method, 2, self.train, seed=0)
            X = self.test[analyze.feature_columns(method)].values
            self.assertGreater((model.predict(X) == y).mean(), 0.97, method)

    def test_leaf_size_limit_is_applied(self):
        model = analyze.fit_explainer("tree", 10, self.train, seed=0)
        leaves = model.tree_.children_left == -1
        self.assertGreaterEqual(model.tree_.n_node_samples[leaves].min(), MIN_SAMPLES_LEAF)

    def test_majority_baseline_predicts_one_action(self):
        model = analyze.fit_explainer("majority", 0, self.train, seed=0)
        pred = model.predict(self.test[FEATURE_NAMES].values)
        self.assertEqual(len(set(pred)), 1)
        self.assertEqual(pred[0], self.train["action"].mode()[0])

    def test_previous_action_columns(self):
        one = self.df[self.df["episode_id"] == "low_0"].sort_values("t")
        prev = one[analyze.PREV_COLS].values
        self.assertEqual(prev[0].sum(), 0.0)                 # nothing before step 0
        for i in range(1, len(one)):
            self.assertEqual(prev[i].sum(), 1.0)
            self.assertEqual(int(prev[i].argmax()), int(one["action"].iloc[i - 1]))

    def test_explainer_never_sees_answers(self):
        # Q-values, TTC and the current action must not be input features.
        for method in analyze.METHODS:
            columns = analyze.feature_columns(method)
            for leaked in analyze.Q_COLS + ["ttc", "gap", "action", "crashed", "reward"]:
                self.assertNotIn(leaked, columns)

    def test_cross_validated_depth(self):
        depth, scores = analyze.choose_depth_by_cv(self.train, seed=0)
        self.assertIn(depth, TREE_DEPTHS)
        self.assertEqual(set(scores), set(TREE_DEPTHS))
        self.assertEqual(scores[depth], max(scores.values()))
        self.assertGreater(scores[depth], 0.95)

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze.fit_explainer("nonsense", 2, self.train, seed=0)


if __name__ == "__main__":
    unittest.main()
