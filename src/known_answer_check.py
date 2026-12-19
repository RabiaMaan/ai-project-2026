"""Known-answer check (positive control) for the whole pipeline.

The DQN agent is replaced by a driver that follows three hand-written rules on
the observation. Because the driver IS a small set of rules, a decision tree
must be able to recover it almost perfectly, and there can be no real gap
between safety-critical events and ordinary driving. If the pipeline reported
low fidelity or a gap here, the pipeline itself would be wrong.

The rule driver is not meant to drive well. It only needs to be a known,
simple policy that goes through the same recording, splitting, tree fitting
and fidelity code as the real agents.

Usage:  python src/known_answer_check.py
"""
import numpy as np
import pandas as pd

import analyze
import bootstrap
from common import front_ttc, make_env
from config import (DENSITIES, FEATURE_NAMES, PRECRASH_STEPS, RESULTS_DIR,
                    TTC_THRESHOLD)
from events import critical_steps

EPISODES_PER_DENSITY = 60
DEPTHS = [1, 2, 3, 4, 5, 6]
SEED = 0
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


def rule_driver(obs: np.ndarray) -> int:
    """Three rules on the nearest other vehicle (row 1 of the observation).

    x is its distance ahead (1.0 = 200 m), y its lateral offset (1/3 = a lane).
    """
    x, y = obs[1][1], obs[1][2]
    if 0.0 < x < 0.08 and abs(y) < 0.1:   # close ahead in the same lane
        return SLOWER
    if x < 0.16:                          # something within about 32 m
        return IDLE
    return FASTER


def record() -> pd.DataFrame:
    rows = []
    for d_index, (label, density) in enumerate(DENSITIES.items()):
        env = make_env(density)
        for ep in range(EPISODES_PER_DENSITY):
            obs, _ = env.reset(seed=7_000_000 + 10_000 * d_index + ep)
            done, t = False, 0
            while not done:
                ttc, gap = front_ttc(env)
                action = rule_driver(obs)
                flat = np.asarray(obs, dtype=np.float32).reshape(-1)
                obs, reward, terminated, truncated, info = env.step(action)
                rows.append([label, ep, t, action, ttc, gap, float(reward),
                             bool(info.get("crashed", False)), 0, 0, 0, 0, 0, *flat])
                done, t = terminated or truncated, t + 1
        env.close()
    columns = (["density", "episode", "t", "action", "ttc", "gap", "reward", "crashed"]
               + analyze.Q_COLS + FEATURE_NAMES)
    df = pd.DataFrame(rows, columns=columns)
    df["episode_id"] = df["density"] + "_" + df["episode"].astype(str)
    return analyze.add_previous_action(df)


def main():
    df = record()
    train, test = analyze.split_by_episode(df, SEED)
    critical = critical_steps(test, TTC_THRESHOLD, "ttc", PRECRASH_STEPS)
    rows = []
    for depth in DEPTHS:
        model = analyze.fit_explainer("tree", depth, train, SEED)
        match = model.predict(test[FEATURE_NAMES].values) == test["action"].values
        result = analyze.evaluate(test, match, critical)
        gaps = bootstrap.gaps(bootstrap.episode_summaries(test, match, critical))
        rows.append({"depth": depth, "step_fid_all": result["step_fid_all"],
                     "step_fid_in_event": result["step_fid_in_event"],
                     "event_fid": result["event_fid"],
                     "event_fid_chance": result["event_fid_chance"],
                     "gap_chance": gaps["gap_chance"], "gap_matched": gaps["gap_matched"],
                     "n_events": result["n_events"]})
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "known_answer_check.csv", index=False)

    pd.set_option("display.width", 200)
    shares = df["action"].map({1: "IDLE", 3: "FASTER", 4: "SLOWER"}).value_counts(normalize=True)
    print(f"rule driver: {len(df)} steps, {df['episode_id'].nunique()} episodes, "
          f"action shares {shares.round(2).to_dict()}")
    print(table.round(3).to_string(index=False))
    best = table["step_fid_all"].max()
    print(f"\nbest per-step fidelity: {best:.1%} "
          f"({'PASS' if best >= 0.97 else 'FAIL'}: a rule-based driver must be recovered almost perfectly)")


if __name__ == "__main__":
    main()
