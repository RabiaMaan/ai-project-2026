"""Step 3: build the explainer and measure how faithful it is.

For each trained agent (seed) we
  1. split the recorded EPISODES into train and test,
  2. fit decision trees that imitate the agent's actions,
  3. measure fidelity three ways on the held-out episodes:
       a. per-step fidelity      - share of steps where tree action = agent action
       b. event-level fidelity   - share of safety-critical events in which the
                                   tree matches EVERY action of the event
       c. two fair references for (b):
            - chance level: what (b) would be if every step of an event were
              matched independently at the overall per-step rate, i.e. p^L
            - ordinary windows: the same all-steps-match score on equally long
              stretches of ordinary driving
  4. repeat over tree depth, TTC threshold and traffic density (ablations).

Usage:  python src/analyze.py
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from events import find_events
from config import (ACTION_NAMES, DATA_DIR, DEFAULT_DEPTH, EVENT_PAD_AFTER,
                    FEATURE_NAMES, RESULTS_DIR, SEEDS, TEST_FRACTION,
                    TREE_DEPTHS, TTC_THRESHOLD, TTC_THRESHOLDS)

Q_COLS = [f"q{i}" for i in range(5)]
ORDINARY_SAMPLES_PER_EVENT = 20


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_seed(seed: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"rollouts_seed{seed}.csv")
    # One id per episode across densities; the split below is done on this id.
    df["episode_id"] = df["density"] + "_" + df["episode"].astype(str)
    return df


def split_by_episode(df: pd.DataFrame, seed: int):
    """Hold out whole episodes.

    Consecutive steps of one episode are almost identical. A random split of
    STEPS would put near-copies of test steps in the training set and inflate
    fidelity, so we split by episode instead.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["episode_id"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


# --------------------------------------------------------------------------
# Explainers
# --------------------------------------------------------------------------
def fit_explainer(method: str, depth: int, train: pd.DataFrame, seed: int):
    X, y = train[FEATURE_NAMES].values, train["action"].values
    if method == "majority":
        # Floor baseline: always predict the agent's most common action. If the
        # agent mostly accelerates, this already scores high per step, which
        # shows why per-step fidelity alone can mislead.
        return DummyClassifier(strategy="most_frequent").fit(X, y)
    tree = DecisionTreeClassifier(max_depth=depth, random_state=seed)
    if method == "tree":
        # Plain CART tree: every recorded step counts equally.
        return tree.fit(X, y)
    if method == "tree_qweighted":
        # VIPER-style weighting (Bastani et al., 2018), without its DAgger loop:
        # a state matters more when the agent's Q-values differ a lot across
        # actions, i.e. when choosing the wrong action is costly.
        q = train[Q_COLS].values
        weight = q.max(axis=1) - q.min(axis=1)
        weight = weight / weight.mean()
        return tree.fit(X, y, sample_weight=weight)
    raise ValueError(method)


# --------------------------------------------------------------------------
# Fidelity measures
# --------------------------------------------------------------------------
def evaluate(test: pd.DataFrame, match: np.ndarray, tau: float, rng) -> dict:
    """All fidelity measures for one explainer on one set of test episodes.

    `match[i]` is True when the explainer picked the agent's action at step i.
    """
    test = test.assign(match=match, critical=test["ttc"].values < tau)
    event_hits, event_lengths = [], []
    in_event_all, match_all = [], []
    ordinary_pool = {}  # window length -> list of all-match flags

    episodes = []
    for _, ep in test.groupby("episode_id", sort=False):
        ep = ep.sort_values("t")
        m, crit = ep["match"].values, ep["critical"].values
        events = find_events(crit, EVENT_PAD_AFTER)
        in_event = np.zeros(len(m), dtype=bool)
        for start, end in events:
            in_event[start:end + 1] = True
            event_hits.append(bool(m[start:end + 1].all()))
            event_lengths.append(end - start + 1)
        in_event_all.append(in_event)
        match_all.append(m)
        episodes.append((m, in_event))

    in_event_all = np.concatenate(in_event_all)
    match_all = np.concatenate(match_all)
    lengths = np.array(event_lengths, dtype=int)
    p_all = match_all.mean()

    # Ordinary windows: every stretch of length L that touches no event.
    for L in np.unique(lengths):
        flags = []
        for m, in_event in episodes:
            for s in range(0, len(m) - L + 1):
                if not in_event[s:s + L].any():
                    flags.append(bool(m[s:s + L].all()))
        ordinary_pool[int(L)] = np.array(flags, dtype=bool)

    ordinary_scores = []
    for L in lengths:
        pool = ordinary_pool[int(L)]
        if len(pool):
            ordinary_scores.append(rng.choice(pool, ORDINARY_SAMPLES_PER_EVENT).mean())

    n_events = len(lengths)
    return {
        "n_steps": len(match_all),
        "n_critical_steps": int(test["critical"].sum()),
        "n_events": n_events,
        "mean_event_len": lengths.mean() if n_events else np.nan,
        "step_fid_all": p_all,
        "step_fid_ordinary": match_all[~in_event_all].mean() if (~in_event_all).any() else np.nan,
        "step_fid_in_event": match_all[in_event_all].mean() if in_event_all.any() else np.nan,
        "event_fid": np.mean(event_hits) if n_events else np.nan,
        # Chance reference: events as hard as an average step, steps independent.
        "event_fid_chance": np.mean(p_all ** lengths) if n_events else np.nan,
        "ordinary_window_fid": np.mean(ordinary_scores) if ordinary_scores else np.nan,
    }


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def run_seed(seed: int) -> tuple[list[dict], pd.DataFrame, str]:
    df = load_seed(seed)
    train, test = split_by_episode(df, seed)
    rng = np.random.default_rng(seed)
    rows = []

    def record(experiment, method, depth, tau, density, subset, match):
        result = evaluate(subset, match, tau, rng)
        rows.append({"experiment": experiment, "seed": seed, "method": method,
                     "depth": depth, "tau": tau, "density": density, **result})

    predictions = {}
    for method in ["majority", "tree", "tree_qweighted"]:
        depths = [0] if method == "majority" else TREE_DEPTHS
        for depth in depths:
            model = fit_explainer(method, depth, train, seed)
            predictions[(method, depth)] = model.predict(test[FEATURE_NAMES].values)

    y = test["action"].values
    # Ablation 1: tree depth (simplicity against fidelity).
    for (method, depth), pred in predictions.items():
        record("depth", method, depth, TTC_THRESHOLD, "all", test, pred == y)
    # Ablation 2: how strict the definition of "critical" is.
    for method in ["tree", "tree_qweighted"]:
        pred = predictions[(method, DEFAULT_DEPTH)]
        for tau in TTC_THRESHOLDS:
            record("tau", method, DEFAULT_DEPTH, tau, "all", test, pred == y)
    # Ablation 3: traffic density.
    for method in ["majority", "tree", "tree_qweighted"]:
        depth = 0 if method == "majority" else DEFAULT_DEPTH
        pred = predictions[(method, depth)]
        for density in ["low", "medium", "high"]:
            mask = (test["density"] == density).values
            record("density", method, depth, TTC_THRESHOLD, density,
                   test[mask], (pred == y)[mask])

    # Material for the error analysis: events the default tree gets wrong.
    pred = predictions[("tree", DEFAULT_DEPTH)]
    detail = test.assign(tree_action=pred, critical=test["ttc"].values < TTC_THRESHOLD)
    failed = []
    for ep_id, ep in detail.groupby("episode_id", sort=False):
        ep = ep.sort_values("t")
        for k, (start, end) in enumerate(find_events(ep["critical"].values, EVENT_PAD_AFTER)):
            window = ep.iloc[start:end + 1]
            if (window["tree_action"] != window["action"]).any():
                failed.append(window.assign(event=f"{ep_id}#{k}"))
    failed_df = pd.concat(failed) if failed else pd.DataFrame()
    if len(failed_df):
        failed_df = failed_df[["seed", "event", "density", "t", "ttc", "gap", "speed",
                               "action", "tree_action", "crashed"]].copy()
        failed_df["action"] = failed_df["action"].map(ACTION_NAMES)
        failed_df["tree_action"] = failed_df["tree_action"].map(ACTION_NAMES)

    # A small readable tree, to show what the explanation looks like.
    small = fit_explainer("tree", 3, train, seed)
    rules = export_text(small, feature_names=FEATURE_NAMES,
                        class_names=[ACTION_NAMES[c] for c in small.classes_])

    # Facts about the agent itself, for the report.
    ep_stats = df.groupby("episode_id").agg(crashed=("crashed", "max"),
                                            ret=("reward", "sum"), steps=("t", "count"))
    print(f"seed {seed}: {len(df)} steps, {df['episode_id'].nunique()} episodes, "
          f"crash rate {ep_stats['crashed'].mean():.1%}, mean return {ep_stats['ret'].mean():.1f}")
    print("  action shares:", df["action"].map(ACTION_NAMES).value_counts(normalize=True).round(3).to_dict())
    return rows, failed_df, rules


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    all_rows, all_failed = [], []
    for seed in SEEDS:
        if not (DATA_DIR / f"rollouts_seed{seed}.csv").exists():
            print(f"seed {seed}: no data file, skipped")
            continue
        rows, failed, rules = run_seed(seed)
        all_rows += rows
        all_failed.append(failed)
        (RESULTS_DIR / f"tree_rules_depth3_seed{seed}.txt").write_text(rules)

    results = pd.DataFrame(all_rows)
    results.to_csv(RESULTS_DIR / "metrics_per_seed.csv", index=False)
    pd.concat(all_failed).to_csv(RESULTS_DIR / "failed_events.csv", index=False)

    # Mean and standard deviation over seeds: the numbers for the report.
    keys = ["experiment", "method", "depth", "tau", "density"]
    metrics = [c for c in results.columns if c not in keys + ["seed"]]
    summary = results.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)

    show = ["method", "depth", "tau", "density", "n_events_mean", "step_fid_all_mean",
            "step_fid_in_event_mean", "event_fid_mean", "event_fid_chance_mean",
            "ordinary_window_fid_mean"]
    pd.set_option("display.width", 200)
    for experiment in ["depth", "tau", "density"]:
        print(f"\n=== {experiment} ablation (mean over seeds) ===")
        print(summary[summary["experiment"] == experiment][show].round(3).to_string(index=False))
    print(f"\nresults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
