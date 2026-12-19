"""Step 4: build the explainer and measure how faithful it is.

For each trained agent (seed) we
  1. split the recorded EPISODES into train and test,
  2. fit decision trees that imitate the agent's actions,
  3. measure fidelity on the held-out episodes:
       a. per-step fidelity      - share of steps where tree action = agent action
       b. event-level fidelity   - share of safety-critical events in which the
                                   tree matches EVERY action of the event
       c. references for (b):
            - chance level: what (b) would be if every step of an event were
              matched independently at the overall per-step rate, i.e. p^L
            - ordinary windows: the same all-steps-match score on equally long
              stretches of ordinary driving
            - switch-matched ordinary windows: ordinary stretches with the same
              length AND the same number of action changes by the agent
  4. repeat over tree depth, TTC threshold, traffic density and event rule.

Usage:  python src/analyze.py
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from config import (ACTION_NAMES, CV_FOLDS, DATA_DIR, DEFAULT_DEPTH,
                    EVENT_PAD_AFTER, EVENT_RULES, FEATURE_NAMES,
                    MIN_SAMPLES_LEAF, PRECRASH_STEPS, RESULTS_DIR, SEEDS,
                    TEST_FRACTION, TREE_DEPTHS, TTC_THRESHOLD, TTC_THRESHOLDS)
import bootstrap
from events import critical_steps, find_events
from features import READABLE_FEATURES, readable_features

Q_COLS = [f"q{i}" for i in range(5)]
PREV_COLS = [f"prev_action_{ACTION_NAMES[a]}" for a in range(5)]
TREE_METHODS = ["tree", "tree_readable", "tree_qweighted", "tree_prev_action"]
METHODS = ["majority"] + TREE_METHODS
MIN_MATCHED_WINDOWS = bootstrap.MIN_MATCHED_WINDOWS  # smallest ordinary pool accepted
BOOTSTRAP_METHODS = ["tree", "tree_readable"]  # tested at the default depth
BOOTSTRAP_RESAMPLES = 2000


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def add_previous_action(df: pd.DataFrame) -> pd.DataFrame:
    """Add one 0/1 column per action saying what the agent did one step earlier.

    All five are 0 at the first step of an episode. Only the
    "tree_prev_action" explainer uses these columns.
    """
    previous = (df.sort_values(["episode_id", "t"])
                  .groupby("episode_id")["action"].shift(1))
    for a in range(5):
        df[PREV_COLS[a]] = (previous.reindex(df.index) == a).astype(float)
    return df


def load_seed(seed: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"rollouts_seed{seed}.csv")
    # One id per episode across densities; the split below is done on this id.
    df["episode_id"] = df["density"] + "_" + df["episode"].astype(str)
    df = add_previous_action(df)
    return pd.concat([df, readable_features(df)], axis=1)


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
def feature_columns(method: str) -> list[str]:
    if method == "tree_prev_action":
        return FEATURE_NAMES + PREV_COLS
    if method == "tree_readable":
        return READABLE_FEATURES
    return FEATURE_NAMES


def fit_explainer(method: str, depth: int, train: pd.DataFrame, seed: int):
    X, y = train[feature_columns(method)].values, train["action"].values
    if method == "majority":
        # Floor baseline: always predict the agent's most common action. If the
        # agent mostly accelerates, this already scores high per step, which
        # shows why per-step fidelity alone can mislead.
        return DummyClassifier(strategy="most_frequent").fit(X, y)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_SAMPLES_LEAF,
                                  random_state=seed)
    if method in ("tree", "tree_prev_action", "tree_readable"):
        # Plain CART tree: every recorded step counts equally.
        # "tree_prev_action" additionally sees the agent's previous action,
        # which gives the explainer one step of memory.
        # "tree_readable" sees the observation restated as gaps, closing
        # speeds and time-to-collision per lane (features.py).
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


def choose_depth_by_cv(train: pd.DataFrame, seed: int) -> tuple[int, dict]:
    """Pick the tree depth by cross-validation over training EPISODES.

    The test episodes are never touched, so the chosen depth is not tuned on
    the data used for the final numbers.
    """
    folds = GroupKFold(n_splits=CV_FOLDS)
    scores = {}
    for depth in TREE_DEPTHS:
        fold_scores = []
        for fit_idx, val_idx in folds.split(train, groups=train["episode_id"]):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            model = fit_explainer("tree", depth, fit, seed)
            fold_scores.append((model.predict(val[FEATURE_NAMES].values)
                                == val["action"].values).mean())
        scores[depth] = float(np.mean(fold_scores))
    return max(scores, key=scores.get), scores


# --------------------------------------------------------------------------
# Fidelity measures
# --------------------------------------------------------------------------
def evaluate(test: pd.DataFrame, match: np.ndarray, critical: np.ndarray) -> dict:
    """All fidelity measures for one explainer on one set of test episodes.

    `match[i]` is True when the explainer picked the agent's action at step i.
    `critical[i]` is True when step i is safety-critical.
    """
    test = test.assign(match=match, critical=critical)
    events = []        # (length, action changes, fully matched?)
    episodes = []      # (match, in_event, switch) arrays per episode
    for _, ep in test.groupby("episode_id", sort=False):
        ep = ep.sort_values("t")
        m, crit, act = ep["match"].values, ep["critical"].values, ep["action"].values
        # switch[i]: the agent's action at step i differs from step i-1.
        switch = np.zeros(len(m), dtype=bool)
        switch[1:] = act[1:] != act[:-1]
        in_event = np.zeros(len(m), dtype=bool)
        for start, end in find_events(crit, EVENT_PAD_AFTER):
            in_event[start:end + 1] = True
            events.append((end - start + 1, int(switch[start + 1:end + 1].sum()),
                           bool(m[start:end + 1].all())))
        episodes.append((m, in_event, switch))

    match_all = np.concatenate([e[0] for e in episodes])
    in_event_all = np.concatenate([e[1] for e in episodes])
    p_all = match_all.mean()
    lengths = np.array([e[0] for e in events], dtype=int)
    hits = np.array([e[2] for e in events], dtype=bool)
    n_events = len(events)

    # Ordinary windows: every stretch that touches no event, grouped by length
    # and by (length, number of action changes).
    by_length, by_length_switch = defaultdict(list), defaultdict(list)
    for L in np.unique(lengths):
        L = int(L)
        for m, in_event, switch in episodes:
            for s in range(0, len(m) - L + 1):
                if not in_event[s:s + L].any():
                    hit = bool(m[s:s + L].all())
                    by_length[L].append(hit)
                    by_length_switch[(L, int(switch[s + 1:s + L].sum()))].append(hit)

    ordinary = [np.mean(by_length[L]) for L, _, _ in events if by_length[L]]
    # Switch-matched comparison, restricted to events that have enough
    # ordinary windows with the same length and number of action changes.
    matched_ordinary, matched_event_hits = [], []
    for L, k, hit in events:
        pool = by_length_switch.get((L, k), [])
        if len(pool) >= MIN_MATCHED_WINDOWS:
            matched_ordinary.append(np.mean(pool))
            matched_event_hits.append(hit)

    # How often the agent changes action from one step to the next.
    ev_switch = ev_pairs = od_switch = od_pairs = 0
    for m, in_event, switch in episodes:
        both_in = in_event[1:] & in_event[:-1]
        both_out = ~in_event[1:] & ~in_event[:-1]
        ev_switch += int(switch[1:][both_in].sum())
        ev_pairs += int(both_in.sum())
        od_switch += int(switch[1:][both_out].sum())
        od_pairs += int(both_out.sum())

    nan = np.nan
    return {
        "n_steps": len(match_all),
        "n_critical_steps": int(np.sum(critical)),
        "share_critical": float(np.mean(critical)),
        "n_events": n_events,
        "mean_event_len": lengths.mean() if n_events else nan,
        "step_fid_all": p_all,
        "step_fid_ordinary": match_all[~in_event_all].mean() if (~in_event_all).any() else nan,
        "step_fid_in_event": match_all[in_event_all].mean() if in_event_all.any() else nan,
        "event_fid": hits.mean() if n_events else nan,
        # Chance reference: events as hard as an average step, steps independent.
        "event_fid_chance": np.mean(p_all ** lengths) if n_events else nan,
        "ordinary_window_fid": np.mean(ordinary) if ordinary else nan,
        "event_fid_on_matched": np.mean(matched_event_hits) if matched_event_hits else nan,
        "ordinary_fid_switch_matched": np.mean(matched_ordinary) if matched_ordinary else nan,
        "switch_matched_coverage": len(matched_event_hits) / n_events if n_events else nan,
        "switch_rate_in_event": ev_switch / ev_pairs if ev_pairs else nan,
        "switch_rate_ordinary": od_switch / od_pairs if od_pairs else nan,
    }


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def run_seed(seed: int):
    df = load_seed(seed)
    train, test = split_by_episode(df, seed)
    y_train, y_test = train["action"].values, test["action"].values
    rows = []

    def record(experiment, method, depth, tau, density, rule, subset, match, extra=None):
        critical = critical_steps(subset, tau, rule, PRECRASH_STEPS)
        rows.append({"experiment": experiment, "seed": seed, "method": method,
                     "depth": depth, "tau": tau, "density": density, "rule": rule,
                     **evaluate(subset, match, critical), **(extra or {})})

    test_match, train_fid = {}, {}
    for method in METHODS:
        for depth in ([0] if method == "majority" else TREE_DEPTHS):
            model = fit_explainer(method, depth, train, seed)
            cols = feature_columns(method)
            test_match[(method, depth)] = model.predict(test[cols].values) == y_test
            train_fid[(method, depth)] = (model.predict(train[cols].values) == y_train).mean()

    def default_depth(method):
        return 0 if method == "majority" else DEFAULT_DEPTH

    # Ablation 1: tree depth (simplicity against fidelity), with the fidelity
    # on the training episodes alongside to expose overfitting.
    for (method, depth), match in test_match.items():
        record("depth", method, depth, TTC_THRESHOLD, "all", "ttc", test, match,
               {"train_step_fid": train_fid[(method, depth)]})
    # Ablation 2: how strict the definition of "critical" is.
    for method in TREE_METHODS:
        for tau in TTC_THRESHOLDS:
            record("tau", method, DEFAULT_DEPTH, tau, "all", "ttc", test,
                   test_match[(method, DEFAULT_DEPTH)])
    # Ablation 3: traffic density.
    for method in METHODS:
        match = test_match[(method, default_depth(method))]
        for density in ["low", "medium", "high"]:
            mask = (test["density"] == density).values
            record("density", method, default_depth(method), TTC_THRESHOLD, density,
                   "ttc", test[mask], match[mask])
    # Ablation 4: event rule (time-to-collision only, or also pre-crash steps).
    for method in METHODS:
        for rule in EVENT_RULES:
            record("rule", method, default_depth(method), TTC_THRESHOLD, "all", rule,
                   test, test_match[(method, default_depth(method))])

    # Depth chosen by cross-validation on the training episodes only.
    best_depth, cv_scores = choose_depth_by_cv(train, seed)
    depth_rows = [{"seed": seed, "depth": d, "cv_fidelity": s,
                   "train_fidelity": train_fid[("tree", d)],
                   "test_fidelity": test_match[("tree", d)].mean(),
                   "chosen": d == best_depth} for d, s in cv_scores.items()]

    # Material for the error analysis: events the default tree gets wrong.
    model = fit_explainer("tree", DEFAULT_DEPTH, train, seed)
    detail = test.assign(tree_action=model.predict(test[FEATURE_NAMES].values),
                         critical=critical_steps(test, TTC_THRESHOLD, "ttc"))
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

    # Small trees, to show what the explanation looks like: one on the raw
    # observation and one on the readable features.
    small = fit_explainer("tree", 3, train, seed)
    rules = export_text(small, feature_names=FEATURE_NAMES,
                        class_names=[ACTION_NAMES[c] for c in small.classes_])
    small = fit_explainer("tree_readable", 3, train, seed)
    readable_rules = export_text(small, feature_names=READABLE_FEATURES, decimals=1,
                                 class_names=[ACTION_NAMES[c] for c in small.classes_])

    # Per-episode summaries for the bootstrap test (default depth and rule).
    critical = critical_steps(test, TTC_THRESHOLD, "ttc")
    summaries = {m: bootstrap.episode_summaries(test, test_match[(m, DEFAULT_DEPTH)], critical)
                 for m in BOOTSTRAP_METHODS}

    # Facts about the agent's driving in the recorded data, for the report.
    episodes = (df.groupby(["density", "episode_id"])
                  .agg(crashed=("crashed", "max"), ret=("reward", "sum"), steps=("t", "count"))
                  .reset_index())
    driving = (episodes.groupby("density")
                       .agg(crash_rate=("crashed", "mean"), mean_return=("ret", "mean"),
                            mean_steps=("steps", "mean"), episodes=("crashed", "count"))
                       .reset_index().assign(seed=seed))
    shares = df["action"].map(ACTION_NAMES).value_counts(normalize=True).round(3).to_dict()
    print(f"seed {seed}: {len(df)} steps, {len(episodes)} episodes, "
          f"crash rate {episodes['crashed'].mean():.1%}, cv-chosen depth {best_depth}")
    print("  action shares:", shares)
    return {"rows": rows, "failed": failed_df, "rules": rules,
            "readable_rules": readable_rules, "depth_rows": depth_rows,
            "driving": driving, "summaries": summaries}


def bootstrap_table(summaries_by_seed: dict) -> pd.DataFrame:
    """Confidence intervals and p-values for the gaps, per agent and pooled.

    The pooled row averages the gap over agents; each resample redraws the
    episodes of every agent independently.
    """
    rows = []
    for method in BOOTSTRAP_METHODS:
        draws_by_seed = {}
        for seed, summaries in summaries_by_seed.items():
            observed = bootstrap.gaps(summaries[method])
            draws = bootstrap.bootstrap(summaries[method], BOOTSTRAP_RESAMPLES, seed)
            draws_by_seed[seed] = (observed, draws)
            for gap in bootstrap.GAPS:
                rows.append({"method": method, "agent": str(seed), "measure": gap,
                             **bootstrap.describe(observed[gap], draws[gap])})
        for gap in bootstrap.GAPS:
            observed = np.nanmean([o[gap] for o, _ in draws_by_seed.values()])
            pooled = np.nanmean(np.stack([d[gap] for _, d in draws_by_seed.values()]), axis=0)
            rows.append({"method": method, "agent": "all (mean)", "measure": gap,
                         **bootstrap.describe(observed, pooled)})
    return pd.DataFrame(rows)


def seeds_to_analyse() -> list[int]:
    """Agents that passed the quality bar in evaluate_agent.py.

    Falls back to every seed when that step has not been run.
    """
    selection = RESULTS_DIR / "selected_agents.csv"
    if not selection.exists():
        return list(SEEDS)
    table = pd.read_csv(selection)
    passing = table[table["passes_bar"]]["seed"].tolist()
    excluded = table[~table["passes_bar"]]["seed"].tolist()
    print(f"agents analysed (pass the quality bar): {passing}; excluded: {excluded}")
    return passing


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    all_rows, all_failed, all_depth, all_driving, all_summaries = [], [], [], [], {}
    for seed in seeds_to_analyse():
        if not (DATA_DIR / f"rollouts_seed{seed}.csv").exists():
            print(f"seed {seed}: no data file, skipped")
            continue
        out = run_seed(seed)
        all_rows += out["rows"]
        all_failed.append(out["failed"])
        all_depth += out["depth_rows"]
        all_driving.append(out["driving"])
        all_summaries[seed] = out["summaries"]
        (RESULTS_DIR / f"tree_rules_depth3_seed{seed}.txt").write_text(out["rules"])
        (RESULTS_DIR / f"tree_rules_readable_depth3_seed{seed}.txt").write_text(out["readable_rules"])

    if not all_rows:
        raise SystemExit("No data files found. Run src/collect_data.py first.")
    results = pd.DataFrame(all_rows)
    results.to_csv(RESULTS_DIR / "metrics_per_seed.csv", index=False)
    tests = bootstrap_table(all_summaries)
    tests.to_csv(RESULTS_DIR / "bootstrap_gaps.csv", index=False)
    pd.concat(all_failed).to_csv(RESULTS_DIR / "failed_events.csv", index=False)
    pd.DataFrame(all_depth).to_csv(RESULTS_DIR / "depth_selection.csv", index=False)
    pd.concat(all_driving).to_csv(RESULTS_DIR / "agent_driving_stats.csv", index=False)

    # Mean and standard deviation over seeds: the numbers for the report.
    keys = ["experiment", "method", "depth", "tau", "density", "rule"]
    metrics = [c for c in results.columns if c not in keys + ["seed"]]
    summary = results.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)

    show = ["method", "depth", "tau", "density", "rule", "n_events_mean",
            "step_fid_all_mean", "step_fid_in_event_mean", "event_fid_mean",
            "event_fid_chance_mean", "ordinary_window_fid_mean",
            "event_fid_on_matched_mean", "ordinary_fid_switch_matched_mean"]
    pd.set_option("display.width", 250)
    for experiment in ["depth", "tau", "density", "rule"]:
        print(f"\n=== {experiment} ablation (mean over seeds) ===")
        print(summary[summary["experiment"] == experiment][show].round(3).to_string(index=False))
    print(f"\n=== bootstrap test of the gaps (depth {DEFAULT_DEPTH}, "
          f"{BOOTSTRAP_RESAMPLES} episode resamples; negative gap = worse in events) ===")
    print(tests.round(3).to_string(index=False))
    print(f"\nresults written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
