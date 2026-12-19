"""Robustness of the main result (plain tree, default depth).

Two questions the main table cannot answer:
  1. Does the gap survive when the weakest agent is left out?
  2. At which traffic densities does the gap appear?

Uses the same episode bootstrap as analyze.py.

Usage:  python src/robustness_checks.py
"""
import numpy as np
import pandas as pd

import analyze
import bootstrap
from config import DEFAULT_DEPTH, FEATURE_NAMES, RESULTS_DIR, TTC_THRESHOLD
from events import critical_steps

RESAMPLES = 2000


def pooled(summaries_by_seed: dict, label: str) -> list[dict]:
    """Mean gap over agents with a bootstrap interval, for one subset."""
    observed, draws = [], []
    for seed, summaries in summaries_by_seed.items():
        observed.append(bootstrap.gaps(summaries))
        draws.append(bootstrap.bootstrap(summaries, RESAMPLES, seed))
    rows = []
    for gap in bootstrap.GAPS:
        mean_observed = np.nanmean([o[gap] for o in observed])
        mean_draws = np.nanmean(np.stack([d[gap] for d in draws]), axis=0)
        events = sum(len(s["events"]) for summaries in summaries_by_seed.values() for s in summaries)
        rows.append({"subset": label, "agents": len(summaries_by_seed), "events": events,
                     "measure": gap, **bootstrap.describe(mean_observed, mean_draws)})
    return rows


def main():
    seeds = analyze.seeds_to_analyse()
    full, by_density = {}, {d: {} for d in ["low", "medium", "high"]}
    for seed in seeds:
        df = analyze.load_seed(seed)
        train, test = analyze.split_by_episode(df, seed)
        model = analyze.fit_explainer("tree", DEFAULT_DEPTH, train, seed)
        match = model.predict(test[FEATURE_NAMES].values) == test["action"].values
        critical = critical_steps(test, TTC_THRESHOLD, "ttc")
        full[seed] = bootstrap.episode_summaries(test, match, critical)
        for density in by_density:
            mask = (test["density"] == density).values
            by_density[density][seed] = bootstrap.episode_summaries(
                test[mask], match[mask], critical[mask])

    rows = pooled(full, "all passing agents")
    worst = min(full, key=lambda s: bootstrap.gaps(full[s])["gap_chance"])
    rows += pooled({s: v for s, v in full.items() if s != worst},
                   f"without agent {worst} (largest gap)")
    for density, summaries in by_density.items():
        rows += pooled(summaries, f"{density} density only")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "robustness_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
