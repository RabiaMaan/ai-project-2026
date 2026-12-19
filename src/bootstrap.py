"""Is the gap between events and their references more than luck?

Method: episode bootstrap. The held-out EPISODES of an agent are resampled
with replacement many times; each time the gaps are recomputed. The spread of
the recomputed gaps gives a 95% confidence interval, and the share of
resamples in which the gap is not negative gives a one-sided p-value.

Why episodes and not steps or windows: steps inside one episode depend on each
other, and ordinary windows overlap. Resampling whole episodes keeps that
dependence intact. A plain permutation of window labels would treat
overlapping windows as independent and overstate the evidence.

Gaps (negative = the tree does worse in events):
  gap_chance   event-level fidelity  -  level expected from the per-step rate
  gap_matched  event-level fidelity  -  ordinary windows with the same length
               and the same number of action changes
  gap_step     per-step fidelity inside events  -  outside events
"""
from collections import defaultdict

import numpy as np

from config import EVENT_PAD_AFTER
from events import find_events

MIN_MATCHED_WINDOWS = 5
GAPS = ["gap_chance", "gap_matched", "gap_step"]


def episode_summaries(test, match, critical) -> list[dict]:
    """Everything the gaps need, stored per held-out episode."""
    test = test.assign(match=match, critical=critical)
    raw = []
    for _, ep in test.groupby("episode_id", sort=False):
        ep = ep.sort_values("t")
        m, crit, act = ep["match"].values, ep["critical"].values, ep["action"].values
        switch = np.zeros(len(m), dtype=bool)
        switch[1:] = act[1:] != act[:-1]
        in_event = np.zeros(len(m), dtype=bool)
        events = []
        for start, end in find_events(crit, EVENT_PAD_AFTER):
            in_event[start:end + 1] = True
            events.append((end - start + 1, int(switch[start + 1:end + 1].sum()),
                           bool(m[start:end + 1].all())))
        raw.append((m, in_event, switch, events))

    lengths = sorted({L for _, _, _, events in raw for L, _, _ in events})
    summaries = []
    for m, in_event, switch, events in raw:
        by_length = defaultdict(lambda: [0, 0])          # L -> [hits, windows]
        by_length_switch = defaultdict(lambda: [0, 0])   # (L, k) -> [hits, windows]
        for L in lengths:
            for s in range(0, len(m) - L + 1):
                if not in_event[s:s + L].any():
                    hit = int(m[s:s + L].all())
                    k = int(switch[s + 1:s + L].sum())
                    by_length[L][0] += hit
                    by_length[L][1] += 1
                    by_length_switch[(L, k)][0] += hit
                    by_length_switch[(L, k)][1] += 1
        summaries.append({
            "steps": len(m), "matches": int(m.sum()),
            "steps_in": int(in_event.sum()), "matches_in": int(m[in_event].sum()),
            "events": events, "by_length": dict(by_length),
            "by_length_switch": dict(by_length_switch),
        })
    return summaries


def gaps(summaries: list[dict]) -> dict:
    """Compute the three gaps from a list of episode summaries."""
    steps = sum(s["steps"] for s in summaries)
    matches = sum(s["matches"] for s in summaries)
    steps_in = sum(s["steps_in"] for s in summaries)
    matches_in = sum(s["matches_in"] for s in summaries)
    events = [e for s in summaries for e in s["events"]]
    nan = float("nan")
    if not events or steps == steps_in or steps_in == 0:
        return {g: nan for g in GAPS}

    p_all = matches / steps
    hits = np.array([hit for _, _, hit in events], dtype=float)
    lengths = np.array([L for L, _, _ in events])
    gap_chance = hits.mean() - np.mean(p_all ** lengths)

    pool = defaultdict(lambda: [0, 0])
    for s in summaries:
        for key, (h, n) in s["by_length_switch"].items():
            pool[key][0] += h
            pool[key][1] += n
    event_hits, ordinary = [], []
    for L, k, hit in events:
        h, n = pool.get((L, k), (0, 0))
        if n >= MIN_MATCHED_WINDOWS:
            event_hits.append(hit)
            ordinary.append(h / n)
    gap_matched = np.mean(event_hits) - np.mean(ordinary) if event_hits else nan

    gap_step = matches_in / steps_in - (matches - matches_in) / (steps - steps_in)
    return {"gap_chance": gap_chance, "gap_matched": gap_matched, "gap_step": gap_step}


def bootstrap(summaries: list[dict], n_resamples: int, seed: int) -> dict:
    """Resample episodes; return the recomputed gaps as arrays."""
    rng = np.random.default_rng(seed)
    n = len(summaries)
    draws = {g: np.empty(n_resamples) for g in GAPS}
    for b in range(n_resamples):
        sample = [summaries[i] for i in rng.integers(0, n, n)]
        result = gaps(sample)
        for g in GAPS:
            draws[g][b] = result[g]
    return draws


def describe(observed: float, draws: np.ndarray) -> dict:
    """Observed gap, 95% interval and one-sided p-value from bootstrap draws."""
    draws = draws[~np.isnan(draws)]
    return {"gap": observed,
            "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)),
            # Share of resamples in which the gap is zero or positive.
            "p_one_sided": float((draws >= 0).mean())}
