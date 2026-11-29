"""Definition of safety-critical steps and events (no simulator needed)."""
import numpy as np
import pandas as pd


def critical_steps(df: pd.DataFrame, tau: float, rule: str = "ttc",
                   precrash_steps: int = 2) -> np.ndarray:
    """Mark which recorded steps are safety-critical.

    rule "ttc":             time-to-collision with the car ahead is below tau.
    rule "ttc_or_precrash": the above, OR the step is one of the last
                            `precrash_steps` steps of an episode that ended in
                            a crash.

    Time-to-collision only looks at the car ahead in the same lane, so it
    misses side collisions during lane changes. The second rule is defined by
    the outcome and therefore covers every crash.
    """
    critical = df["ttc"].values < tau
    if rule == "ttc":
        return critical
    if rule == "ttc_or_precrash":
        by_episode = df.groupby("episode_id")
        last_t = by_episode["t"].transform("max").values
        crashed = by_episode["crashed"].transform("max").values.astype(bool)
        return critical | (crashed & (df["t"].values > last_t - precrash_steps))
    raise ValueError(f"unknown rule: {rule}")


def find_events(critical: np.ndarray, pad_after: int) -> list[tuple[int, int]]:
    """Return (start, end) index pairs of events inside one episode.

    An event is a maximal run of consecutive critical steps, extended by
    `pad_after` steps so the agent's follow-up action is included.
    Indices are inclusive. A fixed rule like this avoids hand-picking events.
    """
    events = []
    n = len(critical)
    i = 0
    while i < n:
        if critical[i]:
            j = i
            while j + 1 < n and critical[j + 1]:
                j += 1
            end = min(j + pad_after, n - 1)
            events.append((i, end))
            i = end + 1
        else:
            i += 1
    return events
