"""Definition of a safety-critical event (no simulator needed)."""
import numpy as np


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
