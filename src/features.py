"""Readable features: the agent's observation restated in driving terms.

The agent sees 25 normalised numbers (5 vehicles x presence, x, y, vx, vy).
A rule such as "veh2_x <= 0.11" is hard to read. Here the same observation is
turned into quantities a driver would name: speed, lane, and for the lane
ahead, the lane to the left and the lane to the right, the gap to the nearest
car in front, how fast the ego car is closing on it, and the time-to-collision.
Samadi et al. (2025) state their extracted rules in time-to-collision too.

Nothing is added that the agent could not see: every feature is computed from
the recorded observation only.

Units of the highway-env "Kinematics" observation (checked on recorded data):
  x  : 1.0 = 200 m   (other vehicles: distance ahead of the ego car)
  y  : 1/3 = one lane (other vehicles: lateral offset from the ego car)
  vx : 1.0 = 80 m/s  (other vehicles: speed relative to the ego car)
"""
import numpy as np
import pandas as pd

X_SCALE = 200.0      # metres per unit of x
V_SCALE = 80.0       # m/s per unit of vx
LANE = 1.0 / 3.0     # one lane in units of y
LANES = 3
CAR_LENGTH = 5.0     # metres; centre distance minus this is the bumper gap
NO_CAR_GAP = 200.0   # gap reported when no car is seen ahead in that lane
NO_TTC = 99.0        # time-to-collision reported when not closing in

READABLE_FEATURES = [
    "speed_mps", "lane_index", "left_lane_exists", "right_lane_exists",
    "gap_ahead_m", "closing_ahead_mps", "ttc_ahead_s",
    "gap_left_m", "closing_left_mps", "ttc_left_s", "left_alongside",
    "gap_right_m", "closing_right_mps", "ttc_right_s", "right_alongside",
]


def readable_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the readable features for every recorded step."""
    others = range(1, 5)
    present = np.stack([df[f"veh{i}_presence"].values for i in others], axis=1) > 0.5
    ahead_m = np.stack([df[f"veh{i}_x"].values for i in others], axis=1) * X_SCALE
    lane_offset = np.rint(np.stack([df[f"veh{i}_y"].values for i in others], axis=1) / LANE)
    rel_speed = np.stack([df[f"veh{i}_vx"].values for i in others], axis=1) * V_SCALE
    rows = np.arange(len(df))

    lane_index = np.clip(np.rint(df["ego_y"].values / LANE), 0, LANES - 1)
    out = {
        "speed_mps": df["ego_vx"].values * V_SCALE,
        "lane_index": lane_index,                       # 0 = leftmost lane
        "left_lane_exists": (lane_index > 0).astype(float),
        "right_lane_exists": (lane_index < LANES - 1).astype(float),
    }
    for name, offset in [("ahead", 0), ("left", -1), ("right", 1)]:
        in_lane = present & (lane_offset == offset)
        in_front = in_lane & (ahead_m > 0)
        distance = np.where(in_front, ahead_m, np.inf)
        nearest = distance.argmin(axis=1)
        has_car = in_front.any(axis=1)
        gap = np.where(has_car, np.clip(distance[rows, nearest] - CAR_LENGTH, 0, None), NO_CAR_GAP)
        # Positive closing speed: the ego car is catching up with that car.
        closing = np.where(has_car, -rel_speed[rows, nearest], 0.0)
        ttc = np.where(has_car & (closing > 0.1), gap / np.maximum(closing, 0.1), NO_TTC)
        out[f"gap_{name}_m"] = gap
        out[f"closing_{name}_mps"] = closing
        out[f"ttc_{name}_s"] = np.minimum(ttc, NO_TTC)
        if offset != 0:
            # A car beside or just behind in that lane makes a lane change unsafe.
            out[f"{name}_alongside"] = (in_lane & (ahead_m <= 0)).any(axis=1).astype(float)
    return pd.DataFrame(out, index=df.index)[READABLE_FEATURES]
