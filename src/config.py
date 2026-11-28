"""Shared settings for the whole project.

Every number that affects the results lives here, so the experiments can be
reproduced (and changed) from one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# --- Reproducibility -------------------------------------------------------
# Three independent agents. Results are reported as mean +/- std over seeds,
# so a finding cannot be an accident of one lucky training run.
SEEDS = [0, 1, 2]

# --- Simulator -------------------------------------------------------------
# "highway-fast-v0" is highway-env's faster variant of the highway task
# (fewer lanes and vehicles, coarser simulation). It makes laptop training
# feasible. The observation is the default "Kinematics" table: 5 vehicles x
# 5 features (presence, x, y, vx, vy), other vehicles relative to the ego car.
ENV_ID = "highway-fast-v0"

# --- Agent (the black box we explain) --------------------------------------
TRAIN_TIMESTEPS = 20_000

# --- Data collection -------------------------------------------------------
# Traffic density is highway-env's "vehicles_density" setting. The agent is
# trained at 1.0 (the default) and then observed at three levels.
DENSITIES = {"low": 1.0, "medium": 1.5, "high": 2.0}
EPISODES_PER_DENSITY = 200

# --- Safety-critical events ------------------------------------------------
# A step is "critical" when time-to-collision (TTC) with the car ahead in the
# same lane is below this many seconds. An event is an unbroken run of
# critical steps plus EVENT_PAD_AFTER following step(s), so that the agent's
# response (for example braking, then changing lane) is inside the event.
TTC_THRESHOLD = 3.0
TTC_THRESHOLDS = [2.0, 3.0, 4.0, 5.0]   # sensitivity analysis
EVENT_PAD_AFTER = 1

# --- Explainer (decision tree) ---------------------------------------------
TREE_DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]  # ablation: simplicity vs fidelity
DEFAULT_DEPTH = 4
TEST_FRACTION = 0.3                      # share of EPISODES held out for testing

ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}

# Readable names for the 25 observation values the agent (and the tree) sees.
_ROWS = ["ego", "veh1", "veh2", "veh3", "veh4"]
_COLS = ["presence", "x", "y", "vx", "vy"]
FEATURE_NAMES = [f"{r}_{c}" for r in _ROWS for c in _COLS]
