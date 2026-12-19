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
# Ten independently trained agents (seeds 5-9 were added on 19 December to
# strengthen the evidence; same code and settings as seeds 0-4). Results are
# reported as mean +/- std over the agents that pass the quality bar below,
# so a finding cannot be an accident of one lucky training run.
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# --- Simulator -------------------------------------------------------------
# "highway-fast-v0" is highway-env's faster variant of the highway task
# (fewer lanes and vehicles, coarser simulation). It makes laptop training
# feasible. The observation is the default "Kinematics" table: 5 vehicles x
# 5 features (presence, x, y, vx, vy), other vehicles relative to the ego car.
ENV_ID = "highway-fast-v0"

# --- Traffic ---------------------------------------------------------------
# Traffic density is highway-env's "vehicles_density" setting. The agent is
# trained on all three levels (one picked at random per episode) and then
# observed at each level, so no level is unfamiliar to it.
DENSITIES = {"low": 1.0, "medium": 1.5, "high": 2.0}

# --- Agent (the black box we explain) --------------------------------------
# History of this setting:
#   run 1: 20,000 steps at low density only -> agents crashed in most episodes
#          (archive_v1_20k_low_density/).
#   run 2: 60,000 steps on mixed densities, interrupted at 40,000. The 40,000-
#          step agents were no better than the 20,000-step ones, and one was
#          much worse (archive_v2_interrupted_60k/). DQN training is unstable:
#          longer is not reliably better.
#   run 3 (current): save the agent every 5,000 steps and keep, per seed, the
#          checkpoint that crashes least on validation episodes. This is
#          ordinary model selection (early stopping).
TRAIN_TIMESTEPS = 30_000
CHECKPOINT_EVERY = 5_000
EVAL_EPISODES = 50             # validation episodes per density, own seeds
# Quality bar, fixed before run 2 was trained: an agent counts as competent
# if it crashes in at most 10% of low-density validation episodes. Only
# competent agents are explained.
MAX_CRASH_RATE_LOW = 0.10

# --- Data collection -------------------------------------------------------
EPISODES_PER_DENSITY = 200

# --- Safety-critical events ------------------------------------------------
# A step is "critical" when time-to-collision (TTC) with the car ahead in the
# same lane is below this many seconds. An event is an unbroken run of
# critical steps plus EVENT_PAD_AFTER following step(s), so that the agent's
# response (for example braking, then changing lane) is inside the event.
TTC_THRESHOLD = 3.0
TTC_THRESHOLDS = [2.0, 3.0, 4.0, 5.0]   # sensitivity analysis
EVENT_PAD_AFTER = 1
# Second event rule: also treat the last steps before a crash as critical,
# because time-to-collision cannot see side collisions.
EVENT_RULES = ["ttc", "ttc_or_precrash"]
PRECRASH_STEPS = 2

# --- Explainer (decision tree) ---------------------------------------------
TREE_DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]  # ablation: simplicity vs fidelity
DEFAULT_DEPTH = 4
# A leaf must cover at least this many recorded steps. Without it, deep trees
# memorise single situations (the first run: 0.88 fidelity on training
# episodes against 0.71 on held-out ones at depth 10).
MIN_SAMPLES_LEAF = 20
CV_FOLDS = 5                             # depth is also chosen by cross-validation
TEST_FRACTION = 0.3                      # share of EPISODES held out for testing

ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}

# Readable names for the 25 observation values the agent (and the tree) sees.
_ROWS = ["ego", "veh1", "veh2", "veh3", "veh4"]
_COLS = ["presence", "x", "y", "vx", "vy"]
FEATURE_NAMES = [f"{r}_{c}" for r in _ROWS for c in _COLS]
