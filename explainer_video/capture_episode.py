"""Replay one held-out trip of agent 0 in the simulator and save pictures.

The explainer video shows a real trip: what the agent did at every step,
what the depth-4 tree said, and how close a crash was. This script picks the
trip from the saved data, drives it again with the same seed, checks that the
replay is identical to the saved data, and saves one picture per step.

Usage:  python explainer_video/capture_episode.py <output_folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze  # noqa: E402
from common import front_ttc, make_env  # noqa: E402
from config import DENSITIES, MODELS_DIR, TTC_THRESHOLD, EVENT_PAD_AFTER  # noqa: E402
from events import critical_steps, find_events  # noqa: E402

SEED = 0
DEPTH = 4


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    df = analyze.load_seed(SEED)
    train, test = analyze.split_by_episode(df, SEED)
    tree = analyze.fit_explainer("tree", DEPTH, train, SEED)
    cols = analyze.feature_columns("tree")
    test = test.sort_values(["episode_id", "t"]).copy()
    test["tree_action"] = tree.predict(test[cols].values)
    test["match"] = test["tree_action"] == test["action"]
    test["critical"] = critical_steps(test, TTC_THRESHOLD)
    print("held-out per-step fidelity, agent 0:", round(test["match"].mean(), 4))

    # Pick a trip that shows the idea: long enough, one clear event that the
    # tree gets partly wrong, and an ordinary per-step score.
    candidates = []
    for eid, ep in test.groupby("episode_id"):
        if ep["density"].iloc[0] != "medium" or not 22 <= len(ep) <= 30:
            continue
        events = find_events(ep["critical"].values, EVENT_PAD_AFTER)
        if len(events) != 1:
            continue
        s, e = events[0]
        length = e - s + 1
        inside = ep["match"].values[s:e + 1]
        if 3 <= length <= 5 and 0 < inside.sum() < length and 5 <= s <= 18:
            score = abs(ep["match"].mean() - 0.635)
            candidates.append((score, eid, s, e))
    candidates.sort()
    print("candidates:", candidates[:5])
    _, eid, s, e = candidates[0]
    ep = test[test["episode_id"] == eid]
    ep_number = int(ep["episode"].iloc[0])
    d_index = list(DENSITIES).index("medium")

    from stable_baselines3 import DQN
    model = DQN.load(MODELS_DIR / f"dqn_seed{SEED}")
    env = make_env(density=DENSITIES["medium"], render_mode="rgb_array")
    env.unwrapped.config.update({"screen_width": 1200, "screen_height": 260,
                                 "scaling": 9.0, "offscreen_rendering": True})
    obs, _ = env.reset(seed=100_000 * (SEED + 1) + 10_000 * d_index + ep_number)

    steps = []
    for t, row in enumerate(ep.itertuples()):
        Image.fromarray(env.render()).save(out / f"frame_{t:02d}.png")
        ttc, gap = front_ttc(env)
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        assert action == row.action, f"replay differs from saved data at step {t}"
        steps.append({"t": t, "agent": action, "tree": int(row.tree_action),
                      "match": bool(row.match), "critical": bool(row.critical),
                      "ttc": None if np.isinf(ttc) else round(float(ttc), 2),
                      "gap": None if np.isinf(gap) else round(float(gap), 1),
                      "speed": round(float(env.unwrapped.vehicle.speed), 1)})
        obs, _, terminated, truncated, info = env.step(action)
    Image.fromarray(env.render()).save(out / f"frame_{len(steps):02d}.png")
    env.close()

    info = {"episode_id": eid, "event": [int(s), int(e)],
            "crashed": bool(ep["crashed"].max()), "steps": steps,
            "per_step": round(float(ep["match"].mean()), 4),
            "sample_rows": ep[["t", "ego_vx", "veh1_x", "veh1_y", "veh1_vx",
                               "action", "ttc", "crashed"]].head(6).round(3)
                           .astype(object).values.tolist()}
    (out / "episode.json").write_text(json.dumps(info, indent=1))
    print("trip", eid, "steps", len(steps), "event", (s, e),
          "per-step", info["per_step"], "crashed", info["crashed"])
    print("agent:", [x["agent"] for x in steps])
    print("tree :", [x["tree"] for x in steps])
    print("ttc  :", [x["ttc"] for x in steps])


if __name__ == "__main__":
    main()
