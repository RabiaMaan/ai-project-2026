"""Build the narrated explainer video of the project.

Every scene is drawn with matplotlib, the narration is spoken by the Windows
text-to-speech voice, and ffmpeg (from the imageio-ffmpeg package) joins them.
The trip shown in the video is a real held-out trip of agent 0; run
capture_episode.py first to create its pictures.

Usage:  python explainer_video/make_video.py <work_folder> [--stills]
        --stills draws the pictures only (no voice, no video), for checking.
"""
import json
import subprocess
import sys
import textwrap
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(sys.argv[1])
EP_DIR = WORK / "episode"
FRAME_DIR = WORK / "frames"
AUDIO_DIR = WORK / "audio"
OUT = ROOT / "explainer_video" / "project_explainer.mp4"
FPS = 10
PAD = 0.45          # silence after each sentence, seconds

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# Colours (validated default palette of the chart guide)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_L = "#257de0", "#cce3fd"
ORANGE, ORANGE_L = "#f47230", "#fde3d3"
GREY, GREY_L = "#9a9a9a", "#efefef"
GOOD, BAD, BAD_L = "#008a17", "#dc3c3d", "#fbe3e3"

ACTIONS = ["LEFT", "STAY", "RIGHT", "FASTER", "SLOWER"]
ACTIONS_LONG = ["Change to left lane", "Stay", "Change to right lane",
                "Go faster", "Go slower"]

EP = json.loads((EP_DIR / "episode.json").read_text())
STEPS = EP["steps"]
N = len(STEPS)
EV0, EV1 = EP["event"]
MATCHES = sum(s["match"] for s in STEPS)


# ---------------------------------------------------------------- numbers
def project_numbers():
    sel = pd.read_csv(ROOT / "results" / "selected_agents.csv")
    passing = sel[sel["passes_bar"]]["seed"].tolist()
    steps = trips = 0
    for seed in passing:
        d = pd.read_csv(ROOT / "data" / f"rollouts_seed{seed}.csv",
                        usecols=["density", "episode"])
        steps += len(d)
        trips += len(d.drop_duplicates())
    return sel, passing, steps, trips


SEL, PASSING, TOTAL_STEPS, TOTAL_TRIPS = project_numbers()
print("agents", PASSING, "steps", TOTAL_STEPS, "trips", TOTAL_TRIPS)


# ---------------------------------------------------------------- drawing
def canvas(title):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 720)
    ax.axis("off")
    ax.text(50, 676, title, fontsize=25, fontweight="bold", color=INK, va="center")
    ax.plot([50, 1230], [642, 642], color=AXIS, lw=1)
    return fig, ax


def caption(ax, text):
    ax.add_patch(Rectangle((0, 0), 1280, 112, fc="#f2f2f2", ec="none"))
    lines = textwrap.wrap(text, 96)
    ax.text(640, 56, "\n".join(lines), fontsize=15.5, color=INK, ha="center",
            va="center", linespacing=1.35)


def box(ax, x, y, w, h, text="", fc="white", ec=AXIS, lw=1.2, size=13,
        color=INK, weight="normal", r=8, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw,
                                alpha=alpha))
    if text:
        ax.text(x + w / 2, y + h / 2, text, fontsize=size, color=color, ha="center",
                va="center", fontweight=weight, linespacing=1.3, alpha=alpha)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=18))


def tick(ax, x, y, r=11, lw=3.2):
    ax.plot([x - r, x - r * 0.3, x + r], [y, y - r * 0.75, y + r * 0.8],
            color=GOOD, lw=lw, solid_capstyle="round", solid_joinstyle="round")


def cross(ax, x, y, r=10, lw=3.2):
    ax.plot([x - r, x + r], [y - r, y + r], color=BAD, lw=lw, solid_capstyle="round")
    ax.plot([x - r, x + r], [y + r, y - r], color=BAD, lw=lw, solid_capstyle="round")


_road_cache = {}


def road(t, x0=None, x1=None):
    """Picture of the road at step t, cropped to the lanes."""
    key = (t, x0, x1)
    if key not in _road_cache:
        img = np.asarray(Image.open(EP_DIR / f"frame_{t:02d}.png").convert("RGB"))
        img = img[36:224, slice(x0, x1)]
        _road_cache[key] = img
    return _road_cache[key]


def show_road(ax, t, cx, y, width, x0=None, x1=None):
    img = road(t, x0, x1)
    h = width * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=[cx - width / 2, cx + width / 2, y, y + h],
              aspect="auto", zorder=2)
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 720)
    return h


def bullets(ax, items, shown, y0=585, dy=74, size=16, x=90):
    for i, (head, body) in enumerate(items[:shown]):
        y = y0 - i * dy
        new = i == shown - 1
        ax.add_patch(plt.Circle((x, y), 15, fc=BLUE if new else BLUE_L, ec="none"))
        ax.text(x, y, str(i + 1), fontsize=13, fontweight="bold", ha="center",
                va="center", color="white" if new else INK)
        ax.text(x + 34, y + 11, head, fontsize=size, fontweight="bold", color=INK,
                va="center")
        ax.text(x + 34, y - 15, body, fontsize=size - 3, color=INK2, va="center")


# ---------------------------------------------------------------- beats
BEATS = []   # (title, text, [draw functions], minimum duration)


def beat(title, text, draws, min_dur=0.0):
    if callable(draws):
        draws = [draws]
    BEATS.append((title, text, draws, min_dur))


# ---- 1. title
def d_title(ax):
    ax.text(640, 500, "Can we trust the explanation\nof a self-driving agent?",
            fontsize=38, fontweight="bold", ha="center", va="center", color=INK,
            linespacing=1.3)
    ax.text(640, 385, "Per-step versus event-level fidelity of decision-tree explanations",
            fontsize=17, ha="center", color=INK2)
    show_road(ax, 8, 640, 185, 760)
    ax.text(640, 160, "CS-860 Artificial Intelligence  |  project explained in simple words",
            fontsize=13, ha="center", color=INK2)


beat("Our project in simple words",
     "This video explains our project in simple words. We ask one question. When a "
     "computer drives a car, and we explain its decisions with simple rules, can we "
     "trust those rules in dangerous moments?", d_title)

# ---- 2. how an agent car works
T2 = "1. How an agent car works"


def d_agent(stage, t=0):
    def draw(ax):
        show_road(ax, t, 640, 498, 880)
        ax.text(200, 478, "green = our agent     blue = other traffic     the cars drive to the right",
                fontsize=12, color=INK2)
        if stage >= 1:
            box(ax, 60, 250, 330, 170, fc=GREY_L, ec="none")
            ax.text(225, 392, "1. SEES", fontsize=15, fontweight="bold", ha="center")
            ax.text(225, 325, "position and speed of itself\nand of 4 nearby cars\n= 25 numbers",
                    fontsize=13.5, ha="center", va="center", linespacing=1.4)
        if stage >= 2:
            arrow(ax, 400, 335, 465, 335)
            box(ax, 475, 250, 330, 170, fc=BLUE_L, ec="none")
            ax.text(640, 392, "2. BRAIN", fontsize=15, fontweight="bold", ha="center")
            ax.text(640, 325, "a neural network\npicks the action it thinks\nis best",
                    fontsize=13.5, ha="center", va="center", linespacing=1.4)
            arrow(ax, 815, 335, 880, 335)
            box(ax, 890, 250, 330, 170, fc=GREY_L, ec="none")
            ax.text(1055, 392, "3. ACTS", fontsize=15, fontweight="bold", ha="center")
            ax.text(1055, 325, "one of 5 actions:\nleft lane, stay, right lane,\nfaster, slower",
                    fontsize=13.5, ha="center", va="center", linespacing=1.4)
        if stage == 3:
            chosen = STEPS[t]["agent"]
            ax.text(60, 205, f"Step {t + 1}", fontsize=20, fontweight="bold", va="center")
            ax.text(190, 205, f"speed {STEPS[t]['speed']:.0f} m/s", fontsize=14,
                    color=INK2, va="center")
            for a in range(5):
                on = a == chosen
                box(ax, 380 + a * 172, 180, 160, 50, ACTIONS_LONG[a], size=12,
                    fc=BLUE if on else "white", ec=BLUE if on else AXIS,
                    color="white" if on else INK2, weight="bold" if on else "normal")
            ax.text(1245, 150, "the agent's choice at this step is filled in",
                    fontsize=11, color=INK2, ha="right")
    return draw


beat(T2, "This is a highway simulator. The green car is driven by a computer program. "
         "We call it the agent. The blue cars are other traffic.", d_agent(0))
beat(T2, "Once every second, the agent looks at the road. It gets the position and "
         "speed of itself and of four nearby cars. That is 25 numbers.", d_agent(1))
beat(T2, "A neural network, which is the brain, takes these numbers and picks one of "
         "five actions. Change to the left lane, stay, change to the right lane, go "
         "faster, or go slower.", d_agent(2))
beat(T2, "One second later it looks again and picks again. Each of these seconds is "
         "called a step. Watch our real agent drive, step by step.",
     [d_agent(3, t) for t in range(0, 14)], min_dur=10.0)

# ---- 3. how it learned
T3 = "2. How the agent learned to drive"


def d_learn(stage):
    def draw(ax):
        box(ax, 110, 430, 280, 120, "The agent tries\nan action", fc=BLUE_L, ec="none", size=16)
        arrow(ax, 400, 490, 490, 490)
        box(ax, 500, 430, 280, 120, "The simulator\ngives points", fc=GREY_L, ec="none", size=16)
        arrow(ax, 790, 490, 880, 490)
        box(ax, 890, 430, 280, 120, "The brain is\nadjusted a little", fc=BLUE_L, ec="none", size=16)
        ax.annotate("", xy=(250, 425), xytext=(1030, 425),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2,
                                    connectionstyle="arc3,rad=-0.25", mutation_scale=18))
        ax.text(640, 318, "repeat thousands of times", fontsize=13, color=INK2, ha="center")
        tick(ax, 540, 595)
        ax.text(562, 595, "fast and safe driving: plus points", fontsize=13, va="center")
        cross(ax, 540, 565)
        ax.text(562, 565, "a crash: points lost, trip ends", fontsize=13, va="center")
        if stage >= 1:
            facts = [("Method", "DQN (deep Q-learning)"), ("From our course", "reinforcement learning, Q-learning"),
                     ("Practice", "30,000 steps per agent"), ("Brain size", "2 layers of 256 units")]
            for i, (k, v) in enumerate(facts):
                x = 70 + i * 290
                box(ax, x, 160, 270, 110, fc="white", ec=AXIS)
                ax.text(x + 135, 238, k, fontsize=12, color=INK2, ha="center")
                ax.text(x + 135, 198, v, fontsize=13.5, fontweight="bold", ha="center")
    return draw


beat(T3, "Nobody wrote driving rules for this agent. It learned by trial and error. "
         "Driving fast and safely gives points. A crash loses points.", d_learn(0))
beat(T3, "This learning method is called deep Q learning, or DQN for short. It is the "
         "reinforcement learning from our course. We trained each agent for 30,000 "
         "practice steps.", d_learn(1))

# ---- 4. the problem
T4 = "3. The problem: nobody can read the brain"


def d_problem(stage):
    def draw(ax):
        box(ax, 80, 400, 250, 150, "25 numbers\nfrom the road", fc=GREY_L, ec="none", size=16)
        arrow(ax, 345, 475, 455, 475)
        box(ax, 470, 370, 340, 210, fc="#222222", ec="none")
        ax.text(640, 500, "?", fontsize=60, color="white", ha="center", va="center",
                fontweight="bold")
        ax.text(640, 410, "about 74,000 numbers inside", fontsize=14, color="white", ha="center")
        arrow(ax, 825, 475, 935, 475)
        box(ax, 950, 400, 250, 150, '"Go slower"', fc=BLUE_L, ec="none", size=18, weight="bold")
        if stage >= 1:
            asks = [("Engineer", '"Why did it brake here?"'),
                    ("Passenger", '"Can I trust this car?"'),
                    ("Accident investigator", '"Why did it crash?"')]
            for i, (who, q) in enumerate(asks):
                x = 80 + i * 390
                box(ax, x, 170, 350, 130, fc="white", ec=AXIS)
                ax.text(x + 175, 262, who, fontsize=13, color=INK2, ha="center")
                ax.text(x + 175, 215, q, fontsize=16, fontweight="bold", ha="center")
    return draw


beat(T4, "Here is the problem. The brain is about 74,000 numbers. No human can read "
         "it. We see what goes in and what comes out, but not the reason.", d_problem(0))
beat(T4, "So when the car brakes, or crashes, nobody can see why. Engineers, "
         "passengers and accident investigators all need an explanation.", d_problem(1))

# ---- 5. decision tree
T5 = "4. The usual answer: a small decision tree that copies the agent"

TREE_L2 = [("Time to crash 2.4 s\nor less?", "SLOWER", "SLOWER"),
           ("Gap ahead 14 m\nor less?", "LEFT LANE", "SLOWER"),
           ("Gap in left lane\n24 m or less?", "SLOWER", "FASTER"),
           ("Time to crash, right\nlane, 5.4 s or less?", "SLOWER", "STAY")]


def d_tree(stage):
    path = stage == 1

    def edge(ax, x0, y0, x1, y1, label, on):
        ax.plot([x0, x1], [y0, y1], color=ORANGE if on else AXIS, lw=3.5 if on else 1.5, zorder=1)
        ax.text((x0 + x1) / 2 + (-16 if x1 < x0 else 16), (y0 + y1) / 2 + 4, label,
                fontsize=11, color=INK if on else INK2, ha="center",
                fontweight="bold" if on else "normal")

    def node(ax, x, y, text, on, w=250, h=62):
        box(ax, x - w / 2, y - h / 2, w, h, text, size=11.5,
            fc=ORANGE_L if on else "white", ec=ORANGE if on else AXIS,
            lw=2.5 if on else 1.2)

    def draw(ax):
        edge(ax, 640, 560, 340, 500, "yes", path)
        edge(ax, 640, 560, 940, 500, "no", False)
        l1 = [(340, "Speed 21 m/s\nor less?"), (940, "Left side clear?")]
        xs2 = [190, 490, 790, 1090]
        for i, (x, _) in enumerate(l1):
            for j in range(2):
                k = i * 2 + j
                edge(ax, x, 440, xs2[k], 380, "yes" if j == 0 else "no", path and k == 1)
        for k, (q, a, b) in enumerate(TREE_L2):
            for j, leaf in enumerate((a, b)):
                lx = xs2[k] - 72 + j * 144
                on = path and k == 1 and j == 0
                edge(ax, xs2[k], 320, lx, 262, "yes" if j == 0 else "no", on)
                box(ax, lx - 62, 208, 124, 46, leaf, size=11, weight="bold",
                    fc=ORANGE if on else GREY_L, ec="none",
                    color="white" if on else INK)
            node(ax, xs2[k], 350, q, path and k == 1)
        for i, (x, q) in enumerate(l1):
            node(ax, x, 470, q, path and i == 0)
        node(ax, 640, 590, "Gap to the car ahead\n40 m or less?", path, w=270)
        ax.text(640, 150, "Real rules learned from our agent 0 (readable-features tree, depth 3)",
                fontsize=11.5, color=INK2, ha="center")
    return draw


beat(T5, "The usual answer is to build a small decision tree that copies the agent. "
         "A tree is just a few simple questions, each answered with yes or no.", d_tree(0))
beat(T5, "For example. Is the gap to the car ahead 40 metres or less? Yes. Is our "
         "speed 21 metres per second or less? No. Is the gap 14 metres or less? Yes. "
         "Then change to the left lane.", d_tree(1))
beat(T5, "A human can read this. So the tree becomes the explanation of the agent. "
         "But a copy is never perfect. We must check how good the copy is.", d_tree(0))

# ---- 6. per-step fidelity (the strip)
T6 = "5. Per-step fidelity: how often does the tree agree with the agent?"
X0, CW = 150, 36.5


def strip(ax, tree=False, marks=0, ttc=False, event=False, road_t=0, big=None):
    show_road(ax, road_t, 640, 522, 740)
    ax.text(640, 512, f"the road at step {road_t + 1}", fontsize=10.5, color=INK2,
            ha="center", va="top")
    if event:
        ax.add_patch(Rectangle((X0 + EV0 * CW - 3, 150), (EV1 - EV0 + 1) * CW + 4, 332,
                               fc=BAD_L, ec=BAD, lw=1.5, zorder=0))
        ax.text(X0 + (EV0 + EV1 + 1) / 2 * CW, 138, "EVENT", fontsize=12, color=BAD,
                fontweight="bold", ha="center", va="top")
    ax.text(X0 - 12, 420, "Agent did", fontsize=13, fontweight="bold", ha="right", va="center")
    if tree:
        ax.text(X0 - 12, 320, "Tree said", fontsize=13, fontweight="bold", ha="right", va="center")
    if marks:
        ax.text(X0 - 12, 250, "Same?", fontsize=13, fontweight="bold", ha="right", va="center")
    if ttc:
        ax.text(X0 - 12, 196, "Seconds\nto crash", fontsize=11.5, fontweight="bold",
                ha="right", va="center")
    for i, s in enumerate(STEPS):
        x = X0 + i * CW
        ax.text(x + CW / 2 - 1, 474, str(i + 1), fontsize=9, color=INK2, ha="center")
        ax.add_patch(Rectangle((x, 378), CW - 2, 86, fc=BLUE_L, ec="none"))
        ax.text(x + CW / 2 - 1, 421, ACTIONS[s["agent"]], rotation=90, fontsize=9.5,
                ha="center", va="center", color=INK)
        if tree:
            wrong = not s["match"] and marks > i
            ax.add_patch(Rectangle((x, 278), CW - 2, 86, fc=ORANGE_L,
                                   ec=BAD if wrong else "none", lw=2))
            ax.text(x + CW / 2 - 1, 321, ACTIONS[s["tree"]], rotation=90, fontsize=9.5,
                    ha="center", va="center", color=INK)
        if marks > i:
            (tick if s["match"] else cross)(ax, x + CW / 2 - 1, 250, r=8, lw=2.6)
        if ttc:
            v = s["ttc"]
            danger = v is not None and v < 3
            ax.add_patch(Rectangle((x, 178), CW - 2, 36, fc=BAD if danger else GREY_L, ec="none"))
            label = "-" if v is None else (f"{v:.1f}" if v < 10 else f"{v:.0f}")
            ax.text(x + CW / 2 - 1, 196, label, fontsize=9.5, ha="center", va="center",
                    color="white" if danger else INK, fontweight="bold" if danger else "normal")
    if marks and not ttc:
        done = min(marks, N)
        same = sum(s["match"] for s in STEPS[:done])
        ax.text(X0, 190, f"Same action in {same} of {done} steps", fontsize=17,
                fontweight="bold", va="center")
    if big:
        ax.text(1245, 190, big, fontsize=24, fontweight="bold", color=BLUE, ha="right",
                va="center")


beat(T6, "Here is one real trip of 30 steps. The top row shows what the agent did at "
         "each step.", lambda ax: strip(ax))
beat(T6, "The second row shows what the tree said the agent would do.",
     lambda ax: strip(ax, tree=True))
beat(T6, "Now compare them step by step. Same action, a tick. Different action, a cross.",
     [(lambda ax, m=m: strip(ax, tree=True, marks=m, road_t=m - 1)) for m in range(1, N + 1)],
     min_dur=11.0)
PCT = round(100 * MATCHES / N)
beat(T6, f"{MATCHES} ticks out of {N} steps. That is {PCT} percent. This number is "
         "called per-step fidelity. Fidelity simply means how faithful the copy is.",
     lambda ax: strip(ax, tree=True, marks=N, road_t=N - 1,
                      big=f"per-step fidelity = {PCT}%"))


def d_hero(ax):
    ax.text(640, 470, "63.5%", fontsize=110, fontweight="bold", color=BLUE, ha="center",
            va="center")
    ax.text(640, 340, "per-step fidelity of the depth-4 tree", fontsize=20, ha="center")
    ax.text(640, 295, "average of 7 agents, measured on trips the tree never saw",
            fontsize=14, color=INK2, ha="center")
    box(ax, 340, 160, 600, 70, "Most papers report only this kind of number",
        fc=GREY_L, ec="none", size=16, weight="bold")


beat(T6, "Over all our test trips, the per-step fidelity of the tree is 63.5 percent. "
         "Most papers stop here and report only this kind of number.", d_hero)

# ---- 7. the hidden problem
T7 = "6. The hidden problem: not every step matters the same"

beat(T7, "Per-step fidelity treats every step the same. But some steps are dangerous. "
         "For each step we also measured the time to collision. That is how many "
         "seconds are left until we hit the car ahead, if nobody reacts.",
     lambda ax: strip(ax, tree=True, marks=N, ttc=True, road_t=5))
beat(T7, "When this time drops below 3 seconds, the step is dangerous. A run of "
         "dangerous steps, plus the one step after it, is what we call a "
         "safety-critical event.",
     lambda ax: strip(ax, tree=True, marks=N, ttc=True, event=True, road_t=EV0))
beat(T7, "Most of the road is easy. Dangerous steps are only 6 to 10 percent of all "
         "steps. But they are the steps that decide whether there is a crash.",
     lambda ax: strip(ax, tree=True, marks=N, ttc=True, event=True, road_t=EV0 + 1))

# ---- 8. event-level fidelity
T8 = "7. Our new score: event-level fidelity"


def d_event(stage):
    def draw(ax):
        cols = [300, 640, 980]
        ax.text(120, 440, "Agent did", fontsize=14, fontweight="bold", ha="right", va="center")
        if stage >= 1:
            ax.text(120, 345, "Tree said", fontsize=14, fontweight="bold", ha="right", va="center")
        for c, t in zip(cols, range(EV0, EV1 + 1)):
            s = STEPS[t]
            ax.text(c, 622, f"Step {t + 1}", fontsize=14, fontweight="bold", ha="center", va="center")
            show_road(ax, t, c, 520, 320, 130, 830)
            v = s["ttc"]
            ax.text(c, 500, f"{v:.1f} seconds to crash" if v is not None and v < 3
                    else "the step after the danger", fontsize=11.5, ha="center",
                    color=BAD if v is not None and v < 3 else INK2, fontweight="bold")
            box(ax, c - 150, 405, 300, 70, ACTIONS_LONG[s["agent"]], fc=BLUE_L, ec="none",
                size=16, weight="bold")
            if stage >= 1:
                box(ax, c - 150, 310, 300, 70, ACTIONS_LONG[s["tree"]], fc=ORANGE_L,
                    ec="none" if s["match"] else BAD, lw=2.5, size=16, weight="bold")
                (tick if s["match"] else cross)(ax, c, 272, r=14, lw=4)
        if stage >= 2:
            box(ax, 260, 140, 760, 92, fc=BAD_L, ec=BAD, lw=2)
            cross(ax, 305, 186, r=13, lw=4)
            ax.text(660, 200, "EVENT NOT EXPLAINED", fontsize=20, fontweight="bold",
                    color=INK, ha="center", va="center")
            ax.text(660, 166, "rule: the tree must match every step inside the event",
                    fontsize=13, color=INK, ha="center", va="center")
    return draw


beat(T8, "Look inside the event. The agent slowed down, then changed to the right "
         "lane, then slowed down again.", d_event(0))
beat(T8, "The tree said: slower, slower, slower. It got two steps out of three. But it "
         "missed the lane change. That was the move that took the car out of danger.",
     d_event(1))
beat(T8, "So we use a strict rule. An event counts as explained only if the tree "
         "matches every step inside it. The share of events that pass is our new "
         "score: event-level fidelity.", d_event(2))

# ---- 9. fair comparison
T9 = "8. A fair comparison: is it worse than luck?"


def d_luck(stage):
    def draw(ax):
        ax.text(640, 590, "Matching 3 steps in a row is harder than matching 1 step",
                fontsize=17, ha="center", color=INK2)
        xs = [215, 445, 675]
        for i, x in enumerate(xs):
            box(ax, x - 90, 440, 180, 100, "63.5%", fc=BLUE_L, ec="none", size=26, weight="bold")
            ax.text(x, 420, f"step {i + 1} right", fontsize=12, color=INK2, ha="center", va="top")
            if i < 2:
                ax.text(x + 115, 490, "x", fontsize=26, ha="center", va="center")
        if stage >= 1:
            ax.text(820, 490, "=", fontsize=30, ha="center", va="center")
            box(ax, 880, 440, 220, 100, "25.6%", fc=GREY_L, ec=INK2, size=28, weight="bold")
            ax.text(990, 420, "all 3 right, by luck alone", fontsize=12, color=INK2,
                    ha="center", va="top")
        if stage >= 2:
            box(ax, 90, 190, 520, 150, fc="white", ec=AXIS)
            ax.text(350, 300, "Reference 1: the luck level", fontsize=15, fontweight="bold", ha="center")
            ax.text(350, 245, "what the per-step score alone\nwould give for each event length",
                    fontsize=13, ha="center", va="center", color=INK2, linespacing=1.4)
            box(ax, 670, 190, 520, 150, fc="white", ec=AXIS)
            ax.text(930, 300, "Reference 2: ordinary driving", fontsize=15, fontweight="bold", ha="center")
            ax.text(930, 245, "non-dangerous pieces with the same length\nand the same number of action changes",
                    fontsize=13, ha="center", va="center", color=INK2, linespacing=1.4)
    return draw


beat(T9, "Is that rule unfair? Matching three steps in a row is harder than matching "
         "one. So we compare with luck.", d_luck(0))
beat(T9, "If the tree is right 63.5 percent of the time, then luck alone gives three "
         "in a row about 26 percent of the time. We work out this luck level for the "
         "length of every event.", d_luck(1))
beat(T9, "We also compare with ordinary pieces of driving that have the same length "
         "and the same number of action changes. If the tree scores lower in events "
         "than both, it is weaker exactly where it matters.", d_luck(2))

# ---- 10. value
T10 = "9. Why this is valuable"
VALUE = [("Explanations are scored step by step", "in the papers we read, per-step agreement is the reported score"),
         ("A good score can hide failures", "the tree can look faithful and still be wrong just before a crash"),
         ("Those seconds matter most", "they are what an engineer or accident investigator asks about"),
         ("Our contribution", "a score for whole dangerous events, with a fair comparison against luck")]

beat(T10, "Why does this matter? In the papers we read, explanations are scored step "
          "by step. A tree with a good score looks trustworthy.",
     lambda ax: bullets(ax, VALUE, 1, dy=105, size=18))
beat(T10, "But it can still fail in the seconds before a crash.",
     lambda ax: bullets(ax, VALUE, 2, dy=105, size=18))
beat(T10, "And those are the seconds an accident investigator asks about.",
     lambda ax: bullets(ax, VALUE, 3, dy=105, size=18))
beat(T10, "Measuring whole dangerous events, with a fair comparison, is the gap our "
          "project fills.", lambda ax: bullets(ax, VALUE, 4, dy=105, size=18))

# ---- 11. data
T11 = "10. Where the data came from"


def d_source(ax):
    show_road(ax, 3, 640, 470, 900)
    facts = [("Source", "highway-env simulator\n(open source)"),
             ("Road", "3 lanes, traffic at\n3 density levels"),
             ("Drivers", "our own trained\nDQN agents"),
             ("No download", "the simulator generates\nevery step")]
    for i, (k, v) in enumerate(facts):
        x = 70 + i * 290
        box(ax, x, 230, 270, 150, fc="white", ec=AXIS)
        ax.text(x + 135, 345, k, fontsize=13, color=INK2, ha="center")
        ax.text(x + 135, 285, v, fontsize=14.5, fontweight="bold", ha="center",
                va="center", linespacing=1.4)


def d_agents(ax):
    # Crash rate at low density on the 50 validation trips, selected checkpoint.
    ax.text(90, 610, "Crashes in light traffic, 50 validation trips per agent",
            fontsize=15, fontweight="bold")
    x0, y0, sc = 150, 200, 11.0          # 11 px per percentage point
    for g in (0, 10, 20, 30):
        ax.plot([x0 - 10, 1210], [y0 + g * sc] * 2, color=GRID, lw=1, zorder=0)
        ax.text(x0 - 20, y0 + g * sc, f"{g}%", fontsize=11, color=INK2, ha="right", va="center")
    ax.plot([x0 - 10, 1210], [y0, y0], color=AXIS, lw=1.2)
    ax.plot([x0 - 10, 1210], [y0 + 10 * sc] * 2, color=INK, lw=1.6, ls=(0, (5, 4)))
    ax.text(745, y0 + 10 * sc + 8, "quality bar: at most 10% crashes", fontsize=12,
            fontweight="bold", ha="center")
    for i, row in enumerate(SEL.itertuples()):
        x = x0 + 30 + i * 104
        v = 100 * row.low
        ok = bool(row.passes_bar)
        ax.add_patch(FancyBboxPatch((x, y0), 60, max(v * sc, 2), boxstyle="square,pad=0",
                                    fc=BLUE if ok else GREY, ec="none"))
        ax.text(x + 30, y0 + v * sc + 10, f"{v:.0f}%", fontsize=13, fontweight="bold", ha="center")
        ax.text(x + 30, y0 - 22, f"agent {row.seed}", fontsize=11.5, color=INK2, ha="center")
        if ok:
            tick(ax, x + 22, y0 - 48, r=7, lw=2.4)
            ax.text(x + 34, y0 - 48, "kept", fontsize=10.5, va="center")
        else:
            cross(ax, x + 14, y0 - 48, r=6, lw=2.4)
            ax.text(x + 25, y0 - 48, "left out", fontsize=10.5, va="center")


def d_trips(ax):
    levels = [("Light traffic", 3), ("Medium traffic", 6), ("Heavy traffic", 10)]
    rng = np.random.default_rng(1)
    for i, (name, cars) in enumerate(levels):
        x = 90 + i * 380
        box(ax, x, 330, 340, 250, fc="white", ec=AXIS)
        ax.text(x + 170, 545, name, fontsize=16, fontweight="bold", ha="center")
        ax.add_patch(Rectangle((x + 25, 420), 290, 84, fc="#666666", ec="none"))
        for ly in (448, 476):
            ax.plot([x + 25, x + 315], [ly, ly], color="white", lw=1, ls=(0, (6, 6)))
        ax.add_patch(Rectangle((x + 60, 455), 26, 13, fc="#2fc50f", ec="none"))
        lanes = [427, 455, 483]
        for k in range(cars):
            ax.add_patch(Rectangle((x + 100 + (k * 290 // (cars + 2)) % 190 + rng.integers(0, 8),
                                    lanes[k % 3]), 26, 13, fc="#6cc5fb", ec="none"))
        ax.text(x + 170, 375, "200 trips", fontsize=22, fontweight="bold", ha="center", color=BLUE)
    ax.text(640, 250, "200 + 200 + 200 = 600 trips for each of the 7 agents",
            fontsize=18, fontweight="bold", ha="center")
    ax.text(640, 205, "the little road pictures are drawings, to show lighter and heavier traffic",
            fontsize=11.5, color=INK2, ha="center")


def d_rows(ax):
    ax.text(90, 605, "What one trip looks like in the saved file (first 6 steps of the trip shown earlier)",
            fontsize=14.5, fontweight="bold")
    heads = ["Step", "Own speed\n(m/s)", "Car 1: distance\nahead (m)", "Car 1: lanes\nto the side",
             "Car 1: speed\ndifference (m/s)", "Action\nchosen", "Seconds\nto crash", "Crashed?"]
    xs = [120, 250, 410, 580, 750, 910, 1040, 1160]
    for x, h in zip(xs, heads):
        ax.text(x, 545, h, fontsize=11.5, fontweight="bold", ha="center", va="center", color=INK2)
    ax.plot([60, 1220], [512, 512], color=AXIS, lw=1.2)
    for r, row in enumerate(EP["sample_rows"]):
        t, ego_vx, x1, y1, vx1, action, ttc, crashed = row
        vals = [str(int(t) + 1), f"{ego_vx * 80:.1f}", f"{x1 * 200:.0f}", ("same lane" if round(y1 * 3) == 0 else f"{y1 * 3:+.0f}"),
                f"{vx1 * 80:+.1f}", ACTIONS[int(action)],
                "-" if ttc is None or ttc > 1e6 else f"{ttc:.1f}", "yes" if crashed else "no"]
        y = 480 - r * 44
        if r % 2 == 0:
            ax.add_patch(Rectangle((60, y - 22), 1160, 44, fc="#f7f7f7", ec="none", zorder=0))
        for x, v in zip(xs, vals):
            ax.text(x, y, v, fontsize=13.5, ha="center", va="center")
    ax.text(640, 205, "Each row also holds the other nearby cars (25 numbers in total) "
                      "and the brain's score for each action",
            fontsize=12.5, color=INK2, ha="center")


def d_totals(ax):
    tiles = [(f"{len(PASSING)}", "agents that passed"), (f"{TOTAL_TRIPS:,}", "recorded trips"),
             (f"{TOTAL_STEPS:,}", "recorded steps"), ("1,068", "dangerous events\nin the test trips")]
    for i, (v, k) in enumerate(tiles):
        x = 70 + i * 290
        box(ax, x, 300, 270, 230, fc="white", ec=AXIS)
        ax.text(x + 135, 440, v, fontsize=40, fontweight="bold", color=BLUE, ha="center", va="center")
        ax.text(x + 135, 355, k, fontsize=14, ha="center", va="center", linespacing=1.3)
    ax.text(640, 225, "70% of the trips build the tree   |   30% are kept hidden and used only for testing",
            fontsize=15, ha="center")


beat(T11, "Where did the data come from? We did not download a dataset. We made the "
          "data ourselves in highway-env, an open source highway simulator that "
          "published research also uses.", d_source)
beat(T11, "We trained ten agents, each from a different random start. Before training, "
          "we fixed a quality bar. In light traffic, an agent may crash in at most 10 "
          "percent of trips. Seven agents passed. Three failed and were left out.", d_agents)
beat(T11, "Each of the seven agents then drove 600 trips. 200 in light traffic, 200 in "
          "medium traffic, and 200 in heavy traffic.", d_trips)
beat(T11, "At every step we saved what the agent saw, the action it chose, the time "
          "to collision, and whether it crashed.", d_rows)
beat(T11, f"In total: {TOTAL_TRIPS:,} trips, {TOTAL_STEPS:,} steps, and 1,068 dangerous "
          "events in the test trips.", d_totals)

# ---- 12. why the data is good
T12 = "11. Why this data is good enough for research"
GOODDATA = [("Same tools as published research", "Samadi et al. (ACM TIST, 2025) also used highway-env with the stable-baselines3 library"),
            ("The truth is known exactly", "we record the agent's real action at every step, so there are no labelling mistakes"),
            ("Dangerous moments can be recorded safely", "on real roads crashes are rare and cannot be staged; here a crash costs nothing"),
            ("It can be repeated", "the same command and seed give the same data, step for step (tested)"),
            ("It is varied and tested fairly", "7 independent agents, 3 traffic levels, scores only from trips the tree never saw"),
            ("One honest limit", "it is a simulator, not a real road; we state this limit openly")]
GOOD_SAY = ["Why is this data good enough for research? First, published research uses "
            "the same tools. Samadi and others, in 2025, also used highway-env with the "
            "same agent library.",
            "Second, we know the truth exactly. We record the agent's real action at "
            "every step, so there are no labelling mistakes.",
            "Third, dangerous moments can be recorded safely. On real roads, crashes "
            "are rare and cannot be staged.",
            "Fourth, it can be repeated. The same command gives the same data, step "
            "for step. We tested this.",
            "Fifth, it is varied. Seven independent agents, three traffic levels, and "
            "every score comes from trips the tree never saw.",
            "One honest limit. It is a simulator, not a real road. We state this "
            "limit openly."]
for i, say in enumerate(GOOD_SAY):
    beat(T12, say, lambda ax, i=i: bullets(ax, GOODDATA, i + 1, y0=595, dy=78, size=16))

# ---- 13. pipeline
T13 = "12. The pipeline, step by step"
PIPE = [("Simulator", "3-lane highway,\n3 traffic levels"),
        ("Train agents", "10 DQN agents,\nsaved every 5,000 steps"),
        ("Select and check", "least crashes on 50\nvalidation trips; 10% bar"),
        ("Record driving", "200 trips per traffic\nlevel per agent"),
        ("Split the trips", "70% build the tree,\n30% hidden for testing"),
        ("Mark events", "time to crash\nbelow 3 seconds"),
        ("Build the tree", "copies the agent;\nmain tree has depth 4"),
        ("Measure fidelity", "per-step and\nevent-level, on hidden trips"),
        ("Compare and test", "luck level, ordinary driving,\n2,000 resamples"),
        ("Check the method", "known-answer test,\n49 automated tests")]
PIPE_SAY = ["Now the whole pipeline. Step one. Set up the highway simulator with three traffic levels.",
            "Step two. Train ten DQN agents, and save a copy of each one every 5,000 steps.",
            "Step three. Test every saved copy on 50 validation trips per traffic level. "
            "Keep the copy that crashes least, then apply the quality bar.",
            "Step four. Record each passing agent driving 200 trips per traffic level.",
            "Step five. Split the trips. 70 percent build the tree. 30 percent stay "
            "hidden for testing. Whole trips are split, so the test is fair.",
            "Step six. Mark the dangerous events with the 3 second rule.",
            "Step seven. Build the decision tree from the training trips. Our main tree has depth four.",
            "Step eight. On the hidden trips, measure per-step fidelity and event-level fidelity.",
            "Step nine. Compare with the luck level and with ordinary driving. Then "
            "resample the trips 2,000 times to get a confidence interval.",
            "Step ten. Check the method itself, with a known-answer test and 49 automated tests."]


def d_pipe(cur):
    def draw(ax):
        for i, (name, desc) in enumerate(PIPE):
            x = 50 + (i % 5) * 240
            y = 420 if i < 5 else 200
            on, done = i == cur, i < cur
            a = 1.0 if (on or done) else 0.35
            box(ax, x, y, 220, 170, fc=BLUE_L if on else "white",
                ec=BLUE if on else AXIS, lw=3 if on else 1.2, alpha=a)
            ax.text(x + 110, y + 138, f"{i + 1}. {name}", fontsize=14.5, fontweight="bold",
                    ha="center", va="center", alpha=a)
            ax.text(x + 110, y + 70, desc, fontsize=11.5, color=INK2, ha="center",
                    va="center", linespacing=1.4, alpha=a)
            if i % 5 < 4:
                arrow(ax, x + 222, y + 85, x + 238, y + 85, color=AXIS, lw=1.5)
        ax.text(640, 150, "steps 1 to 3: the agents   |   4 to 6: the data   |   "
                          "7 and 8: the explanation   |   9 and 10: the checks",
                fontsize=12, color=INK2, ha="center")
    return draw


for i, say in enumerate(PIPE_SAY):
    beat(T13, say, d_pipe(i))

# ---- 14. results
T14 = "13. The result"
BARS = [("Per-step fidelity", "all steps, one at a time", 63.5, BLUE),
        ("Event-level fidelity", "whole dangerous events", 26.9, ORANGE),
        ("Luck level", "what per-step alone predicts", 31.7, GREY),
        ("Ordinary driving", "same length, same action changes", 35.4, GREY)]


def d_bars(shown, grow=1.0):
    def draw(ax):
        x0, sc = 400, 7.6
        ax.text(60, 605, "Depth-4 tree, average of 7 agents, held-out trips", fontsize=14, color=INK2)
        for g in (0, 25, 50, 75, 100):
            ax.plot([x0 + g * sc] * 2, [185, 570], color=GRID if g else AXIS, lw=1, zorder=0)
            ax.text(x0 + g * sc, 165, f"{g}%", fontsize=11, color=INK2, ha="center")
        for i, (name, sub, v, col) in enumerate(BARS[:shown]):
            y = 500 - i * 95
            last = i == shown - 1 or (shown == 4 and i == 2)
            val = v * (grow if last else 1.0)
            ax.text(x0 - 20, y + 36, name, fontsize=15.5, fontweight="bold", ha="right", va="center")
            ax.text(x0 - 20, y + 12, sub, fontsize=11, color=INK2, ha="right", va="center")
            ax.add_patch(Rectangle((x0, y), val * sc, 50, fc=col, ec="none"))
            if not last or grow >= 1.0:
                ax.text(x0 + val * sc + 12, y + 25, f"{v}%", fontsize=18, fontweight="bold", va="center")
    return draw


def grow_frames(shown):
    return [d_bars(shown, g) for g in (0.2, 0.45, 0.7, 0.9, 1.0)]


beat(T14, "Now the result, as an average over seven agents. Step by step, the tree "
          "matches the agent 63.5 percent of the time.", grow_frames(1) + [d_bars(1)] * 12)
beat(T14, "But it gets a whole dangerous event right only 26.9 percent of the time.",
     grow_frames(2) + [d_bars(2)] * 10)
beat(T14, "Luck alone would give 31.7 percent. Ordinary driving of the same shape "
          "gives 35.4 percent. So the tree is weaker inside dangerous events.",
     grow_frames(4) + [d_bars(4)] * 16)


def d_interval(ax):
    x0, sc, y = 1040, 80, 400           # x0 is zero; 80 px per percentage point
    ax.text(640, 590, "Event-level fidelity minus the luck level (percentage points)",
            fontsize=16, fontweight="bold", ha="center")
    ax.plot([x0 - 10 * sc, x0 + 2 * sc], [y - 90] * 2, color=AXIS, lw=1.2)
    for g in range(-10, 3, 2):
        ax.plot([x0 + g * sc] * 2, [y - 96, y - 90], color=AXIS, lw=1.2)
        ax.text(x0 + g * sc, y - 118, f"{g:+d}" if g else "0", fontsize=12, color=INK2, ha="center")
    ax.plot([x0, x0], [y - 90, y + 110], color=INK, lw=1.6, ls=(0, (5, 4)))
    ax.text(x0 + 12, y + 96, "0 = no gap", fontsize=12.5, fontweight="bold", va="center")
    ax.plot([x0 - 7.6 * sc, x0 - 2.1 * sc], [y, y], color=ORANGE, lw=7, solid_capstyle="round")
    ax.add_patch(plt.Circle((x0 - 4.8 * sc, y), 13, fc=ORANGE, ec="white", lw=2.5, zorder=3))
    ax.text(x0 - 4.8 * sc, y + 42, "-4.8", fontsize=24, fontweight="bold", ha="center")
    ax.text(x0 - 7.6 * sc, y - 34, "-7.6", fontsize=14, ha="center")
    ax.text(x0 - 2.1 * sc, y - 34, "-2.1", fontsize=14, ha="center")
    ax.text(x0 - 4.8 * sc, y - 62, "95% interval", fontsize=12, color=INK2, ha="center")
    ax.text(640, 200, "7 agents, 1,068 events, trips resampled 2,000 times.  "
                      "The interval does not reach zero.", fontsize=14, ha="center")


beat(T14, "The gap to the luck level is 4.8 points. The 95 percent interval goes from "
          "minus 7.6 to minus 2.1. It does not reach zero, so the gap is unlikely to "
          "be an accident.", d_interval)

# ---- 15. trust and limits
T15 = "14. Can we trust it? Checks and honest limits"
TRUST = [("The measurement itself works", "a driver with rules we wrote ourselves was recovered at 98.2%, with no false gap"),
         ("Limit: it depends on traffic", "gap of -6.5 points in medium and -8.1 in heavy traffic; none detected in light traffic"),
         ("Limit: one weak agent matters", "without it the gap is -2.7 points and the interval just touches zero"),
         ("A hint for a fix", "with readable features (gap, time to crash) the gap to luck disappears: +0.2 points")]
TRUST_SAY = ["Can we trust this? We tested the method on a driver whose rules we wrote "
             "ourselves. The tree recovered it at 98 percent, with no false gap. So "
             "the measurement works.",
             "We also report the limits. The gap shows in medium and heavy traffic, "
             "but not in light traffic.",
             "One weakly trained agent carries a large part of it. Without that agent, "
             "the gap is 2.7 points and the interval just touches zero.",
             "And when the tree is given readable features, like gap and time to "
             "collision, the gap disappears. That points to a way to fix it."]
for i, say in enumerate(TRUST_SAY):
    beat(T15, say, lambda ax, i=i: bullets(ax, TRUST, i + 1, dy=105, size=18))

# ---- 16. summary
T16 = "15. The whole project in three lines"


def d_summary(ax):
    rows = [(BLUE, "63.5%", "The usual score says:", "the tree agrees with the agent on most single steps"),
            (ORANGE, "26.9%", "Our new score shows:", "it explains only about 1 dangerous event in 4, below the luck level of 31.7%"),
            (INK, "So", "What we add:", "a way to measure explanations where safety matters most")]
    for i, (col, big, head, body) in enumerate(rows):
        y = 500 - i * 135
        box(ax, 70, y, 1140, 115, fc="white", ec=AXIS)
        ax.text(190, y + 57, big, fontsize=34, fontweight="bold", color=col, ha="center", va="center")
        ax.text(320, y + 76, head, fontsize=17, fontweight="bold", va="center")
        ax.text(320, y + 38, body, fontsize=14.5, color=INK2, va="center")


beat(T16, "To sum up. The usual score says the explanation agrees with the agent on "
          "63.5 percent of single steps. Our new score shows it explains only about "
          "one dangerous event in four. Per-step fidelity alone can hide this, and "
          "our project gives a way to measure it.", d_summary)


# ---------------------------------------------------------------- build
def render_stills():
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    table = []
    for b, (title, text, draws, _) in enumerate(BEATS):
        paths, seen = [], {}
        for k, draw in enumerate(draws):
            if id(draw) in seen:                 # repeated frame: reuse the picture
                paths.append(seen[id(draw)])
                continue
            fig, ax = canvas(title)
            draw(ax)
            caption(ax, text)
            p = FRAME_DIR / f"b{b:03d}_{k:02d}.png"
            fig.savefig(p, dpi=100)
            plt.close(fig)
            seen[id(draw)] = p
            paths.append(p)
        table.append(paths)
    print("pictures drawn for", len(BEATS), "narration lines")
    return table


def speak():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    say = [t.replace("DQN", "D Q N").replace("highway-env", "highway env")
           for _, t, _, _ in BEATS]
    (AUDIO_DIR / "beats.json").write_text(json.dumps(say), encoding="utf-8")
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 0
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$b = Get-Content -Raw -Encoding UTF8 '{AUDIO_DIR / "beats.json"}' | ConvertFrom-Json
for ($i = 0; $i -lt $b.Count; $i++) {{
  $s.SetOutputToWaveFile(('{AUDIO_DIR}\\beat_{{0:d3}}.wav' -f $i), $fmt)
  $s.Speak($b[$i])
}}
$s.SetOutputToNull(); $s.Dispose()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def assemble(table):
    import imageio_ffmpeg
    rate = 22050
    audio = bytearray()
    plan = []                                    # (picture, number of video frames)
    for b, (_, _, _, min_dur) in enumerate(BEATS):
        with wave.open(str(AUDIO_DIR / f"beat_{b:03d}.wav")) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (rate, 1, 2)
            pcm = w.readframes(w.getnframes())
        spoken = len(pcm) / 2 / rate
        n_frames = int(np.ceil(max(spoken + PAD, min_dur) * FPS))
        audio += pcm + b"\x00\x00" * (n_frames * rate // FPS - len(pcm) // 2)
        paths = table[b]
        if len(paths) == 1:
            plan.append((paths[0], n_frames))
        else:                                    # spread the pictures over the sentence
            edges = np.linspace(0, n_frames * 0.92, len(paths) + 1).astype(int)
            for k, p in enumerate(paths):
                count = (edges[k + 1] if k < len(paths) - 1 else n_frames) - edges[k]
                if count > 0:
                    plan.append((p, int(count)))
    wav = AUDIO_DIR / "narration.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(bytes(audio))
    total = sum(n for _, n in plan) / FPS
    print(f"video length {total / 60:.1f} minutes")

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(FPS), "-i", "-",
           "-i", str(wav), "-vf", "fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(OUT)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last_path, last_bytes = None, None
    for p, n in plan:
        if p != last_path:
            img = Image.open(p).convert("RGB")
            assert img.size == (1280, 720), img.size
            last_path, last_bytes = p, img.tobytes()
        for _ in range(n):
            proc.stdin.write(last_bytes)
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"
    print("saved", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    pictures = render_stills()
    if "--stills" not in sys.argv:
        speak()
        assemble(pictures)
