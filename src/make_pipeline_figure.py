"""Draw the pipeline overview figure for the report and slides.

Usage:  python src/make_pipeline_figure.py
Writes results/fig_pipeline.png and results/fig_pipeline.pdf.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from config import RESULTS_DIR

AGENT, DATA, EXPLAIN, CHECK = "#2b5f8a", "#2a7f6f", "#a85a1c", "#6a4c93"

# (title, script, colour, one-line details)
STEPS = [
    ("1. Simulator", "common.py", AGENT, [
        'highway-env "highway-fast-v0": 3-lane highway with traffic',
        "Agent sees 5 cars x 5 numbers (presence, position, speed)",
        "5 actions: lane left, idle, lane right, faster, slower",
        "Traffic density levels: low 1.0, medium 1.5, high 2.0",
    ]),
    ("2. Train the driving agents", "train_agent.py", AGENT, [
        "DQN: Q-learning with a neural network (2 layers of 256)",
        "10 agents with different random seeds, 30,000 steps each",
        "Every training episode uses a random traffic density",
        "The agent is saved every 5,000 steps (6 checkpoints)",
    ]),
    ("3. Select and check the agents", "evaluate_agent.py", AGENT, [
        "Each checkpoint drives 50 validation episodes per density",
        "Keep the checkpoint that crashes least (DQN is unstable)",
        "Quality bar: at most 10% crashes at low density",
        "Only agents that pass the bar are explained",
    ]),
    ("4. Record the agents driving", "collect_data.py", DATA, [
        "200 episodes per density per agent, with fixed seeds",
        "The agent always takes its best action (no randomness)",
        "Saved per step: observation, action, Q-values, crash flag",
        "Also saved: time-to-collision (TTC) with the car ahead",
    ]),
    ("5. Split the data", "analyze.py", DATA, [
        "70% of episodes train the tree, 30% are held out for testing",
        "Whole episodes are split: nearby steps are near-copies",
        "Every reported number comes from the held-out episodes",
    ]),
    ("6. Mark safety-critical events", "events.py", DATA, [
        "Critical step: TTC below 3 seconds",
        "Event: unbroken run of critical steps plus 1 following step",
        "Also checked: thresholds of 2 to 5 s, and a pre-crash rule",
    ]),
    ("7. Fit the explainers", "analyze.py, features.py", EXPLAIN, [
        "Baseline: always predict the agent's most common action",
        "Decision tree copying the agent: depth 1-10, 20+ steps per leaf",
        "Variants: Q-weighted, previous action, readable features",
        "Readable features: gap, closing speed and TTC for each lane",
    ]),
    ("8. Measure fidelity on held-out episodes", "analyze.py", EXPLAIN, [
        "Per-step: share of steps where tree action = agent action",
        "Event-level: share of events with every step matched",
        "Reference 1: chance level from the per-step rate",
        "Reference 2: ordinary windows, same length and action changes",
    ]),
    ("9. Ablations and statistics", "analyze.py, bootstrap.py", CHECK, [
        "Varied: tree depth, TTC threshold, traffic density, event rule",
        "Results given as mean and standard deviation over agents",
        "Episode bootstrap, 2,000 resamples: 95% interval and p-value",
    ]),
    ("10. Validity checks", "known_answer_check.py, tests/", CHECK, [
        "Known-answer check: a rule-based driver is recovered at 98%",
        "49 automated tests, including regenerating the saved data",
        "Fixed random seeds and pinned library versions",
    ]),
]

COLUMN_X = [2.0, 51.5]
BOX_W, BOX_H, HEADER_H = 46.5, 14.6, 3.1
ROW_TOP = [91.5 - i * 17.6 for i in range(5)]


def draw_box(ax, x, top, title, script, colour, lines):
    y = top - BOX_H
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor="white", edgecolor=colour, linewidth=1.6))
    ax.add_patch(FancyBboxPatch((x, top - HEADER_H), BOX_W, HEADER_H,
                                boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor=colour, edgecolor=colour, linewidth=1.6))
    # Square off the lower corners of the header band.
    ax.add_patch(Rectangle((x, top - HEADER_H), BOX_W, HEADER_H / 2, facecolor=colour,
                           edgecolor=colour, linewidth=0))
    ax.text(x + 1.0, top - HEADER_H / 2, title, color="white", fontsize=11.5,
            fontweight="bold", va="center", ha="left")
    ax.text(x + BOX_W - 1.0, top - HEADER_H / 2, script, color="white", fontsize=8.5,
            style="italic", va="center", ha="right")
    for k, line in enumerate(lines):
        ly = top - HEADER_H - 1.9 - k * 2.55
        ax.text(x + 1.2, ly, "•", color=colour, fontsize=11, va="center", ha="left")
        ax.text(x + 2.6, ly, line, color="#222222", fontsize=9.3, va="center", ha="left")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.6, color="#555555", shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(13, 11.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 97.6, "Pipeline: measuring how faithful a decision-tree explanation is "
            "to a driving agent", fontsize=14.5, fontweight="bold", ha="center", va="center")
    ax.text(50, 94.6, "Steps run in the order numbered. The file that implements each step "
            "is named in its header.", fontsize=10, color="#444444", ha="center", va="center")

    for i, (title, script, colour, lines) in enumerate(STEPS):
        row, col = divmod(i, 2)
        draw_box(ax, COLUMN_X[col], ROW_TOP[row], title, script, colour, lines)

    left_edge, right_edge = COLUMN_X[0] + BOX_W, COLUMN_X[1]
    for row in range(5):
        mid_y = ROW_TOP[row] - BOX_H / 2
        arrow(ax, (left_edge + 0.3, mid_y), (right_edge - 0.3, mid_y))     # odd -> even step
        if row < 4:
            # even step -> next odd step: down, across to the left column, down.
            x_right = COLUMN_X[1] + BOX_W / 2
            x_left = COLUMN_X[0] + BOX_W / 2
            y_from = ROW_TOP[row] - BOX_H
            y_mid = y_from - 1.5
            ax.plot([x_right, x_right, x_left], [y_from, y_mid, y_mid], color="#555555",
                    linewidth=1.6, solid_capstyle="round")
            arrow(ax, (x_left, y_mid), (x_left, ROW_TOP[row + 1] + 0.1))

    out_top = ROW_TOP[4] - BOX_H - 2.2
    ax.add_patch(FancyBboxPatch((2.0, out_top - 3.6), 96.0, 3.6,
                                boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor="#f1f1f1", edgecolor="#777777", linewidth=1.2))
    ax.text(50, out_top - 1.8, "Outputs:  result tables (CSV)   |   figures (PNG)   |   "
            "readable tree rules (TXT)   |   list of events the tree got wrong (CSV)",
            fontsize=10.2, ha="center", va="center", color="#222222")
    arrow(ax, (COLUMN_X[1] + BOX_W / 2, ROW_TOP[4] - BOX_H), (COLUMN_X[1] + BOX_W / 2, out_top + 0.1))

    handles = [Rectangle((0, 0), 1, 1, facecolor=c) for c in (AGENT, DATA, EXPLAIN, CHECK)]
    ax.legend(handles, ["Agent", "Data", "Explanation and measurement", "Statistics and checks"],
              loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=4, frameon=False, fontsize=9.5)

    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / "fig_pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(RESULTS_DIR / "fig_pipeline.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"pipeline figure written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
