"""Step 4: turn results/metrics_per_seed.csv into the report figures.

Usage:  python src/make_figures.py
"""
import matplotlib

matplotlib.use("Agg")  # write files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from config import DEFAULT_DEPTH, RESULTS_DIR, TTC_THRESHOLD

SERIES = [
    ("step_fid_all", "Per-step fidelity (all steps)", "tab:blue", "o"),
    ("step_fid_in_event", "Per-step fidelity (inside events)", "tab:orange", "s"),
    ("ordinary_window_fid", "All-steps-match, ordinary windows", "tab:green", "^"),
    ("event_fid_chance", "Event fidelity expected by chance", "tab:gray", "x"),
    ("event_fid", "Event-level fidelity (measured)", "tab:red", "D"),
]


def mean_std(df, by):
    grouped = df.groupby(by)
    return grouped.mean(numeric_only=True), grouped.std(numeric_only=True)


def line_figure(df, x, xlabel, title, filename):
    mean, std = mean_std(df, x)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for column, label, color, marker in SERIES:
        ax.errorbar(mean.index, mean[column], yerr=std[column], label=label,
                    color=color, marker=marker, capsize=3, linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Agreement with the agent")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close(fig)


def density_figure(df, filename):
    order = ["low", "medium", "high"]
    mean, std = mean_std(df, "density")
    mean, std = mean.loc[order], std.loc[order]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.16
    for k, (column, label, color, _) in enumerate(SERIES):
        positions = [i + (k - 2) * width for i in range(len(order))]
        ax.bar(positions, mean[column], width, yerr=std[column], label=label,
               color=color, capsize=2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{d} density" for d in order])
    ax.set_ylabel("Agreement with the agent")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Fidelity by traffic density (tree depth {DEFAULT_DEPTH})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close(fig)


def main():
    df = pd.read_csv(RESULTS_DIR / "metrics_per_seed.csv")
    for method in ["tree", "tree_qweighted"]:
        part = df[df["method"] == method]
        line_figure(part[part["experiment"] == "depth"], "depth", "Maximum tree depth",
                    f"Fidelity against tree depth ({method}, TTC < {TTC_THRESHOLD:g} s)",
                    f"fig_depth_{method}.png")
        line_figure(part[part["experiment"] == "tau"], "tau", "TTC threshold for a critical step (s)",
                    f"Sensitivity to the event definition ({method}, depth {DEFAULT_DEPTH})",
                    f"fig_tau_{method}.png")
    density_figure(df[(df["experiment"] == "density") & (df["method"] == "tree")],
                   "fig_density_tree.png")
    print(f"figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
