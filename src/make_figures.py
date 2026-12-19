"""Step 5: turn the result files into the report figures.

Usage:  python src/make_figures.py
"""
import matplotlib

matplotlib.use("Agg")  # write files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from config import DEFAULT_DEPTH, MAX_CRASH_RATE_LOW, RESULTS_DIR, TTC_THRESHOLD

SERIES = [
    ("step_fid_all", "Per-step fidelity (all steps)", "tab:blue", "o"),
    ("step_fid_in_event", "Per-step fidelity (inside events)", "tab:orange", "s"),
    ("ordinary_window_fid", "All-steps-match, ordinary windows", "tab:green", "^"),
    ("event_fid_chance", "Event fidelity expected by chance", "tab:gray", "x"),
    ("event_fid", "Event-level fidelity (measured)", "tab:red", "D"),
]
METHOD_LABELS = {"majority": "Most common\naction", "tree": "Tree",
                 "tree_readable": "Tree, readable\nfeatures",
                 "tree_qweighted": "Tree,\nQ-weighted",
                 "tree_prev_action": "Tree +\nprevious action"}


def mean_std(df, by):
    grouped = df.groupby(by)
    return grouped.mean(numeric_only=True), grouped.std(numeric_only=True)


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=200)
    plt.close(fig)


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
    save(fig, filename)


def grouped_bars(mean, std, labels, series, title, filename, ylabel="Agreement with the agent"):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.8 / len(series)
    for k, (column, label, color) in enumerate(series):
        positions = [i + (k - (len(series) - 1) / 2) * width for i in range(len(labels))]
        ax.bar(positions, mean[column], width, yerr=std[column], label=label,
               color=color, capsize=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, filename)


def main():
    df = pd.read_csv(RESULTS_DIR / "metrics_per_seed.csv")
    bars = [(c, l, col) for c, l, col, _ in SERIES]

    tree = df[df["method"] == "tree"]
    line_figure(tree[tree["experiment"] == "depth"], "depth", "Maximum tree depth",
                f"Fidelity against tree depth (TTC < {TTC_THRESHOLD:g} s)", "fig_depth_tree.png")
    line_figure(tree[tree["experiment"] == "tau"], "tau",
                "TTC threshold for a critical step (s)",
                f"Sensitivity to the event definition (depth {DEFAULT_DEPTH})", "fig_tau_tree.png")

    order = ["low", "medium", "high"]
    mean, std = mean_std(tree[tree["experiment"] == "density"], "density")
    grouped_bars(mean.loc[order], std.loc[order], [f"{d} density" for d in order], bars,
                 f"Fidelity by traffic density (tree depth {DEFAULT_DEPTH})", "fig_density_tree.png")

    # Explainer comparison at the default depth.
    part = df[(df["experiment"] == "rule") & (df["rule"] == "ttc")]
    methods = [m for m in METHOD_LABELS if m in set(part["method"])]
    mean, std = mean_std(part, "method")
    grouped_bars(mean.loc[methods], std.loc[methods], [METHOD_LABELS[m] for m in methods], bars,
                 f"Explainers compared (depth {DEFAULT_DEPTH})", "fig_methods.png")

    # Events against ordinary windows matched on length and action changes.
    mean, std = mean_std(tree[tree["experiment"] == "depth"], "depth")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for column, label, color, marker in [
            ("event_fid_on_matched", "Events", "tab:red", "D"),
            ("ordinary_fid_switch_matched", "Ordinary windows, same length and action changes",
             "tab:green", "^")]:
        ax.errorbar(mean.index, mean[column], yerr=std[column], label=label, color=color,
                    marker=marker, capsize=3)
    ax.set_xlabel("Maximum tree depth")
    ax.set_ylabel("Share of windows fully matched")
    ax.set_ylim(0, 1.02)
    ax.set_title("Events against switch-matched ordinary windows")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_switch_matched.png")

    # Overfitting check: fidelity on training against held-out episodes.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for column, label, color, marker in [("train_step_fid", "Training episodes", "tab:purple", "o"),
                                         ("step_fid_all", "Held-out episodes", "tab:blue", "s")]:
        ax.errorbar(mean.index, mean[column], yerr=std[column], label=label, color=color,
                    marker=marker, capsize=3)
    ax.set_xlabel("Maximum tree depth")
    ax.set_ylabel("Per-step fidelity")
    ax.set_ylim(0, 1.02)
    ax.set_title("Training against held-out fidelity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_train_test.png")

    # Agent quality: crash rate during training, per density.
    quality_file = RESULTS_DIR / "agent_quality.csv"
    if quality_file.exists():
        quality = pd.read_csv(quality_file)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for density, color in zip(order, ["tab:green", "tab:orange", "tab:red"]):
            mean, std = mean_std(quality[quality["density"] == density], "steps_trained")
            ax.errorbar(mean.index, mean["crash_rate"], yerr=std["crash_rate"],
                        label=f"{density} density", color=color, marker="o", capsize=3)
        ax.axhline(MAX_CRASH_RATE_LOW, color="black", linestyle="--", linewidth=1,
                   label=f"quality bar ({MAX_CRASH_RATE_LOW:.0%}, low density)")
        ax.set_xlabel("Training steps")
        ax.set_ylabel("Share of episodes ending in a crash")
        ax.set_ylim(0, 1.02)
        ax.set_title("Agent crash rate during training")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        save(fig, "fig_agent_quality.png")
    print(f"figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
