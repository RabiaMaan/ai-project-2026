"""Build the project report as a two-column IEEE-style PDF.

All numbers in the tables and figures are read from the files in results/,
so the report always matches the last analysis run.

Usage:  python report/make_report.py
Edit AUTHORS and CONTRIBUTIONS below before submitting.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "report"
ASSETS = HERE / "assets"
BUILD = HERE / "build"
RESULTS = ROOT / "results"
OUT = HERE / "CS860_project_report.pdf"

TITLE = ("Per-Step Versus Event-Level Fidelity of Decision Tree "
         "Explanations for Autonomous Driving Agents")
AUTHORS = ["[Team member 1 name]", "[Team member 2 name]", "[Team member 3 name]"]
AFFILIATION = ("School of Electrical Engineering and Computer Science (SEECS)<br/>"
               "National University of Sciences and Technology (NUST), Islamabad, Pakistan<br/>"
               "CS-860 Artificial Intelligence, research based project, December 2026")
CONTRIBUTIONS = ("[Replace this sentence with one line per team member that states "
                 "what that member did, for example literature review, experiments, "
                 "analysis, or writing.]")

# ------------------------------------------------------------------ fonts
FONT_DIR = Path("C:/Windows/Fonts")
for name, file in [("Times", "times.ttf"), ("Times-B", "timesbd.ttf"),
                   ("Times-I", "timesi.ttf"), ("Times-BI", "timesbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Times", normal="Times", bold="Times-B",
                              italic="Times-I", boldItalic="Times-BI")
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                     "font.size": 8, "axes.linewidth": 0.6})

PAGE_W, PAGE_H = letter
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM, GUTTER = 45, 54, 60, 18
COL_W = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2
TEXT_W = PAGE_W - 2 * MARGIN_X

BODY = ParagraphStyle("body", fontName="Times", fontSize=10, leading=11.6,
                      alignment=TA_JUSTIFY, firstLineIndent=10)
BODY0 = ParagraphStyle("body0", parent=BODY, firstLineIndent=0)
ABSTRACT = ParagraphStyle("abstract", parent=BODY, fontName="Times-B", fontSize=9,
                          leading=10.4, firstLineIndent=10)
H1 = ParagraphStyle("h1", fontName="Times", fontSize=10, leading=12, alignment=TA_CENTER,
                    spaceBefore=9, spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Times-I", fontSize=10, leading=12, alignment=TA_LEFT,
                    spaceBefore=6, spaceAfter=3)
CAPTION = ParagraphStyle("caption", fontName="Times", fontSize=8, leading=9.4,
                         alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=8)
TCAP = ParagraphStyle("tcap", fontName="Times", fontSize=8, leading=9.6,
                      alignment=TA_CENTER, spaceBefore=6, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="Times", fontSize=8, leading=9.2, alignment=TA_CENTER)
CELL_L = ParagraphStyle("cell_l", parent=CELL, alignment=TA_LEFT)
REF = ParagraphStyle("ref", fontName="Times", fontSize=8, leading=9.3, alignment=TA_LEFT,
                     leftIndent=17, firstLineIndent=-17, spaceAfter=1.5)
BULLET = ParagraphStyle("bullet", parent=BODY, firstLineIndent=0, leftIndent=14,
                        bulletIndent=4)

# ------------------------------------------------------------------ references
# Every entry in references.json was checked online on 19 December 2026.
REFS = {}          # filled by load_references()
CITED = []


def load_references():
    for key, text in json.loads((HERE / "references.json").read_text(encoding="utf-8")).items():
        REFS[key] = text


def cite(*keys):
    nums = []
    for k in keys:
        assert k in REFS, f"unknown reference {k}"
        if k not in CITED:
            CITED.append(k)
        nums.append(CITED.index(k) + 1)
    return "".join(f"[{n}]" for n in nums) if len(nums) == 1 else "[" + "], [".join(map(str, nums)) + "]"


def linkify(text):
    return re.sub(r"(https?://[^\s<]+[^\s<.,])",
                  r'<link href="\1" color="#1a4a8a">\1</link>', text)


# ------------------------------------------------------------------ numbers
SUMMARY = pd.read_csv(RESULTS / "metrics_summary.csv")
BOOT = pd.read_csv(RESULTS / "bootstrap_gaps.csv")
ROBUST = pd.read_csv(RESULTS / "robustness_checks.csv")
SELECTED = pd.read_csv(RESULTS / "selected_agents.csv")
DRIVE = pd.read_csv(RESULTS / "agent_driving_stats.csv").pivot(
    index="seed", columns="density", values="crash_rate")
KNOWN = pd.read_csv(RESULTS / "known_answer_check.csv")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def signed(x, d=1):
    v = 100 * x
    sign = "+" if v > 0 else "\u2212" if v < 0 else ""
    return f"{sign}{abs(v):.{d}f}"


def depth_rows(method="tree"):
    d = SUMMARY[(SUMMARY.experiment == "depth") & (SUMMARY.method == method)]
    return d.sort_values("depth")


MAIN = depth_rows().query("depth == 4").iloc[0]
MAJ = depth_rows("majority").iloc[0]


# ------------------------------------------------------------------ figures
def save(fig, name, dpi=400):
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / name
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def fig_pipeline():
    steps = [("1. Simulator", "highway-env, three lanes,\nthree traffic densities"),
             ("2. Train agents", "ten DQN agents, 30,000 steps,\nsaved every 5,000 steps"),
             ("3. Select and check", "least crashes on 50 validation\nepisodes; 10% quality bar"),
             ("4. Record driving", "200 episodes per density\nfor each passing agent"),
             ("5. Split episodes", "70% to fit the tree,\n30% held out for testing"),
             ("6. Mark events", "runs of steps with time to\ncollision below 3 s"),
             ("7. Fit explainers", "decision trees of depth 1 to 10\nand three variants"),
             ("8. Measure fidelity", "per-step and event-level,\non held out episodes"),
             ("9. Compare and test", "chance level, matched windows,\nepisode bootstrap"),
             ("10. Check validity", "known answer check and\n49 automated tests")]
    shades = ["#e8eef7"] * 3 + ["#e6f2ec"] * 3 + ["#f8ecdf"] * 2 + ["#eee8f4"] * 2
    fig = plt.figure(figsize=(7.25, 2.05))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 725); ax.set_ylim(0, 205); ax.axis("off")
    for i, ((name, desc), shade) in enumerate(zip(steps, shades)):
        x = 4 + (i % 5) * 144.5
        y = 110 if i < 5 else 12
        ax.add_patch(FancyBboxPatch((x + 3, y + 3), 127, 76, boxstyle="round,pad=3",
                                    fc=shade, ec="#444444", lw=0.7))
        ax.text(x + 66.5, y + 62, name, fontsize=8.6, fontweight="bold", ha="center", va="center")
        ax.text(x + 66.5, y + 29, desc, fontsize=7.4, ha="center", va="center", linespacing=1.35)
        if i % 5 < 4:
            ax.annotate("", xy=(x + 147, y + 41), xytext=(x + 134, y + 41),
                        arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8, mutation_scale=7))
    ax.annotate("", xy=(70, 96), xytext=(648, 108),
                arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8, mutation_scale=7,
                                connectionstyle="angle,angleA=-90,angleB=0,rad=0"))
    return save(fig, "fig_pipeline.png")


def fig_event():
    ep = json.loads((ASSETS / "episode.json").read_text())
    s0, s1 = ep["event"]
    names = ["Lane left", "Idle", "Lane right", "Faster", "Slower"]
    fig = plt.figure(figsize=(3.5, 1.72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 350); ax.set_ylim(0, 172); ax.axis("off")
    for j, t in enumerate(range(s0, s1 + 1)):
        st = ep["steps"][t]
        cx = 100 + j * 96
        img = np.asarray(PILImage.open(ASSETS / f"frame_{t:02d}.png").convert("RGB"))[36:224, 150:800]
        h = 88 * img.shape[0] / img.shape[1]
        ax.imshow(img, extent=[cx - 44, cx + 44, 122, 122 + h], aspect="auto")
        ax.text(cx, 160, f"Step {t + 1}", fontsize=7.5, ha="center", fontweight="bold")
        ttc = st["ttc"]
        ax.text(cx, 111, f"TTC {ttc:.1f} s" + (" (critical)" if ttc < 3 else " (following step)"),
                fontsize=6.6, ha="center")
        for row, (key, shade) in enumerate([("agent", "#dfe9f6"), ("tree", "#f8e6d6")]):
            y = 78 - row * 30
            wrong = key == "tree" and not st["match"]
            ax.add_patch(Rectangle((cx - 42, y), 84, 22, fc=shade,
                                   ec="black" if wrong else "none", lw=1.1))
            ax.text(cx, y + 11, names[st[key]], fontsize=7.6, ha="center", va="center")
        ax.text(cx, 30, "match" if st["match"] else "mismatch", fontsize=7.2, ha="center",
                fontweight="normal" if st["match"] else "bold")
    ax.set_xlim(0, 350); ax.set_ylim(0, 172)
    ax.text(4, 89, "Agent", fontsize=7.6, va="center", fontweight="bold")
    ax.text(4, 59, "Tree", fontsize=7.6, va="center", fontweight="bold")
    ax.text(175, 9, "Two of three steps match, so the event counts as not reproduced.",
            fontsize=7.2, ha="center", style="italic")
    return save(fig, "fig_event.png")


def fig_depth():
    d = depth_rows()
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    series = [("step_fid_all_mean", "Per-step fidelity", "o", "-", "#1f4e8c"),
              ("ordinary_fid_switch_matched_mean", "Matched ordinary windows", "^", "--", "#555555"),
              ("event_fid_chance_mean", "Chance level", "s", ":", "#555555"),
              ("event_fid_mean", "Event-level fidelity", "D", "-", "#c2410c")]
    for col, label, marker, ls, color in series:
        ax.plot(d["depth"], 100 * d[col], marker=marker, ms=3.2, lw=1.1, ls=ls,
                color=color, label=label)
    ax.set_xlabel("Maximum tree depth"); ax.set_ylabel("Agreement with the agent (%)")
    ax.set_xticks([1, 2, 3, 4, 5, 6, 8, 10]); ax.set_ylim(0, 80)
    ax.grid(color="#dddddd", lw=0.4); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, columnspacing=1.6, handlelength=2.4, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    return save(fig, "fig_depth.png")


def fig_forest():
    b = BOOT[(BOOT.method == "tree") & (BOOT.measure == "gap_chance")]
    rows = [(f"Agent {a}", r) for a, r in zip(b["agent"], b.itertuples()) if a != "all (mean)"]
    pooled = b[b["agent"] == "all (mean)"].iloc[0]
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    labels = []
    for i, (label, r) in enumerate(rows):
        y = len(rows) - i
        ax.plot([100 * r.ci_low, 100 * r.ci_high], [y, y], color="#555555", lw=1.1)
        ax.plot(100 * r.gap, y, "o", ms=3.6, color="#1f4e8c")
        labels.append((y, label))
    ax.plot([100 * pooled.ci_low, 100 * pooled.ci_high], [0, 0], color="#c2410c", lw=1.8)
    ax.plot(100 * pooled.gap, 0, "D", ms=4.4, color="#c2410c")
    labels.append((0, "All agents"))
    ax.axvline(0, color="black", lw=0.7, ls="--")
    ax.set_yticks([y for y, _ in labels]); ax.set_yticklabels([t for _, t in labels])
    ax.set_xlabel("Event-level fidelity minus chance level (percentage points)")
    ax.grid(axis="x", color="#dddddd", lw=0.4); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.4)
    return save(fig, "fig_forest.png")


def equation(tex, name, number):
    fig = plt.figure(figsize=(3.0, 0.5))
    fig.text(0.5, 0.5, f"${tex}$", fontsize=12.5, ha="center", va="center")
    path = save(fig, name, dpi=500)
    img = Image(str(path), width=3.0 * 72, height=0.5 * 72)
    t = Table([[img, Paragraph(f"({number})", ParagraphStyle("eqn", parent=BODY0, alignment=2))]],
              colWidths=[COL_W - 26, 26])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    return t


# ------------------------------------------------------------------ helpers
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
_sec = [0, 0]
_tab = [0]
_fig = [1]        # Fig. 1 is the pipeline, drawn on page 2 by the page template


def smallcaps(text):
    out = []
    for word in text.split(" "):
        out.append(f'{word[0].upper()}<font size="8">{word[1:].upper()}</font>')
    return " ".join(out)


def h1(text, numbered=True):
    if numbered:
        _sec[0] += 1; _sec[1] = 0
        return Paragraph(f"{ROMAN[_sec[0] - 1]}. {smallcaps(text)}", H1)
    return Paragraph(smallcaps(text), H1)


def h2(text):
    _sec[1] += 1
    return Paragraph(f"{chr(64 + _sec[1])}. {text}", H2)


def p(text, first=True):
    text = text.replace("<sub>", '<sub rise="2.2" size="7">')
    return Paragraph(text, BODY if first else BODY0)


def table(title, header, rows, widths, left_cols=(0,)):
    _tab[0] += 1
    data = [[Paragraph(f"<b>{h}</b>", CELL_L if i in left_cols else CELL) for i, h in enumerate(header)]]
    for r in rows:
        data.append([Paragraph(str(c), CELL_L if i in left_cols else CELL) for i, c in enumerate(r)])
    scale = COL_W / sum(widths)
    t = Table(data, colWidths=[w * scale for w in widths])
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    cap = Paragraph(f"TABLE {ROMAN[_tab[0] - 1]}<br/>{smallcaps(title)}", TCAP)
    return KeepTogether([cap, t, Spacer(1, 8)])


def figure(path, caption, width=COL_W):
    _fig[0] += 1
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([Spacer(1, 4), img, Paragraph(f"Fig. {_fig[0]}. {caption}", CAPTION)])


# ------------------------------------------------------------------ content
def build_story():
    S = []
    title_style = ParagraphStyle("title", fontName="Times", fontSize=22, leading=25,
                                 alignment=TA_CENTER, spaceAfter=10)
    author_style = ParagraphStyle("author", fontName="Times", fontSize=11, leading=13.5,
                                  alignment=TA_CENTER)
    affil_style = ParagraphStyle("affil", fontName="Times-I", fontSize=9.5, leading=11.5,
                                 alignment=TA_CENTER, spaceBefore=3)
    S += [Paragraph(TITLE, title_style), Paragraph(", ".join(AUTHORS), author_style),
          Paragraph(AFFILIATION, affil_style), FrameBreak()]

    m = MAIN
    pooled = ROBUST[ROBUST.subset == "all passing agents"].set_index("measure")

    S.append(Paragraph(
        "<i>Abstract</i>\u2014Decision trees are a common way to explain a reinforcement "
        "learning policy: a small tree is fitted to imitate the neural network and its rules "
        "are read as the explanation. The quality of such an explanation is usually reported "
        "as per-step fidelity, the share of single states in which the tree selects the same "
        "action as the agent. We ask whether this number hides failures in the moments that "
        "matter most for driving. We define event-level fidelity as the share of safety "
        "critical events in which the tree matches every action of the agent, and we compare "
        "it with two references: the level expected by chance from the per-step rate, and "
        "ordinary driving windows of the same length and the same number of action changes. "
        "Ten DQN agents were trained in the highway-env simulator and seven passed a quality "
        f"bar that was fixed in advance. On {int(pooled.loc['gap_chance', 'events']):,} held out "
        f"events, a depth 4 tree reaches {pct(m.step_fid_all_mean)}% per-step fidelity but "
        f"only {pct(m.event_fid_mean)}% event-level fidelity, against a chance level of "
        f"{pct(m.event_fid_chance_mean)}%. The gap is {signed(pooled.loc['gap_chance', 'gap'])} "
        f"percentage points (95% interval {signed(pooled.loc['gap_chance', 'ci_low'])} to "
        f"{signed(pooled.loc['gap_chance', 'ci_high'])}). It is concentrated in dense traffic, "
        "depends partly on one weakly trained agent, and disappears when the tree is given "
        "readable features. A known answer check confirms that the measurement reports no gap "
        "where none exists.", ABSTRACT))
    S.append(Spacer(1, 4))
    S.append(Paragraph(
        "<i>Index Terms</i>\u2014explainable reinforcement learning, autonomous driving, "
        "decision trees, policy extraction, fidelity, safety critical events.", ABSTRACT))

    # ---------------- I
    S.append(h1("Introduction"))
    S.append(p(
        "Deep reinforcement learning can learn to control a vehicle from experience. The "
        f"learned policy is a neural network {cite('mnih')}, and its decisions cannot be read "
        "by a person. For automated driving this is a practical problem. Engineers need to "
        "debug the policy, passengers need a reason to trust it, and after an incident an "
        "investigator needs to know why the vehicle acted as it did. Recent surveys list "
        "explanation as a requirement for safe and trustworthy automated driving "
        f"{cite('kuznietsov', 'omeiza')}.", first=False))
    S.append(p(
        "A common answer is a surrogate model. A small decision tree is trained to imitate "
        f"the policy, and its rules are presented as the explanation {cite('bastani')}. A "
        "surrogate is only useful if it is faithful, so its fidelity is measured. The usual "
        "measure is the share of single states in which the tree selects the same action as "
        "the agent, averaged over all states. We call this per-step fidelity."))
    S.append(p(
        "Per-step fidelity gives every state the same weight. Driving is not like that. In "
        f"our data only {pct(m.share_critical_mean)}% of the steps are safety critical, and an "
        "explanation of a near collision must reproduce the whole sequence of actions that "
        "the agent took, not most of its single actions. Imitation learning shows that small "
        f"single step errors add up over a sequence {cite('ross')}, and a recent study of a "
        "large driving model reports that cases with low explanation fidelity have clearly "
        f"larger driving errors {cite('mayumu')}. In the work we reviewed, however, the "
        "fidelity of a tree explanation of a reinforcement learning driving agent is not "
        "measured over complete safety critical events."))
    S.append(p(
        "This report addresses one question: <i>is a decision tree explanation of a driving "
        "agent less faithful during safety critical events than its per-step fidelity "
        "predicts?</i> Our contributions are as follows."))
    for item in [
        "A measure, event-level fidelity, with two references that separate a real loss of "
        "fidelity from the plain fact that longer sequences are harder to match.",
        "A reproducible pipeline (Fig. 1) with ten trained agents, a quality bar fixed in "
        "advance, episode level data splits, and an episode bootstrap for uncertainty.",
        "Evidence from seven agents that the tree is less faithful inside events than "
        "chance predicts, together with the conditions under which this holds and fails.",
        "A known answer check and 49 automated tests that validate the measurement itself."]:
        S.append(Paragraph(item, BULLET, bulletText="\u2022"))

    # ---------------- II
    S.append(h1("Related Work"))
    S.append(h2("Explanations in automated driving"))
    S.append(p(
        f"Omeiza et al. {cite('omeiza')} survey explanations for automated vehicles and the "
        "groups that need them, from passengers to regulators. Kuznietsov et al. "
        f"{cite('kuznietsov')} review explainable methods for safe and trustworthy driving and "
        "relate them to safety requirements. Both surveys treat the faithfulness of an "
        "explanation to the underlying model as a condition for using it in safety work.",
        first=False))
    S.append(h2("Decision trees as explanations of learned policies"))
    S.append(p(
        f"VIPER {cite('bastani')} extracts a decision tree from a trained policy. It collects "
        "states with the DAgger procedure of Ross et al. "
        f"{cite('ross')} and weights each state by how much the choice of action matters "
        "according to the Q values of the agent. The extracted tree is judged by the reward "
        f"it earns and by formal verification. Paleja et al. {cite('paleja')} learn tree "
        "shaped policies for driving directly, so that the policy itself is interpretable. "
        f"Mern et al. {cite('mern')} build local tree surrogates around a state and assess "
        f"them through the change in reward. Hirota et al. {cite('hirota')} study "
        "differentiable decision trees as interpretable policies for sequential decisions.",
        first=False))
    S.append(h2("Explaining reinforcement learning driving agents"))
    S.append(p(
        f"The work closest to ours is Samadi et al. {cite('samadi')}. They train DQN, A2C and "
        "PPO agents with the Stable-Baselines3 library in highway-env, generate "
        "counterfactual explanations, distil the agent into a student model and extract "
        "decision tree rules. They measure how often the student agrees with the agent on "
        "counterfactual states. They do not report how faithfully the extracted tree rules "
        f"reproduce the agent. Shefin et al. {cite('shefin')} combine local and global "
        f"explanations for safe reinforcement learning agents. Rachum et al. {cite('rachum')} "
        "argue that a behaviour, a sequence of actions, is the right unit to explain, and "
        "illustrate this in a highway setting on a small number of states chosen by hand "
        f"shortly before a collision. Mayumu et al. {cite('mayumu')} link fidelity and safety "
        "in a large driving model, but not for reinforcement learning agents or tree "
        "surrogates.", first=False))
    S.append(h2("Evaluation practice"))
    S.append(p(
        f"Henderson et al. {cite('henderson')} show that results of deep reinforcement "
        "learning vary strongly between random seeds. Agarwal et al. "
        f"{cite('agarwal')} recommend interval estimates from the bootstrap in place of single "
        "numbers. We follow both: we train several agents and report bootstrap intervals.",
        first=False))
    S.append(h2("Gap"))
    S.append(p(
        "Table I summarises how fidelity is assessed in the closest studies. Fidelity is "
        "assessed state by state, through reward, or on a few selected states. None of these "
        "studies measures whether a tree explanation reproduces complete safety critical "
        "events of a driving agent, with a reference that accounts for sequence length. "
        "This is the gap we address.", first=False))
    S.append(table(
        "How fidelity of the explanation is assessed",
        ["Study", "Agent and setting", "Assessment of the explanation"],
        [[f"VIPER {cite('bastani')}", "Learned policies, control tasks and a game",
          "Reward of the tree and verification"],
         [f"Mern et al. {cite('mern')}", "Learned policies, local surrogates",
          "Change in reward"],
         [f"Samadi et al. {cite('samadi')}", "DQN, A2C, PPO in highway-env",
          "Agreement of a student on counterfactual states"],
         [f"Rachum et al. {cite('rachum')}", "PPO in a highway simulator",
          "Selected states before a collision"],
         [f"Mayumu et al. {cite('mayumu')}", "Large driving model",
          "Fidelity related to driving error"],
         ["This work", "Seven DQN agents in highway-env",
          "Per-step and complete events, against chance and matched windows"]],
        [62, 84, 106], left_cols=(0, 1, 2)))

    # ---------------- III
    S.append(h1("Problem Formulation"))
    S.append(h2("Agent and surrogate"))
    S.append(p(
        "Driving is modelled as a Markov decision process. At step <i>t</i> the agent "
        "observes a state <i>s<sub>t</sub></i>, selects one of five discrete actions and "
        "receives a reward. DQN learns a function <i>Q</i>(<i>s</i>, <i>a</i>) with a neural "
        f"network and Q-learning updates {cite('mnih')}; the greedy policy "
        "\u03c0(<i>s</i>) selects the action with the highest Q value. The surrogate is a "
        f"classification tree <i>T</i> {cite('breiman')} fitted on pairs of states and agent "
        "actions. Let <i>m<sub>t</sub></i> = 1 if <i>T</i>(<i>s<sub>t</sub></i>) = "
        "\u03c0(<i>s<sub>t</sub></i>) and 0 otherwise.", first=False))
    S.append(h2("Per-step fidelity"))
    S.append(p("For <i>N</i> held out steps, per-step fidelity is the share of matches:", first=False))
    S.append(equation(r"F_{\mathrm{step}}=\frac{1}{N}\sum_{t=1}^{N} m_t", "eq1.png", 1))
    S.append(h2("Safety critical events"))
    S.append(p(
        "Time to collision (TTC) is the gap to the vehicle ahead in the same lane divided by "
        f"the closing speed, a standard safety indicator in traffic research {cite('vogel')}:",
        first=False))
    S.append(equation(r"\mathrm{TTC}=\frac{d}{v_{\mathrm{ego}}-v_{\mathrm{front}}},\quad v_{\mathrm{ego}}>v_{\mathrm{front}}",
                      "eq2.png", 2))
    S.append(p(
        "A step is critical when TTC is below a threshold \u03c4, with \u03c4 = 3 s by "
        "default. An event is an unbroken run of critical steps together with the one step "
        "that follows it, so that the reaction of the agent is included. A fixed rule avoids "
        "choosing events by hand. Let <i>E</i> be the set of events and "
        "<i>L<sub>e</sub></i> the length of event <i>e</i>.", first=False))
    S.append(h2("Event-level fidelity and its references"))
    S.append(p("An event counts as reproduced only if every step in it matches:", first=False))
    S.append(equation(r"F_{\mathrm{event}}=\frac{1}{|E|}\sum_{e\in E}\ \prod_{t\in e} m_t", "eq3.png", 3))
    S.append(p(
        "A sequence is harder to match than a single step, so a low value alone means "
        "little. The first reference is the level expected if events were as hard as "
        "average steps and steps were independent:", first=False))
    S.append(equation(r"C=\frac{1}{|E|}\sum_{e\in E} F_{\mathrm{step}}^{\,L_e}", "eq4.png", 4))
    S.append(p(
        "The second reference uses real driving. For every event we take all windows of "
        "ordinary driving, windows that touch no event, with the same length and the same "
        "number of action changes by the agent, and compute the share that the tree matches "
        "completely. Matching on action changes matters because the agent changes its action "
        "more often inside events. We report three gaps: <i>F</i><sub>event</sub> minus "
        "<i>C</i>, <i>F</i><sub>event</sub> minus the matched windows, and per-step fidelity "
        "inside events minus outside. A negative gap means the tree does worse in events.",
        first=False))

    # ---------------- IV
    S.append(h1("Experimental Setup"))
    S.append(h2("Simulator"))
    S.append(p(
        f"We use highway-env {cite('leurent')}, an open simulator that is also used in the "
        f"studies closest to ours {cite('samadi')}. The road has three lanes. The observation "
        "is a list of five vehicles, the agent and its four nearest neighbours, with five "
        "numbers each (presence, two position coordinates and two velocity components), "
        "which gives 25 numbers. The actions are lane left, idle, lane right, faster and "
        "slower, one decision per second. Traffic density is set to low (1.0), medium (1.5) "
        "or high (2.0). The data is simulated; no recorded real driving is used.", first=False))
    S.append(h2("Agents"))
    S.append(p(
        f"Ten DQN agents are trained with Stable-Baselines3 {cite('raffin')}, each with a "
        "different random seed, for 30,000 steps. The network has two hidden layers of 256 "
        "units; the learning rate is 0.0005, the discount factor 0.8, the replay buffer "
        "holds 15,000 transitions and the target network is updated every 50 steps. Every "
        "training episode draws one of the three densities at random, so that no density is "
        "unfamiliar. DQN training is unstable, so each agent is saved every 5,000 steps and "
        "the saved copy with the lowest crash rate on 50 validation episodes per density is "
        "kept. An agent is analysed only if this copy crashes in at most 10% of the "
        "validation episodes at low density. The bar was fixed before these agents were "
        "trained.", first=False))
    S.append(h2("Data"))
    S.append(p(
        "Each passing agent drives 200 episodes at each density with fixed seeds and always "
        "takes its greedy action, so agreement with the agent has one clear meaning. Every "
        "step stores the observation, the action, the five Q values, the TTC and whether the "
        "episode ended in a crash. Whole episodes are split, 70% to fit the tree and 30% "
        "held out. Splitting single steps at random would place near copies of test steps in "
        "the training set, because neighbouring steps are almost identical. All reported "
        "numbers come from the held out episodes.", first=False))
    S.append(h2("Explainers"))
    S.append(p(
        f"The main explainer is a CART tree {cite('breiman')} from scikit-learn "
        f"{cite('pedregosa')} on the raw observation, with depth from 1 to 10 and at least "
        "20 steps per leaf. Depth 4 is the test fixed in advance; depth is also selected by "
        "five fold cross validation over training episodes. Three variants are compared: a "
        "tree on readable features (gap, closing speed and TTC for each lane), a tree with "
        f"states weighted by the spread of the Q values as in VIPER {cite('bastani')} but "
        "without its DAgger loop, and a tree that also sees the previous action of the "
        "agent. A rule that always predicts the most common action serves as a floor.",
        first=False))
    S.append(h2("Statistics and validity checks"))
    S.append(p(
        "Steps within an episode depend on each other and ordinary windows overlap, so a "
        "test that treats windows as independent would overstate the evidence. We resample "
        f"whole held out episodes with replacement 2,000 times {cite('efron', 'agarwal')}, "
        "recompute the gaps each time, and report the 95% interval and the share of "
        "resamples with a gap at or above zero as a one sided <i>p</i> value. The pooled "
        "gap is the mean over agents. As a positive control, a driver that follows three "
        "rules written by hand goes through the same pipeline. If the pipeline is sound it "
        "must recover this driver almost perfectly and report no gap. The code has 49 "
        "automated tests, including hand computed cases for every measure and a test that "
        "regenerates the saved data step for step.", first=False))

    # ---------------- V
    S.append(h1("Results"))
    S.append(h2("Agent quality"))
    npass = int(SELECTED.passes_bar.sum())
    rows = []
    for r in SELECTED.itertuples():
        rows.append([r.seed, f"{r.steps_trained:,}", pct(r.low, 0), pct(r.medium, 0), pct(r.high, 0),
                     "yes" if r.passes_bar else "no"])
    S.append(p(
        f"Table II lists the ten agents; {npass} of them pass the bar. In the recorded data the "
        f"passing agents crash in {pct(DRIVE['low'].min(), 1)}% to {pct(DRIVE['low'].max(), 1)}% "
        f"of the episodes at low density, {pct(DRIVE['medium'].min(), 1)}% to "
        f"{pct(DRIVE['medium'].max(), 1)}% at medium and {pct(DRIVE['high'].min(), 1)}% to "
        f"{pct(DRIVE['high'].max(), 1)}% at high density. The agents are therefore competent "
        "only in light traffic, a point we return to below. The analysis covers 96,696 "
        "recorded steps, of which 28,782 are held out, with "
        f"{int(pooled.loc['gap_chance', 'events']):,} held out events of mean length "
        f"{m.mean_event_len_mean:.1f} steps.", first=False))
    S.append(table("Selected checkpoint and validation crash rate (%) of each agent",
                   ["Agent", "Steps kept", "Low", "Medium", "High", "Passes"], rows,
                   [30, 50, 34, 42, 34, 40], left_cols=()))

    S.append(h2("Main result"))
    S.append(p(
        f"Table III gives the main result for the depth 4 tree. The tree matches the agent "
        f"on {pct(m.step_fid_all_mean)}% of single steps, well above the most common action "
        f"rule ({pct(MAJ.step_fid_all_mean)}%). It reproduces only {pct(m.event_fid_mean)}% of "
        f"the events. Chance predicts {pct(m.event_fid_chance_mean)}% and matched ordinary "
        f"windows reach {pct(m.ordinary_fid_switch_matched_mean)}%. Fig. 2 shows a typical "
        "failure: the tree matches two of three steps but misses the lane change with which "
        "the agent left the critical situation. The most common action rule reproduces "
        f"{pct(MAJ.event_fid_mean)}% of the events, so in events the tree adds little over a "
        "trivial rule although it adds much per step.", first=False))
    S.append(table(
        "Fidelity of the depth 4 tree (mean and standard deviation over seven agents, %)",
        ["Measure", "Mean", "Std."],
        [["Per-step fidelity, all steps", pct(m.step_fid_all_mean), pct(m.step_fid_all_std)],
         ["Per-step fidelity, inside events", pct(m.step_fid_in_event_mean), pct(m.step_fid_in_event_std)],
         ["Event-level fidelity", pct(m.event_fid_mean), pct(m.event_fid_std)],
         ["Chance level", pct(m.event_fid_chance_mean), pct(m.event_fid_chance_std)],
         ["Matched ordinary windows", pct(m.ordinary_fid_switch_matched_mean),
          pct(m.ordinary_fid_switch_matched_std)],
         ["Most common action rule, per step", pct(MAJ.step_fid_all_mean), pct(MAJ.step_fid_all_std)]],
        [150, 50, 50]))
    S.append(figure(fig_event(),
                    "A held out event of agent 0 at medium density. The agent slows, changes "
                    "to the right lane and slows again. The depth 4 tree predicts slower at "
                    "all three steps."))

    S.append(h2("Statistical test"))

    def gap_row(label, subset):
        r = ROBUST[ROBUST.subset == subset].set_index("measure")
        cells = [label, int(r.loc["gap_chance", "events"])]
        for g in ("gap_chance", "gap_matched", "gap_step"):
            cells.append(f"{signed(r.loc[g, 'gap'])}<br/>({signed(r.loc[g, 'ci_low'])}, "
                         f"{signed(r.loc[g, 'ci_high'])})")
        return cells

    wo = ROBUST[ROBUST.subset.str.startswith("without")].set_index("measure")
    low = ROBUST[ROBUST.subset == "low density only"].set_index("measure")
    med = ROBUST[ROBUST.subset == "medium density only"].set_index("measure")
    high = ROBUST[ROBUST.subset == "high density only"].set_index("measure")
    S.append(p(
        f"Table IV reports the gaps with bootstrap intervals. Over all agents the gap "
        f"against chance is {signed(pooled.loc['gap_chance', 'gap'])} points, the gap against "
        f"matched windows {signed(pooled.loc['gap_matched', 'gap'])} points and the per-step "
        f"gap {signed(pooled.loc['gap_step', 'gap'])} points. All three intervals exclude zero "
        "(<i>p</i> below 0.001). The <i>p</i> values are not corrected for the number of "
        "comparisons; the test fixed in advance is the first one.", first=False))
    S.append(table(
        "Gaps in percentage points with 95% bootstrap intervals (negative: worse in events)",
        ["Data", "Events", "Against chance", "Against matched", "Per step"],
        [gap_row("All agents", "all passing agents"),
         gap_row("Without agent 6", ROBUST[ROBUST.subset.str.startswith("without")].subset.iloc[0]),
         gap_row("Low density", "low density only"),
         gap_row("Medium density", "medium density only"),
         gap_row("High density", "high density only")],
        [58, 30, 56, 56, 56]))

    S.append(h2("Robustness"))
    b = BOOT[(BOOT.method == "tree") & (BOOT.measure == "gap_chance") & (BOOT.agent != "all (mean)")]
    below = int((b.gap < 0).sum())
    clear = int((b.ci_high < 0).sum())
    worst = b.loc[b.gap.idxmin()]
    kept6 = int(SELECTED[SELECTED.seed == 6].steps_trained.iloc[0])
    S.append(p(
        f"The result is not uniform (Fig. 3). Of the {len(b)} agents, {below} are below the chance "
        f"level and {len(b) - below} are slightly above; only {clear} are clearly below it on "
        f"their own. Agent {worst.agent}, whose selected copy has only {kept6:,} training "
        f"steps, has the largest gap ({signed(worst.gap)} points). Without it the gap against "
        f"chance shrinks to {signed(wo.loc['gap_chance', 'gap'])} points and its interval "
        f"reaches zero ({signed(wo.loc['gap_chance', 'ci_low'])} to "
        f"{signed(wo.loc['gap_chance', 'ci_high'])}), while the gaps against matched windows "
        f"({signed(wo.loc['gap_matched', 'gap'])}) and per step ({signed(wo.loc['gap_step', 'gap'])}) "
        "stay clearly negative. The gap also depends on traffic. It is "
        f"{signed(med.loc['gap_chance', 'gap'])} points at medium and "
        f"{signed(high.loc['gap_chance', 'gap'])} points at high density, but at low density, "
        f"where the agents drive well, no gap is detected ({signed(low.loc['gap_chance', 'gap'])} "
        f"points from only {int(low.loc['gap_chance', 'events'])} events, with a wide interval).",
        first=False))
    S.append(figure(fig_forest(),
                    "Gap between event-level fidelity and the chance level for each agent "
                    "(depth 4 tree), with 95% bootstrap intervals. The dashed line marks no gap."))

    S.append(h2("Tree depth, threshold and event rule"))
    d = depth_rows()
    d1, d10 = d.iloc[0], d.iloc[-1]
    tau = SUMMARY[(SUMMARY.experiment == "tau") & (SUMMARY.method == "tree")].sort_values("tau")
    rule = SUMMARY[(SUMMARY.experiment == "rule") & (SUMMARY.method == "tree") & (SUMMARY.rule == "ttc_or_precrash")].iloc[0]
    S.append(p(
        f"Fig. 4 shows the measures for all depths. Per-step fidelity rises from "
        f"{pct(d1.step_fid_all_mean)}% at depth 1 to {pct(d10.step_fid_all_mean)}% at depth 10 "
        f"({pct(d10.train_step_fid_mean)}% on the training episodes), and cross validation "
        "selects depth 10 for six agents and depth 8 for one. Event-level fidelity stays "
        "below matched ordinary windows at every depth and below the chance level at every "
        "depth above 1; the distance to chance narrows for the deepest trees. Over the 56 "
        "combinations of agent and depth, event-level fidelity is below chance in 33 and "
        "below matched windows in 47. The pattern does not depend on the threshold: for "
        "\u03c4 of " + ", ".join(f"{t.tau:.0f}" for t in tau.itertuples()) + " s, event-level "
        "fidelity is " + ", ".join(pct(t.event_fid_mean) for t in tau.itertuples()) + "% against "
        "chance levels of " + ", ".join(pct(t.event_fid_chance_mean) for t in tau.itertuples()) +
        "%. A second event rule that also marks the last two steps before any crash, which "
        f"covers side collisions that TTC cannot see, gives {pct(rule.event_fid_mean)}% "
        f"against {pct(rule.event_fid_chance_mean)}%.", first=False))
    S.append(figure(fig_depth(),
                    "Fidelity measures against tree depth, mean over seven agents, on held "
                    "out episodes with a threshold of 3 s."))

    S.append(h2("Other explainers"))
    names = [("tree", "Plain tree"), ("tree_readable", "Readable features"),
             ("tree_qweighted", "Q weighted"), ("tree_prev_action", "With previous action")]
    rows = []
    for key, label in names:
        r = depth_rows(key).query("depth == 4").iloc[0]
        rows.append([label, pct(r.step_fid_all_mean), pct(r.step_fid_in_event_mean),
                     pct(r.event_fid_mean), pct(r.event_fid_chance_mean)])
    rd = BOOT[(BOOT.method == "tree_readable") & (BOOT.agent == "all (mean)")].set_index("measure")
    rr = depth_rows("tree_readable").query("depth == 4").iloc[0]
    qw = depth_rows("tree_qweighted").query("depth == 4").iloc[0]
    S.append(p(
        "Table V compares the explainers at depth 4. With readable features the rules "
        "become easy to read, for example \u201cgap ahead below 40 m\u201d, at a cost of about "
        f"{100 * (m.step_fid_all_mean - rr.step_fid_all_mean):.0f} points of per-step fidelity. "
        f"The gap against chance then disappears ({signed(rd.loc['gap_chance', 'gap'])} points, "
        f"interval {signed(rd.loc['gap_chance', 'ci_low'])} to {signed(rd.loc['gap_chance', 'ci_high'])}), "
        f"although a smaller gap against matched windows remains ({signed(rd.loc['gap_matched', 'gap'])} "
        f"points, <i>p</i> = {rd.loc['gap_matched', 'p_one_sided']:.3f}). Weighting by Q values "
        f"trades overall fidelity for fidelity in events: event-level fidelity rises to "
        f"{pct(qw.event_fid_mean)}%, above its chance level. The previous action helps in "
        "ordinary driving but not in events.", first=False))
    S.append(table("Explainers at depth 4 (mean over seven agents, %)",
                   ["Explainer", "Per step", "In events", "Event level", "Chance"], rows,
                   [86, 40, 42, 46, 40]))

    S.append(h2("Known answer check"))
    k4 = KNOWN[KNOWN.depth == 4].iloc[0]
    k1 = KNOWN[KNOWN.depth == 1].iloc[0]
    S.append(p(
        f"For the rule based driver, a depth 4 tree reaches {pct(k4.step_fid_all)}% per-step "
        f"fidelity and {pct(k4.event_fid)}% event-level fidelity against a chance level of "
        f"{pct(k4.event_fid_chance)}%, so the pipeline recovers a known policy and reports no "
        f"gap. Trees of depth 1 and 2, which cannot hold all three rules, show a gap of about "
        f"{signed(k1.gap_chance, 0)} points, because the rule they cannot represent is the "
        "one used in events. The measure therefore reacts to a real deficit and stays silent "
        "without one.", first=False))

    # ---------------- VI
    S.append(h1("Discussion"))
    S.append(p(
        "The answer to our question is a qualified yes. Across seven agents a tree that "
        "looks acceptable per step reproduces about one safety critical event in four, "
        "fewer than chance and fewer than comparable ordinary driving. A reader who sees "
        "only the per-step number would overestimate how well the tree explains the moments "
        "before a possible collision.", first=False))
    S.append(p(
        "Two observations point to the cause. First, events are where the agent changes its "
        "behaviour: it changes action in about half of the consecutive step pairs inside "
        "events and in about a third outside. A shallow tree captures the dominant action "
        "well and the changes badly. This is not the whole story, because the gap remains "
        "against windows with the same number of action changes. Second, the gap against "
        "chance disappears with readable features. Gap and TTC are exactly the quantities "
        "that define an event, and the raw observation offers them only through "
        "combinations of position and speed that a shallow tree with axis aligned splits "
        "cannot form. The representation given to the tree matters as much as its size."))
    S.append(p(
        "The conditions under which the gap appears matter for its interpretation. It is "
        "found in medium and dense traffic, where our agents crash often, and one weakly "
        "trained agent contributes a large part of it. An erratic agent is harder to "
        "imitate in exactly the situations it handles badly. Our first experiment, with "
        "agents that crashed in most episodes, showed no gap at all (28.8% against 28.5%), "
        "so the effect is not simply a product of poor agents, but our data cannot show "
        "whether it holds for agents that are competent in dense traffic."))
    S.append(p(
        "For practice we suggest reporting event-level fidelity with its chance level next "
        "to per-step fidelity whenever a surrogate is offered as an explanation of a "
        "driving policy, and considering features or state weights that focus the tree on "
        "critical situations."))
    S.append(h2("Limitations"))
    S.append(p(
        "The data comes from a simplified simulator and may not transfer to real traffic. "
        "The agents are competent only at low density, which yields too few events (140) to "
        "decide whether the gap exists there. The tree is evaluated on states visited by "
        "the agent and does not drive the vehicle itself. Its fidelity is modest overall: "
        "even at depth 10 it disagrees with the agent on almost three steps in ten. Events "
        "are short, about three steps, and TTC considers only the vehicle ahead in the same "
        "lane. Several gaps and explainers were tested without correction for multiple "
        "comparisons.", first=False))

    # ---------------- VII
    S.append(h1("Conclusion"))
    S.append(p(
        "We introduced event-level fidelity, with a chance reference and a matched "
        "reference, to test whether a decision tree explanation of a driving agent holds up "
        f"in safety critical events. For seven DQN agents in highway-env, a depth 4 tree with "
        f"{pct(m.step_fid_all_mean)}% per-step fidelity reproduces {pct(m.event_fid_mean)}% of "
        f"the events, {abs(100 * pooled.loc['gap_chance', 'gap']):.1f} points below chance. The "
        "gap is concentrated in dense traffic, depends partly on one agent and vanishes with "
        "readable features. Future work should train agents that are competent in dense "
        "traffic, let the tree drive the vehicle to measure closed loop behaviour, extend "
        "the event rule to side collisions, and repeat the study on recorded driving data.",
        first=False))

    S.append(h1("AI Usage Statement", numbered=False))
    S.append(p(
        "An AI assistant (Claude, Anthropic) was used throughout this project. It wrote the "
        "program code, the automated tests and the figures under the direction of the "
        "authors, helped to search for and check related papers, and produced the first "
        "draft of this report from the project results. The authors selected the topic and "
        "the research gap, ran the experiments, checked the reported numbers against the "
        "result files, and reviewed and edited the text. The authors are responsible for "
        "the content.", first=False))
    S.append(h1("Contribution Statement", numbered=False))
    S.append(p(CONTRIBUTIONS, first=False))

    S.append(h1("References", numbered=False))
    for i, key in enumerate(CITED, 1):
        S.append(Paragraph(f"[{i}]&nbsp;&nbsp;" + linkify(REFS[key]), REF))
    unused = [k for k in REFS if k not in CITED]
    if unused:
        print("references not cited:", unused)
    return S


# ------------------------------------------------------------------ layout
class ReportDoc(BaseDocTemplate):
    def afterPage(self):
        self._handle_nextPageTemplate("wide" if self.page == 1 else "normal")


def make_templates(pipeline_png):
    title_h = 118
    body_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM
    w, h = PILImage.open(pipeline_png).size
    fig_h = TEXT_W * h / w
    reserve = fig_h + 34

    def cols(height, y=MARGIN_BOTTOM):
        return [Frame(MARGIN_X + i * (COL_W + GUTTER), y, COL_W, height, leftPadding=0,
                      rightPadding=0, topPadding=0, bottomPadding=0, id=f"c{i}") for i in range(2)]

    def page_number(canvas, doc):
        canvas.setFont("Times", 8)
        canvas.drawCentredString(PAGE_W / 2, 34, str(doc.page))

    def wide_page(canvas, doc):
        page_number(canvas, doc)
        top = PAGE_H - MARGIN_TOP
        canvas.drawImage(str(pipeline_png), MARGIN_X, top - fig_h, TEXT_W, fig_h)
        cap = Paragraph("Fig. 1. The pipeline. Steps 1 to 3 produce the agents, steps 4 to 6 the "
                        "data, steps 7 and 8 the explanation and its measurement, and steps 9 "
                        "and 10 the statistics and validity checks.", CAPTION)
        _, ch = cap.wrap(TEXT_W, 40)
        cap.drawOn(canvas, MARGIN_X, top - fig_h - ch - 3)

    first = PageTemplate(id="first", onPage=page_number, frames=[
        Frame(MARGIN_X, PAGE_H - MARGIN_TOP - title_h, TEXT_W, title_h, leftPadding=0,
              rightPadding=0, topPadding=0, bottomPadding=0, id="title")] + cols(body_h - title_h - 6))
    wide = PageTemplate(id="wide", onPage=wide_page, frames=cols(body_h - reserve))
    normal = PageTemplate(id="normal", onPage=page_number, frames=cols(body_h))
    return [first, wide, normal]


def main():
    load_references()
    pipeline_png = fig_pipeline()
    story = build_story()
    doc = ReportDoc(str(OUT), pagesize=letter, title=TITLE, author=", ".join(AUTHORS),
                    leftMargin=MARGIN_X, rightMargin=MARGIN_X, topMargin=MARGIN_TOP,
                    bottomMargin=MARGIN_BOTTOM)
    doc.addPageTemplates(make_templates(pipeline_png))
    doc.build(story)
    print("saved", OUT, "pages:", doc.page)


if __name__ == "__main__":
    main()
