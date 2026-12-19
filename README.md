# Per-Step Versus Event-Level Fidelity of Decision-Tree Explanations for Autonomous Driving Agents

CS-860 Artificial Intelligence, research-based project.

## What this project does

1. Trains driving agents with DQN (Q-learning with a neural network) in the
   `highway-env` simulator, on low, medium and high traffic density.
2. Keeps each agent's best checkpoint and checks that it can drive.
3. Records the competent agents driving at the three densities.
4. Fits a small decision tree that imitates each agent. The tree is the
   "explanation": readable if-then rules.
5. Measures how faithful the tree is to the agent:
   - **per-step fidelity**: share of steps where the tree picks the agent's action;
   - **event-level fidelity**: share of safety-critical events (time-to-collision
     below a threshold) in which the tree matches *every* action;
   - references for the event score: the level expected by chance from the
     per-step rate, equally long windows of ordinary driving, and ordinary
     windows that also have the same number of action changes.
6. Tests whether the differences are more than luck, and checks the pipeline
   against a driver whose rules are known.

Research question: is a decision-tree explanation of a driving agent less
faithful during safety-critical events than its per-step agreement predicts?

The data is simulated. No real driving data is used.

![Pipeline](results/fig_pipeline.png)

## Setup

Python 3.11.9 on Windows 10 was used. Install the libraries:

```
pip install -r requirements.txt
```

No dataset has to be downloaded. The simulator generates all data.

If the machine has several Python versions, use the one the libraries were
installed into for every command below (for example
`py -3.11 src/analyze.py` on Windows).

## Reproduce the results

Run from the project folder. Seeds are fixed, so the same commands give the
same traffic and the same splits. Training takes about 40 minutes for five
seeds side by side on a laptop; keep the machine awake and on mains power.

```
python src/train_agent.py --seed 0      (repeat for seeds 1 to 9)
python src/evaluate_agent.py
python src/collect_data.py --seed 0     (repeat for seeds 1 to 9)
python src/analyze.py                   (about 5 minutes)
python src/robustness_checks.py
python src/known_answer_check.py
python src/make_figures.py
python src/make_pipeline_figure.py
```

Outputs:

| File | Content |
|---|---|
| `models/checkpoints/` | every agent saved every 5,000 training steps |
| `models/dqn_seed*.zip` | the selected checkpoint of each agent |
| `results/agent_quality.csv` | validation crash rate of every checkpoint |
| `results/selected_agents.csv` | selected checkpoint per agent and whether it passes the quality bar |
| `data/rollouts_seed*.csv` | one row per driving step: observation, action, Q-values, time-to-collision |
| `results/agent_driving_stats.csv` | crash rate of each analysed agent in the recorded data |
| `results/metrics_per_seed.csv` | every fidelity measure, per agent |
| `results/metrics_summary.csv` | mean and standard deviation over agents |
| `results/bootstrap_gaps.csv` | confidence intervals and p-values, per agent and pooled |
| `results/robustness_checks.csv` | the main result without the weakest agent, and per density |
| `results/known_answer_check.csv` | the pipeline applied to a rule-based driver |
| `results/depth_selection.csv` | cross-validated, training and test fidelity for each tree depth |
| `results/fig_*.png` | figures for the report (`fig_pipeline.pdf` for print) |
| `results/failed_events.csv` | events the tree got wrong, step by step (error analysis) |
| `results/tree_rules_depth3_seed*.txt` | a depth-3 tree on the raw observation |
| `results/tree_rules_readable_depth3_seed*.txt` | a depth-3 tree on readable features |

## Tests

```
python -m unittest discover tests
```

49 tests, about 15 seconds. They check the event rules, the fidelity measures
against hand-computed cases, the episode-level split, the leaf-size limit, the
readable features, the bootstrap (it finds a planted difference and finds
none where none exists), the time-to-collision formula, that the same seed
gives the same traffic, and that the saved data can be regenerated step for
step. Tests that need trained agents or recorded data are skipped when those
files are missing.

## Files

| File | Role |
|---|---|
| `src/config.py` | all settings (seeds, densities, thresholds, depths, quality bar) |
| `src/common.py` | environment creation, mixed-density training wrapper, time-to-collision |
| `src/events.py` | rules that define safety-critical steps and events |
| `src/features.py` | readable features (gap, closing speed, time-to-collision per lane) |
| `src/train_agent.py` | trains a DQN agent and saves checkpoints |
| `src/evaluate_agent.py` | selects the best checkpoint per agent and applies the quality bar |
| `src/collect_data.py` | records an agent driving |
| `src/analyze.py` | trees, baselines, fidelity measures, ablations |
| `src/bootstrap.py` | episode bootstrap: confidence intervals and p-values |
| `src/robustness_checks.py` | main result without the weakest agent and per density |
| `src/known_answer_check.py` | pipeline applied to a hand-written rule driver |
| `src/make_figures.py`, `src/make_pipeline_figure.py` | figures |
| `tests/` | automated tests |
| `archive_v1_20k_low_density/` | first run: agents trained 20,000 steps at low density only |
| `archive_v2_interrupted_60k/` | second run: longer training, interrupted at 40,000 steps |

## Design choices

- **Vehicle-list observation, not images.** It is small enough to train on a
  laptop, and the tree's rules are stated in positions and speeds.
- **Training on mixed densities.** Each training episode draws one of the
  three densities, so no density is unfamiliar to the agent.
- **Checkpoint selection.** DQN training is unstable: the same agent crashed
  in 2% of low-density episodes at one checkpoint and 28% at a later one. Each
  agent is saved every 5,000 steps and the checkpoint with the lowest crash
  rate on 50 validation episodes per density is kept.
- **Quality bar.** Only agents that crash in at most 10% of low-density
  validation episodes are explained. The bar was fixed before these agents
  were trained. Seven of ten agents pass (seeds 0, 2, 3, 4, 5, 6, 8).
- **Greedy agent during recording.** The agent is deterministic, so
  "agreement with the agent" has one clear meaning.
- **Train/test split by episode.** Neighbouring steps are near-copies; splitting
  steps at random would leak test data into training.
- **Event rule instead of hand-picked events.** A step is critical when
  time-to-collision with the car ahead is under 3 s; an event is an unbroken
  run of critical steps plus one following step. The threshold is varied from
  2 s to 5 s. A second rule also marks the last two steps before any crash,
  which covers side collisions that time-to-collision cannot see.
- **Explainers.** Most-common-action rule (floor), plain decision tree, a tree
  on readable features, a tree weighted by the spread of the agent's Q-values
  (the weighting idea of VIPER, Bastani et al. 2018, without its DAgger loop),
  and a tree that also sees the agent's previous action.
- **Leaf-size limit.** Every leaf covers at least 20 recorded steps, which
  limits memorising. Depth is also chosen by 5-fold cross-validation over
  training episodes.
- **Episode bootstrap, not a permutation test.** Steps inside an episode
  depend on each other and ordinary windows overlap. Resampling whole episodes
  (2,000 times) keeps that dependence; shuffling window labels would not.
- **Known-answer check.** A driver that follows three hand-written rules goes
  through the same pipeline, to confirm the pipeline recovers a known policy
  and reports no gap where none exists.
- **Ablations.** Tree depth, time-to-collision threshold, traffic density,
  event rule.

## Results (seven agents, 96,696 recorded steps, 1,068 held-out events)

Agent quality in the recorded data (200 episodes per density): crash rate
0% to 4.5% at low density, 27% to 49% at medium, 68% to 83% at high.
Safety-critical steps are 6% to 10% of all steps.

Plain tree, depth 4, 3-second threshold, mean over seven agents:

| Measure | Value |
|---|---|
| Per-step fidelity, all steps | 63.5% |
| Per-step fidelity, inside events | 58.0% |
| Event-level fidelity (every step matched) | 26.9% |
| Event-level fidelity expected by chance | 31.7% |
| Ordinary windows of equal length and equal action changes | 35.4% |
| Most-common-action baseline, per step | 48.2% |

Bootstrap test of the gaps (negative = the tree does worse in events):

| Gap | Mean over agents | 95% interval | One-sided p |
|---|---|---|---|
| Event fidelity minus chance level | -4.8 points | -7.6 to -2.1 | below 0.001 |
| Events minus matched ordinary windows | -8.5 points | -11.0 to -6.1 | below 0.001 |
| Per-step fidelity inside minus outside events | -6.1 points | -8.2 to -4.0 | below 0.001 |

How far the result can be trusted:

- **Not uniform across agents.** At depth 4, five of seven agents are below
  the chance level and two are slightly above. Only two agents (seeds 0 and 6)
  are clearly below it on their own.
- **One agent carries much of it.** Seed 6, whose selected checkpoint has only
  5,000 training steps, has the largest gap (-17.3 points). Without it the
  gap against chance shrinks to -2.7 points (interval -5.6 to +0.1, p = 0.032).
  The gaps against matched ordinary windows (-5.4 points) and in per-step
  fidelity (-4.3 points) stay clearly below zero without it.
- **It appears where the agents drive badly.** The gap against chance is -6.5
  points at medium density and -8.1 at high, both clear. At low density, where
  the agents are competent, no gap is detected (+1.2 points, interval -9.4 to
  +10.9, from only 140 events).
- **Across depths.** Event-level fidelity is below chance in 33 of 56
  agent-and-depth cases, and below matched ordinary windows in 47 of 56.

Other explainers at depth 4:

| Explainer | Per step | Inside events | Event-level | Chance level |
|---|---|---|---|---|
| Plain tree (raw observation) | 63.5% | 58.0% | 26.9% | 31.7% |
| Tree on readable features | 58.2% | 57.0% | 25.9% | 25.7% |
| Q-weighted tree | 59.2% | 61.7% | 31.8% | 26.6% |
| Tree with previous action | 67.6% | 56.2% | 25.1% | 36.3% |

- **Readable features** make the rules readable (for example "gap ahead under
  40 m") but lower per-step fidelity by about 5 points. With them the gap
  against chance disappears (+0.2 points, interval -2.8 to +2.9); a smaller gap
  against matched ordinary windows remains (-3.3 points, p = 0.005).
- **Q-weighting** trades overall fidelity for fidelity inside events.
- **The previous action** helps in ordinary driving, not in events.
- Per-step fidelity of the plain tree rises from 53.2% at depth 1 to 71.7% at
  depth 10 (79.7% on training episodes). Cross-validation picks depth 10 for
  six agents and depth 8 for one.

Known-answer check: the rule-based driver is recovered at 98.2% per-step
fidelity from depth 4, with event-level fidelity 95.5% against a chance level
of 95.3%. Trees too shallow to hold the rules (depth 1 and 2) show a gap of
about -7 points, because the rule they cannot represent is the one used in
events.

The first run, with agents that crashed in most episodes, showed no gap
between event-level fidelity and chance (28.8% against 28.5%).

## Limitations

- Simulated data from a simplified simulator (`highway-fast-v0`); results may
  not transfer to real traffic.
- The agents are competent only at low density, and the gap is detected only
  at medium and high density, where they crash often. Low density gives too
  few events (140 in the held-out episodes) to tell.
- One weakly trained agent accounts for a large part of the pooled gap.
- The tree is tested on states the agent visited. It does not drive the car
  itself, so closed-loop behaviour of the tree is not measured.
- Tree fidelity is low overall: even at depth 10 the tree disagrees with the
  agent on almost three steps in ten.
- Several gaps and explainers were tested; the p-values are not corrected for
  that. The pre-specified test is the plain tree at depth 4 against chance.
- The selected checkpoint's validation crash rate is slightly optimistic,
  because it is the best of six. The recorded-data crash rate is unbiased.
- Events are short (about three steps); time-to-collision only looks at the
  car ahead in the same lane.

## Credits

- highway-env: E. Leurent, "An Environment for Autonomous Driving
  Decision-Making", 2018. DQN hyperparameters follow its documentation example.
- Stable-Baselines3: A. Raffin et al., JMLR 2021.
- scikit-learn decision trees.
- The code was written with the help of an AI assistant (Claude).
