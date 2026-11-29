# Are Explanations Faithful When It Matters?

Event-level fidelity of decision-tree explanations for a reinforcement-learning
highway driving agent. CS-860 Artificial Intelligence, research-based project.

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

Research question: is a decision-tree explanation of a driving agent less
faithful during safety-critical events than its per-step agreement predicts?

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
same traffic and the same splits. Training takes about 40 minutes when the
five seeds run side by side on a laptop; keep the machine awake.

```
python src/train_agent.py --seed 0      (repeat for seeds 1, 2, 3, 4)
python src/evaluate_agent.py
python src/collect_data.py --seed 0     (repeat for seeds 1, 2, 3, 4)
python src/analyze.py
python src/make_figures.py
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
| `results/depth_selection.csv` | cross-validated, training and test fidelity for each tree depth |
| `results/fig_*.png` | figures for the report |
| `results/failed_events.csv` | events the tree got wrong, step by step (error analysis) |
| `results/tree_rules_depth3_seed*.txt` | a readable depth-3 tree |

## Tests

```
python -m unittest discover tests
```

39 tests, about 15 seconds. They check the event rules, the fidelity measures
against hand-computed cases, the episode-level split, the leaf-size limit, the
time-to-collision formula, that the same seed gives the same traffic, and
that the saved data can be regenerated step for step. Tests that need trained
agents or recorded data are skipped when those files are missing.

## Files

| File | Role |
|---|---|
| `src/config.py` | all settings (seeds, densities, thresholds, depths, quality bar) |
| `src/common.py` | environment creation, mixed-density training wrapper, time-to-collision |
| `src/events.py` | rules that define safety-critical steps and events |
| `src/train_agent.py` | trains a DQN agent and saves checkpoints |
| `src/evaluate_agent.py` | selects the best checkpoint per agent and applies the quality bar |
| `src/collect_data.py` | records an agent driving |
| `src/analyze.py` | trees, baselines, fidelity measures, ablations |
| `src/make_figures.py` | figures |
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
  were trained. Four of five agents pass.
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
  weighted by the spread of the agent's Q-values (the weighting idea of VIPER,
  Bastani et al. 2018, without its DAgger loop), and a tree that also sees the
  agent's previous action.
- **Leaf-size limit.** Every leaf covers at least 20 recorded steps, which
  limits memorising. Depth is also chosen by 5-fold cross-validation over
  training episodes.
- **Ablations.** Tree depth, time-to-collision threshold, traffic density,
  event rule.
- **Variability.** Mean and standard deviation over the four analysed agents.

## Results (run 3, four agents)

Agent quality in the recorded data (200 episodes per density): crash rate
0% to 4.5% at low density, 27% to 33% at medium, 68% to 74% at high.
Safety-critical steps are 6% to 10% of all steps.

Plain tree, depth 4, 3-second threshold, mean over four agents:

| Measure | Value |
|---|---|
| Per-step fidelity, all steps | 59.5% |
| Per-step fidelity, inside events | 53.3% |
| Event-level fidelity (every step matched) | 20.9% |
| Event-level fidelity expected by chance | 26.3% |
| Ordinary windows of equal length | 41.3% |
| Ordinary windows of equal length and equal action changes | 28.2% |
| Most-common-action baseline, per step | 43.4% |

- At depth 4, event-level fidelity is below the chance level for all four
  agents. Across all eight depths it is below chance in 22 of 32
  agent-and-depth cases; one agent is mostly above chance.
- Events are matched less often than ordinary windows with the same length
  and the same number of action changes in 28 of 32 cases.
- No significance test was run. With four agents the evidence is suggestive.
- The Q-weighted tree trades overall fidelity (55.0%) for fidelity inside
  events (56.0%); its event-level fidelity (24.9%) is above its chance level
  (21.9%).
- The tree that sees the previous action is better per step (65.1%) but not
  on events (20.6% against a chance level of 32.8%).
- Per-step fidelity rises from 47.5% at depth 1 to 69.1% at depth 10.
  Cross-validation picks depth 10 for every agent, so fidelity is still
  rising where readability is already poor.
- The pre-crash event rule adds about one event per agent and changes nothing.

The first run, with agents that crashed in most episodes, showed no gap
between event-level fidelity and chance (28.8% against 28.5%).

## Limitations

- The tree is tested on states the agent visited. It does not drive the car
  itself, so closed-loop behaviour of the tree is not measured.
- The agents are competent only at low density. Medium and high density are
  stress conditions in which they crash often.
- Low density gives few events in the held-out episodes (6 to 46 per agent).
- Tree fidelity is low overall: even at depth 10 the tree disagrees with the
  agent on about three steps in ten.
- Four agents, no statistical test.
- The selected checkpoint's validation crash rate is slightly optimistic,
  because it is the best of six. The recorded-data crash rate is unbiased.
- `highway-fast-v0` is a simplified simulator; results may not transfer to
  real traffic.
- Time-to-collision only looks at the car ahead in the same lane.

## Credits

- highway-env: E. Leurent, "An Environment for Autonomous Driving
  Decision-Making", 2018. DQN hyperparameters follow its documentation example.
- Stable-Baselines3: A. Raffin et al., JMLR 2021.
- scikit-learn decision trees.
