# Are Explanations Faithful When It Matters?

Event-level fidelity of decision-tree explanations for a reinforcement-learning
highway driving agent. CS-860 Artificial Intelligence, research-based project.

## What this project does

1. Trains a driving agent with DQN (Q-learning with a neural network) in the
   `highway-env` simulator.
2. Records the agent driving at three traffic densities.
3. Fits a small decision tree that imitates the agent. The tree is the
   "explanation": readable if-then rules.
4. Measures how faithful the tree is to the agent:
   - **per-step fidelity**: share of steps where the tree picks the agent's action;
   - **event-level fidelity**: share of safety-critical events (time-to-collision
     below a threshold) in which the tree matches *every* action;
   - two references for the event score: the level expected by chance from the
     per-step rate, and equally long windows of ordinary driving.

Research question: is a decision-tree explanation of a driving agent less
faithful during safety-critical events than its per-step agreement predicts?

## Setup

Python 3.11 was used. Install the libraries:

```
pip install -r requirements.txt
```

No dataset has to be downloaded. The simulator generates all data.

## Reproduce the results

Run from the project folder. Seeds are fixed, so the same commands give the
same traffic and the same splits.

```
python src/train_agent.py --seed 0
python src/train_agent.py --seed 1
python src/train_agent.py --seed 2

python src/collect_data.py --seed 0
python src/collect_data.py --seed 1
python src/collect_data.py --seed 2

python src/analyze.py
python src/make_figures.py
```

Outputs:

| File | Content |
|---|---|
| `models/dqn_seed*.zip` | trained agents |
| `data/rollouts_seed*.csv` | one row per driving step: observation, action, Q-values, time-to-collision |
| `results/metrics_per_seed.csv` | every fidelity measure, per seed |
| `results/metrics_summary.csv` | mean and standard deviation over seeds |
| `results/fig_*.png` | figures for the report |
| `results/failed_events.csv` | events the tree got wrong, step by step (error analysis) |
| `results/tree_rules_depth3_seed*.txt` | a readable depth-3 tree |

## Files

| File | Role |
|---|---|
| `src/config.py` | all settings (seeds, densities, thresholds, depths) |
| `src/common.py` | environment creation and time-to-collision |
| `src/events.py` | rule that defines a safety-critical event |
| `src/train_agent.py` | trains the DQN agent |
| `src/collect_data.py` | records the agent driving |
| `src/analyze.py` | trees, baselines, fidelity measures, ablations |
| `src/make_figures.py` | figures |

## Design choices

- **Vehicle-list observation, not images.** It is small enough to train on a
  laptop, and the tree's rules are stated in positions and speeds.
- **Greedy agent during recording.** The agent is deterministic, so
  "agreement with the agent" has one clear meaning.
- **Train/test split by episode.** Neighbouring steps are near-copies; splitting
  steps at random would leak test data into training.
- **Event rule instead of hand-picked events.** A step is critical when
  time-to-collision with the car ahead is under 3 s; an event is an unbroken
  run of critical steps plus one following step. The threshold is varied from
  2 s to 5 s as a sensitivity check.
- **Baselines.** Most-common-action rule (floor), plain decision tree, and a
  tree weighted by the spread of the agent's Q-values (the weighting idea of
  VIPER, Bastani et al. 2018, without its DAgger loop).
- **Ablations.** Tree depth, time-to-collision threshold, traffic density.
- **Variability.** Three independently trained agents; mean and standard
  deviation are reported.

## Limitations

- The tree is tested on states the agent visited. It does not drive the car
  itself, so closed-loop behaviour of the tree is not measured.
- The agent is trained at one traffic density and observed at three.
- `highway-fast-v0` is a simplified simulator; results may not transfer to
  real traffic.

## Credits

- highway-env: E. Leurent, "An Environment for Autonomous Driving
  Decision-Making", 2018. DQN hyperparameters follow its documentation example.
- Stable-Baselines3: A. Raffin et al., JMLR 2021.
- scikit-learn decision trees.
