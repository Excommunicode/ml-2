# Lab 9 — Project 3: Autonomous Vehicle Control

Reinforcement learning for lane keeping, car following and collision avoidance on a three-lane road.

**Research question:** can an RL agent learn safe and efficient driving behaviour under different traffic
conditions?

## What is here

| Path | What it is |
|---|---|
| `src/project_av_control.py` | the whole project as cell-marked source (builds the notebook) |
| `notebooks/av_control.ipynb` | the executed notebook: environment, PPO, experiments, plots, discussion |
| `build_notebook.py` | builds the notebook from the source, `--execute` runs it |
| `dev_run.py` | runs the code cells of the source without building a notebook (development aid) |
| `reports/*.png` | every figure the notebook produces |
| `data/*.csv` | metrics tables (comparison, density sweep, grip sweep, reward ablation, training history) |
| `models/ppo_av.pt` | trained actor-critic weights (`state_dict`) |
| `models/ppo_av_norm.npz` | the observation-normalisation statistics that go with the weights |

## Reproduce

```bash
cd lab9
../.venv/bin/python build_notebook.py --execute     # build and run (~4 min on a laptop CPU)
```

or during development, without writing an `.ipynb`:

```bash
cd lab9/notebooks && ../../.venv/bin/python ../dev_run.py ../src/project_av_control.py
```

## What the project does

1. **Simulator.** Vectorised three-lane road, bicycle-model ego, IDM traffic recycled through a moving
   200 m window. Friction limits both braking and steering, so ice changes the problem rather than just
   the numbers.
2. **MDP.** 53-dimensional observation (ego state, lane one-hots, six nearest vehicles, per-lane gaps),
   two continuous actions (steering normalised to the grip limit, pedal), shaped reward on progress,
   lane keeping, comfort and two safety margins.
3. **Baselines.** IDM + Stanley + MOBIL, tuned on a grid before it is used as a comparison, plus a blind
   constant-speed lane keeper as the naive reference.
4. **Agent.** PPO written out by hand: GAE, clipped surrogate, tanh-squashed Gaussian policy with the
   log-Jacobian correction, observation normalisation, curriculum over density and friction.
5. **Evaluation.** Collision rate, TTC violations per km, efficiency, lane-keeping RMSE, lane changes and
   hard brakes, over 40 episodes per cell, identical seeds for every controller.
6. **Sensitivity.** Density sweep 4–36 veh/km/lane, dry/wet/ice, and three deliberately damaged reward
   functions.

## Compute

No GPU, no library beyond NumPy and PyTorch. The policy is a 128×128 MLP with 23 813 parameters; training
it took 250 PPO iterations (1.02 M environment steps) and 81 s on one CPU.

The notebook **loads the trained weights by default** (`TRAIN_FROM_SCRATCH = False`) and takes about a
minute end to end, almost all of it in evaluation. Set `TRAIN_FROM_SCRATCH = True` to re-run the training,
and `RUN_ABLATIONS = True` to re-train the three damaged-reward policies.

## Results

120 evaluation episodes per cell (three traffic draws of 40), dry road, PPO against the tuned controller:

| 8 / 18 / 30 veh/km/lane | PPO | IDM + Stanley | constant 15 m/s |
|---|---|---|---|
| collision rate | 5.0 / 32.5 / 10.0 % | 0 / 2.5 / 2.5 % | 0 / 0 / 2.5 % |
| efficiency (speed ÷ limit) | 0.65 / 0.71 / 0.66 | 0.84 / 0.74 / 0.66 | 0.56 / 0.56 / 0.56 |
| lane-keeping RMSE | 0.84 / 0.48 / 0.41 m | 0.16 / 0.41 / 0.62 m | 0.02 m |
| TTC violations per km | 0.17 / 1.67 / 0.44 | 0 / 0.03 / 0.09 | 0 |
| lane changes per episode | 0.6 / 0 / 0 | 0.75 / 2.63 / 4.83 | 0 |
| hard brakes per episode | 0 / 0 / 0 | 0.08 / 0.43 / 2.73 | 0.8 / 0.7 / 1.2 |

**The answer to the research question is "partly".** PPO learns lane keeping, speed regulation and car
following from scratch, holds its lane better than Stanley at high density, and matches the tuned
controller's efficiency from 16 veh/km/lane upward. It does not learn to brake hard: every collision is a
rear-end (`hit_dx ≈ +4.5 m`), there is not one hard braking event in 120 episodes, and it never changes
lanes to overtake. The notebook measures *why*: the reward shapes the lateral loop densely and the safety
constraint only in the tail.

| friction at 18 veh/km/lane | dry | wet | ice |
|---|---|---|---|
| PPO collision rate | 36.7 % | 35.0 % | 32.5 % |
| IDM + Stanley | 4.2 % | 8.3 % | 8.3 % |

Reward ablation (18 / 30 veh/km/lane, 40 episodes per cell): removing the lane term takes collisions from
45 / 22 % to 85 / 75 % and doubles lane RMSE — the reward, not the architecture, decides what is learned.

Full numbers and figures: `data/*.csv`, `reports/p3_*.png`, and §4–§6 of the notebook.
