# DQN for DonkeyKong - Roadmap

Porting the tabular Q-learning approach (`frozen_lake_practice.py`) to a DQN for
`ALE/DonkeyKong-v5`. Raw observations are images, so a Q-table won't work —
this tracks the steps to move from table lookups to a neural network.

## Steps

- [x] **1. Preprocessing pipeline** - grayscale, resize/downsample (e.g. 84x84),
      normalize pixel values, stack last N frames (e.g. 4) for motion info
- [x] **2. Environment wrappers** - frame-skipping w/ max-pooling over last 2
      frames, reward clipping (-1/0/1), optional episodic-life handling
      (check `AtariPreprocessing` / frame-stack wrappers in gymnasium/ale-py)
- [x] **3. Replace Q-table with a neural network (CNN)** - takes stacked frames
      as input, outputs one Q-value per action (replaces `self.qtable`)
- [x] **4. Rework `choose_action`** - forward pass through network instead of
      `q_table[state, :]`; keep epsilon-greedy logic
- [x] **5. Add a replay buffer (experience replay)** - store
      `(state, action, reward, next_state, done)` transitions, train on random
      mini-batches instead of updating every step
- [x] **6. Add a target network** - slowly-updated copy of the network used to
      compute target Q-values, for training stability
- [x] **7. Define loss + optimizer** - MSE/Huber loss between predicted and
      target Q, backprop via Adam (replaces the tabular update rule)
- [x] **8. Restructure training loop** - reset -> act -> step -> push to buffer
      -> periodically sample batch + gradient step -> periodically sync target
      network
- [x] **9. Epsilon decay schedule** - decay from ~1.0 to ~0.01-0.1 over
      training instead of a fixed epsilon
- [x] **10. New hyperparameters** - replay buffer size, batch size, target
      network update frequency, learning rate (~1e-4), frame-stack size,
      buffer warm-up period
- [x] **11. Pick deep learning framework** - PyTorch or TensorFlow (numpy
      alone can't do backprop through a CNN)
- [x] **12. Rework plotting/postprocessing** - trainer logs train/eval CSVs
      per run; `plot_results.py` makes learning curves, final-performance,
      diagnostics and throughput figures + results tables; `visualize.py`
      makes preprocessing, gameplay strip/video and action-distribution figures

## Multi-algorithm restructure

- [x] **13. Factory architecture** - `BaseAgent` interface + `factory.py`
      registry + shared `trainer.py` loop; per-algorithm config dataclasses;
      shared `NatureCNN` encoder; DQN ported onto it with no behavior change
- [x] **14. DQN variants as `DQNConfig` flags** - `double`, `dueling`,
      `prioritized` (proportional PER with a sum tree); presets in
      `factory.VARIANTS`
- [x] **15. PPO** - `PPOAgent(BaseAgent)`, actor-critic head on `NatureCNN`,
      rollout buffer + GAE; single env (rollout of 1024 consecutive steps)
      to fit the shared trainer, no vectorized envs yet

## Experiments / report

- [x] **16. Experiment runner** - `experiments.py` runs variant x seed grids
      in parallel, resumable; random-policy baseline included
- [x] **17. Main comparison sweep** - 7 variants x 3 seeds x 200k agent steps
      (800k frames), CPU, `runs/main` -> `results/` (~15 CPU-hours). Result:
      no agent beats random play; PPO = random (160 vs 158), all DQN variants
      significantly below random (47-76); greedy DQN policies collapse onto a
      few actions as epsilon decays. Differences between DQN variants are not
      significant.
- [x] **18. Report** - `report/main.tex` -> `report/main.pdf` (~10 pages of
      main text + references + per-run appendix), built with `latexmk -pdf`

## Ideas not done yet

- vectorized envs for PPO; episodic-life termination; n-step returns /
  distributional heads (full Rainbow); longer (10M+ frame) GPU runs;
  hyperparameter sweeps

## Notes / Decisions

- Framework: PyTorch. Budget is measured in agent steps (1 step = 4 frames)
  so all algorithms get the same amount of interaction.
- Bug fixed while starting the experiments: `ALE/DonkeyKong-v5` already
  skips 4 frames internally, so with our `FrameSkip(4)` the agent acted only
  every 16 frames. `make_env` now passes `frameskip=1`.
- DQN now trains every 4 agent steps (`train_freq=4`, as in Nature DQN) and
  bootstraps through time-limit truncations (only `terminated` is "done").
