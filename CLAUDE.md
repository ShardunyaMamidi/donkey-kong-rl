# donkey-kong-rl

Started as a port of a tabular Q-learning agent (`frozen_lake_practice.py`,
FrozenLake) to a DQN that plays `ALE/DonkeyKong-v5`. Now a small
multi-algorithm framework: a `BaseAgent` interface + factory, with DQN (plus
Double / Dueling / PER flags), PPO and a random baseline, an experiment runner
and plotting for a research-style report.

The authoritative roadmap and step-by-step status lives in `todo.md` — check
it for what's done and what's next before assuming project state from memory.

## File layout

- `main.py` — one real, possibly long-running training run: `--variant`
  (preset from `factory.VARIANTS`, default `dqn`), `--seed`, `--total-steps`,
  `--run-dir` (default `runs/<variant>/seed_<seed>`), `--set key=value`
  for any config field. **Running it starts a real training job**, not a
  smoke test.
- `experiments.py` — runs a variant x seed grid in parallel worker processes
  (1 torch thread each), output `<out>/<variant>/seed_<n>/`; skips runs that
  already have `summary.json` (resumable). Defaults: all 7 variants, seeds
  1 2 3, 200k steps, eval every 10k.
- `plot_results.py` — `--runs runs/main --out results`: figures
  (`results/figures/*.png|pdf`) + `results_table.md|tex` + `stats.json`.
- `visualize.py` — qualitative figures: `preprocessing`, `rollout
  --checkpoint` (mp4 + frame strip), `actions` (action-distribution heatmap).
- `config.py` — `BaseConfig`, frozen `kw_only` dataclass of settings every
  algorithm shares: run length (`total_steps`, optional `total_episodes`),
  `seed`, env (`num_frames`, `frame_skip`, `sticky_action_prob`), outputs
  (`run_dir`, `checkpoint_every`), evaluation (`eval_every`,
  `eval_episodes`, `eval_max_steps`), `torch_threads`.
- `envs.py` — `make_env(cfg, render_mode=None)`, the one place the env +
  wrapper chain is built (used by training, evaluation, `play.py`,
  `visualize.py`).
- `wrappers.py` — all `gym.Wrapper` subclasses (preprocessing pipeline).
- `run_logger.py` — `RunLogger`: CSV rows + JSON files in a run dir.
- `networks/encoder.py` — `NatureCNN`, the shared conv trunk (outputs 3136
  features); every algorithm's network puts its own head on top of it.
- `networks/q_network.py` — `QNetwork` (FC Q head) and `DuelingQNetwork`.
- `networks/actor_critic.py` — `ActorCritic` (policy + value heads, PPO).
- `buffers/replay_buffer.py` — `ReplayBuffer` (uniform, numpy ring buffer).
- `buffers/prioritized_replay.py` — `SumTree` + `PrioritizedReplayBuffer`.
- `buffers/rollout_buffer.py` — `RolloutBuffer` + `compute_gae` (PPO).
- `agents/base.py` — `BaseAgent` ABC (the hook interface the trainer
  drives) + `StatsAccumulator`.
- `agents/dqn.py` — `DQNConfig(BaseConfig)` + `DQNAgent(BaseAgent)`.
- `agents/ppo.py` — `PPOConfig(BaseConfig)` + `PPOAgent(BaseAgent)`.
- `agents/random_agent.py` — `RandomAgent`, uniform-random baseline.
- `agents/exploration.py` — `EpsilonGreedy` and `linear_epsilon`.
- `factory.py` — `AGENTS` registry (name -> agent class), `VARIANTS`
  presets (name -> (algo, config overrides)), `make_config`,
  `make_variant_config`, `config_from_dict` (tolerates stale keys from old
  checkpoints), `make_agent`.
- `trainer.py` — the algorithm-agnostic loop `train(algo, cfg, variant)`:
  seeding, env stepping, episode logging, periodic evaluation, checkpoints,
  summary. Its own `__main__` block smoke-tests dqn / combined_dqn / ppo /
  random for 600 steps each (writes to `runs/smoke/`).
- `play.py` — loads a checkpoint, rebuilds the matching config/env/agent from
  the algo + config stored inside it, and runs `agent.act(obs,
  explore=False)` with `render_mode="human"`. CLI args: `--checkpoint`,
  `--episodes` (default 5).
- `tests/test_components.py` — pytest: replay reconstruction, sum tree, PER
  weights, GAE vs a naive reference, network shapes / dueling identity.
- `runs/` — experiment outputs. Per run: `config.json`, `train.csv` (one row
  per episode), `eval.csv` (one row per eval round), `eval_episodes.csv`,
  `summary.json`, `checkpoints/` (`{algo}_step_{n}.pt`, `{algo}_final.pt`).
  Checkpoints, `stdout.log` and `runs/smoke/` are gitignored; the small
  CSV/JSON logs are meant to be committed (the report's data).
- `results/` — generated figures and tables (committed).
- `frozen_lake_practice.py` — old tabular Q-learning reference implementation.
  Not part of the DonkeyKong pipeline; kept for comparison only.
- `todo.md` — roadmap and status.

## Environment

- `ALE/DonkeyKong-v5` via `gym.make(..., obs_type="grayscale", frameskip=1,
  repeat_action_probability=cfg.sticky_action_prob)` — grayscale conversion
  happens in ALE itself. **`frameskip=1` is essential**: v5 skips 4 frames
  internally by default, which on top of our `FrameSkip(4)` made the agent act
  every 16 frames (bug found and fixed; runs before the fix are not
  comparable). Sticky actions (0.25) stay on, so the game is stochastic.
- 18 actions; an episode ends at game over (`terminated`). Random play lasts
  ~600–900 agent steps and scores ~0–400 points.
- Hardware so far: CPU only (4 cores, no GPU). One DQN run trains at ~80–100
  agent steps/s on 1 thread; PPO ~200; random ~1700.
- Run scripts with `.venv/bin/python main.py` (or `uv run main.py`). Bare
  `python`/`python3` on PATH is not this project's interpreter and won't have
  `gymnasium`/`ale_py`/`cv2` installed.

## Preprocessing pipeline (`wrappers.py`) — decisions made so far

Wrapper chain order (each wraps the previous):

```
raw env -> FrameSkip -> ClipReward -> ResizeObservation -> FrameStack
```

- **`FrameSkip`** (`gym.Wrapper`, `skip=4`): repeats one action for `skip` raw
  emulator steps, sums reward across them, and returns the pixel-wise max of
  the last 2 raw frames (handles Atari's flickering-sprite rendering quirk).
  Breaks early on `terminated`/`truncated`.
- **`ClipReward`** (`gym.RewardWrapper`): `np.sign(reward)` -> -1/0/1. Placed
  directly after `FrameSkip` so it clips the already-summed skip-window
  reward, not each sub-frame's reward individually. Puts the unclipped reward
  in `info["raw_reward"]`; all logged/reported "scores" are raw game points.
- **`ResizeObservation`** (`gym.ObservationWrapper`): plain `cv2.resize` to
  84x84 with `INTER_AREA` (no cropping — revisit only if training struggles
  and the HUD/score region turns out to be noise worth removing).
- **`FrameStack`** (`gym.ObservationWrapper`, `num_frames=4`): keeps a
  `deque(maxlen=4)`; `reset()` is overridden explicitly to fill the deque with
  4 copies of the first frame (the default `ObservationWrapper.reset()` flow
  would only append one frame and not clear stale frames from a prior
  episode); `step()` uses the inherited `observation()` hook to append+stack.

Other decisions:
- **Normalization is deferred to batch/training time** — frames stay `uint8`
  all the way through preprocessing and (eventually) the replay buffer, to
  keep memory down. Division by 255 happens right before the network forward
  pass, not in `wrappers.py`.
- **Episodic-life handling is intentionally not implemented yet** — deferred
  until/unless training stability needs it (see `todo.md` step 2).

## Agent architecture (`agents/base.py`, `factory.py`, `trainer.py`)

- **`BaseAgent` (ABC)** is the contract between an algorithm and the shared
  trainer. Per env step the trainer calls `act(obs)` ->
  `observe(obs, action, reward, next_obs, terminated, truncated)` ->
  `update()`. Abstract: `act(obs, explore=True)`, `observe`, `update`,
  `checkpoint_modules()` (name -> `nn.Module` to save). Optional:
  `log_stats()` (dict logged per episode; must return the same keys every
  call, NaN when unavailable, because the CSV header is fixed by the first
  row). `act(explore=False)` is the agent's *evaluation policy*: DQN is
  epsilon-greedy with `eval_epsilon=0.05`, PPO samples from its policy.
- **Why hooks + one shared loop (not each algo owning its loop)**: env
  stepping, logging and checkpointing are identical across algorithms. The
  off-policy/on-policy difference is absorbed by `update()`: DQN takes a
  gradient step every call once warmed up; PPO is meant to cache log-prob/
  value in `act()`, append to a rollout in `observe()`, and no-op `update()`
  until the rollout is full.
- **`observe` receives `terminated` and `truncated` separately** so
  algorithms that need the distinction have it. Both DQN and PPO bootstrap
  through truncation: only `terminated` stops bootstrapping.
- **Factory (`factory.py`)**: explicit `AGENTS` dict, not a register
  decorator — adding an algorithm = implement `BaseAgent` + one import + one
  dict entry. Each agent class carries `name` and `config_cls` as
  `ClassVar`s, so `make_config(algo)` / `make_agent(algo, ...)` need only the
  name string.
- **Config: one frozen `kw_only` dataclass per algorithm**, subclassing
  `BaseConfig` (`DQNConfig` lives in `agents/dqn.py` next to its algorithm).
  Defaults *are* the real-training values; smoke tests/experiments override
  via `make_config(algo, field=value, ...)`. Replaced the old
  `Params(NamedTuple)` in `main.py` (NamedTuples can't be subclassed per
  algorithm), which also removed the old `main.py` <-> `train.py` circular
  import.
- **Algorithm variants are config flags on `DQNConfig`** (`double`,
  `dueling`, `prioritized`), not separate factory entries, so they compose
  freely. Named combinations live in `factory.VARIANTS`.
- **Run length is in agent steps (`total_steps`)**, not episodes, so every
  algorithm gets the same interaction budget.
- **Evaluation**: every `eval_every` steps on a separate env, `eval_episodes`
  episodes; episode k always resets with seed `seed + 10_000 + k`, so every
  eval round (and every variant with the same seed) sees the same starts.
- **Seeding**: `random`/numpy/torch seeded with `cfg.seed`; train env reset
  with it once; action spaces seeded. Runs are reproducible on CPU.
- **Checkpoint format**: `agent.checkpoint()` -> `{"algo", "config"
  (asdict), "modules": {name: state_dict}}`, saved with `torch.save`. Storing
  algo + config lets `play.py` rebuild the right agent from the file alone.
  Only weights needed for playback are saved (DQN/PPO: `net`, not
  `target_net`, optimizer or buffer) — enough to watch a trained agent, not to resume
  training exactly. Loads fine under `torch.load`'s default
  `weights_only=True` (plain dict/str/number/tensor content only).
- **Device: CUDA if available, else CPU**, chosen in `trainer.train()` /
  `play.py` and passed into the agent, which moves its own networks.

## Networks (`networks/`) — decisions made so far

- **Framework: PyTorch.** Chosen over TensorFlow for more idiomatic/eager
  debugging and closer alignment with common DQN reference implementations.
- **Split into shared encoder + per-algorithm head** so DQN and future PPO
  (actor-critic head) reuse the same conv trunk.
- **`NatureCNN` (`encoder.py`)** — the classic "Nature DQN" conv stack, sized
  for the `(4, 84, 84)` uint8 input `FrameStack` produces:
  - Conv1: 32 filters, 8x8, stride 4 -> Conv2: 64 filters, 4x4, stride 2 ->
    Conv3: 64 filters, 3x3, stride 1 (ReLU after each)
  - Flatten to `out_features = 64 * 7 * 7 = 3136` (hardcoded — verified via a
    dummy forward pass rather than computed dynamically).
- **`QNetwork` (`q_network.py`)** — `NatureCNN` -> FC 512 -> FC `num_actions`
  (18 for Donkey Kong), no output activation (raw Q-values).
- **Normalization lives inside `NatureCNN.forward()`** (`x.float() / 255.0`
  as the first op), not in `wrappers.py` or the replay buffer. Rationale:
  every network built on the encoder automatically gets correctly-scaled
  input, and callers hand it raw uint8 observations.

## DQN (`agents/dqn.py`, `agents/exploration.py`) — decisions made so far

- **`EpsilonGreedy`** — same exploration-vs-exploitation shape as the old
  tabular version (`frozen_lake_practice.py`), reworked for DQN:
  - Takes `rng` in the constructor (`np.random.default_rng(cfg.seed)`)
    instead of relying on a module-level global.
  - `greedy_action()`: adds a batch dim (`unsqueeze(0)`), runs the network
    inside `torch.no_grad()`, takes a plain `argmax` — no tie-breaking logic
    like the Q-table version, since exact ties are effectively impossible
    with continuous outputs. `choose_action()` uses it for the exploit
    branch. `DQNAgent.act(explore=False)` temporarily sets epsilon to
    `eval_epsilon` (0.05) and calls `choose_action()` (evaluation/playback).
  - Takes a required `device` and moves the observation tensor there.
- **Target network (`make_target_network`)** — `copy.deepcopy(net)`, sets
  `.eval()`, disables grad on all params; never trained directly, only
  synced. (deepcopy rather than re-constructing, so it works unchanged for
  future network variants like dueling.)
- **Target sync is a hard periodic copy**, gated on `train_steps` — a counter
  that only increments once a real gradient step has happened (i.e. after
  buffer warm-up), not on raw env steps. Verified correct (pre-refactor) via
  a one-off diagnostic script, deleted after confirming.
- **Loss: Huber (`F.smooth_l1_loss`, per sample, then IS-weighted mean)**, not MSE — more robust to outlier
  TD-errors, matches the original DQN paper. **Optimizer: Adam.**
- **`gamma=0.99`** — deliberately not the old FrozenLake `0.95`; Atari's
  longer reward horizons call for a higher discount factor.
- **Gradient step**: `predicted_q` via `net(states).gather(1, actions...)`;
  `target_q` via `rewards + gamma * target_net(next_states).max(...) *
  (1 - dones)` inside `torch.no_grad()`. Only `net`'s parameters are
  registered with the optimizer.
- **Epsilon decay: linear, per-step (not per-episode)** — `epsilon_start` ->
  `epsilon_end` over `epsilon_decay_steps` env steps (`DQNAgent.env_steps`),
  then held. Per-step since episode lengths vary.
- **Replay buffer (`buffers/replay_buffer.py`)**: preallocated numpy ring
  buffer. Stores the state stack + only the newest frame of next_state
  (FrameStack shifts by exactly one frame per step; `push()` verifies this),
  5 frames instead of 8 per transition. Uniform sampling with replacement via
  a seeded numpy rng. `sample()` returns a dict of numpy arrays incl.
  `weights` (all ones) and `indices`, so the loss code is shared with PER.
- **Training cadence**: one gradient step every `train_freq=4` agent steps
  after `warmup_steps`; gradient-norm clip 10; Adam eps 1.5e-4.
- **Double DQN**: online net picks argmax at next_state, target net evaluates.
- **Dueling**: `Q = V + A - mean(A)`, two 512-unit streams on the encoder.
- **PER**: proportional, `alpha=0.6`, priorities `|TD| + 1e-6`, new
  transitions at max priority, stratified sampling. `SumTree` rounds leaf
  count up to a power of two so sampling descends the tree for the whole
  batch with numpy. IS weights `(N P(i))^-beta` normalised by the *batch* max
  (not the global max as in the paper); beta annealed 0.4 -> 1 over
  `total_steps`. Loss = IS-weighted per-sample Huber.

## PPO (`agents/ppo.py`) — decisions made so far

- Clipped surrogate (clip 0.1), clipped value loss, entropy 0.01, vf 0.5,
  grad-norm 0.5, Adam lr 2.5e-4 (eps 1e-5) linearly annealed to 0, GAE
  (gamma 0.99, lambda 0.95), 4 epochs, minibatch 256, per-minibatch advantage
  normalisation, orthogonal init (CleanRL-style Atari settings).
- **Single env**: a rollout is `rollout_steps=1024` consecutive steps of one
  env (instead of 8 envs x 128) to fit the shared per-step trainer.
  `act()` caches (action, log-prob, value); `observe()` appends to the
  rollout and computes V(next_obs) where the trajectory is cut without a game
  over (truncation or end of rollout); `update()` no-ops until full.
- Action sampling uses its own seeded torch `Generator` for reproducibility.

## Hyperparameters (`DQNConfig` defaults) — decisions made so far

- **Values are deliberately modest**, not the original DQN paper's scale
  (millions of frames, 1M-transition buffer) — chosen for CPU/single-GPU
  hobby runs: `total_steps=500_000` (main.py default), `buffer_capacity=50_000`
  (~1.8 GB), `epsilon` 1.0 -> 0.05 over `100_000` steps, `warmup_steps=5_000`,
  `train_freq=4`, `target_sync_steps=1_000` gradient steps (= 4000 agent
  steps), `batch_size=32`, `learning_rate=1e-4`, `gamma=0.99`. A starting
  point, not tuned values.
- **Main sweep** (`experiments.py` defaults): 200k agent steps (800k frames)
  per run, 3 seeds, eval every 10k steps x 5 episodes, 4 parallel workers.
- **Known limitation (discussed, not yet acted on):** Donkey Kong is a
  historically hard game for vanilla DQN (sparse/delayed rewards, precise
  timing-dependent actions) — plain epsilon-greedy at this scale is unlikely
  to finish a level; differences between variants at 800k frames are small
  relative to seed noise, so report them with seed-level spread and tests.
