# donkey-kong-rl

Deep reinforcement learning agents for Atari Donkey Kong (`ALE/DonkeyKong-v5`,
Gymnasium + ALE), in PyTorch: DQN and its Double / Dueling / Prioritized-replay
variants, PPO, and a random baseline, all on one shared training loop.

## Setup

```bash
uv sync
```

## Usage

Run the tests and a quick smoke run of every algorithm:

```bash
uv run pytest -q tests
```

```bash
uv run trainer.py
```

Train one agent (a real, long run):

```bash
uv run main.py --variant double_dqn --seed 1 --total-steps 500000
```

Run the comparison sweep (variants x seeds, in parallel, resumable):

```bash
uv run experiments.py --out runs/main --total-steps 200000 --seeds 1 2 3 --workers 4
```

Make the figures and tables from it:

```bash
uv run plot_results.py --runs runs/main --out results
```

```bash
uv run visualize.py actions --runs runs/main --out results/figures
```

Watch a trained agent:

```bash
uv run play.py --checkpoint runs/main/dqn/seed_1/checkpoints/dqn_final.pt
```

Variants (`factory.VARIANTS`): `random`, `dqn`, `double_dqn`, `dueling_dqn`,
`per_dqn`, `combined_dqn` (double + dueling + PER), `ppo`.
