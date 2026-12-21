from dataclasses import dataclass


# settings every algorithm shares (run length, env preprocessing, evaluation,
# logging/checkpointing); each algorithm subclasses this with its own
# hyperparameters, e.g. DQNConfig in agents/dqn.py. kw_only lets subclasses add
# fields without default-order headaches.
#
# Run length is measured in *agent steps* (one agent step = frame_skip emulator
# frames), so different algorithms get an identical interaction budget.
@dataclass(frozen=True, kw_only=True)
class BaseConfig:
    total_steps: int = 500_000
    # optional extra cap on training episodes (None = only total_steps counts)
    total_episodes: int | None = None
    seed: int = 123

    # environment / preprocessing
    num_frames: int = 4
    frame_skip: int = 4
    # ALE v5 default (Machado et al. 2018): each raw frame repeats the previous
    # action with this probability, so the game is stochastic
    sticky_action_prob: float = 0.25

    # outputs: logs (train.csv / eval.csv / summary.json) and checkpoints
    run_dir: str = "runs/default"
    checkpoint_every: int = 100_000  # agent steps

    # periodic evaluation on a separate env, using the agent's evaluation policy
    eval_every: int = 25_000  # agent steps
    eval_episodes: int = 5
    eval_max_steps: int = 5_000  # cap on agent steps per evaluation episode

    # 0 = leave torch's default; experiments.py sets 1 per parallel worker
    torch_threads: int = 0
