from dataclasses import fields

from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.random_agent import RandomAgent


# algorithm name -> agent class; adding an algorithm means implementing
# BaseAgent and adding one entry here
AGENTS = {
    DQNAgent.name: DQNAgent,
    PPOAgent.name: PPOAgent,
    RandomAgent.name: RandomAgent,
}

# named experiment presets: variant name -> (algo, config overrides).
# DQN variants are config flags on DQNConfig, so they compose freely.
VARIANTS = {
    "random": ("random", {}),
    "dqn": ("dqn", {}),
    "double_dqn": ("dqn", {"double": True}),
    "dueling_dqn": ("dqn", {"dueling": True}),
    "per_dqn": ("dqn", {"prioritized": True}),
    "combined_dqn": ("dqn", {"double": True, "dueling": True, "prioritized": True}),
    "ppo": ("ppo", {}),
}


def get_agent_cls(algo):
    if algo not in AGENTS:
        raise ValueError(f"unknown algo {algo!r}, choose from {sorted(AGENTS)}")
    return AGENTS[algo]


# builds the algorithm's config class; unspecified fields keep their defaults
def make_config(algo, **overrides):
    return get_agent_cls(algo).config_cls(**overrides)


# rebuilds a config from a stored dict (e.g. a checkpoint), ignoring keys
# the current config class no longer has
def config_from_dict(algo, values):
    known = {f.name for f in fields(get_agent_cls(algo).config_cls)}
    return make_config(algo, **{k: v for k, v in values.items() if k in known})


def make_variant_config(variant, **overrides):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, choose from {sorted(VARIANTS)}")
    algo, preset = VARIANTS[variant]
    return algo, make_config(algo, **{**preset, **overrides})


def make_agent(algo, cfg, env, device):
    return get_agent_cls(algo)(cfg, env.observation_space, env.action_space, device)
