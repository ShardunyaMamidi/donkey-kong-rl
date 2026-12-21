from dataclasses import dataclass

import torch.nn as nn

from agents.base import BaseAgent
from config import BaseConfig


@dataclass(frozen=True, kw_only=True)
class RandomConfig(BaseConfig):
    pass


# Uniform-random policy: the reference baseline every learning agent should
# beat. Runs through the same trainer, so it gets the same logs and evaluation.
class RandomAgent(BaseAgent):
    name = "random"
    config_cls = RandomConfig

    def __init__(self, cfg, observation_space, action_space, device):
        super().__init__(cfg, observation_space, action_space, device)
        # an empty module so checkpointing works the same as for other agents
        self._dummy = nn.Module()

    def act(self, obs, explore=True):
        return int(self.action_space.sample())

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        pass

    def update(self):
        pass

    def checkpoint_modules(self):
        return {"dummy": self._dummy}
