import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.base import BaseAgent, StatsAccumulator
from agents.exploration import EpsilonGreedy, linear_epsilon
from buffers.prioritized_replay import PrioritizedReplayBuffer
from buffers.replay_buffer import ReplayBuffer
from config import BaseConfig
from networks.q_network import DuelingQNetwork, QNetwork


# Modest values for a single-machine hobby run, not the original DQN paper's
# multi-million-frame scale. The three variant flags compose freely:
#   double      - Double DQN target (van Hasselt et al. 2016)
#   dueling     - dueling V/A head (Wang et al. 2016)
#   prioritized - proportional prioritized replay (Schaul et al. 2016)
@dataclass(frozen=True, kw_only=True)
class DQNConfig(BaseConfig):
    learning_rate: float = 1e-4
    adam_eps: float = 1.5e-4
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 100_000
    # epsilon used by the evaluation policy (act(explore=False)); a small
    # non-zero value as in Mnih et al. 2015 so a greedy policy can't get stuck
    eval_epsilon: float = 0.05
    batch_size: int = 32
    buffer_capacity: int = 50_000
    warmup_steps: int = 5_000
    # one gradient step every train_freq agent steps (Nature DQN uses 4)
    train_freq: int = 4
    # hard target copy every target_sync_steps *gradient* steps
    target_sync_steps: int = 1_000
    max_grad_norm: float = 10.0

    double: bool = False
    dueling: bool = False
    prioritized: bool = False
    per_alpha: float = 0.6
    # importance-sampling exponent, annealed linearly to 1 over total_steps
    per_beta_start: float = 0.4
    per_eps: float = 1e-6


# Copies the original network into a duplicate
def make_target_network(net):
    target_net = copy.deepcopy(net)
    target_net.eval()
    for param in target_net.parameters():
        param.requires_grad_(False)
    return target_net


class DQNAgent(BaseAgent):
    name = "dqn"
    config_cls = DQNConfig

    def __init__(self, cfg, observation_space, action_space, device):
        super().__init__(cfg, observation_space, action_space, device)
        net_cls = DuelingQNetwork if cfg.dueling else QNetwork
        self.net = net_cls(num_actions=action_space.n, num_frames=cfg.num_frames).to(device)
        self.target_net = make_target_network(self.net)

        rng = np.random.default_rng(cfg.seed)
        self.policy = EpsilonGreedy(epsilon=cfg.epsilon_start, rng=rng, device=device)
        buffer_rng = np.random.default_rng(cfg.seed + 1)
        if cfg.prioritized:
            self.buffer = PrioritizedReplayBuffer(
                cfg.buffer_capacity, observation_space.shape, buffer_rng,
                alpha=cfg.per_alpha, eps=cfg.per_eps,
            )
        else:
            self.buffer = ReplayBuffer(cfg.buffer_capacity, observation_space.shape, buffer_rng)

        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps
        )

        self.env_steps = 0
        self.train_steps = 0
        self.stats = StatsAccumulator(["loss", "q_mean", "td_abs"])

    @property
    def per_beta(self):
        fraction = min(self.env_steps / self.cfg.total_steps, 1.0)
        return self.cfg.per_beta_start + fraction * (1.0 - self.cfg.per_beta_start)

    def act(self, obs, explore=True):
        if not explore:
            # evaluation policy: near-greedy with a fixed small epsilon
            saved = self.policy.epsilon
            self.policy.epsilon = self.cfg.eval_epsilon
            action = self.policy.choose_action(self.action_space, obs, self.net)
            self.policy.epsilon = saved
            return action

        # epsilon value updated based on the no of steps
        self.policy.epsilon = linear_epsilon(
            self.env_steps, self.cfg.epsilon_start, self.cfg.epsilon_end,
            self.cfg.epsilon_decay_steps,
        )
        return self.policy.choose_action(self.action_space, obs, self.net)

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        # only a real termination stops bootstrapping; on a time-limit
        # truncation next_obs is a perfectly valid state to bootstrap from
        self.buffer.push(obs, action, reward, next_obs, terminated)
        self.env_steps += 1

    def update(self):
        # the purpose of warmup_steps is to fill the buffer with states inorder to start learning
        if len(self.buffer) < max(self.cfg.warmup_steps, self.cfg.batch_size):
            return
        if self.env_steps % self.cfg.train_freq != 0:
            return

        if self.cfg.prioritized:
            batch = self.buffer.sample(self.cfg.batch_size, beta=self.per_beta)
        else:
            batch = self.buffer.sample(self.cfg.batch_size)

        states = torch.from_numpy(batch["states"]).to(self.device)
        actions = torch.from_numpy(batch["actions"]).to(self.device)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device)
        next_states = torch.from_numpy(batch["next_states"]).to(self.device)
        dones = torch.from_numpy(batch["dones"]).to(self.device)
        weights = torch.from_numpy(batch["weights"]).to(self.device)

        # Q(s, a) for the actions actually taken
        predicted_q = self.net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_target = self.target_net(next_states)
            if self.cfg.double:
                # online net picks the action, target net evaluates it
                next_actions = self.net(next_states).argmax(dim=1, keepdim=True)
                next_q = next_q_target.gather(1, next_actions).squeeze(1)
            else:
                next_q = next_q_target.max(dim=1)[0]
            target_q = rewards + self.cfg.gamma * next_q * (1 - dones)

        # Huber loss per sample, weighted by the PER importance weights
        # (all ones for uniform replay, i.e. plain SmoothL1Loss)
        elementwise = F.smooth_l1_loss(predicted_q, target_q, reduction="none")
        loss = (weights * elementwise).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        td_errors = (target_q - predicted_q).detach()
        if self.cfg.prioritized:
            self.buffer.update_priorities(batch["indices"], td_errors.cpu().numpy())

        self.stats.add(
            loss=loss.item(), q_mean=predicted_q.mean().item(),
            td_abs=td_errors.abs().mean().item(),
        )

        self.train_steps += 1
        # for every target_sync_steps, we copy the weights of original into target
        if self.train_steps % self.cfg.target_sync_steps == 0:
            self.target_net.load_state_dict(self.net.state_dict())

    # target_net is rebuilt from net on load, so only net needs saving
    def checkpoint_modules(self):
        return {"net": self.net}

    def log_stats(self):
        stats = {"epsilon": self.policy.epsilon}
        stats.update(self.stats.pop_means())
        stats["per_beta"] = self.per_beta if self.cfg.prioritized else float("nan")
        return stats
