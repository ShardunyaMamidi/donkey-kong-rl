from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from agents.base import BaseAgent, StatsAccumulator
from buffers.rollout_buffer import RolloutBuffer, compute_gae
from config import BaseConfig
from networks.actor_critic import ActorCritic


# Proximal Policy Optimization with a clipped surrogate objective (Schulman et
# al. 2017), in the common Atari configuration, adapted to the shared
# single-environment trainer: the rollout is rollout_steps consecutive steps of
# one env (instead of e.g. 8 envs x 128 steps), so the per-update batch size
# matches the usual setup.
@dataclass(frozen=True, kw_only=True)
class PPOConfig(BaseConfig):
    learning_rate: float = 2.5e-4
    # linearly anneal the learning rate to 0 over total_steps
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    rollout_steps: int = 1024
    num_epochs: int = 4
    minibatch_size: int = 256
    clip_coef: float = 0.1
    clip_value_loss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    # evaluation policy: sample from the policy (False) or take its argmax
    eval_deterministic: bool = False


class PPOAgent(BaseAgent):
    name = "ppo"
    config_cls = PPOConfig

    def __init__(self, cfg, observation_space, action_space, device):
        super().__init__(cfg, observation_space, action_space, device)
        self.net = ActorCritic(action_space.n, num_frames=cfg.num_frames).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate, eps=1e-5)
        self.buffer = RolloutBuffer(cfg.rollout_steps, observation_space.shape)
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)

        self.env_steps = 0
        self.num_updates = 0
        self.total_updates = max(cfg.total_steps // cfg.rollout_steps, 1)
        # log-prob/value of the last training action, consumed by observe()
        self._cached = None
        self.stats = StatsAccumulator([
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
            "explained_variance",
        ])
        self._lr = cfg.learning_rate

    def _obs_tensor(self, obs):
        return torch.from_numpy(np.asarray(obs)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def _value(self, obs):
        _, value = self.net(self._obs_tensor(obs))
        return value.item()

    @torch.no_grad()
    def act(self, obs, explore=True):
        logits, value = self.net(self._obs_tensor(obs))
        if not explore and self.cfg.eval_deterministic:
            return int(logits.argmax(dim=1).item())
        # sample on CPU with our own generator so runs are reproducible
        probs = torch.softmax(logits, dim=1).cpu()
        action = torch.multinomial(probs, 1, generator=self.generator).item()
        if explore:
            log_prob = torch.log_softmax(logits, dim=1)[0, action].item()
            self._cached = (action, log_prob, value.item())
        return int(action)

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        cached_action, log_prob, value = self._cached
        assert cached_action == action, "observe() must follow act(explore=True)"
        i = self.buffer.add(obs, action, log_prob, value, reward, terminated, truncated)
        # bootstrap from next_obs where the trajectory is cut without a real
        # game over: time-limit truncation, or the end of this rollout
        if not terminated and (truncated or self.buffer.full):
            self.buffer.bootstrap_values[i] = self._value(next_obs)
        self.env_steps += 1

    def update(self):
        if not self.buffer.full:
            return
        cfg = self.cfg
        buf = self.buffer

        if cfg.anneal_lr:
            frac = 1.0 - self.num_updates / self.total_updates
            self._lr = cfg.learning_rate * max(frac, 0.0)
            for group in self.optimizer.param_groups:
                group["lr"] = self._lr

        advantages, returns = compute_gae(
            buf.rewards, buf.values, buf.terminated, buf.truncated,
            buf.bootstrap_values, cfg.gamma, cfg.gae_lambda,
        )

        obs = torch.from_numpy(buf.obs).to(self.device)
        actions = torch.from_numpy(buf.actions).to(self.device)
        old_log_probs = torch.from_numpy(buf.log_probs).to(self.device)
        old_values = torch.from_numpy(buf.values).to(self.device)
        advantages_t = torch.from_numpy(advantages).to(self.device)
        returns_t = torch.from_numpy(returns).to(self.device)

        n = buf.size
        for _ in range(cfg.num_epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, cfg.minibatch_size):
                mb = torch.from_numpy(order[start:start + cfg.minibatch_size]).to(self.device)
                logits, values = self.net(obs[mb])
                dist = Categorical(logits=logits)
                log_probs = dist.log_prob(actions[mb])
                entropy = dist.entropy().mean()

                log_ratio = log_probs - old_log_probs[mb]
                ratio = log_ratio.exp()
                mb_adv = advantages_t[mb]
                if cfg.normalize_advantages:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # clipped surrogate objective (maximised -> negate for loss)
                surrogate = torch.min(
                    ratio * mb_adv,
                    ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef) * mb_adv,
                )
                policy_loss = -surrogate.mean()

                if cfg.clip_value_loss:
                    clipped = old_values[mb] + (values - old_values[mb]).clamp(
                        -cfg.clip_coef, cfg.clip_coef
                    )
                    value_loss = 0.5 * torch.max(
                        (values - returns_t[mb]) ** 2, (clipped - returns_t[mb]) ** 2
                    ).mean()
                else:
                    value_loss = 0.5 * ((values - returns_t[mb]) ** 2).mean()

                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    # low-variance KL estimator (Schulman, "Approximating KL")
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1).abs() > cfg.clip_coef).float().mean().item()
                self.stats.add(
                    policy_loss=policy_loss.item(), value_loss=value_loss.item(),
                    entropy=entropy.item(), approx_kl=approx_kl, clip_frac=clip_frac,
                )

        # fraction of return variance the value function explains (1 = perfect)
        var_returns = np.var(returns)
        explained = (
            1 - np.var(returns - buf.values) / var_returns if var_returns > 0 else float("nan")
        )
        self.stats.add(explained_variance=explained)

        self.num_updates += 1
        buf.reset()

    def checkpoint_modules(self):
        return {"net": self.net}

    def log_stats(self):
        stats = {"learning_rate": self._lr}
        stats.update(self.stats.pop_means())
        return stats
