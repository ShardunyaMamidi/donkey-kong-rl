import numpy as np


# Fixed-length on-policy rollout storage for PPO (single environment).
#
# Besides the usual (obs, action, log-prob, value, reward) it keeps
# terminated and truncated separately, plus bootstrap_values: V(next_obs) for
# steps where the episode was *truncated* (time limit, not a real game over)
# and for the final step of the rollout. GAE then bootstraps from those values
# instead of treating the cut as a terminal state.
class RolloutBuffer:
    def __init__(self, size, obs_shape):
        self.size = size
        self.obs = np.zeros((size, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(size, dtype=np.int64)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.terminated = np.zeros(size, dtype=np.float32)
        self.truncated = np.zeros(size, dtype=np.float32)
        self.bootstrap_values = np.zeros(size, dtype=np.float32)
        self.pos = 0

    @property
    def full(self):
        return self.pos == self.size

    def add(self, obs, action, log_prob, value, reward, terminated, truncated):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.values[i] = value
        self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self.truncated[i] = float(truncated)
        self.bootstrap_values[i] = 0.0
        self.pos += 1
        return i

    def reset(self):
        self.pos = 0


# Generalised Advantage Estimation (Schulman et al. 2016) for one trajectory
# segment that may contain several episode boundaries.
#   next value  = 0                      if step t terminated
#               = bootstrap_values[t]    if truncated, or t is the last step
#               = values[t + 1]          otherwise
#   advantages do not propagate across an episode boundary (terminated or
#   truncated). Returns (advantages, returns = advantages + values).
def compute_gae(rewards, values, terminated, truncated, bootstrap_values, gamma, lam):
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        ended = terminated[t] or truncated[t]
        if terminated[t]:
            next_value = 0.0
        elif truncated[t] or t == n - 1:
            next_value = bootstrap_values[t]
        else:
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        if ended:
            last_gae = 0.0
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values
