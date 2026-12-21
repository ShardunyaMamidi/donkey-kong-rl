import numpy as np

from buffers.replay_buffer import ReplayBuffer


# Binary sum tree over leaf priorities, used for O(log n) proportional
# sampling. The leaf count is rounded up to a power of two so every leaf sits
# at the same depth, which lets sampling descend the tree for the whole batch
# at once with numpy instead of one Python loop per sample. Unused leaves keep
# priority 0 and are therefore never sampled.
class SumTree:
    def __init__(self, capacity):
        self.leaves = 1
        while self.leaves < capacity:
            self.leaves *= 2
        # 1-indexed heap layout: node i has children 2i and 2i+1, leaves live
        # in [leaves, 2 * leaves)
        self.tree = np.zeros(2 * self.leaves, dtype=np.float64)

    @property
    def total(self):
        return self.tree[1]

    def update(self, data_idx, priorities):
        data_idx = np.atleast_1d(data_idx)
        priorities = np.atleast_1d(priorities).astype(np.float64)
        # duplicates in one batch: keep the last write, like sequential updates
        for i, p in zip(data_idx, priorities):
            node = int(i) + self.leaves
            change = p - self.tree[node]
            while node >= 1:
                self.tree[node] += change
                node //= 2

    def get(self, data_idx):
        return self.tree[np.asarray(data_idx) + self.leaves]

    # for each value in [0, total), find the leaf whose cumulative-priority
    # interval contains it
    def find(self, values):
        values = np.asarray(values, dtype=np.float64).copy()
        node = np.ones(len(values), dtype=np.int64)
        while node[0] < self.leaves:
            left = 2 * node
            left_sum = self.tree[left]
            go_right = values >= left_sum
            values = np.where(go_right, values - left_sum, values)
            node = np.where(go_right, left + 1, left)
        return node - self.leaves


# Proportional prioritized experience replay (Schaul et al. 2016).
# P(i) = p_i^alpha / sum_k p_k^alpha, with p_i = |TD error| + eps; importance-
# sampling weights w_i = (N * P(i))^-beta, normalised by the batch maximum.
# New transitions get the current max priority so each is seen at least once.
class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, obs_shape, rng, alpha=0.6, eps=1e-6):
        super().__init__(capacity, obs_shape, rng)
        self.alpha = alpha
        self.eps = eps
        self.tree = SumTree(capacity)
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        idx = super().push(state, action, reward, next_state, done)
        self.tree.update(idx, self.max_priority**self.alpha)
        return idx

    # stratified: one sample from each of batch_size equal-mass segments
    def sample(self, batch_size, beta=0.4):
        total = self.tree.total
        segment = total / batch_size
        values = (np.arange(batch_size) + self.rng.uniform(size=batch_size)) * segment
        values = np.minimum(values, np.nextafter(total, 0))
        idx = self.tree.find(values)
        # guard against float round-off landing on an empty leaf
        idx = np.minimum(idx, self.size - 1)

        probs = self.tree.get(idx) / total
        weights = (self.size * probs) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        batch = self._gather(idx)
        batch["weights"] = weights
        return batch

    def update_priorities(self, idx, td_errors):
        priorities = np.abs(td_errors) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.tree.update(idx, priorities**self.alpha)
