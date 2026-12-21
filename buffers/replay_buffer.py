import numpy as np


# Experience replay for off-policy agents (DQN).
#
# Storage is preallocated numpy (uint8 frames) in a ring buffer. Because
# FrameStack shifts its window by exactly one frame per step, next_state is
# always state[1:] + one new frame, so each transition stores the full state
# stack plus only the newest frame of next_state (5 frames instead of 8,
# ~37% less memory). push() checks that invariant so a future wrapper change
# can't silently corrupt the buffer.
#
# sample() returns a dict of numpy arrays (framework-agnostic); the agent
# converts them to tensors. "weights" are all ones here and only differ in
# PrioritizedReplayBuffer, so the agent's loss code is the same for both.
class ReplayBuffer:
    def __init__(self, capacity, obs_shape, rng):
        self.capacity = capacity
        self.rng = rng
        self.states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_frames = np.zeros((capacity, *obs_shape[1:]), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        # done = "no bootstrapping from next_state" (true termination only)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        if not np.array_equal(state[1:], next_state[:-1]):
            raise ValueError("next_state is not state shifted by one frame")
        idx = self.pos
        self.states[idx] = state
        self.next_frames[idx] = next_state[-1]
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return idx

    def _gather(self, idx):
        states = self.states[idx]
        next_states = np.concatenate(
            [states[:, 1:], self.next_frames[idx][:, None]], axis=1
        )
        return {
            "states": states,
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": next_states,
            "dones": self.dones[idx],
            "indices": idx,
        }

    # uniform sampling with replacement
    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        batch = self._gather(idx)
        batch["weights"] = np.ones(batch_size, dtype=np.float32)
        return batch

    def __len__(self):
        return self.size
