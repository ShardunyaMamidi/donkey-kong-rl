import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from buffers.prioritized_replay import PrioritizedReplayBuffer, SumTree  # noqa: E402
from buffers.replay_buffer import ReplayBuffer  # noqa: E402
from buffers.rollout_buffer import compute_gae  # noqa: E402
from networks.q_network import DuelingQNetwork, QNetwork  # noqa: E402
from networks.actor_critic import ActorCritic  # noqa: E402


def _stack_stream(n, shape=(4, 84, 84), seed=0):
    # a fake FrameStack stream: obs[t+1] = obs[t][1:] + new frame
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, size=(n + shape[0], *shape[1:]), dtype=np.uint8)
    return [frames[t:t + shape[0]] for t in range(n + 1)]


def test_replay_reconstructs_next_state():
    obs = _stack_stream(50)
    buf = ReplayBuffer(20, (4, 84, 84), np.random.default_rng(0))
    for t in range(50):
        buf.push(obs[t], t % 18, 1.0, obs[t + 1], t % 7 == 0)
    assert len(buf) == 20
    batch = buf.sample(64)
    for i, idx in enumerate(batch["indices"]):
        t = int(np.where([np.array_equal(batch["states"][i], o) for o in obs])[0][0])
        np.testing.assert_array_equal(batch["next_states"][i], obs[t + 1])
        assert batch["actions"][i] == t % 18
        assert batch["dones"][i] == float(t % 7 == 0)
    assert np.all(batch["weights"] == 1.0)


def test_replay_rejects_inconsistent_next_state():
    buf = ReplayBuffer(5, (4, 84, 84), np.random.default_rng(0))
    a, b = _stack_stream(1, seed=1)[0], _stack_stream(1, seed=2)[0]
    with pytest.raises(ValueError):
        buf.push(a, 0, 0.0, b, False)


def test_sum_tree_total_and_proportional_sampling():
    tree = SumTree(5)  # rounded up to 8 leaves internally
    priorities = np.array([1.0, 2.0, 3.0, 4.0, 0.0])
    tree.update(np.arange(5), priorities)
    assert tree.total == pytest.approx(10.0)
    values = np.random.default_rng(0).uniform(0, tree.total, size=200_000)
    idx = tree.find(values)
    freq = np.bincount(idx, minlength=8)[:5] / len(idx)
    np.testing.assert_allclose(freq, priorities / priorities.sum(), atol=0.01)
    tree.update(1, 0.0)
    assert tree.total == pytest.approx(8.0)


def test_per_weights_and_priority_updates():
    obs = _stack_stream(10)
    buf = PrioritizedReplayBuffer(10, (4, 84, 84), np.random.default_rng(0), alpha=1.0)
    for t in range(10):
        buf.push(obs[t], 0, 0.0, obs[t + 1], False)
    # all new transitions share the max priority -> uniform, weights all 1
    batch = buf.sample(8, beta=1.0)
    np.testing.assert_allclose(batch["weights"], 1.0)
    # make transition 3 dominate; it should be sampled most and get the
    # smallest importance weight
    buf.update_priorities(np.arange(10), np.where(np.arange(10) == 3, 100.0, 1.0))
    batch = buf.sample(32, beta=1.0)
    assert np.mean(batch["indices"] == 3) > 0.8
    assert batch["weights"][batch["indices"] == 3].max() < 1.0
    assert batch["weights"].max() == pytest.approx(1.0)


def _naive_gae(rewards, values, term, trunc, boot, gamma, lam):
    n = len(rewards)
    adv = np.zeros(n)
    for t in range(n):
        total, discount = 0.0, 1.0
        for k in range(t, n):
            if term[k]:
                nv = 0.0
            elif trunc[k] or k == n - 1:
                nv = boot[k]
            else:
                nv = values[k + 1]
            delta = rewards[k] + gamma * nv - values[k]
            total += discount * delta
            if term[k] or trunc[k]:
                break
            discount *= gamma * lam
        adv[t] = total
    return adv


def test_gae_matches_naive_sum_across_episode_boundaries():
    rng = np.random.default_rng(0)
    n = 40
    rewards = rng.normal(size=n).astype(np.float32)
    values = rng.normal(size=n).astype(np.float32)
    term = np.zeros(n, dtype=np.float32)
    trunc = np.zeros(n, dtype=np.float32)
    term[[7, 25]] = 1
    trunc[15] = 1
    boot = np.zeros(n, dtype=np.float32)
    boot[[15, n - 1]] = rng.normal(size=2)
    adv, ret = compute_gae(rewards, values, term, trunc, boot, 0.99, 0.95)
    np.testing.assert_allclose(adv, _naive_gae(rewards, values, term, trunc, boot, 0.99, 0.95),
                               rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(ret, adv + values, rtol=1e-6)


def test_network_output_shapes_and_dueling_identity():
    x = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    assert QNetwork(18)(x).shape == (3, 18)
    dueling = DuelingQNetwork(18)
    q = dueling(x)
    assert q.shape == (3, 18)
    # mean over actions of Q equals V for the mean-subtracted dueling head
    v = dueling.value(dueling.encoder(x)).squeeze(1)
    torch.testing.assert_close(q.mean(dim=1), v)
    logits, value = ActorCritic(18)(x)
    assert logits.shape == (3, 18) and value.shape == (3,)
