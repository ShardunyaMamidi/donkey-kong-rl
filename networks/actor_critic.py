import numpy as np
import torch.nn as nn

from networks.encoder import NatureCNN


def _orthogonal_init(module, gain):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


# Actor-critic network for PPO: shared NatureCNN trunk + FC 512, then a policy
# head (logits over actions) and a value head (scalar V(s)). Orthogonal init
# with the gains used by common PPO Atari implementations: sqrt(2) for hidden
# layers, 0.01 for the policy (near-uniform initial policy), 1 for the value.
class ActorCritic(nn.Module):
    def __init__(self, num_actions, num_frames=4):
        super().__init__()
        self.encoder = NatureCNN(num_frames)
        self.body = nn.Sequential(nn.Linear(self.encoder.out_features, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

        self.encoder.apply(lambda m: _orthogonal_init(m, np.sqrt(2)))
        self.body.apply(lambda m: _orthogonal_init(m, np.sqrt(2)))
        _orthogonal_init(self.policy_head, 0.01)
        _orthogonal_init(self.value_head, 1.0)

    # returns (logits [B, A], value [B])
    def forward(self, x):
        hidden = self.body(self.encoder(x))
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)
