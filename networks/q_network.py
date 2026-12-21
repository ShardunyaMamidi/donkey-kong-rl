import torch.nn as nn

from networks.encoder import NatureCNN


# shared CNN encoder + fully-connected head outputting one Q-value per action
class QNetwork(nn.Module):
    def __init__(self, num_actions, num_frames=4):
        super().__init__()
        self.encoder = NatureCNN(num_frames)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_features, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )
        # the output is converted to 18 actions each with their Q-value

    def forward(self, x):
        return self.head(self.encoder(x))


# Dueling architecture (Wang et al. 2016): the same encoder feeds two streams,
# a scalar state value V(s) and per-action advantages A(s, a), recombined as
#   Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a')
# Subtracting the mean makes the V/A split identifiable. Lets the network learn
# how good a state is without having to learn the effect of every action there.
class DuelingQNetwork(nn.Module):
    def __init__(self, num_actions, num_frames=4):
        super().__init__()
        self.encoder = NatureCNN(num_frames)
        features = self.encoder.out_features
        self.value = nn.Sequential(nn.Linear(features, 512), nn.ReLU(), nn.Linear(512, 1))
        self.advantage = nn.Sequential(
            nn.Linear(features, 512), nn.ReLU(), nn.Linear(512, num_actions)
        )

    def forward(self, x):
        features = self.encoder(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
