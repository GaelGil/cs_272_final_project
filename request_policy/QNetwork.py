"""q network for the request policy."""

import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F


class QNetwork(nn.Module):
    """small conv net that scores each request action."""

    def __init__(self, action_space: spaces.Discrete):
        """build the conv layers and the output head."""
        super().__init__()
        self.conv_1 = nn.Conv2d(6, 64, kernel_size=3, stride=2)
        self.layer_norm_1 = nn.LayerNorm(64, eps=0.001)
        self.conv_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.layer_norm_2 = nn.LayerNorm(64, eps=0.001)
        self.conv_3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.layer_norm_3 = nn.LayerNorm(64, eps=0.001)
        self.linear = nn.Linear(64, int(action_space.n))

    def forward(self, observation: torch.Tensor):
        """return one q value per request action."""
        # move channels last for layer norm, then back for the convs
        x = observation.float().movedim(-1, -3) / 255.0
        x = F.pad(x, (x.shape[-1] % 2, 1, x.shape[-2] % 2, 1))
        for conv, norm in (
            (self.conv_1, self.layer_norm_1),
            (self.conv_2, self.layer_norm_2),
            (self.conv_3, self.layer_norm_3),
        ):
            x = F.relu(norm(conv(x).movedim(-3, -1))).movedim(-1, -3)
        return self.linear(x.mean(dim=(-2, -1)))
