import math

import torch
from torch import nn
from torch.nn import functional as F


def crash_prob(logits, pos_weight=20.0):
    return (logits - math.log(pos_weight)).sigmoid()


class WorldModel(nn.Module):
    def __init__(self, num_actions: int, latent_dim: int = 128):
        super().__init__()
        self.num_actions = int(num_actions)
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.01),
            nn.Flatten(),
            nn.Linear(64 * 11 * 11, latent_dim),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + num_actions, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + num_actions, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.done_head = nn.Linear(latent_dim + num_actions, 1)
        self.crash_head = nn.Linear(latent_dim + num_actions, 1)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 11 * 11),
            nn.ReLU(),
            nn.Unflatten(1, (64, 11, 11)),
            nn.Upsample(size=(21, 21), mode="nearest"),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(42, 42), mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(84, 84), mode="nearest"),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, frames):
        x = frames.float().permute(0, 1, 4, 2, 3).flatten(1, 2) / 255.0
        return self.encoder(x)

    def predict(self, latent, action):
        inputs = torch.cat(
            (latent, F.one_hot(action.long(), self.num_actions).float()), -1
        )
        return (
            self.dynamics(inputs),
            self.reward_head(inputs).squeeze(-1),
            self.done_head(inputs).squeeze(-1),
            self.crash_head(inputs).squeeze(-1),
        )

    def decode(self, latent):
        return self.decoder(latent).permute(0, 2, 3, 1)

    def forward(self, frames, action):
        latent, reward, _, _ = self.predict(self.encode(frames), action)
        return self.decode(latent), reward
