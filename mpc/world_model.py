"""image world model used by the mpc planner."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def crash_prob(logits, pos_weight=20.0):
    """turn crash logits into probabilities with a positive weight."""
    return (logits - math.log(pos_weight)).sigmoid()


class WorldModel(nn.Module):
    """encode frames, predict the next latent, and decode the next image."""

    def __init__(self, num_actions: int, latent_dim: int = 128, intent_dim: int = 0):
        """build the encoder, dynamics, heads, and decoder."""
        super().__init__()
        self.num_actions = int(num_actions)
        self.intent_dim = int(intent_dim)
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
        self.intent_encoder = (
            nn.Sequential(
                nn.Linear(self.intent_dim, 64),
                nn.ReLU(),
                nn.Linear(64, latent_dim),
            )
            if self.intent_dim
            else None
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

    def encode(self, frames, intents=None):
        """encode two frames and optional intents into one latent."""
        # stack the two frames on the channel axis
        x = frames.float().permute(0, 1, 4, 2, 3).flatten(1, 2) / 255.0
        latent = self.encoder(x)
        if self.intent_encoder is not None:
            if intents is None:
                intents = torch.zeros(
                    (len(frames), self.intent_dim), device=frames.device
                )
            intents = intents.float().flatten(1)
            if intents.shape[1] != self.intent_dim:
                raise ValueError(
                    f"expected intent dimension {self.intent_dim}, got {intents.shape[1]}"
                )
            latent = latent + self.intent_encoder(intents)
        return latent

    def predict(self, latent, action):
        """predict the next latent, reward, done logit, and crash logit."""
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
        """decode a latent into an rgb image."""
        return self.decoder(latent).permute(0, 2, 3, 1)

    def forward(self, frames, action, intents=None):
        """return the predicted next image and reward."""
        latent, reward, _, _ = self.predict(self.encode(frames, intents), action)
        return self.decode(latent), reward
