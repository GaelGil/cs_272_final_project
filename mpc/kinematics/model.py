"""mlp world model over structured kinematic observations."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class KinematicWorldModel(nn.Module):
    """predict structured kinematic states, rewards, and crash risk."""

    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        intent_dim: int,
        latent_dim: int = 128,
        intent_context_dim: int = 32,
    ):
        """build the state encoder, intent encoder, heads, and decoder."""
        super().__init__()
        if latent_dim <= intent_context_dim:
            raise ValueError("latent_dim must be larger than intent_context_dim")
        self.num_actions = int(num_actions)
        self.state_dim = int(state_dim)
        self.intent_dim = int(intent_dim)
        self.latent_dim = int(latent_dim)
        self.intent_context_dim = int(intent_context_dim)
        self.state_latent_dim = self.latent_dim - self.intent_context_dim

        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, self.state_latent_dim),
        )
        self.intent_encoder = nn.Sequential(
            nn.Linear(self.intent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, self.intent_context_dim),
        )
        transition_input = self.latent_dim + self.num_actions
        self.dynamics = nn.Sequential(
            nn.Linear(transition_input, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, self.state_latent_dim),
        )
        self.state_decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.state_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(transition_input, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.done_head = nn.Linear(transition_input, 1)
        self.crash_head = nn.Linear(transition_input, 1)

    def encode(self, state: torch.Tensor, intents: torch.Tensor | None = None):
        """encode a state and optional intents into one latent."""
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected state shape (batch, {self.state_dim}), got {tuple(state.shape)}"
            )
        if intents is None:
            intents = torch.zeros(
                (len(state), self.intent_dim), device=state.device, dtype=state.dtype
            )
        else:
            intents = intents.float().flatten(1)
        if intents.shape != (len(state), self.intent_dim):
            raise ValueError(
                f"expected intents shape {(len(state), self.intent_dim)}, got {tuple(intents.shape)}"
            )
        state_latent = self.state_encoder(state.float())
        context = self.intent_encoder(intents)
        return torch.cat((state_latent, context), dim=-1)

    def predict(self, latent: torch.Tensor, action: torch.Tensor):
        """predict the next latent, reward, done logit, and crash logit."""
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError("invalid kinematic latent shape")
        action = action.long().reshape(-1)
        action_one_hot = F.one_hot(action, self.num_actions).float()
        inputs = torch.cat((latent, action_one_hot), dim=-1)
        next_state_latent = self.dynamics(inputs)
        # keep the intent context fixed across the rollout
        context = latent[:, self.state_latent_dim :]
        next_latent = torch.cat((next_state_latent, context), dim=-1)
        return (
            next_latent,
            self.reward_head(inputs).squeeze(-1),
            self.done_head(inputs).squeeze(-1),
            self.crash_head(inputs).squeeze(-1),
        )

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """decode a latent into a structured state."""
        return self.state_decoder(latent)
