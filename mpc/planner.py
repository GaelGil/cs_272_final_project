"""random shooting mpc over the image world model."""

import math

import torch
from pytorchrl.agent.algorithms.model_based.mpc_rs import MPC_RS
from torch import nn


def crash_prob(logits, pos_weight=20.0):
    """Turn crash logits into probabilities with the positive-weight correction."""
    return (logits - math.log(pos_weight)).sigmoid()


class DynamicsAdapter(nn.Module):
    """match the pytorchrl column shaped actions and rewards."""

    unscale = None

    def __init__(self, model):
        """store the wrapped world model."""
        super().__init__()
        self.model = model

    def predict(self, latent, actions):
        """predict one step and keep the column shape pytorchrl expects."""
        latent, rewards, done_logits, crash_logits = self.model.predict(
            latent, actions.squeeze(-1)
        )
        return (
            latent,
            rewards.unsqueeze(-1),
            done_logits.unsqueeze(-1),
            crash_logits.unsqueeze(-1),
        )


class TerminalMPC(MPC_RS):
    """mpc that subtracts crash risk from the predicted return."""

    risk_weight = 5.0
    crash_pos_weight = 20.0

    @torch.no_grad()
    def compute_returns(self, states, actions, model):
        """score candidate action sequences with reward and crash risk."""
        returns = torch.zeros((len(states), 1), device=states.device)
        alive = torch.ones_like(returns)
        for t in range(self.actor.horizon):
            states, rewards, done_logits, crash_logits = model.predict(
                states, actions[:, t, :]
            )
            risk = crash_prob(crash_logits, self.crash_pos_weight)
            returns += alive * (rewards - self.risk_weight * risk)
            alive *= 1 - done_logits.sigmoid()
        return returns
