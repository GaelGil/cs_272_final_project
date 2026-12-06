"""mpc planner for the structured kinematic world model."""

from types import SimpleNamespace

import torch

from mpc.planner import DynamicsAdapter, TerminalMPC


class KinematicPlanner:
    """random shooting mpc over the structured kinematic model."""

    def __init__(
        self,
        model,
        horizon=4,
        num_sequences=256,
        crash_pos_weight=20.0,
        risk_weight=5.0,
    ):
        """build the mpc actor and set its risk weights."""
        if horizon < 1 or num_sequences < 1:
            raise ValueError("horizon and num_sequences must be positive")
        self.model = model
        # pytorchrl expects a small actor config
        actor = SimpleNamespace(
            action_type="discrete",
            action_dims=model.num_actions,
            n_planner=num_sequences,
            horizon=horizon,
            dynamics_model=DynamicsAdapter(model),
        )
        self.mpc = TerminalMPC(
            lr=1e-3,
            envs=None,
            actor=actor,
            device=next(model.parameters()).device,
            mb_epochs=1,
            start_steps=0,
            update_every=1,
            action_noise=False,
            max_grad_norm=1.0,
            mini_batch_size=32,
            num_test_episodes=1,
            test_every=1,
        )
        self.mpc.crash_pos_weight = crash_pos_weight
        self.mpc.risk_weight = risk_weight

    @torch.no_grad()
    def predict(self, state, intents=None):
        """return one driving action for a structured state."""
        self.mpc.device = next(self.model.parameters()).device
        state = torch.as_tensor(state, dtype=torch.float32, device=self.mpc.device)
        if state.ndim != 1 or state.shape[0] != self.model.state_dim:
            raise ValueError(
                f"expected state shape ({self.model.state_dim},), got {tuple(state.shape)}"
            )
        if intents is not None:
            intents = torch.as_tensor(
                intents, dtype=torch.float32, device=self.mpc.device
            )
        training = self.model.training
        self.model.eval()
        try:
            latent = self.model.encode(
                state.unsqueeze(0),
                None if intents is None else intents.reshape(1, -1),
            )
            action, _, _, _ = self.mpc.acting_step(latent, {}, None)
            return int(action.item())
        finally:
            self.model.train(training)
