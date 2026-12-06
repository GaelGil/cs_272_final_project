"""Image-based random-shooting planner."""

from types import SimpleNamespace

import torch

from mpc.planner import DynamicsAdapter, TerminalMPC


class Planner:
    """random shooting mpc over the world model latent states."""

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
    def predict(self, frames, intents=None):
        """return one driving action for uint8 frames shaped

        the previous frame no arrow but the current frame contains the
        requested arrow if any.
        call again after each environment step.
        """
        self.mpc.device = next(self.model.parameters()).device
        frames = torch.as_tensor(frames, device=self.mpc.device)
        if frames.shape != (2, 84, 84, 3):
            raise ValueError("expected two RGB frames with shape (2, 84, 84, 3)")
        training = self.model.training
        self.model.eval()
        # restore the model mode after planning
        try:
            if intents is not None:
                intents = torch.as_tensor(intents, device=self.mpc.device).unsqueeze(0)
            latent = self.model.encode(frames.unsqueeze(0), intents)
            action, _, _, _ = self.mpc.acting_step(latent, {}, None)
            return int(action.item())
        finally:
            self.model.train(training)
