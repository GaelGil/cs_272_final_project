"""load either the image or structured kinematic mpc driver."""

from pathlib import Path

import torch

from mpc.kinematics.model import KinematicWorldModel
from mpc.kinematics.planner import KinematicPlanner
from mpc.image.planner import Planner
from mpc.image.world_model import WorldModel


def load_planner(
    checkpoint_path: Path,
    driver: str | None = None,
    horizon: int = 4,
    num_sequences: int = 256,
    risk_weight: float | None = None,
):
    """load a checkpoint and return its planner and driver settings."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    # old checkpoints used model_type instead of driver
    checkpoint_driver = config.get("driver", config.get("model_type", "image"))
    if checkpoint_driver == "mpc":
        checkpoint_driver = "image"
    if driver is None:
        driver = checkpoint_driver
    if driver != checkpoint_driver:
        raise ValueError(
            f"checkpoint is for driver={checkpoint_driver!r}, requested {driver!r}"
        )
    if risk_weight is None:
        # the structured driver uses a lower default risk
        risk_weight = 5.0 if driver == "kinematic" else 6.5

    if driver == "image":
        model = WorldModel(
            config["num_actions"],
            config["latent_dim"],
            config.get("intent_dim", 0),
        )
        model.load_state_dict(checkpoint["model"])
        model.eval()
        planner = Planner(
            model,
            horizon=horizon,
            num_sequences=num_sequences,
            risk_weight=risk_weight,
        )
    elif driver == "kinematic":
        model = KinematicWorldModel(
            config["num_actions"],
            config["state_dim"],
            config["intent_dim"],
            config.get("latent_dim", 128),
            config.get("intent_context_dim", 32),
        )
        model.load_state_dict(checkpoint["model"])
        model.eval()
        planner = KinematicPlanner(
            model,
            horizon=horizon,
            num_sequences=num_sequences,
            crash_pos_weight=config.get("crash_pos_weight", 20.0),
            risk_weight=risk_weight,
        )
    else:
        raise ValueError(f"unsupported driver type: {driver!r}")
    return planner, checkpoint, driver, risk_weight
