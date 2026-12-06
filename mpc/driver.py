"""Load either the image or structured kinematic MPC driver."""

from pathlib import Path

import torch

from mpc.kinematic_model import KinematicWorldModel
from mpc.kinematic_planner import KinematicPlanner
from mpc.planner import Planner
from mpc.world_model import WorldModel


def load_planner(
    checkpoint_path: Path,
    driver: str | None = None,
    horizon: int = 4,
    num_sequences: int = 256,
    risk_weight: float | None = None,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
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
