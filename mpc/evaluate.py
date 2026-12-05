"""Compare MPC with always-faster driving on fresh environment seeds."""

from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.planner import Planner
from mpc.train import frame
from mpc.world_model import WorldModel


def run_episode(env, planner, seed):
    torch.manual_seed(seed)
    env.reset(seed=seed)
    if planner is not None:
        previous = current = frame(env)
    total = 0.0
    while True:
        action = (
            env.action_type.actions_indexes["FASTER"]
            if planner is None
            else planner.predict(np.stack((previous, current)))
        )
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            crashed = bool(info["crashed"])
            arrived = bool(env.has_arrived(env.vehicle))
            return total, crashed, arrived, bool(truncated and not (crashed or arrived))
        if planner is not None:
            previous, current = current, frame(env)


def main():
    config = {
        "checkpoint": Path("runs/wm_10car_leaky1/world_model.pt"),
        "seed": 2007,
        "episodes": 100,
    }
    if config["episodes"] < 1:
        raise ValueError("episodes must be positive")
    if not config["checkpoint"].is_file():
        raise FileNotFoundError(config["checkpoint"])
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with current mpc.train"
        )
    start = checkpoint["seed"]
    end = start + checkpoint["collected_episodes"] - 1
    if config["seed"] <= end and config["seed"] + config["episodes"] - 1 >= start:
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")

    torch.set_num_threads(1)
    model_config = checkpoint["config"]
    model = WorldModel(model_config["num_actions"], model_config["latent_dim"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # Only decision frames are needed.
    try:
        if env.action_space["drive"].n != model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        print(
            f"seeds {config['seed']}-{config['seed'] + config['episodes'] - 1}, "
            f"cars={env.config['initial_vehicle_count']}, destination={env.config['destination']}"
        )
        for name, planner in (
            ("always faster", None),
            ("MPC horizon 1", Planner(model, horizon=1)),
            ("MPC horizon 3", Planner(model, horizon=3)),
        ):
            results = [
                run_episode(env, planner, seed)
                for seed in range(config["seed"], config["seed"] + config["episodes"])
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{config['episodes']}, "
                f"arrivals={sum(row[2] for row in results)}/{config['episodes']}, "
                f"timeouts={sum(row[3] for row in results)}/{config['episodes']}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
