"""Compare MPC with always-faster driving on fresh environment seeds."""

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        parser.error(
            "checkpoint has no saved environment config; retrain with current mpc.train"
        )
    start = checkpoint["seed"]
    end = start + checkpoint["collected_episodes"] - 1
    if args.seed <= end and args.seed + args.episodes - 1 >= start:
        parser.error(f"evaluation seeds overlap collection seeds {start}-{end}")

    torch.set_num_threads(1)
    config = checkpoint["config"]
    model = WorldModel(config["num_actions"], config["latent_dim"])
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
            f"seeds {args.seed}-{args.seed + args.episodes - 1}, "
            f"cars={env.config['initial_vehicle_count']}, destination={env.config['destination']}"
        )
        for name, planner in (
            ("always faster", None),
            ("MPC horizon 1", Planner(model, horizon=1)),
            ("MPC horizon 3", Planner(model, horizon=3)),
        ):
            results = [
                run_episode(env, planner, seed)
                for seed in range(args.seed, args.seed + args.episodes)
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{args.episodes}, "
                f"arrivals={sum(row[2] for row in results)}/{args.episodes}, "
                f"timeouts={sum(row[3] for row in results)}/{args.episodes}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
