"""watch a saved world model drive using random shooting MPC."""

import argparse
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from env_config import train_config
from mpc.driver import load_planner
from mpc.intent import intent_message
from mpc.kinematic import extract_physical_state
from mpc.train import frame
from request_policy.DQN import DQN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=("image", "kinematic"), default="image")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--request-checkpoint", type=Path, default=Path("runs/request_policy/dqn.pt"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument(
        "--requests", choices=("random", "closest", "none", "dqn"), default="none"
    )
    args = parser.parse_args()
    config = {
        "checkpoint": args.checkpoint
        or {
            "image": Path("runs/world_model/world_model.pt"),
            "kinematic": Path("runs/world_model_kinematic/world_model.pt"),
        }[args.driver],
        "driver": args.driver,
        "request_checkpoint": args.request_checkpoint,
        "episodes": args.episodes,
        "seed": args.seed,
        "horizon": 4,
        "num_sequences": 256,
        "requests": args.requests,
    }

    if config["episodes"] < 1:
        raise ValueError("episodes must be positive")
    if not config["checkpoint"].is_file():
        raise FileNotFoundError(config["checkpoint"])

    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    planner, _, driver, risk_weight = load_planner(
        config["checkpoint"],
        driver=config["driver"],
        horizon=config["horizon"],
        num_sequences=config["num_sequences"],
    )
    if "env_config" not in checkpoint:
        print(
            "checkpoint has no saved environment config; using env_config.py",
            flush=True,
        )
    env = CustomEnv(
        config={
            **checkpoint.get("env_config", train_config),
            "offscreen_rendering": False,
        },
        render_mode="human",
    )
    try:
        if env.action_space["drive"].n != planner.model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        dqn = None
        if config["requests"] == "dqn":
            request_checkpoint = torch.load(
                config["request_checkpoint"], map_location="cpu", weights_only=True
            )
            request_driver = request_checkpoint["config"].get("driver", "image")
            if request_driver == "mpc":
                request_driver = "image"
            if request_driver != driver:
                raise ValueError(
                    f"request checkpoint is for driver={request_driver!r}, "
                    f"but planner is {driver!r}"
                )
            if request_checkpoint["config"].get("frames") != 2:
                raise ValueError("request checkpoint must use two-frame observations")
            dqn = DQN(env.action_space["request"], seed=config["seed"])
            dqn.q_net.load_state_dict(request_checkpoint["model"])
            dqn.q_net.eval()
        for episode in range(config["episodes"]):
            env.reset(seed=config["seed"] + episode)
            previous = current = frame(env)
            total_reward = 0.0
            steps = requests = 0
            while True:
                if dqn is not None:
                    target, _ = dqn.predict(
                        np.stack((previous, current)), deterministic=True
                    )
                else:
                    count = len(env._requestable_vehicles())
                    target = (
                        int(rng.integers(count + 1))
                        if config["requests"] == "random"
                        else int(config["requests"] == "closest" and count > 0)
                    )
                replies = env.request_intent(target)
                message = intent_message(replies, env.num_prox_cars)
                if driver == "image":
                    planner_state = np.stack((previous, frame(env)))
                else:
                    planner_state = extract_physical_state(env)
                action = planner.predict(planner_state, message)
                _, reward, terminated, truncated, info = env.step(action)
                following = frame(env)
                previous, current = current, following
                total_reward += reward
                steps += 1
                requests += info["cars_asked"]
                if (
                    terminated
                    or truncated
                    or env.viewer is None
                    or not env.viewer.enabled
                ):
                    break
            print(
                f"Episode {episode + 1}: reward={total_reward:.2f}, steps={steps}, requests={requests}, crashed={env.vehicle.crashed}",
                flush=True,
            )
            if env.viewer is None or not env.viewer.enabled:
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
