from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.intent import intent_message
from mpc.planner import Planner
from mpc.train import frame
from mpc.world_model import WorldModel
from request_policy.DQN import DQN


def run_episode(env, planner, requests, seed):
    torch.manual_seed(seed)
    env.reset(seed=seed)
    previous = current = frame(env)
    total = 0.0
    asked = 0
    while True:
        target = (
            {"none": 0, "closest": 1, "all": env.config["max_requestable_vehicles"]}[
                requests
            ]
            if isinstance(requests, str)
            else int(
                requests.predict(
                    np.stack((previous, current)), deterministic=True
                )[0]
            )
        )
        replies = env.request_intent(target)
        message = intent_message(replies, env.num_prox_cars)
        action = planner.predict(np.stack((previous, frame(env))), message)
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        asked += info["cars_asked"]
        if terminated or truncated:
            crashed = bool(info["crashed"])
            arrived = bool(env.has_arrived(env.vehicle))
            return (
                total,
                crashed,
                arrived,
                bool(truncated and not (crashed or arrived)),
                asked,
            )
        previous, current = current, frame(env)


def main():
    config = {
        "checkpoint": Path("runs/world_model/world_model.pt"),
        "request_checkpoint": Path("runs/request_policy/dqn.pt"),
        "seed": 2007,
        "episodes": 100,
        "horizon": 4,
    }
    if config["episodes"] < 1:
        raise ValueError("episodes must be positive")
    if not config["checkpoint"].is_file():
        raise FileNotFoundError(config["checkpoint"])
    if not config["request_checkpoint"].is_file():
        raise FileNotFoundError(config["request_checkpoint"])
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with current mpc.train"
        )
    start = checkpoint["seed"]
    end = start + checkpoint["collected_episodes"] - 1
    if config["seed"] <= end and config["seed"] + config["episodes"] - 1 >= start:
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")
    request_checkpoint = torch.load(
        config["request_checkpoint"], map_location="cpu", weights_only=True
    )
    torch.set_num_threads(1)
    model_config = checkpoint["config"]
    model = WorldModel(
        model_config["num_actions"],
        model_config["latent_dim"],
        model_config.get("intent_dim", 0),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    env = CustomEnv(
        config={
            **checkpoint["env_config"],
            "request_cost": request_checkpoint["config"]["request_cost"],
            "offscreen_rendering": True,
        },
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # Only decision frames are needed.
    try:
        if env.action_space["drive"].n != model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        dqn = DQN(env.action_space["request"], seed=config["seed"])
        if request_checkpoint["config"].get("frames") != 2:
            raise ValueError("request checkpoint must be retrained with two-frame observations")
        dqn.q_net.load_state_dict(request_checkpoint["model"])
        dqn.q_net.eval()
        planner = Planner(model, horizon=config["horizon"])
        print(
            f"seeds {config['seed']}-{config['seed'] + config['episodes'] - 1}, "
            f"cars={env.config['initial_vehicle_count']}, horizon={config['horizon']}, "
            f"request cost={env.config['request_cost']} per car"
        )
        for name, requests in (
            ("never ask", "none"),
            ("ask closest", "closest"),
            ("ask all", "all"),
            ("DQN", dqn),
        ):
            results = [
                run_episode(env, planner, requests, seed)
                for seed in range(config["seed"], config["seed"] + config["episodes"])
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{config['episodes']}, "
                f"arrivals={sum(row[2] for row in results)}/{config['episodes']}, "
                f"timeouts={sum(row[3] for row in results)}/{config['episodes']}, "
                f"cars asked per episode={np.mean([row[4] for row in results]):.1f}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
