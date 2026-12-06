"""evaluate the request policy against fixed request strategies."""

import argparse
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.driver import load_planner
from mpc.intent import intent_message
from mpc.kinematics.state import extract_physical_state
from mpc.image.observations import frame
from request_policy.DQN import DQN


def run_episode(env, planner, driver, requests, seed):
    """run one episode and return reward, crash, arrival, timeout, and asks."""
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
        if driver == "image":
            planner_state = np.stack((previous, frame(env)))
        else:
            planner_state = extract_physical_state(env)
        action = planner.predict(planner_state, message)
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        asked += info["cars_asked"]
        if terminated or truncated:
            crashed = bool(info["crashed"])
            arrived = bool(env.has_arrived(env.vehicle))
            # a timeout means the episode ended without a crash or arrival
            return (
                total,
                crashed,
                arrived,
                bool(truncated and not (crashed or arrived)),
                asked,
            )
        previous, current = current, frame(env)


def main():
    """load a request checkpoint and compare request strategies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=("image", "kinematic"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--request-checkpoint", type=Path, default=Path("runs/request_policy/dqn.pt"))
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--risk-weight", type=float)
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1:
        raise ValueError("episodes must be positive")
    if not args.request_checkpoint.is_file():
        raise FileNotFoundError(args.request_checkpoint)
    request_checkpoint = torch.load(
        args.request_checkpoint, map_location="cpu", weights_only=True
    )
    request_config = request_checkpoint["config"]
    driver = args.driver or request_config.get("driver", "image")
    if driver == "mpc":
        driver = "image"
    checkpoint_path = args.checkpoint or Path(
        request_config.get(
            "planner_checkpoint",
            "runs/world_model_kinematic/world_model.pt"
            if driver == "kinematic"
            else "runs/world_model_new/world_model.pt",
        )
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with mpc.image.train"
        )
    start = checkpoint.get("seed")
    end = (
        start + checkpoint["collected_episodes"] - 1
        if start is not None and "collected_episodes" in checkpoint
        else None
    )
    if (
        start is not None
        and end is not None
        and args.seed <= end
        and args.seed + args.episodes - 1 >= start
    ):
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")
    torch.set_num_threads(1)
    selected_risk_weight = (
        args.risk_weight
        if args.risk_weight is not None
        else request_config.get(
            "risk_weight", 5.0 if driver == "kinematic" else 6.5
        )
    )
    planner, _, loaded_driver, risk_weight = load_planner(
        checkpoint_path,
        driver=driver,
        horizon=args.horizon,
        risk_weight=selected_risk_weight,
    )
    driver = loaded_driver
    env = CustomEnv(
        config={
            **checkpoint["env_config"],
            "request_cost": request_config["request_cost"],
            "offscreen_rendering": True,
        },
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # only decision frames are needed
    try:
        if env.action_space["drive"].n != planner.model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        if request_config.get("frames") != 2:
            raise ValueError("request checkpoint must be retrained with two-frame observations")
        checkpoint_driver = request_config.get("driver", "image")
        if checkpoint_driver == "mpc":
            checkpoint_driver = "image"
        if checkpoint_driver != driver:
            raise ValueError(
                f"request checkpoint is for driver={checkpoint_driver!r}, "
                f"but planner is {driver!r}"
            )
        dqn = DQN(env.action_space["request"], seed=args.seed)
        dqn.q_net.load_state_dict(request_checkpoint["model"])
        dqn.q_net.eval()
        print(
            f"driver={driver}, risk={risk_weight}, "
            f"seeds {args.seed}-{args.seed + args.episodes - 1}, "
            f"cars={env.config['initial_vehicle_count']}, horizon={args.horizon}, "
            f"request cost={env.config['request_cost']} per car"
        )
        # compare the learned policy against simple request baselines
        for name, requests in (
            ("never ask", "none"),
            ("ask closest", "closest"),
            ("ask all", "all"),
            ("DQN", dqn),
        ):
            results = [
                run_episode(env, planner, driver, requests, seed)
                for seed in range(args.seed, args.seed + args.episodes)
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{args.episodes}, "
                f"arrivals={sum(row[2] for row in results)}/{args.episodes}, "
                f"timeouts={sum(row[3] for row in results)}/{args.episodes}, "
                f"cars asked per episode={np.mean([row[4] for row in results]):.1f}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
