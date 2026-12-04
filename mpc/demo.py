"""Watch a saved world model drive using random-shooting MPC."""

import argparse
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from env_config import train_config
from mpc.planner import Planner
from mpc.train import frame
from mpc.world_model import WorldModel
from request_policy.DQN import DQN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/wm_10car_crash3/world_model.pt")
    )
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    config = {
        "checkpoint": args.checkpoint,
        "request_checkpoint": Path("runs/request_policy/dqn.pt"),
        "episodes": args.episodes,
        "seed": args.seed,
        "horizon": 3,
        "num_sequences": 256,
        "requests": "none",  # random, closest, none, dqn
    }

    if not config["checkpoint"].is_file():
        parser.error(f"checkpoint not found: {config['checkpoint']}")

    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    ckpt_config = checkpoint["config"]
    if ckpt_config["image_size"] != 84 or ckpt_config["frames"] != 2:
        print("this demo expects two 84x84 frames")

    model = WorldModel(ckpt_config["num_actions"], ckpt_config["latent_dim"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if "env_config" not in checkpoint:
        print(
            "checkpoint has no saved environment config; using env_config.py",
            flush=True,
        )
    planner = Planner(
        model, horizon=config["horizon"], num_sequences=config["num_sequences"]
    )
    env = CustomEnv(
        config={
            **checkpoint.get("env_config", train_config),
            "offscreen_rendering": False,
        },
        render_mode="human",
    )
    try:
        if env.action_space["drive"].n != model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        dqn = None
        if config["requests"] == "dqn":
            request_checkpoint = torch.load(
                config["request_checkpoint"], map_location="cpu", weights_only=True
            )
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
                    target, _ = dqn.predict(current, deterministic=True)
                else:
                    count = len(env._requestable_vehicles())
                    target = (
                        int(rng.integers(count + 1))
                        if config["requests"] == "random"
                        else int(config["requests"] == "closest" and count > 0)
                    )
                env.request_intent(target)
                action = planner.predict(np.stack((previous, frame(env))))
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
