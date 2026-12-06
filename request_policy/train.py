import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from PIL import Image

from env.intersection import CustomEnv
from env_config import train_config
from mpc.intent import intent_message
from mpc.planner import Planner
from mpc.world_model import WorldModel
from request_policy.DQN import DQN


def frame(env):
    return np.array(
        Image.fromarray(env.render()).resize((84, 84), Image.Resampling.BILINEAR)
    )


def collect(
    env,
    dqn,
    planner,
    timesteps,
    seed,
    output,
    checkpoint_config,
    extra_crash_penalty,
):
    history = []
    step = 0
    episode = 0
    best_metric = None
    best_episode = 0
    while step < timesteps:
        env.reset(seed=seed + episode)
        previous = current = frame(env)
        total = 0.0
        requests = 0
        while True:
            request_observation = np.stack((previous, current))
            target, _ = dqn.predict(request_observation)
            replies = env.request_intent(target)
            message = intent_message(replies, env.num_prox_cars)
            action = planner.predict(np.stack((previous, frame(env))), message)
            _, reward, terminated, truncated, info = env.step(action)
            following = frame(env)
            training_reward = reward - extra_crash_penalty * float(info["crashed"])
            dqn.observe(
                request_observation,
                target,
                training_reward,
                np.stack((current, following)),
                terminated,
                truncated,
            )
            total += reward
            requests += info["cars_asked"]
            step += 1
            previous, current = current, following
            if terminated or truncated or step >= timesteps:
                break
        episode += 1
        history.append(
            {
                "episode": episode,
                "timestep": step,
                "reward": total,
                "requests": int(requests),
                "crashed": bool(info["crashed"]),
                "arrived": bool(env.has_arrived(env.vehicle)),
            }
        )
        if episode % 10 == 0:
            recent = history[-10:]
            reward = float(np.mean([h["reward"] for h in recent]))
            crash_rate = float(np.mean([h["crashed"] for h in recent]))
            arrival_rate = float(np.mean([h["arrived"] for h in recent]))
            metric = (crash_rate, -arrival_rate, -reward)
            if best_metric is None or metric < best_metric:
                best_metric = metric
                best_episode = episode
                torch.save(
                    {
                        "model": dqn.q_net.state_dict(),
                        "config": checkpoint_config,
                        "seed": seed,
                        "episode": episode,
                        "metric": crash_rate,
                        "selection": {
                            "crash_rate": crash_rate,
                            "arrival_rate": arrival_rate,
                            "reward": reward,
                        },
                    },
                    output / "dqn.pt",
                )
            print(
                f"Episode {episode} ({step}/{timesteps} steps): "
                f"reward = {reward:.3f}, "
                f"requests = {np.mean([h['requests'] for h in recent]):.1f}, "
                f"crashed = {np.mean([h['crashed'] for h in recent]):.0%}, "
                f"epsilon = {dqn.exploration_rate:.2f}, "
                f"best crash rate = {best_metric[0]:.0%} (episode {best_episode})",
                flush=True,
            )
    if best_episode == 0:
        torch.save(
            {
                "model": dqn.q_net.state_dict(),
                "config": checkpoint_config,
                "seed": seed,
                "episode": episode,
                "metric": None,
            },
            output / "dqn.pt",
        )
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--request-cost", type=float, default=0.05)
    parser.add_argument("--extra-crash-penalty", type=float, default=0.0)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/world_model_new/world_model.pt")
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs/request_policy"))
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"world model checkpoint not found: {args.checkpoint}")
    if args.extra_crash_penalty < 0:
        parser.error("--extra-crash-penalty must be non-negative")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env_config = train_config | {"request_cost": args.request_cost}

    env = CustomEnv(
        config=env_config,
        render_mode="rgb_array",
    )
    request_action_space = spaces.Discrete(env.config["max_requestable_vehicles"] + 1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if env.action_space["drive"].n != config["num_actions"]:
        raise ValueError("checkpoint driving actions do not match the environment")
    model = WorldModel(
        config["num_actions"],
        config["latent_dim"],
        config.get("intent_dim", 0),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    planner = Planner(model, risk_weight=6.5)
    dqn = DQN(
        request_action_space,
        learning_starts=500,
        target_update_interval=1000,
        total_timesteps=args.timesteps,
        exploration_fraction=0.3,
        seed=args.seed,
    )
    checkpoint_config = {
        "num_action": int(request_action_space.n),
        "image_size": 84,
        "frames": 2,
        "request_cost": args.request_cost,
        "extra_crash_penalty": args.extra_crash_penalty,
        "driver": "mpc",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        history = collect(
            env,
            dqn,
            planner,
            args.timesteps,
            args.seed,
            args.output,
            checkpoint_config,
            args.extra_crash_penalty,
        )
    finally:
        env.close()

    (args.output / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved {args.output / 'dqn.pt'}")


if __name__ == "__main__":
    main()
