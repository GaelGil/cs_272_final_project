"""train the dqn request policy against the mpc driver."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from PIL import Image

from env.intersection import CustomEnv
from env_config import train_config
from mpc.driver import load_planner
from mpc.intent import intent_message
from mpc.kinematic import extract_physical_state
from request_policy.DQN import DQN


def frame(env):
    """return the current env frame resized to 84 by 84."""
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
    driver,
):
    """collect episodes, train the dqn, and save the best checkpoint."""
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
        # the dqn sees the last two frames at each decision
        while True:
            request_observation = np.stack((previous, current))
            target, _ = dqn.predict(request_observation)
            replies = env.request_intent(target)
            message = intent_message(replies, env.num_prox_cars)
            if driver == "image":
                planner_state = np.stack((previous, frame(env)))
            else:
                planner_state = extract_physical_state(env)
            action = planner.predict(planner_state, message)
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
            # prefer fewer crashes, then more arrivals, then higher reward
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
        # save something if training ends before the first checkpoint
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
    """parse args, build the env and planner, then train the dqn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--request-cost", type=float, default=0.05)
    parser.add_argument("--extra-crash-penalty", type=float, default=0.0)
    parser.add_argument("--driver", choices=("image", "kinematic"), default="image")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--risk-weight", type=float, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    checkpoint_path = (
        args.checkpoint
        or {
            "image": Path("runs/world_model_new/world_model.pt"),
            "kinematic": Path("runs/world_model_kinematic/world_model.pt"),
        }[args.driver]
    )
    output = args.output or {
        "image": Path("runs/request_policy"),
        "kinematic": Path("runs/request_policy_kinematic"),
    }[args.driver]
    if not checkpoint_path.is_file():
        parser.error(f"world model checkpoint not found: {checkpoint_path}")
    if args.extra_crash_penalty < 0:
        parser.error("--extra-crash-penalty must be non-negative")
    torch.manual_seed(args.seed)
    # one thread is enough for this small loop
    torch.set_num_threads(1)
    env_config = train_config | {"request_cost": args.request_cost}

    env = CustomEnv(
        config=env_config,
        render_mode="rgb_array",
    )
    request_action_space = spaces.Discrete(env.config["max_requestable_vehicles"] + 1)
    planner, _, driver, risk_weight = load_planner(
        checkpoint_path,
        driver=args.driver,
        horizon=4,
        risk_weight=args.risk_weight,
    )
    if env.action_space["drive"].n != planner.model.num_actions:
        raise ValueError("checkpoint driving actions do not match the environment")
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
        "driver": driver,
        "planner_checkpoint": str(checkpoint_path),
        "horizon": 4,
        "risk_weight": risk_weight,
    }
    output.mkdir(parents=True, exist_ok=True)
    try:
        history = collect(
            env,
            dqn,
            planner,
            args.timesteps,
            args.seed,
            output,
            checkpoint_config,
            args.extra_crash_penalty,
            driver,
        )
    finally:
        env.close()

    (output / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved {output / 'dqn.pt'}")


if __name__ == "__main__":
    main()
