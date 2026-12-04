import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from PIL import Image

from env.intersection import CustomEnv
from request_policy.DQN import DQN


def frame(env):
    return np.array(
        Image.fromarray(env.render()).resize((84, 84), Image.Resampling.BILINEAR)
    )


def idle(env):
    return 1


def collect(env, dqn, driver, timesteps, request_cost, seed):
    history = []
    step = 0
    episode = 0
    while step < timesteps:
        env.reset(seed=seed + episode)
        previous = frame(env)
        total = 0.0
        net_total = 0.0
        requests = 0
        while True:
            target, _ = dqn.predict(previous)
            env.request_intent(target)
            action = driver(env)
            _, reward, terminated, truncated, info = env.step(action)
            following = frame(env)
            net_reward = reward - request_cost * (target > 0)
            dqn.observe(previous, target, net_reward, following, terminated, truncated)
            total += reward
            net_total += net_reward
            requests += target > 0
            step += 1
            previous = following
            if terminated or truncated or step >= timesteps:
                break
        episode += 1
        history.append(
            {
                "episode": episode,
                "timestep": step,
                "reward": total,
                "net_reward": net_total,
                "requests": int(requests),
                "crashed": bool(info["crashed"]),
                "arrived": bool(env.has_arrived(env.vehicle)),
            }
        )
        if episode % 10 == 0:
            recent = history[-10:]
            print(
                f"Episode {episode} ({step}/{timesteps} steps): "
                f"net_reward = {np.mean([h['net_reward'] for h in recent]):.3f}, "
                f"requests = {np.mean([h['requests'] for h in recent]):.1f}, "
                f"crashed = {np.mean([h['crashed'] for h in recent]):.0%}, "
                f"epsilon = {dqn.exploration_rate:.2f}",
                flush=True,
            )
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--request-cost", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs/request_policy"))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    env = CustomEnv(
        config={
            "offscreen_rendering": True,
            "traffic_speed_mean": 8.0,
            "traffic_speed_std": 1.0,
            "traffic_speed_min": 2.0,
            "traffic_speed_max": 10.0,
            "draw_intentions": True,
            "scaling": 5.5,
            "initial_vehicle_count": 15,
            "intent_arrow_length": 12.0,
            "intent_destination_tilt": 0.2,
            "max_requestable_vehicles": 10,
            "intent_lookahead_seconds": 2.0,
            "request_cost": args.request_cost,
        },
        render_mode="rgb_array",
    )
    request_action_space = spaces.Discrete(env.config["max_requestable_vehicles"] + 1)
    dqn = DQN(
        request_action_space,
        learning_starts=500,
        target_update_interval=1000,
        total_timesteps=args.timesteps,
        exploration_fraction=0.3,
        seed=args.seed,
    )
    try:
        history = collect(env, dqn, idle, args.timesteps, args.request_cost, args.seed)
    finally:
        env.close()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": dqn.q_net.state_dict(),
            "config": {
                "num_action": int(request_action_space.n),
                "image_size": 84,
                "request_cost": args.request_cost,
                "driver": "idle",
            },
            "seed": args.seed,
        },
        args.output / "dqn.pt",
    )
    (args.output / "history.json").write_text(json.dumps(history, indent=2))
    print(f"saved {args.output / 'dqn.pt'}")


if __name__ == "__main__":
    main()
