from __future__ import annotations

import argparse

import numpy as np
import torch

from mpc.agent import load_checkpoint

from .agent import build_query_dqn, greedy_query_action
from .query_env import IntentQueryEnv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mpc-checkpoint", default="runs/intent_mpc_label_random.pt")
    p.add_argument("--checkpoint", default="runs/intent_query_ddqn.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--query-cost", type=float, default=0.05)
    p.add_argument("--traffic", action="store_true")
    p.add_argument(
        "--scenario",
        default="default",
        help="default or comma-separated modifiers: traffic, fast, tailgate",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    env = IntentQueryEnv(
        mpc_checkpoint=args.mpc_checkpoint,
        seed=args.seed,
        traffic=args.traffic,
        query_cost=args.query_cost,
        device=args.device,
        scenario=args.scenario,
    )
    actor, _, _ = build_query_dqn(env.observation_space, env.action_space, device)
    load_checkpoint(actor, args.checkpoint, device)
    actor.eval()

    successes = crashes = timeouts = 0
    returns, lengths, requests = [], [], []
    for episode in range(args.episodes):
        obs = env.reset()
        total = 0.0
        steps = 0
        while True:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(
                0
            )
            done_t = torch.zeros((1, 1), dtype=torch.float32, device=device)
            action = greedy_query_action(actor, obs_t, done_t)
            obs, reward, done, info = env.step(action)
            total += reward
            steps += 1
            if done:
                break
        successes += int(bool(info.get("is_success", False)))
        crashes += int(bool(info.get("crashed", False)))
        timeouts += int(bool(info.get("timeout", False)))
        returns.append(total)
        lengths.append(steps)
        requests.append(info["episode_requests"])
        print(
            f"episode={episode + 1:3d} success={bool(info.get('is_success', False))} "
            f"crashed={bool(info.get('crashed', False))} return={total:8.2f} "
            f"steps={steps} requests={info['episode_requests']}"
        )

    print(
        f"success_rate={successes / args.episodes:.2f} "
        f"crash_rate={crashes / args.episodes:.2f} "
        f"timeout_rate={timeouts / args.episodes:.2f} "
        f"mean_return={np.mean(returns):.2f} mean_steps={np.mean(lengths):.1f} "
        f"mean_requests={np.mean(requests):.2f}"
    )
    env.close()


if __name__ == "__main__":
    main()
