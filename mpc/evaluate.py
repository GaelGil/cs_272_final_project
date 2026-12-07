from __future__ import annotations

import argparse

import numpy as np
import torch

from .agent import AgentConfig, build_runtime, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="runs/mpc_cem.pt")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--traffic", action="store_true")
    p.add_argument(
        "--intent-mode",
        choices=("none", "random", "all"),
        help="intent information: none (manual, no reveals), random, or all",
    )
    p.add_argument(
        "--intent",
        action="store_true",
        help="keep the manual intent observation without revealing anything",
    )
    p.add_argument(
        "--scenario",
        default="default",
        help="default or comma-separated modifiers: traffic, fast, tailgate",
    )
    p.add_argument("--query-cost", type=float, default=0.05)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    intent_mode = args.intent_mode
    if args.intent and intent_mode is None:
        intent_mode = "none"
    # here `none` maps to the manual intent env, which keeps the
    # 110-dim observation but reveals nothing.
    cfg = AgentConfig(
        seed=args.seed,
        traffic=args.traffic,
        intent_mode=("manual" if intent_mode == "none" else intent_mode or "none"),
        scenario=args.scenario,
    )
    envs, actor, algorithm, _ = build_runtime(cfg=cfg, device=device)
    load_checkpoint(actor, args.checkpoint, device)
    actor.eval()
    print(f"intent_mode={intent_mode or 'disabled'}")

    successes = 0
    crashes = 0
    returns = []
    lengths = []
    requests = []

    for episode in range(args.episodes):
        obs = envs.reset()
        done = torch.zeros((1, 1), dtype=torch.float32, device=device)
        rhs = torch.zeros((1, 1), dtype=torch.float32, device=device)
        total = 0.0
        steps = 0
        success = False
        crashed = False
        last_requests = 0

        while True:
            with torch.no_grad():
                _, action, rhs, _ = algorithm.acting_step(
                    obs, rhs, done, deterministic=True
                )
            obs, reward, done, infos = envs.step(action.detach().cpu().numpy())
            steps += 1
            info = infos[0] if infos else {}
            request_count = int(info.get("intent_requests", 0))
            total += float(reward.item()) - args.query_cost * (
                request_count - last_requests
            )
            last_requests = request_count
            success = success or bool(info.get("is_success", False))
            crashed = crashed or bool(info.get("crashed", False))
            if bool(done.item()):
                break

        successes += int(success)
        crashes += int(crashed)
        returns.append(total)
        lengths.append(steps)
        requests.append(last_requests)
        print(
            f"episode={episode + 1:3d} success={success} crashed={crashed} "
            f"return={total:8.2f} steps={steps} requests={last_requests}"
        )

    print(
        f"success_rate={successes / args.episodes:.2f} "
        f"crash_rate={crashes / args.episodes:.2f} "
        f"mean_return={np.mean(returns):.2f} "
        f"mean_steps={np.mean(lengths):.1f} "
        f"mean_requests={np.mean(requests):.2f}"
    )


if __name__ == "__main__":
    main()
