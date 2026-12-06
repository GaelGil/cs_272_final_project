"""compare structured mpc action rankings with short real rollouts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.driver import load_planner
from mpc.intent import intent_message
from mpc.kinematics.state import extract_physical_state
from mpc.world_model import crash_prob


def collect_states(env, seeds, limit, behavior):
    """collect structured states while a fixed behavior drives the env."""
    states = []
    for seed in seeds:
        env.reset(seed=seed)
        prefix = []
        while len(states) < limit:
            states.append(
                {
                    "seed": seed,
                    "prefix": tuple(prefix),
                    "state": extract_physical_state(env),
                }
            )
            env.request_intent(0)
            _, _, terminated, truncated, _ = env.step(behavior)
            if terminated or truncated:
                break
            prefix.append(behavior)
        if len(states) >= limit:
            break
    return states


def replay(env, seed, prefix):
    """reset the env and replay a stored action prefix."""
    env.reset(seed=seed)
    for action in prefix:
        env.request_intent(0)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise RuntimeError("state prefix ended before requested state")


def actual_rollout(env, seed, prefix, first_action, follow_action, horizon):
    """run a real rollout with one first action and a fixed follow action."""
    replay(env, seed, prefix)
    total = 0.0
    crashed = False
    arrived = False
    for step in range(horizon):
        env.request_intent(0)
        action = first_action if step == 0 else follow_action
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        crashed |= bool(info["crashed"])
        if terminated or truncated:
            arrived = bool(env.has_arrived(env.vehicle))
            break
    return total, crashed, arrived


@torch.no_grad()
def predicted_rollout(model, state, intents, first_action, follow_action, horizon, risk_weight):
    """score one first action with the kinematic model over a short horizon."""
    device = next(model.parameters()).device
    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    intent_tensor = torch.as_tensor(
        intents, dtype=torch.float32, device=device
    ).reshape(1, -1)
    latent = model.encode(state_tensor, intent_tensor)
    alive = 1.0
    total = 0.0
    for step in range(horizon):
        action = first_action if step == 0 else follow_action
        action_tensor = torch.tensor([action], device=device)
        latent, reward, done, crash = model.predict(latent, action_tensor)
        risk = crash_prob(crash, 20.0).item()
        total += alive * (reward.item() - risk_weight * risk)
        alive *= 1.0 - done.sigmoid().item()
    return total


def main():
    """compare predicted and real action rankings for structured states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/world_model_kinematic/world_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/action_ranking_kinematic.csv"))
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--states", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--risk-weight", type=float, default=5.0)
    parser.add_argument("--behavior", choices=("FASTER", "IDLE", "SLOWER"), default="FASTER")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    planner, checkpoint, driver, _ = load_planner(
        args.checkpoint,
        driver="kinematic",
        horizon=args.horizon,
        risk_weight=args.risk_weight,
    )
    model = planner.model
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None
    behavior = env.action_type.actions_indexes[args.behavior]
    actions = list(range(env.action_space["drive"].n))
    names = {index: name for name, index in env.action_type.actions_indexes.items()}
    try:
        states = collect_states(
            env, range(args.seed, args.seed + args.seeds), args.states, behavior
        )
        if not states:
            parser.error("no evaluation states collected")
        rows = []
        # track the best action for each mode
        best = {"none": [], "all": [], "actual": []}
        for index, item in enumerate(states):
            replay(env, item["seed"], item["prefix"])
            count = len(env._requestable_vehicles())
            replies = env.request_intent(count)
            all_intents = intent_message(replies, env.num_prox_cars)
            # no intent baseline for the comparison
            no_intents = np.zeros_like(all_intents)
            actual = [
                actual_rollout(
                    env,
                    item["seed"],
                    item["prefix"],
                    action,
                    behavior,
                    args.horizon,
                )
                for action in actions
            ]
            actual_scores = [result[0] for result in actual]
            best["actual"].append(int(np.argmax(actual_scores)))
            predicted = {}
            for mode, intents in (("none", no_intents), ("all", all_intents)):
                predicted[mode] = [
                    predicted_rollout(
                        model,
                        item["state"],
                        intents,
                        action,
                        behavior,
                        args.horizon,
                        args.risk_weight,
                    )
                    for action in actions
                ]
                best[mode].append(int(np.argmax(predicted[mode])))
            for action, result in zip(actions, actual):
                rows.append(
                    {
                        "state": index,
                        "seed": item["seed"],
                        "step": len(item["prefix"]),
                        "action": names[action],
                        "predicted_score_no_intent": predicted["none"][action],
                        "predicted_score_all_intent": predicted["all"][action],
                        "actual_return": result[0],
                        "actual_crashed": result[1],
                        "actual_arrived": result[2],
                    }
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        actual = np.asarray(best["actual"])
        print(f"none: model top-1 vs actual-return best={np.mean(np.asarray(best['none']) == actual):.1%}")
        print(f"all: model top-1 vs actual-return best={np.mean(np.asarray(best['all']) == actual):.1%}")
        print(
            "intent changes model top action: "
            f"{sum(a != b for a, b in zip(best['none'], best['all']))}/{len(states)}"
        )
        print(f"saved {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
