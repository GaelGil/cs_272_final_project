"""Compare model action rankings with short counterfactual simulator rollouts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.intent import intent_message
from mpc.train import frame
from mpc.world_model import WorldModel, crash_prob


def collect_states(env, seeds, limit, behavior):
    states = []
    for seed in seeds:
        env.reset(seed=seed)
        previous = current = frame(env)
        prefix = []
        while len(states) < limit:
            states.append(
                {
                    "seed": seed,
                    "prefix": tuple(prefix),
                    "observation": np.stack((previous, current)),
                }
            )
            _, _, terminated, truncated, _ = env.step(behavior)
            if terminated or truncated:
                break
            prefix.append(behavior)
            previous, current = current, frame(env)
        if len(states) >= limit:
            break
    return states


def replay(env, seed, prefix):
    env.reset(seed=seed)
    for action in prefix:
        env.request_intent(0)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            raise RuntimeError("state prefix ended before the requested state")


def actual_rollout(env, seed, prefix, first_action, follow_action, horizon):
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
def predicted_rollout(
    model,
    observation,
    intents,
    first_action,
    follow_action,
    horizon,
    risk_weight,
    pos_weight,
):
    device = next(model.parameters()).device
    intent_tensor = None
    if intents is not None:
        intent_tensor = torch.as_tensor(intents, device=device).unsqueeze(0)
    latent = model.encode(
        torch.as_tensor(observation, device=device).unsqueeze(0), intent_tensor
    )
    alive = 1.0
    total = 0.0
    for step in range(horizon):
        action = first_action if step == 0 else follow_action
        action_tensor = torch.tensor([action], device=device)
        latent, reward, done, crash = model.predict(latent, action_tensor)
        risk = crash_prob(crash, pos_weight).item()
        total += alive * (reward.item() - risk_weight * risk)
        alive *= 1.0 - done.sigmoid().item()
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/world_model_intent_rich/world_model.pt"),
    )
    parser.add_argument("--output", type=Path, default=Path("runs/action_ranking.csv"))
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--states", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--risk-weight", type=float, default=6.5)
    parser.add_argument(
        "--behavior", choices=("FASTER", "IDLE", "SLOWER"), default="FASTER"
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]
    model = WorldModel(
        model_config["num_actions"],
        model_config["latent_dim"],
        model_config.get("intent_dim", 0),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    pos_weight = float(checkpoint.get("crash_pos_weight", 20.0))
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None
    names = {index: name for name, index in env.action_type.actions_indexes.items()}
    actions = list(range(env.action_space["drive"].n))
    behavior = env.action_type.actions_indexes[args.behavior]
    follow_action = env.action_type.actions_indexes["FASTER"]
    states = []
    try:
        states = collect_states(
            env, range(args.seed, args.seed + args.seeds), args.states, behavior
        )
        if not states:
            parser.error("no evaluation states collected")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        summary = {"none": [], "all": []}
        actual_best = []
        for index, state in enumerate(states):
            replay(env, state["seed"], state["prefix"])
            no_arrow = state["observation"]
            count = len(env._requestable_vehicles())
            replies = env.request_intent(count)
            arrow = frame(env)
            env.request_intent(0)
            arrow_observation = np.stack((no_arrow[0], arrow))
            arrow_message = intent_message(replies, env.num_prox_cars)
            actual = [
                actual_rollout(
                    env,
                    state["seed"],
                    state["prefix"],
                    action,
                    follow_action,
                    args.horizon,
                )
                for action in actions
            ]
            actual_scores = [result[0] for result in actual]
            actual_best.append(int(np.argmax(actual_scores)))
            predicted = {}
            for mode, observation, intents in (
                ("none", no_arrow, None),
                ("all", arrow_observation, arrow_message),
            ):
                scores = [
                    predicted_rollout(
                        model,
                        observation,
                        intents,
                        action,
                        follow_action,
                        args.horizon,
                        args.risk_weight,
                        pos_weight,
                    )
                    for action in actions
                ]
                predicted[mode] = scores
                summary[mode].append(int(np.argmax(scores)))
            for action, result in zip(actions, actual):
                rows.append(
                    {
                        "state": index,
                        "seed": state["seed"],
                        "step": len(state["prefix"]),
                        "action": names[action],
                        "predicted_score_no_arrow": predicted["none"][action],
                        "predicted_score_all_arrows": predicted["all"][action],
                        "actual_return": result[0],
                        "actual_crashed": result[1],
                        "actual_arrived": result[2],
                    }
                )
        with args.output.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for mode in ("none", "all"):
            accuracy = np.mean(np.asarray(summary[mode]) == np.asarray(actual_best))
            print(f"{mode}: model top-1 vs actual-return best={accuracy:.1%}")
        print(
            "arrow changes model top action: "
            f"{sum(a != b for a, b in zip(summary['none'], summary['all']))}/{len(states)}"
        )
        print(f"saved {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
