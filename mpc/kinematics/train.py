"""train a structured kinematic world model for mpc."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from env.intersection import CustomEnv
from env_config import train_config
from mpc.intent import intent_message
from mpc.kinematics.state import (
    CAR_FEATURES,
    DESTINATION_SCALE,
    EGO_FEATURES,
    INTENT_FEATURES,
    POSITION_SCALE,
    VELOCITY_SCALE,
    extract_physical_state,
    physical_feature_size,
)
from mpc.kinematics.model import KinematicWorldModel


def collect(
    env,
    episodes,
    seed,
    collectors,
    add_request_cost_back,
):
    """collect structured transitions with the given driving policies."""
    rng = np.random.default_rng(seed)
    rows = []
    for episode in range(episodes):
        policy = collectors[episode % len(collectors)]
        env.reset(seed=seed + episode)
        while True:
            count = len(env._requestable_vehicles())
            target = count
            replies = env.request_intent(target)
            intents = intent_message(replies, env.num_prox_cars)
            state = extract_physical_state(env)

            if policy in {"random", "uniform"}:
                action = int(rng.integers(env.action_space["drive"].n))
            elif policy == "faster":
                action = env.action_type.actions_indexes["FASTER"]
            elif policy == "slower":
                action = env.action_type.actions_indexes["SLOWER"]
            else:
                raise ValueError(f"unsupported collector: {policy}")

            _, reward, terminated, truncated, info = env.step(action)
            if add_request_cost_back:
                reward += env.config["request_cost"] * info["cars_asked"]
            rows.append(
                (
                    state,
                    intents,
                    action,
                    reward,
                    extract_physical_state(env),
                    terminated,
                    truncated,
                    info["crashed"],
                    episode,
                )
            )
            if terminated or truncated:
                break
    fields = zip(*rows)
    tensors = tuple(torch.from_numpy(np.stack(field)) for field in fields)
    print(
        f"collected {len(rows)} transitions from {episodes} episodes; "
        f"crashes={int(tensors[7].sum())}",
        flush=True,
    )
    return tensors


def sequence_starts(episode_ids, horizon):
    """return window starts that stay inside one episode."""
    starts = []
    for start in range(len(episode_ids) - horizon + 1):
        if torch.all(episode_ids[start : start + horizon] == episode_ids[start]):
            starts.append(start)
    return torch.tensor(starts, dtype=torch.long)


def compute_loss(model, tensors, starts, horizon, crash_pos_weight):
    """compute the multi step state, reward, done, and crash loss."""
    states, intents, actions, rewards, next_states, terminated, truncated, crashed, _ = (
        tensors
    )
    device = next(model.parameters()).device
    starts = starts.to(device)
    states = states.to(device)
    intents = intents.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device).float()
    next_states = next_states.to(device)
    terminated = terminated.to(device)
    truncated = truncated.to(device)
    crashed = crashed.to(device)

    latent = model.encode(states[starts], intents[starts])
    loss = 0.1 * F.mse_loss(model.decode(latent), states[starts])
    alive = torch.ones(len(starts), device=device)
    total = loss
    for step in range(horizon):
        indices = starts + step
        latent, predicted_rewards, done_logits, crash_logits = model.predict(
            latent, actions[indices]
        )
        done = terminated[indices] | truncated[indices]
        state_error = (model.decode(latent) - next_states[indices]).square().mean(1)
        reward_error = (predicted_rewards - rewards[indices]).square()
        done_error = F.binary_cross_entropy_with_logits(
            done_logits, done.float(), reduction="none"
        )
        crash_error = F.binary_cross_entropy_with_logits(
            crash_logits,
            crashed[indices].float(),
            pos_weight=torch.as_tensor(crash_pos_weight, device=device),
            reduction="none",
        )
        step_loss = state_error + reward_error + done_error + crash_error
        total = total + (step_loss * alive).sum() / alive.sum().clamp_min(1) / horizon
        alive = alive * (~done).float()
    return total


def main():
    """collect data, train the kinematic model, and save the best epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--crash-pos-weight", type=float, default=20.0)
    parser.add_argument(
        "--request-zero-prob",
        type=float,
        default=0.0,
        help="deprecated and ignored; all eligible intents are always collected",
    )
    parser.add_argument("--request-cost", type=float, default=0.05)
    parser.add_argument(
        "--collectors",
        nargs="+",
        choices=("random", "uniform", "faster", "slower"),
        default=("random", "uniform", "faster", "slower"),
    )
    parser.add_argument("--output", type=Path, default=Path("runs/world_model_kinematic"))
    parser.add_argument(
        "--data", type=Path, default=Path("runs/data/world_model_kinematic.pt")
    )
    parser.add_argument(
        "--add-request-cost-back",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if args.episodes < 2 or args.epochs < 1:
        parser.error("need at least two episodes and one epoch")
    if args.crash_pos_weight < 1 or args.request_cost < 0:
        parser.error("invalid crash weight or request cost")

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_config = train_config | {"request_cost": args.request_cost}
    # build the env used to collect the kinematic data
    env = CustomEnv(config=env_config, render_mode="rgb_array")
    env._automatic_rendering = lambda: None
    num_actions = env.action_space["drive"].n
    try:
        validation_episodes = max(1, args.episodes // 5)
        training_episodes = args.episodes - validation_episodes
        training = collect(
            env,
            training_episodes,
            args.seed,
            args.collectors,
            args.add_request_cost_back,
        )
        validation = collect(
            env,
            validation_episodes,
            args.seed + training_episodes,
            args.collectors,
            args.add_request_cost_back,
        )
    finally:
        env.close()

    args.data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "env_config": env_config,
            "episodes": args.episodes,
            "seed": args.seed,
            "collectors": args.collectors,
            "request_mode": "all_eligible",
            "add_request_cost_back": args.add_request_cost_back,
            "training": training,
            "validation": validation,
        },
        args.data,
    )

    max_cars = int(env_config["max_requestable_vehicles"])
    state_dim = physical_feature_size(max_cars)
    intent_dim = max_cars * INTENT_FEATURES
    model = KinematicWorldModel(
        num_actions=num_actions,
        state_dim=state_dim,
        intent_dim=intent_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_starts = sequence_starts(training[-1], horizon=3)
    validation_starts = sequence_starts(validation[-1], horizon=3)
    if not len(train_starts) or not len(validation_starts):
        parser.error("not enough complete three-step sequences")

    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        permutation = train_starts[torch.randperm(len(train_starts))]
        total = 0.0
        batches = 0
        for batch in DataLoader(permutation, batch_size=64):
            loss = compute_loss(
                model,
                training,
                batch,
                horizon=3,
                crash_pos_weight=args.crash_pos_weight,
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total += loss.item()
            batches += 1
        model.eval()
        with torch.no_grad():
            validation_loss = compute_loss(
                model,
                validation,
                validation_starts,
                horizon=3,
                crash_pos_weight=args.crash_pos_weight,
            ).item()
        print(
            f"Epoch {epoch + 1}: train={total / max(batches, 1):.5f}, "
            f"validation={validation_loss:.5f}",
            flush=True,
        )
        if validation_loss < best:
            best = validation_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "driver": "kinematic",
                        "model_type": "kinematic",
                        "num_actions": model.num_actions,
                        "state_dim": model.state_dim,
                        "intent_dim": model.intent_dim,
                        "latent_dim": model.latent_dim,
                        "intent_context_dim": model.intent_context_dim,
                        "max_cars": max_cars,
                        "feature_version": 1,
                        "feature_config": {
                            "ego_features": EGO_FEATURES,
                            "car_features": CAR_FEATURES,
                            "intent_features": INTENT_FEATURES,
                            "position_scale": POSITION_SCALE,
                            "velocity_scale": VELOCITY_SCALE,
                            "destination_scale": DESTINATION_SCALE,
                        },
                    },
                    "env_config": env_config,
                    "seed": args.seed,
                    "collected_episodes": args.episodes,
                    "epoch": epoch + 1,
                    "validation_loss": validation_loss,
                    "crash_pos_weight": args.crash_pos_weight,
                    "request_cost": args.request_cost,
                },
                args.output / "world_model.pt",
            )
    print(f"saved {args.output / 'world_model.pt'}")


if __name__ == "__main__":
    main()
