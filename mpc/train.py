import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from env.intersection import CustomEnv
from env_config import train_config
from mpc.planner import Planner
from mpc.world_model import WorldModel, crash_prob


def frame(env):
    return np.array(
        Image.fromarray(env.render()).resize((84, 84), Image.Resampling.BILINEAR)
    )


def collect(env, episodes, seed, collectors):
    rng = np.random.default_rng(seed)
    actions = range(env.action_space["drive"].n)
    faster = env.action_type.actions_indexes["FASTER"]
    slower = env.action_type.actions_indexes["SLOWER"]
    others = [a for a in actions if a != slower]
    rows = []
    counts = dict.fromkeys(collectors, 0)
    for episode in range(episodes):
        policy = collectors[episode % len(collectors)]
        env.reset(seed=seed + episode)
        previous = current = frame(env)
        brake_chance = rng.uniform(0.0, 0.6)
        brake_steps = 0
        while True:
            target = int(rng.integers(len(env._requestable_vehicles()) + 1))
            env.request_intent(target)
            observation = np.stack((previous, frame(env)))
            if policy == "uniform":
                action = int(rng.integers(len(actions)))
            elif policy == "faster":
                action = faster
            elif policy == "slower":
                action = slower
            else:
                if brake_steps == 0 and rng.random() < brake_chance:
                    brake_steps = int(rng.integers(1, 4))
                if brake_steps > 0:
                    action = slower
                    brake_steps -= 1
                else:
                    action = int(rng.choice(others))
            _, reward, terminated, truncated, info = env.step(action)
            reward += env.config["request_cost"] * info["cars_asked"]
            following = frame(env)
            rows.append(
                (
                    observation,
                    action,
                    reward,
                    following,
                    terminated,
                    truncated,
                    info["crashed"],
                )
            )
            counts[policy] += 1
            previous, current = current, following
            if terminated or truncated:
                break
    print(f"transitions by policy: {counts}", flush=True)
    return TensorDataset(*(torch.from_numpy(np.stack(field)) for field in zip(*rows)))


@torch.no_grad()
def driving_score(env, model, seeds):
    """run the deployed planner for a few seeds and score the driving."""
    planner = Planner(model, horizon=4, risk_weight=5.0)
    score = arrivals = crashes = timeouts = 0
    for seed in seeds:
        torch.manual_seed(seed)
        env.reset(seed=seed)
        previous = current = frame(env)
        while True:
            action = planner.predict(np.stack((previous, current)))
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                arrived = bool(env.has_arrived(env.vehicle))
                crashed = bool(info["crashed"])
                timeout = bool(truncated and not (crashed or arrived))
                arrivals += arrived
                crashes += crashed
                timeouts += timeout
                break
            previous, current = current, frame(env)
    return arrivals - crashes - timeouts, arrivals, crashes, timeouts


def image_errors(images, targets):
    colored = targets.amax(-1) - targets.amin(-1) > 25
    squared = (images - targets.float() / 255).square().mean(-1)
    return squared.mean(), (squared * colored).sum() / colored.sum().clamp_min(1)


def per_sample_image_errors(images, targets):
    colored = targets.amax(-1) - targets.amin(-1) > 25
    squared = (images - targets.float() / 255).square().mean(-1)
    return squared.mean((1, 2)), (squared * colored).sum((1, 2)) / colored.sum(
        (1, 2)
    ).clamp_min(1)


def training_windows(dataset, horizon=3):
    return torch.arange(max(0, len(dataset) - horizon + 1))


def sequence_starts(dataset, horizon=3):
    terminated, truncated = dataset.tensors[4:6]
    count = len(dataset) - horizon + 1
    if count < 1:
        return torch.empty(0, dtype=torch.long)
    valid = torch.ones(count, dtype=torch.bool)
    for step in range(horizon - 1):
        valid &= ~(terminated[step : step + count] | truncated[step : step + count])
    return valid.nonzero(as_tuple=True)[0]


@torch.no_grad()
def evaluate(model, dataset, crash_weight=1.0):
    model.eval()
    device = next(model.parameters()).device
    image_error = colored_error = current_colored_error = reward_error = 0.0
    crash_error = safe_error = 0.0
    crash_count = safe_count = 0
    for frames, actions, rewards, targets, _, _, crashed in DataLoader(
        dataset, batch_size=32
    ):
        frames, actions, rewards, targets, crashed = (
            tensor.to(device) for tensor in (frames, actions, rewards, targets, crashed)
        )
        latent = model.encode(frames)
        next_latent, predicted_rewards, _, _ = model.predict(latent, actions)
        images = model.decode(next_latent)
        batch_image_error, batch_colored_error = image_errors(images, targets)
        _, batch_current_colored_error = image_errors(
            model.decode(latent), frames[:, 1]
        )
        image_error += batch_image_error.item() * len(frames)
        colored_error += batch_colored_error.item() * len(frames)
        current_colored_error += batch_current_colored_error.item() * len(frames)
        squared_reward_error = (predicted_rewards - rewards.float()).square()
        reward_error += squared_reward_error.sum().item()
        crash_error += squared_reward_error[crashed].sum().item()
        safe_error += squared_reward_error[~crashed].sum().item()
        crash_count += crashed.sum().item()
        safe_count += (~crashed).sum().item()
    return (
        image_error / len(dataset),
        colored_error / len(dataset),
        current_colored_error / len(dataset),
        reward_error / len(dataset),
        crash_error / crash_count if crash_count else float("nan"),
        safe_error / safe_count if safe_count else float("nan"),
        (crash_weight * crash_error + safe_error) / len(dataset),
    )


@torch.no_grad()
def rollout_error(model, dataset, starts, horizon=3, crash_pos_weight=20.0):
    device = next(model.parameters()).device
    frames, actions, rewards, targets, terminated, truncated, crashed = dataset.tensors
    if len(starts) == 0:
        return None
    image_error = reward_error = done_error = crash_error = 0.0
    crash_count = detected_crashes = 0
    for indices in DataLoader(starts, batch_size=32):
        latent = model.encode(frames[indices].to(device))
        for step in range(horizon):
            latent, prediction, done_logits, crash_logits = model.predict(
                latent, actions[indices + step].to(device)
            )
            image_error += F.mse_loss(
                model.decode(latent), targets[indices + step].to(device).float() / 255
            ).item() * len(indices)
            reward_error += F.mse_loss(
                prediction, rewards[indices + step].to(device).float()
            ).item() * len(indices)
            done = (terminated[indices + step] | truncated[indices + step]).to(device)
            done_error += F.binary_cross_entropy_with_logits(
                done_logits, done.float()
            ).item() * len(indices)
            crash = crashed[indices + step].to(device)
            crash_error += F.binary_cross_entropy_with_logits(
                crash_logits, crash.float()
            ).item() * len(indices)
            crash_count += crash.sum().item()
            detected_crashes += (
                (crash_prob(crash_logits, crash_pos_weight) >= 0.5) & crash
            ).sum().item()
    count = len(starts) * horizon
    return (
        image_error / count,
        reward_error / count,
        done_error / count,
        detected_crashes / crash_count if crash_count else float("nan"),
        crash_error / count,
    )


@torch.no_grad()
def crash_contrast(model, dataset, slower, crash_pos_weight=20.0):
    model.eval()
    device = next(model.parameters()).device
    frames, actions, *_, crashed = dataset.tensors
    steps = (crashed & (actions != slower)).nonzero(as_tuple=True)[0]
    if len(steps) == 0:
        return float("nan"), float("nan")
    latent = model.encode(frames[steps].to(device))
    taken = (
        crash_prob(
            model.predict(latent, actions[steps].to(device))[3], crash_pos_weight
        )
        .mean()
        .item()
    )
    braked = model.predict(latent, torch.full_like(actions[steps], slower).to(device))
    return taken, crash_prob(braked[3], crash_pos_weight).mean().item()


def main():
    # easier to use this for when training
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--crash-weight", type=float, default=1.0)
    parser.add_argument("--crash-pos-weight", type=float, default=20.0)
    parser.add_argument("--data", type=Path, default=Path("runs/data/world_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/world_model"))
    parser.add_argument(
        "--collectors",
        nargs="+",
        default=["random", "uniform", "faster", "slower"],
        choices=["random", "uniform", "faster", "slower"],
    )
    parser.add_argument("--near-crash-weight", type=float, default=3.0)
    parser.add_argument("--driving-episodes", type=int, default=20)
    parser.add_argument("--driving-seed", type=int, default=9000)
    parser.add_argument("--driving-every", type=int, default=3)
    args = parser.parse_args()
    if args.episodes < 2 or args.epochs < 1:
        parser.error("need at least two episodes and one epoch")
    if not np.isfinite(args.crash_weight) or args.crash_weight < 1:
        parser.error("--crash-weight must be finite and at least 1")
    if args.near_crash_weight < 0:
        parser.error("--near-crash-weight must be non-negative")
    if args.driving_episodes < 1 or args.driving_every < 1:
        parser.error("--driving-episodes and --driving-every must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # our training env
    env = CustomEnv(
        config=train_config,
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # Only decision frames are training data.
    try:
        env_config = dict(env.config)
        if args.data.is_file():
            cached = torch.load(args.data, map_location="cpu", weights_only=True)
            if (
                cached["env_config"] != env_config
                or cached["episodes"] != args.episodes
                or cached["seed"] != args.seed
                or cached.get("collectors") != args.collectors
            ):
                parser.error(
                    f"cached data settings differ: {args.data}; choose another --data path"
                )
            training = TensorDataset(*cached["training"])
            validation = TensorDataset(*cached["validation"])
            print(f"loaded episodes from {args.data}", flush=True)
        else:
            validation_episodes = max(1, args.episodes // 5)
            training_episodes = args.episodes - validation_episodes
            training = collect(env, training_episodes, args.seed, args.collectors)
            validation = collect(
                env, validation_episodes, args.seed + training_episodes, args.collectors
            )
            args.data.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "env_config": env_config,
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "collectors": args.collectors,
                    "training": training.tensors,
                    "validation": validation.tensors,
                },
                args.data,
            )
            print(f"saved episodes to {args.data}", flush=True)
        model = WorldModel(env.action_space["drive"].n).to(device)
        slower = env.action_type.actions_indexes["SLOWER"]
    finally:
        env.close()
    print(
        f"collected {len(training)} training and {len(validation)} validation transitions; "
        f"crashes={training.tensors[-1].sum().item()} train, {validation.tensors[-1].sum().item()} validation",
        flush=True,
    )
    training_starts = training_windows(training)
    validation_starts = sequence_starts(validation)
    if not len(training_starts) or not len(validation_starts):
        parser.error("need at least one three-step sequence in each split")
    crashed = training.tensors[6]
    near = torch.zeros(len(crashed), dtype=torch.bool)
    window = min(5, len(crashed))
    near[: len(crashed) - window + 1] = crashed.unfold(0, window, 1).any(1)
    weights = 1 + args.near_crash_weight * near[training_starts].float()
    sampler = WeightedRandomSampler(weights, len(training_starts), replacement=True)
    args.output.mkdir(parents=True, exist_ok=True)
    driving_env = CustomEnv(
        config={**env_config, "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    driving_env._automatic_rendering = lambda: None
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    crash_pos_weight = torch.tensor(args.crash_pos_weight, device=device)
    best_driving = float("-inf")
    best_epoch = 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for indices in DataLoader(
            training_starts, batch_size=32, sampler=sampler
        ):
            frames = training.tensors[0][indices].to(device)
            latent = model.encode(frames)
            current_image_error, current_colored_error = image_errors(
                model.decode(latent), frames[:, 1]
            )
            loss = current_image_error + 50 * current_colored_error
            alive = torch.ones(len(indices), device=device)
            for step in range(3):
                batch = indices + step
                actions, rewards, targets, terminated, truncated, crashed = (
                    tensor[batch].to(device) for tensor in training.tensors[1:]
                )
                latent, predicted_rewards, done_logits, crash_logits = model.predict(
                    latent, actions
                )
                image_error, colored_error = per_sample_image_errors(
                    model.decode(latent), targets
                )
                done = terminated | truncated
                step_loss = (
                    image_error
                    + 50 * colored_error
                    + (predicted_rewards - rewards.float()).square()
                    * (1 + (args.crash_weight - 1) * crashed.float())
                    + F.binary_cross_entropy_with_logits(
                        done_logits, done.float(), reduction="none"
                    )
                    + F.binary_cross_entropy_with_logits(
                        crash_logits,
                        crashed.float(),
                        pos_weight=crash_pos_weight,
                        reduction="none",
                    )
                )
                loss = loss + (step_loss * alive).sum() / alive.sum().clamp_min(1) / 3
                alive = alive * (~done).float()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        (
            image_error,
            colored_error,
            current_colored_error,
            reward_error,
            crash_error,
            safe_error,
            weighted_error,
        ) = evaluate(model, validation, args.crash_weight)
        rollout_image, rollout_reward, done_error, crash_recall, crash_bce = (
            rollout_error(
                model,
                validation,
                validation_starts,
                crash_pos_weight=args.crash_pos_weight,
            )
        )
        crash_if_taken, crash_if_braked = crash_contrast(
            model, validation, slower, crash_pos_weight=args.crash_pos_weight
        )
        print(
            f"Epoch {epoch + 1}: train={total / len(training_starts):.5f}, validation image={image_error:.5f}, colored={colored_error:.5f}, current colored={current_colored_error:.5f}, reward={reward_error:.5f}, crash reward={crash_error:.5f}, noncrash reward={safe_error:.5f}, weighted reward={weighted_error:.5f}, three-step image={rollout_image:.5f}, reward={rollout_reward:.5f}, done={done_error:.5f}, crash={crash_bce:.5f}, crash recall={crash_recall:.1%}",
            f"before real crashes P(crash) as driven={crash_if_taken:.2f} vs if braked={crash_if_braked:.2f}",
            flush=True,
        )
        if (epoch + 1) % args.driving_every == 0 or epoch + 1 == args.epochs:
            score, arrived, crashed, timed_out = driving_score(
                driving_env,
                model,
                range(
                    args.driving_seed,
                    args.driving_seed + args.driving_episodes,
                ),
            )
            print(
                f"driving: score={score}, arrivals={arrived}, "
                f"crashes={crashed}, timeouts={timed_out}",
                flush=True,
            )
            if best_epoch == 0 or score > best_driving:
                best_driving = score
                best_epoch = epoch + 1
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": {
                            "num_actions": model.num_actions,
                            "latent_dim": 128,
                            "image_size": 84,
                            "frames": 2,
                        },
                        "env_config": env_config,
                        "seed": args.seed,
                        "collected_episodes": args.episodes,
                        "epoch": best_epoch,
                        "crash_weight": args.crash_weight,
                        "crash_pos_weight": args.crash_pos_weight,
                        "validation_crash_bce": crash_bce,
                        "validation_reward_mse": reward_error,
                        "validation_three_step_reward_mse": rollout_reward,
                        "validation_done_bce": done_error,
                        "driving_score": score,
                        "driving_seed": args.driving_seed,
                        "driving_episodes": args.driving_episodes,
                    },
                    args.output / "world_model.pt",
                )
    driving_env.close()
    print(f"best epoch={best_epoch}, driving score={best_driving}")
    checkpoint = torch.load(
        args.output / "world_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    print(
        f"three step validation (image, reward, done, crash recall, crash): {rollout_error(model, validation, validation_starts, crash_pos_weight=args.crash_pos_weight)}"
    )
    with torch.no_grad():
        latents = model.encode(validation.tensors[0][:32].to(device))
        reward_stds = [
            model.predict(latents, torch.full((len(latents),), action, device=device))[
                1
            ]
            .std(unbiased=False)
            .item()
            for action in range(model.num_actions)
        ]
        print(
            f"validation latent std={latents.std(dim=0, unbiased=False).mean().item():.6g}, "
            f"reward std by action={reward_stds}"
        )
    with torch.no_grad():
        indices = torch.linspace(0, len(validation) - 1, min(5, len(validation))).long()
        predictions, _ = model(
            validation.tensors[0][indices].to(device),
            validation.tensors[1][indices].to(device),
        )
        for index, predicted, actual in zip(
            indices.tolist(), predictions, validation.tensors[3][indices]
        ):
            pair = np.concatenate(
                (
                    (predicted.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                    actual.numpy(),
                ),
                axis=1,
            )
            Image.fromarray(pair).save(args.output / f"prediction_target_{index}.png")


if __name__ == "__main__":
    main()
