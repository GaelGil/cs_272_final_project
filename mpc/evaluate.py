"""Compare MPC with always faster driving on fresh environment seeds."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.driver import load_planner
from mpc.intent import intent_message
from mpc.kinematic import extract_physical_state
from mpc.train import frame
from mpc.world_model import crash_prob


def run_episode(env, planner, seed, driver, actions=None, crash_rows=None):
    torch.manual_seed(seed)
    env.reset(seed=seed)
    if not isinstance(planner, str) and driver == "image":
        previous = current = frame(env)
    total = 0.0
    step = 0
    names = {index: name for name, index in env.action_type.actions_indexes.items()}
    while True:
        if isinstance(planner, str):
            action = env.action_type.actions_indexes[planner]
        else:
            if driver == "image":
                observation = np.stack((previous, current))
                intents = None
                model_input = torch.as_tensor(observation).unsqueeze(0)
            else:
                observation = extract_physical_state(env)
                intents = intent_message([], env.num_prox_cars)
                model_input = torch.as_tensor(observation).unsqueeze(0)
            if crash_rows is not None:
                with torch.no_grad():
                    if driver == "image":
                        latent = planner.model.encode(model_input)
                    else:
                        latent = planner.model.encode(
                            model_input,
                            torch.as_tensor(intents).reshape(1, -1),
                        )
                    risks = {}
                    for name in ("FASTER", "SLOWER"):
                        candidate = torch.tensor(
                            [env.action_type.actions_indexes[name]]
                        )
                        logit = planner.model.predict(latent, candidate)[3]
                        risks[name] = crash_prob(
                            logit, planner.mpc.crash_pos_weight
                        ).item()
            action = planner.predict(observation, intents)
        step += 1
        if actions is not None:
            actions[names[action]] += 1
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        if crash_rows is not None and info["crashed"]:
            crash_rows.append(
                {
                    "horizon": planner.mpc.actor.horizon,
                    "seed": seed,
                    "step": step,
                    "action": names[action],
                    "p_crash_faster": risks["FASTER"],
                    "p_crash_slower": risks["SLOWER"],
                }
            )
        if terminated or truncated:
            crashed = bool(info["crashed"])
            arrived = bool(env.has_arrived(env.vehicle))
            return total, crashed, arrived, bool(truncated and not (crashed or arrived))
        if not isinstance(planner, str) and driver == "image":
            previous, current = current, frame(env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=("image", "kinematic"), default="image")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=2007)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint or {
        "image": Path("runs/world_model_new/world_model.pt"),
        "kinematic": Path("runs/world_model_kinematic/world_model.pt"),
    }[args.driver]
    diagnostics = args.diagnostics or {
        "image": Path("runs/mpc_precrash.csv"),
        "kinematic": Path("runs/mpc_precrash_kinematic.csv"),
    }[args.driver]
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with current mpc.train"
        )
    start = checkpoint.get("seed")
    end = (
        start + checkpoint["collected_episodes"] - 1
        if start is not None and "collected_episodes" in checkpoint
        else None
    )
    if (
        start is not None
        and end is not None
        and args.seed <= end
        and args.seed + args.episodes - 1 >= start
    ):
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")

    torch.set_num_threads(1)
    planner, _, driver, _ = load_planner(
        checkpoint_path, driver=args.driver, horizon=4, risk_weight=5.0
    )
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # Only decision frames are needed.
    try:
        if env.action_space["drive"].n != planner.model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        print(
            f"driver={driver}, seeds {args.seed}-{args.seed + args.episodes - 1}, "
            f"cars={env.config['initial_vehicle_count']}, destination={env.config.get('destination')}"
        )
        precrashes = []
        def make_planner(horizon, risk_weight):
            return load_planner(
                checkpoint_path,
                driver=driver,
                horizon=horizon,
                risk_weight=risk_weight,
            )[0]

        planners = [
            ("always faster", "FASTER"),
            ("always slower", "SLOWER"),
            ("MPC horizon 1", make_planner(1, 5.0)),
            ("MPC horizon 3", make_planner(3, 5.0)),
        ] + [
            (
                f"MPC horizon 4 risk {weight}",
                make_planner(4, weight),
            )
            for weight in (0, 1, 2.5, 5, 5.5, 10)
        ]
        for name, planner in planners:
            actions = Counter() if not isinstance(planner, str) else None
            crash_rows = [] if actions is not None else None
            results = [
                run_episode(env, planner, seed, driver, actions, crash_rows)
                for seed in range(args.seed, args.seed + args.episodes)
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{args.episodes}, "
                f"arrivals={sum(row[2] for row in results)}/{args.episodes}, "
                f"timeouts={sum(row[3] for row in results)}/{args.episodes}",
                flush=True,
            )
            if actions is not None:
                precrashes.extend(crash_rows)
                faster_risk = (
                    np.mean([row["p_crash_faster"] for row in crash_rows])
                    if crash_rows
                    else float("nan")
                )
                slower_risk = (
                    np.mean([row["p_crash_slower"] for row in crash_rows])
                    if crash_rows
                    else float("nan")
                )
                print(
                    f"  actions={dict(actions)}, before crashes mean P(crash) "
                    f"FASTER={faster_risk:.3f}, "
                    f"SLOWER={slower_risk:.3f}",
                    flush=True,
                )
        diagnostics.parent.mkdir(parents=True, exist_ok=True)
        with diagnostics.open("w", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=(
                    "horizon",
                    "seed",
                    "step",
                    "action",
                    "p_crash_faster",
                    "p_crash_slower",
                ),
            )
            writer.writeheader()
            writer.writerows(precrashes)
        print(f"saved {diagnostics}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
