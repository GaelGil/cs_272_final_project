"""Compare MPC with always faster driving on fresh environment seeds."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.planner import Planner
from mpc.train import frame
from mpc.world_model import WorldModel, crash_prob


def run_episode(env, planner, seed, actions=None, crash_rows=None):
    torch.manual_seed(seed)
    env.reset(seed=seed)
    if not isinstance(planner, str):
        previous = current = frame(env)
    total = 0.0
    step = 0
    names = {index: name for name, index in env.action_type.actions_indexes.items()}
    while True:
        if isinstance(planner, str):
            action = env.action_type.actions_indexes[planner]
        else:
            observation = np.stack((previous, current))
            if crash_rows is not None:
                with torch.no_grad():
                    latent = planner.model.encode(
                        torch.as_tensor(observation).unsqueeze(0)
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
            action = planner.predict(observation)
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
        if not isinstance(planner, str):
            previous, current = current, frame(env)


def main():
    config = {
        "checkpoint": Path("runs/world_model_intent/world_model.pt"),
        "seed": 2007,
        "episodes": 100,
        "diagnostics": Path("runs/mpc_precrash.csv"),
    }
    if config["episodes"] < 1:
        raise ValueError("episodes must be positive")
    if not config["checkpoint"].is_file():
        raise FileNotFoundError(config["checkpoint"])
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with current mpc.train"
        )
    start = checkpoint["seed"]
    end = start + checkpoint["collected_episodes"] - 1
    if config["seed"] <= end and config["seed"] + config["episodes"] - 1 >= start:
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")

    torch.set_num_threads(1)
    model_config = checkpoint["config"]
    model = WorldModel(
        model_config["num_actions"],
        model_config["latent_dim"],
        model_config.get("intent_dim", 0),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None  # Only decision frames are needed.
    try:
        if env.action_space["drive"].n != model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        print(
            f"seeds {config['seed']}-{config['seed'] + config['episodes'] - 1}, "
            f"cars={env.config['initial_vehicle_count']}, destination={env.config['destination']}"
        )
        precrashes = []
        planners = [
            ("always faster", "FASTER"),
            ("always slower", "SLOWER"),
            ("MPC horizon 1", Planner(model, horizon=1)),
            ("MPC horizon 3", Planner(model, horizon=3)),
        ] + [
            (
                f"MPC horizon 4 risk {weight}",
                Planner(model, horizon=4, risk_weight=weight),
            )
            for weight in (0, 1, 2.5, 5, 10)
        ]
        for name, planner in planners:
            actions = Counter() if not isinstance(planner, str) else None
            crash_rows = [] if actions is not None else None
            results = [
                run_episode(env, planner, seed, actions, crash_rows)
                for seed in range(config["seed"], config["seed"] + config["episodes"])
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{config['episodes']}, "
                f"arrivals={sum(row[2] for row in results)}/{config['episodes']}, "
                f"timeouts={sum(row[3] for row in results)}/{config['episodes']}",
                flush=True,
            )
            if actions is not None:
                precrashes.extend(crash_rows)
                print(
                    f"  actions={dict(actions)}, before crashes mean P(crash) "
                    f"FASTER={np.mean([row['p_crash_faster'] for row in crash_rows]):.3f}, "
                    f"SLOWER={np.mean([row['p_crash_slower'] for row in crash_rows]):.3f}",
                    flush=True,
                )
        config["diagnostics"].parent.mkdir(parents=True, exist_ok=True)
        with config["diagnostics"].open("w", newline="") as output:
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
        print(f"saved {config['diagnostics']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
