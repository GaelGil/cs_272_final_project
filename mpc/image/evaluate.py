"""Compare the image MPC with fixed driving policies on fresh seeds."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from env.intersection import CustomEnv
from mpc.driver import load_planner
from mpc.image.observations import frame
from mpc.planner import crash_prob


CONFIG = {
    "checkpoint": Path("runs/world_model_new/world_model.pt"),
    "diagnostics": Path("runs/mpc_precrash.csv"),
    "seed": 2007,
    "episodes": 100,
}


def run_episode(env, planner, seed, actions=None, crash_rows=None):
    """Run one image-MPC episode and return reward, crash, arrival, and timeout."""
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
            model_input = torch.as_tensor(observation).unsqueeze(0)
            if crash_rows is not None:
                with torch.no_grad():
                    latent = planner.model.encode(model_input)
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
    """Load the image checkpoint and compare MPC policies."""
    checkpoint_path = CONFIG["checkpoint"]
    diagnostics = CONFIG["diagnostics"]
    start_seed = CONFIG["seed"]
    episodes = CONFIG["episodes"]
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "env_config" not in checkpoint:
        raise ValueError(
            "checkpoint has no saved environment config; retrain with mpc.image.train"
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
        and start_seed <= end
        and start_seed + episodes - 1 >= start
    ):
        raise ValueError(f"evaluation seeds overlap collection seeds {start}-{end}")

    torch.set_num_threads(1)
    planner, _, _, _ = load_planner(
        checkpoint_path,
        driver="image",
        horizon=4,
        risk_weight=6.5,
    )
    env = CustomEnv(
        config={**checkpoint["env_config"], "offscreen_rendering": True},
        render_mode="rgb_array",
    )
    env._automatic_rendering = lambda: None
    try:
        if env.action_space["drive"].n != planner.model.num_actions:
            raise ValueError("checkpoint driving actions do not match the environment")
        print(
            f"driver=image, seeds {start_seed}-{start_seed + episodes - 1}, "
            f"cars={env.config['initial_vehicle_count']}, "
            f"destination={env.config.get('destination')}"
        )
        precrashes = []

        def make_planner(horizon, risk_weight):
            """Load an image planner with one horizon and risk setting."""
            return load_planner(
                checkpoint_path,
                driver="image",
                horizon=horizon,
                risk_weight=risk_weight,
            )[0]

        planners = [
            ("always faster", "FASTER"),
            ("always slower", "SLOWER"),
            ("MPC horizon 1", make_planner(1, 5.0)),
            ("MPC horizon 3", make_planner(3, 5.0)),
        ] + [
            (f"MPC horizon 4 risk {weight}", make_planner(4, weight))
            for weight in (0, 1, 2.5, 5, 6.5, 10)
        ]
        for name, planner in planners:
            actions = Counter() if not isinstance(planner, str) else None
            crash_rows = [] if actions is not None else None
            results = [
                run_episode(
                    env,
                    planner,
                    evaluation_seed,
                    actions,
                    crash_rows,
                )
                for evaluation_seed in range(start_seed, start_seed + episodes)
            ]
            print(
                f"{name}: mean reward={np.mean([row[0] for row in results]):.2f}, "
                f"crashes={sum(row[1] for row in results)}/{episodes}, "
                f"arrivals={sum(row[2] for row in results)}/{episodes}, "
                f"timeouts={sum(row[3] for row in results)}/{episodes}",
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
