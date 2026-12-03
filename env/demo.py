"""Visual demo for the intent layer over HighwayEnv intersection-v2."""

import time

import numpy as np

from env.intersection import CustomEnv

# config for deming we can changes these whenever
CONFIG = {
    "initial_vehicle_count": 40,
    "spawn_probability": 0.8,
    "traffic_speed_mean": 9.0,
    "traffic_speed_std": 1.0,
    "intent_lookahead_seconds": 2.0,
    "draw_intentions": True,
    "intent_overlay_mode": "all",
}


def main():
    environment = CustomEnv(config=CONFIG, render_mode="human")
    environment.reset(seed=7)

    for step in range(1000):
        action = {
            "drive": environment.np_random.integers(3),
            "request": 1 if step % 12 == 0 else 0,
        }
        _, _, terminated, truncated, _ = environment.step(action)
        if terminated or truncated:
            environment.reset(seed=step + 8)
        time.sleep(0.03)

    environment.close()


if __name__ == "__main__":
    main()
