import numpy as np

from env.intersection import CustomEnv

# config for deming we can changes these whenever
CONFIG = {
    "initial_vehicle_count": 10,
    "spawn_probability": 0.8,
    "traffic_speed_mean": 9.0,
    "traffic_speed_std": 1.0,
    "draw_intentions": True,
    "destination": None,
}


def main():
    environment = CustomEnv(config=CONFIG, render_mode="human")
    environment.reset(seed=7)

    for step in range(1000):
        re = environment.request_intent(10)  # request 10 eligible cars every step
        print(f"RE: {re}")
        _, _, terminated, truncated, _ = environment.step(
            np.asarray(environment.action_space.sample())
        )
        if terminated or truncated:
            environment.reset(seed=step + 8)

    environment.close()


if __name__ == "__main__":
    main()
