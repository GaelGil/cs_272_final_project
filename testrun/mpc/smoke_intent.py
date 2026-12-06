"""Print and validate one HighwayEnv traffic route label."""

from __future__ import annotations

import numpy as np

from env import IntentHighwayMPCEnv, OBS_WIDTH, VISIBLE_TRAFFIC_SLOTS


def main():
    env = IntentHighwayMPCEnv(seed=0, traffic=True, intent_mode="manual")
    observation = env.reset()
    slot = next(
        (
            i
            for i in range(1, VISIBLE_TRAFFIC_SLOTS + 1)
            if observation[i * OBS_WIDTH] > 0.0
        ),
        None,
    )
    if slot is None or not env.reveal_intent(slot):
        raise RuntimeError("seed produced no queryable traffic vehicle")
    vehicle = env._visible_objects()[slot - 1]
    shown = env.current_observation().reshape(-1, OBS_WIDTH)[slot, -3:]
    print(f"slot={slot} route={vehicle.route} label={env.route_label(vehicle)} shown={shown}")
    env.step(np.zeros(2, dtype=np.float32))
    env.close()


if __name__ == "__main__":
    main()
