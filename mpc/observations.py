import numpy as np
from PIL import Image


KINEMATICS_SHAPE = (11, 12)  # ego and ten requestable cars
FEATURES = ("presence", "x", "y", "vx", "vy", "cos_h", "sin_h")
INTENTS = ("left", "proceed", "right", "yield")


def frame(env):
    return np.array(Image.fromarray(env.render()).resize((84, 84), Image.Resampling.BILINEAR))


def kinematics(env):
    """Vehicle motion plus only the intents explicitly requested this step."""
    if env.config["max_requestable_vehicles"] != KINEMATICS_SHAPE[0] - 1:
        raise ValueError("kinematics expects ten requestable vehicles")
    result = np.zeros(KINEMATICS_SHAPE, dtype=np.float32)
    requested = {id(car): intent for car, intent in (env._request or [])}
    cars = [env.vehicle, *env._requestable_vehicles()]
    for index, car in enumerate(cars[: KINEMATICS_SHAPE[0]]):
        values = car.to_dict(None if index == 0 else env.vehicle, observe_intentions=False)
        result[index, :7] = [values[name] for name in FEATURES]
        result[index, 1:3] = np.clip(result[index, 1:3] / 100, -1, 1)
        result[index, 3:5] = np.clip(result[index, 3:5] / 20, -1, 1)
        if index and id(car) in requested:
            result[index, 7] = 1
            if requested[id(car)] in INTENTS:
                result[index, 8 + INTENTS.index(requested[id(car)])] = 1
    return result


def driving_input(env, mode, previous=None):
    if mode == "kinematics":
        return kinematics(env)
    if mode == "image":
        current = frame(env)
        return np.stack((current if previous is None else previous, current))
    raise ValueError(f"unknown observation mode: {mode}")
