"""structured, no leak kinematic observations for the intersection."""

from __future__ import annotations

import numpy as np

from env.intersection import CustomEnv

INTENT_FEATURES = 5
EGO_FEATURES = 10
CAR_FEATURES = 9
POSITION_SCALE = 50.0
VELOCITY_SCALE = 12.0
DESTINATION_SCALE = 100.0


def _basis(heading: float) -> tuple[np.ndarray, np.ndarray]:
    """return the forward and left unit vectors for a heading."""
    forward = np.array([np.cos(heading), np.sin(heading)], dtype=np.float32)
    left = np.array([-forward[1], forward[0]], dtype=np.float32)
    return forward, left


def _coordinates(vector: np.ndarray, forward: np.ndarray, left: np.ndarray):
    """project a vector onto the forward and left axes."""
    return float(np.dot(vector, forward)), float(np.dot(vector, left))


def _clip(value: float, scale: float) -> float:
    """scale a value and clip it to the range used by the model."""
    return float(np.clip(value / scale, -1.0, 1.0))


def physical_feature_size(max_cars: int) -> int:
    """return the flat feature size for the ego and visible cars."""
    return EGO_FEATURES + max_cars * CAR_FEATURES


def extract_physical_state(env: CustomEnv) -> np.ndarray:
    """return a fixed size ego relative state without route leakage."""
    ego = env.vehicle
    forward, left = _basis(float(ego.heading))
    ego_forward_velocity, ego_lateral_velocity = _coordinates(
        np.asarray(ego.velocity, dtype=np.float32), forward, left
    )

    destination = np.asarray(ego.destination, dtype=np.float32) - np.asarray(
        ego.position, dtype=np.float32
    )
    destination_direction = np.asarray(
        ego.destination_direction, dtype=np.float32
    )
    destination_forward, destination_lateral = _coordinates(
        destination, forward, left
    )
    direction_forward, direction_lateral = _coordinates(
        destination_direction, forward, left
    )
    duration = max(float(env.config["duration"]), 1.0)
    ego_features = [
        _clip(float(ego.speed), VELOCITY_SCALE),
        _clip(ego_forward_velocity, VELOCITY_SCALE),
        _clip(ego_lateral_velocity, VELOCITY_SCALE),
        float(np.sin(ego.heading)),
        float(np.cos(ego.heading)),
        _clip(destination_forward, DESTINATION_SCALE),
        _clip(destination_lateral, DESTINATION_SCALE),
        float(np.clip(direction_forward, -1.0, 1.0)),
        float(np.clip(direction_lateral, -1.0, 1.0)),
        float(np.clip(float(env.time) / duration, 0.0, 1.0)),
    ]

    cars = env._requestable_vehicles()
    car_features: list[float] = []
    # keep a fixed number of car slots so the model input never changes size
    for index in range(env.num_prox_cars):
        if index >= len(cars):
            car_features.extend([0.0] * CAR_FEATURES)
            continue
        car = cars[index]
        relative_position = np.asarray(car.position, dtype=np.float32) - np.asarray(
            ego.position, dtype=np.float32
        )
        relative_velocity = np.asarray(car.velocity, dtype=np.float32) - np.asarray(
            ego.velocity, dtype=np.float32
        )
        position_forward, position_lateral = _coordinates(
            relative_position, forward, left
        )
        velocity_forward, velocity_lateral = _coordinates(
            relative_velocity, forward, left
        )
        relative_heading = float(car.heading - ego.heading)
        car_features.extend(
            [
                1.0,
                _clip(position_forward, POSITION_SCALE),
                _clip(position_lateral, POSITION_SCALE),
                _clip(velocity_forward, VELOCITY_SCALE),
                _clip(velocity_lateral, VELOCITY_SCALE),
                _clip(float(car.speed), VELOCITY_SCALE),
                float(np.sin(relative_heading)),
                float(np.cos(relative_heading)),
                _clip(float(np.linalg.norm(relative_position)), POSITION_SCALE),
            ]
        )

    return np.asarray(ego_features + car_features, dtype=np.float32)


def extract_state(
    env: CustomEnv, intents: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """return physical features and the aligned requested intent matrix."""
    if intents is None:
        intents = np.zeros((env.num_prox_cars, INTENT_FEATURES), dtype=np.float32)
    intents = np.asarray(intents, dtype=np.float32)
    expected = (env.num_prox_cars, INTENT_FEATURES)
    if intents.shape != expected:
        raise ValueError(f"expected intents with shape {expected}, got {intents.shape}")
    return extract_physical_state(env), intents
