from __future__ import annotations

import gym as old_gym
import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)
import numpy as np

# fixed row count so the observation shape does not change with traffic.
OBS_ROWS = 10
# each kinematics row holds these 7 features; intent envs append intent features after them.
FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]
INTENT_FEATURES = ["intent_known", "intent_left", "intent_straight", "intent_right"]
VISIBLE_TRAFFIC_SLOTS = (
    7  # intersection observation has one ego row plus 7 traffic rows
)

# scenario modifiers can be combined, e.g. "traffic,fast".
# non-default scenarios also turn traffic on.
SCENARIO_MODIFIERS = {"default", "traffic", "fast", "tailgate"}
TRAFFIC_COUNT = 12
TRAFFIC_SPAWN = 1.0
FAST_SPEED = 13.0
TAILGATE_DISTANCE = 3.0
TAILGATE_TIME = 0.5


def parse_scenario(raw: str) -> set[str]:
    """parse comma-separated scenario modifiers."""
    names = {name.strip() for name in raw.split(",") if name.strip()}
    if not names:
        names = {"default"}
    unknown = names - SCENARIO_MODIFIERS
    if unknown:
        raise ValueError(f"unknown scenario modifiers: {sorted(unknown)}")
    if "default" in names and len(names) > 1:
        raise ValueError("default cannot be combined with other scenarios")
    return names


def _flatten_observation(obs: np.ndarray) -> np.ndarray:
    """flatten and pad/truncate the variable-length kinematics tensor."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    # pad missing vehicle rows with zeros so pytorchrl sees a fixed shape.
    if arr.shape[0] < OBS_ROWS:
        pad = np.zeros((OBS_ROWS - arr.shape[0], arr.shape[1]), dtype=np.float32)
        arr = np.vstack((arr, pad))
    elif arr.shape[0] > OBS_ROWS:
        arr = arr[:OBS_ROWS]
    return arr.reshape(-1).copy()


class HighwayMPCEnv:
    """single continuous-action intersection-v2 environment."""

    def __init__(
        self,
        seed: int = 0,
        traffic: bool = False,
        render_mode=None,
        scenario: str = "default",
    ):
        self._pending_seed = seed
        names = parse_scenario(scenario)
        # any non-default scenario needs traffic to be meaningful.
        traffic = traffic or names != {"default"}
        high_traffic = "traffic" in names
        config = {
            "action": {"type": "ContinuousAction"},
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 8,
                "features": FEATURES,
                "flatten": True,
            },
            "initial_vehicle_count": (
                TRAFFIC_COUNT if high_traffic else (5 if traffic else 0)
            ),
            "spawn_probability": (
                TRAFFIC_SPAWN if high_traffic else (0.6 if traffic else 0.0)
            ),
            "duration": 13,
        }
        self.env = gym.make("intersection-v2", config=config, render_mode=render_mode)
        self._fast_speed = FAST_SPEED if "fast" in names else None
        self._tailgate = "tailgate" in names

        # pytorchrl's actors inspect old-gym spaces.
        self.action_space = old_gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.observation_space = old_gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBS_ROWS * len(FEATURES),),
            dtype=np.float32,
        )

    def _reset_raw(self, **kwargs):
        # use the constructor seed only on the first reset.
        if self._pending_seed is not None and "seed" not in kwargs:
            kwargs["seed"] = self._pending_seed
        self._pending_seed = None
        obs, _ = self.env.reset(**kwargs)
        return obs

    def _apply_scenario(self, reset: bool = False):
        """apply fast and tailgating traits to the current traffic."""
        if self._fast_speed is None and not self._tailgate:
            return
        ego = self.unwrapped.vehicle
        if reset and self._fast_speed is not None:
            ego.speed = max(ego.speed, self._fast_speed)
        for vehicle in self.unwrapped.road.vehicles:
            if vehicle is ego:
                continue
            if self._fast_speed is not None:
                vehicle.target_speed = self._fast_speed
                if reset:
                    vehicle.speed = self._fast_speed
            if self._tailgate:
                vehicle.DISTANCE_WANTED = TAILGATE_DISTANCE
                vehicle.TIME_WANTED = TAILGATE_TIME

    def reset(self, **kwargs):
        obs = self._reset_raw(**kwargs)
        self._apply_scenario(reset=True)
        return _flatten_observation(obs)

    def _step_raw(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(2)
        obs, reward, terminated, truncated, info = self.env.step(action)
        # new cars spawned during the step also need the scenario traits.
        self._apply_scenario()
        # highwayenv splits term and trunc; pytorchrl expects one done flag.
        done = bool(terminated or truncated)
        info = dict(info or {})
        rewards = info.get("rewards", {})
        # surface success and crash as stable info keys for evaluation.
        info["is_success"] = bool(rewards.get("arrived_reward", 0.0) > 0.0)
        info["crashed"] = bool(info.get("crashed", False))
        return obs, float(reward), done, info

    def step(self, action):
        obs, reward, done, info = self._step_raw(action)
        return _flatten_observation(obs), reward, done, info

    def close(self):
        self.env.close()

    @property
    def unwrapped(self):
        # the intent env reaches road and observation internals through this.
        return self.env.unwrapped


class IntentHighwayMPCEnv(HighwayMPCEnv):
    """an mpc environment that reveals a fixed route label only after a query.

    ``intent_mode`` is ``manual`` for the DQN-controlled environment,
    ``random`` for partial information, and ``all`` for an oracle evaluation.
    """

    def __init__(
        self,
        seed: int = 0,
        traffic: bool = False,
        render_mode=None,
        intent_mode: str = "manual",
        scenario: str = "default",
    ):
        if intent_mode not in {"manual", "random", "all"}:
            raise ValueError("intent_mode must be 'manual', 'random', or 'all'")
        super().__init__(
            seed=seed,
            traffic=traffic,
            render_mode=render_mode,
            scenario=scenario,
        )
        self.intent_mode = intent_mode
        # keys are object ids; we store the object too so a reused id cannot alias.
        self.known_intents: dict[int, tuple[object, np.ndarray]] = {}
        self.intent_requests = 0
        self._query_rng = np.random.default_rng(seed)
        # the intent env widens each row from 7 features to 11.
        self.observation_space = old_gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBS_ROWS * (len(FEATURES) + len(INTENT_FEATURES)),),
            dtype=np.float32,
        )

    def _visible_objects(self):
        """match HighwayEnv's sorted Kinematics observation order exactly."""
        road = self.unwrapped.road
        observation = self.unwrapped.observation_type
        if road is None:
            return []
        objects = road.close_objects_to(
            self.unwrapped.vehicle,
            self.unwrapped.PERCEPTION_DISTANCE,
            count=observation.vehicles_count - 1,
            see_behind=observation.see_behind,
            sort=observation.order == "sorted",
            vehicles_only=not observation.include_obstacles,
        )
        return list(objects[-(observation.vehicles_count - 1) :])

    @staticmethod
    def _is_vehicle_with_intent(obj) -> bool:
        return hasattr(obj, "destination_direction")

    def _intent_is_known(self, obj) -> bool:
        known = self.known_intents.get(id(obj))
        return known is not None and known[0] is obj

    @staticmethod
    def route_label(vehicle) -> str | None:
        """map this intersection route to a fixed left/straight/right label."""
        entry = exit_ = None
        for start, end, _ in getattr(vehicle, "route", None) or []:
            if start.startswith("o") and end.startswith("ir"):
                entry = int(start[1:])
            if start.startswith("il") and end.startswith("o"):
                exit_ = int(end[1:])
        if entry is None or exit_ is None:
            return None
        return {1: "left", 2: "straight", 3: "right"}.get((exit_ - entry) % 4)

    @classmethod
    def _intent_vector(cls, vehicle) -> np.ndarray | None:
        label = cls.route_label(vehicle)
        if label is None:
            return None
        return np.array(
            [label == "left", label == "straight", label == "right"], dtype=np.float32
        )

    def reveal_intent(self, slot: int) -> bool:
        """remember one visible traffic car's destination; return whether it was new."""
        if not 1 <= int(slot) <= VISIBLE_TRAFFIC_SLOTS:
            return False
        # slot 1 is the first traffic row, matching the intent observation offset.
        objects = self._visible_objects()
        index = int(slot) - 1
        if index >= len(objects) or not self._is_vehicle_with_intent(objects[index]):
            return False
        intent = self._intent_vector(objects[index])
        if intent is None:
            return False
        vehicle_id = id(objects[index])
        if self._intent_is_known(objects[index]):
            return False
        self.known_intents[vehicle_id] = (objects[index], intent)
        self.intent_requests += 1
        return True

    def _random_reveal(self) -> None:
        eligible = [
            slot
            for slot, obj in enumerate(self._visible_objects(), start=1)
            if self._intent_vector(obj) is not None and not self._intent_is_known(obj)
        ]
        # include zero so some steps reveal nothing.
        choice = int(self._query_rng.integers(len(eligible) + 1))
        if choice:
            self.reveal_intent(eligible[choice - 1])

    def _reveal_all(self) -> None:
        for slot in range(1, VISIBLE_TRAFFIC_SLOTS + 1):
            self.reveal_intent(slot)

    def _intent_observation(self, raw_obs: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_obs, dtype=np.float32).reshape(-1, len(FEATURES))
        base = np.zeros((OBS_ROWS, len(FEATURES)), dtype=np.float32)
        base[: min(len(raw), OBS_ROWS)] = raw[:OBS_ROWS]
        # intent columns are appended after the kinematics columns.
        intent = np.zeros((OBS_ROWS, len(INTENT_FEATURES)), dtype=np.float32)
        # row zero is the ego vehicle; traffic rows start at slot 1.
        for slot, obj in enumerate(self._visible_objects(), start=1):
            if slot > VISIBLE_TRAFFIC_SLOTS or not self._intent_is_known(obj):
                continue
            intent[slot] = (1.0, *self.known_intents[id(obj)][1])
        return np.concatenate((base, intent), axis=1).reshape(-1).copy()

    def current_observation(self) -> np.ndarray:
        """return the current partial-intent observation without advancing time."""
        return self._intent_observation(self.unwrapped.observation_type.observe())

    def reset(self, **kwargs):
        self.known_intents.clear()
        self.intent_requests = 0
        raw_obs = self._reset_raw(**kwargs)
        self._apply_scenario(reset=True)
        # random and all preload intents; manual waits for the query dqn.
        if self.intent_mode == "random":
            self._random_reveal()
        elif self.intent_mode == "all":
            self._reveal_all()
        return self._intent_observation(raw_obs)

    def step(self, action):
        raw_obs, reward, done, info = self._step_raw(action)
        # reveal after the move so the intent matches the new observation.
        if not done:
            if self.intent_mode == "random":
                self._random_reveal()
            elif self.intent_mode == "all":
                self._reveal_all()
        info["intent_requests"] = self.intent_requests
        return self._intent_observation(raw_obs), reward, done, info
