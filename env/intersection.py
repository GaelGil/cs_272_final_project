"""custom intersection environment with intent arrows."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pygame
from highway_env.envs.common.graphics import EnvViewer
from highway_env.envs.intersection_env import IntersectionEnv
from highway_env.vehicle.kinematics import Vehicle


class CustomEnv(IntersectionEnv):
    """intersection env that lets the ego car ask nearby cars for intent."""

    @classmethod
    def default_config(cls):
        """return the default config with our traffic and intent settings."""
        config = super().default_config()
        config.update(
            {
                "traffic_speed_mean": 8.0,
                "traffic_speed_std": 1.0,
                "traffic_speed_min": 2.0,
                "traffic_speed_max": 10.0,
                "draw_intentions": True,
                "scaling": 5.5,
                "intent_arrow_length": 12.0,
                "intent_destination_tilt": 0.2,  # tilt slightly toward the destination
                "max_requestable_vehicles": 10,
                "intent_lookahead_seconds": 2.0,
                "request_cost": 0.05,
            }
        )
        return config

    def __init__(self, config=None, render_mode="human"):
        """create the environment with the given config and render mode."""
        super().__init__(config=config, render_mode=render_mode)

    def define_spaces(self):
        """define drive actions, request choices, and the message space."""
        super().define_spaces()
        self.num_prox_cars = int(self.config["max_requestable_vehicles"])
        self.action_space = gym.spaces.Dict(
            {
                "drive": self.action_space,
                "request": gym.spaces.Discrete(self.num_prox_cars + 1),
            }
        )
        self.observation_space = gym.spaces.Dict(
            {
                "obs": self.observation_space,
                "msg": gym.spaces.Box(0.0, 1.0, (self.num_prox_cars, 5), np.float32),
            }
        )

    def _spawn_vehicle(self, *args, **kwargs):
        """spawn a car and set its speed from the traffic config."""
        vehicle = super()._spawn_vehicle(*args, **kwargs)
        if vehicle is None:
            return None

        speed = self.np_random.normal(
            self.config["traffic_speed_mean"], self.config["traffic_speed_std"]
        )
        # keep the sampled speed inside the configured range
        vehicle.speed = float(
            np.clip(
                speed,
                self.config["traffic_speed_min"],
                self.config["traffic_speed_max"],
            )
        )
        vehicle.target_speed = vehicle.speed
        return vehicle

    def _reset(self):
        """clear any pending request before the base reset."""
        self._request = None
        super()._reset()

    def _requestable_vehicles(self):
        """return visible cars, closest first, up to the request limit."""
        visible = self.road.close_vehicles_to(
            self.vehicle, self.PERCEPTION_DISTANCE, see_behind=False, sort=False
        )
        surface = self.viewer.sim_surface if self.viewer else None
        center = (
            surface.centering_position if surface else self.config["centering_position"]
        )
        scale = surface.scaling if surface else self.config["scaling"]
        size = (
            np.array([self.config["screen_width"], self.config["screen_height"]])
            / scale
        )
        camera = self.viewer.window_position() if self.viewer else self.vehicle.position
        lower = camera - size * center
        upper = lower + size
        # only keep cars inside the camera view
        visible = [
            v for v in visible if np.all((lower <= v.position) & (v.position < upper))
        ]
        visible.sort(key=lambda v: np.linalg.norm(v.position - self.vehicle.position))
        return visible[: self.config["max_requestable_vehicles"]]

    def request_intent(self, target: int = 0) -> list[str | None]:
        """ask up to target closest visible cars for their intent."""
        cars = self._requestable_vehicles()[: max(0, target)]
        self._request = [(car, self._intent(car)) for car in cars]
        if cars and self.viewer is not None:
            self.render()
        return [reply for _, reply in self._request]

    def step(self, action):
        """step the base env and charge the request cost."""
        requests = self._request or []
        self._request = None
        obs, reward, terminated, truncated, info = super().step(action)
        reward -= self.config["request_cost"] * len(requests)
        info["cars_asked"] = len(requests)
        return obs, reward, terminated, truncated, info

    def _intent(self, vehicle: Vehicle | None) -> str | None:
        """return the turn or yield intent for one car."""
        if vehicle is None or vehicle.crashed or not getattr(vehicle, "route", None):
            return None
        if getattr(vehicle, "is_yielding", False):
            return "yield"

        lane_from, lane_to, _ = vehicle.lane_index
        if lane_from.startswith("il") and lane_to.startswith("o"):
            return "proceed"

        if lane_from.startswith("o") and lane_to.startswith("ir"):
            connection = next(
                (
                    lane
                    for lane in vehicle.route
                    if lane[0] == lane_to and lane[1].startswith("il")
                ),
                None,
            )
            if connection is None:
                return None
            lane_from, lane_to, _ = connection

        if lane_from.startswith("ir") and lane_to.startswith("il"):
            turn = (int(lane_to[2:]) - int(lane_from[2:])) % 4
            return {1: "left", 2: "proceed", 3: "right"}.get(turn)
        return None

    def _overlay_vehicles(self):
        """return the cars whose intent arrows should be drawn."""
        return (
            [car for car, _ in self._request]
            if self._request and self.config["draw_intentions"]
            else []
        )

    def render(self):
        """render the env and draw intent arrows for requested cars."""
        if self.render_mode == "rgb_array" and self.viewer is None:
            self.viewer = EnvViewer(self)
            self.viewer.enabled = True
        image = super().render()
        if self.viewer is None:
            return image

        surface = self.viewer.sim_surface
        for vehicle in self._overlay_vehicles():
            self._draw_intent(surface, vehicle)

        if not self.viewer.offscreen:
            self.viewer.screen.blit(surface, (0, 0))
            pygame.display.flip()
        return self.viewer.get_image()

    def _draw_intent(self, surface, vehicle: Vehicle):
        """draw one intent arrow on the simulation surface."""
        maneuver = self._intent(vehicle)
        if maneuver is None:
            return
        forward = np.asarray(vehicle.direction, dtype=float)
        forward /= max(np.linalg.norm(forward), 1e-6)
        left = np.array([forward[1], -forward[0]])

        if maneuver == "left":
            intent_direction = left
            start_offset = left * (vehicle.WIDTH / 2 + 1.0)
        elif maneuver == "right":
            intent_direction = -left
            start_offset = -left * (vehicle.WIDTH / 2 + 1.0)
        else:
            intent_direction = forward
            start_offset = forward * (vehicle.LENGTH / 2 + 1.0)

        destination = np.asarray(vehicle.destination_direction, dtype=float)
        if maneuver in {"left", "right"} and np.linalg.norm(destination) > 1e-6:
            destination /= np.linalg.norm(destination)
            tilt = float(self.config["intent_destination_tilt"])
            intent_direction = (1.0 - tilt) * intent_direction + tilt * destination
            intent_direction /= max(np.linalg.norm(intent_direction), 1e-6)

        start_world = vehicle.position + start_offset
        end_world = start_world + intent_direction * self.config["intent_arrow_length"]
        start = tuple(map(int, surface.vec2pix(start_world)))
        end = tuple(map(int, surface.vec2pix(end_world)))
        color = (255, 185, 35) if maneuver == "yield" else (55, 220, 90)
        pygame.draw.line(surface, color, start, end, width=5)
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        head = 12
        arrow_left = (
            end[0] - head * math.cos(angle - math.pi / 6),
            end[1] - head * math.sin(angle - math.pi / 6),
        )
        arrow_right = (
            end[0] - head * math.cos(angle + math.pi / 6),
            end[1] - head * math.sin(angle + math.pi / 6),
        )
        # draw a simple filled arrow head
        pygame.draw.polygon(surface, color, [end, arrow_left, arrow_right])
