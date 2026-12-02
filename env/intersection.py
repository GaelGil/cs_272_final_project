from __future__ import annotations

import math

import gymnasium as gym
import highway_env
import numpy as np
import pygame
from highway_env.envs.intersection_env import IntersectionEnv
from highway_env.vehicle.kinematics import Vehicle

gym.register_envs(highway_env)


class CustomEnv(IntersectionEnv):
    """HighwayEnv intersection with optional visual intent messages."""

    @classmethod
    def default_config(cls):
        """just a default config"""
        config = super().default_config()
        config.update(
            {
                "traffic_speed_mean": 8.0,
                "traffic_speed_std": 1.0,
                "traffic_speed_min": 2.0,
                "traffic_speed_max": 10.0,
                "draw_intentions": True,
                "intent_overlay_mode": "all",  # none, requested, all
                "intent_arrow_length": 12.0,
                "intent_destination_tilt": 0.2,
                "intent_lookahead_seconds": 2.0,
                "max_requestable_vehicles": 4,
            }
        )
        return config

    def __init__(self, config=None, render_mode="human"):
        self._pending_request = 0
        self._requested_vehicle = None
        super().__init__(config=config, render_mode=render_mode)

    def _spawn_vehicle(self, *args, **kwargs):
        """spawn a car and set its speed accordingly to env"""
        vehicle = super()._spawn_vehicle(*args, **kwargs)
        if vehicle is None:
            return None

        speed = self.np_random.normal(
            self.config["traffic_speed_mean"], self.config["traffic_speed_std"]
        )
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
        """reset the env"""
        self._pending_request = 0
        self._requested_vehicle = None
        super()._reset()

    def _requestable_vehicles(self):
        """
        list of requestable vehicles
        """
        vehicles = [v for v in self.road.vehicles if v is not self.vehicle]
        vehicles.sort(key=lambda v: np.linalg.norm(v.position - self.vehicle.position))
        return vehicles[: self.config["max_requestable_vehicles"]]

    def request_intent(self, target: int = 0) -> None:
        """request a nearest-vehicle slot before the next driving step."""
        self._pending_request = max(0, int(target))

    def step(self, action):
        """
        basic step function
        """
        vehicles = self._requestable_vehicles()
        target_index = self._pending_request - 1
        requested = (
            vehicles[target_index] if 0 <= target_index < len(vehicles) else None
        )
        self._requested_vehicle = None
        self._pending_request = 0

        obs, reward, terminated, truncated, info = super().step(action)
        if requested in self.road.vehicles:
            self._requested_vehicle = requested
        info["requested_vehicle_intent"] = self._intent(self._requested_vehicle)
        info["request_target"] = (
            target_index + 1 if self._requested_vehicle is not None else 0
        )
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def _intent(self, vehicle: Vehicle | None) -> str | None:
        """get intent"""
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
            longitudinal, _ = vehicle.lane.local_coordinates(vehicle.position)
            remaining = vehicle.lane.length - longitudinal
            lookahead = max(vehicle.speed, 0) * self.config["intent_lookahead_seconds"]
            if remaining > lookahead:
                return "proceed"
            lane_from, lane_to, _ = connection

        if lane_from.startswith("ir") and lane_to.startswith("il"):
            turn = (int(lane_to[2:]) - int(lane_from[2:])) % 4
            return {1: "left", 2: "proceed", 3: "right"}.get(turn)
        return None

    def _overlay_vehicles(self):
        if not self.config["draw_intentions"]:
            return []
        if self.config["intent_overlay_mode"] == "all":
            return [v for v in self.road.vehicles if v is not self.vehicle]
        if (
            self.config["intent_overlay_mode"] == "requested"
            and self._requested_vehicle in self.road.vehicles
        ):
            return [self._requested_vehicle]
        return []

    def render(self):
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
        pygame.draw.polygon(surface, color, [end, arrow_left, arrow_right])
