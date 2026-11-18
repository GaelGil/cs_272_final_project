import math

import gymnasium as gym
import highway_env
import numpy as np
import pygame

gym.register_envs(
    highway_env,
)


def get_vehicle_intetion(vehicle) -> tuple:
    """https://highway-env.farama.org/dynamics/vehicle/behavior/"""
    acceleration = vehicle.action["acceleration"]
    steering = vehicle.action["steering"]
    speed = vehicle.speed
    angle = vehicle.heading + steering
    direction = np.array([math.cos(angle), math.sin(angle)])
    if acceleration < -0.2:
        direction = -direction
    return acceleration, direction, speed


def draw_intentions(env, surface):
    base_env = env.unwrapped
    for vehicle in base_env.road.vehicles:
        start = surface.vec2pix(vehicle.position)
        accel, direction, _ = get_vehicle_intetion(vehicle=vehicle)
        end_world = vehicle.position + direction * abs(accel * 2)
        end = surface.vec2pix(end_world)
        color = (255, 0, 0) if vehicle is base_env.vehicle else (255, 255, 0)
        pygame.draw.line(
            surface=surface, color=color, start_pos=start, end_pos=end, width=4
        )

        angle = np.arctan2(end[1] - start[1], end[0] - start[0])
        arrow_size = 10
        left = (
            end[0] - arrow_size * math.cos(angle - math.pi / 6),
            end[1] - arrow_size * math.sin(angle - math.pi / 6),
        )

        right = (
            end[0] - arrow_size * math.cos(angle + math.pi / 6),
            end[1] - arrow_size * math.sin(angle + math.pi / 6),
        )

        pygame.draw.polygon(surface, color, [end, left, right])


def enable_intention_overlay(env):

    def draw_overlay(panel, surface):
        draw_intentions(env, surface)

    viewer = env.unwrapped.viewer
    viewer.env.unwrapped.viewer.set_agent_display(draw_overlay)
    viewer.screen = pygame.display.set_mode(viewer.sim_surface.get_size())
    env.render()


# Initialise the environment
env = gym.make(
    "intersection-v2",
    config={
        "observation": {
            "type": "Kinematics",
            "observe_intentions": True,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        },
        "neighbour_vehicles_connected_lanes": True,
    },
    render_mode="human",
)

obs, info = env.reset()
enable_intention_overlay(env)
for _ in range(1000):
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()


env.close()
