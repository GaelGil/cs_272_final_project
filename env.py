import math

import gymnasium as gym
import highway_env
import pygame

gym.register_envs(
    highway_env,
)


def get_vehicle_action(vehicle) -> tuple[float, float]:
    """https://highway-env.farama.org/dynamics/vehicle/behavior/"""
    acceleration = vehicle.action["acceleration"]
    steering = vehicle.action["steering"]

    # if acceleration < 0.2:
    #     speed = "SLOW"
    # elif acceleration > 0.2:
    #     speed = "FAST"
    # else:
    #     speed = "NEUTRAL"

    # if steering > 0.05:
    #     direction = "RIGHT"
    # elif steering > 0.05:
    #     direction = "LEFT"
    # else:
    #     direction = "NEUTRAL"

    return acceleration, steering


def draw_intentions(env, surface):
    base_env = env.unwrapped
    for vehicle in base_env.road.vehicles:
        start = surface.vec2pix(vehicle.position)
        speed, direction = get_vehicle_action(vehicle=vehicle)
        # direction = vehicle.destination_direction
        # if not direction.any():
        #     continue
        end_world = vehicle.position + direction * 10
        end = surface.vec2pix(end_world)
        color = (255, 0, 0) if vehicle is base_env.vehicle else (255, 255, 0)
        pygame.draw.line(
            surface=surface, color=color, start_pos=start, end_pos=end, width=4
        )

        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        arrow_size = speed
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

# Reset the environment to generate the first observation
obs, info = env.reset()
enable_intention_overlay(env)
for _ in range(1000):
    # this is where you would insert your policy
    action = env.action_space.sample()

    # step (transition) through the environment with the action
    # receiving the next observation, reward and if the episode has terminated or truncated
    obs, reward, terminated, truncated, info = env.step(action)

    # If the episode has ended then we can reset to start a new episode
    if terminated or truncated:
        obs, info = env.reset()


env.close()
