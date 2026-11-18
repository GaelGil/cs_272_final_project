import math

import gymnasium as gym
import highway_env
import pygame

gym.register_envs(
    highway_env,
)


def draw_intentions(env, surface):
    base_env = env.unwrapped
    for vehicle in base_env.road.vehicles:
        start = surface.vec2pix(vehicle.position)
        direction = vehicle.destination_direction
        if not direction.any():
            continue
        end_world = vehicle.position + direction * 10
        end = surface.vec2pix(end_world)
        color = (255, 0, 0) if vehicle is base_env.vehicle else (255, 255, 0)
        pygame.draw.line(
            surface=surface, color=color, start_pos=start, end_pos=end, width=4
        )

        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        arrow_size = 12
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
    # The viewer calls this for every frame, including frames inside env.step().
    font = pygame.font.Font(None, 28)

    def draw_overlay(panel, surface):
        draw_intentions(env, surface)
        panel.fill((25, 25, 25))
        for row, (text, color) in enumerate(
            [
                ("Destination directions", (255, 255, 255)),
                ("Red: controlled vehicle", (255, 0, 0)),
                ("Yellow: other traffic", (255, 255, 0)),
                ("Arrows point toward each destination.", (220, 220, 220)),
            ]
        ):
            panel.blit(font.render(text, True, color), (20, 20 + row * 36))

    env.unwrapped.viewer.set_agent_display(draw_overlay)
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
