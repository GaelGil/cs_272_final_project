import gymnasium as gym
import highway_env

gym.register_envs(
    highway_env,
)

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
