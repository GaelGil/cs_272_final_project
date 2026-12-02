"""Custom environments for the CS 272 project."""

import gymnasium as gym

from .intersection import CustomEnv

gym.register(
    id="cs272-intent-intersection-v0",
    entry_point="env.intersection:CustomEnv",
)

__all__ = ["CustomEnv"]
