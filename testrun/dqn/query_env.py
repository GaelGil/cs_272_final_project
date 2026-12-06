"""Discrete intent-query environment driven by a frozen continuous MPC."""

from __future__ import annotations

import gym as old_gym
import numpy as np
import torch

from mpc.agent import AgentConfig, build_actor, build_algorithm, load_checkpoint
from env import IntentHighwayMPCEnv, VISIBLE_TRAFFIC_SLOTS


class IntentQueryEnv:
    """One DQN action buys intent information, then the frozen MPC drives once."""

    def __init__(
        self,
        mpc_checkpoint: str,
        seed: int = 0,
        traffic: bool = True,
        query_cost: float = 0.05,
        device: str = "cpu",
        render_mode=None,
    ):
        self.device = torch.device(device)
        self.query_cost = float(query_cost)
        self.drive_env = IntentHighwayMPCEnv(
            seed=seed,
            traffic=traffic,
            render_mode=render_mode,
            intent_mode="manual",
        )
        self.observation_space = self.drive_env.observation_space
        self.action_space = old_gym.spaces.Discrete(VISIBLE_TRAFFIC_SLOTS + 1)
        cfg = AgentConfig(seed=seed, traffic=traffic, intent_mode="manual")
        self.mpc_actor = build_actor(
            self.drive_env.observation_space,
            self.drive_env.action_space,
            cfg,
            self.device,
        )
        self.mpc_algorithm, _ = build_algorithm(None, self.mpc_actor, cfg, self.device)
        load_checkpoint(self.mpc_actor, mpc_checkpoint, self.device)
        self.mpc_actor.eval()
        self.done = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
        self.rhs = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
        self.requests = 0

    def reset(self, **kwargs):
        self.requests = 0
        self.done.zero_()
        self.rhs.zero_()
        return self.drive_env.reset(**kwargs)

    def step(self, request):
        slot = int(np.asarray(request).reshape(-1)[0])
        revealed = self.drive_env.reveal_intent(slot)
        mpc_obs = torch.as_tensor(
            self.drive_env.current_observation(), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            _, action, self.rhs, _ = self.mpc_algorithm.acting_step(
                mpc_obs, self.rhs, self.done, deterministic=True
            )
        next_obs, driving_reward, done, info = self.drive_env.step(
            action.detach().cpu().numpy()
        )
        self.done.fill_(float(done))
        self.requests += int(revealed)
        info = dict(info)
        info.update(
            driving_reward=driving_reward,
            query_cost=self.query_cost if revealed else 0.0,
            revealed_intent=bool(revealed),
            episode_requests=self.requests,
        )
        return next_obs, driving_reward - info["query_cost"], done, info

    def close(self):
        self.drive_env.close()

    def render(self):
        return self.drive_env.render()

    def seed(self, seed=None):
        return self.drive_env.seed(seed)

    @property
    def unwrapped(self):
        return self.drive_env.unwrapped
