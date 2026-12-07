from __future__ import annotations

import gym as old_gym
import numpy as np
import torch

from env import VISIBLE_TRAFFIC_SLOTS, IntentHighwayMPCEnv
from mpc.agent import AgentConfig, build_actor, build_algorithm, load_checkpoint

# terminal bonuses are additive on top of highwayenv's own arrival and crash rewards.
SUCCESS_BONUS = 5.0
CRASH_PENALTY = 10.0
TIMEOUT_PENALTY = 2.0


class IntentQueryEnv:
    """one dqn action buys intent information, then the frozen mpc drives once."""

    def __init__(
        self,
        mpc_checkpoint: str,
        seed: int = 0,
        traffic: bool = True,
        query_cost: float = 0.05,
        device: str = "cpu",
        render_mode=None,
        scenario: str = "default",
    ):
        self.device = torch.device(device)
        self.query_cost = float(query_cost)
        self.drive_env = IntentHighwayMPCEnv(
            seed=seed,
            traffic=traffic,
            render_mode=render_mode,
            intent_mode="manual",
            scenario=scenario,
        )
        self.observation_space = self.drive_env.observation_space
        # action 0 means no query; actions 1 to 7 query that visible traffic slot.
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
        # the mpc plans from the observation after the reveal.
        mpc_obs = torch.as_tensor(
            self.drive_env.current_observation(),
            dtype=torch.float32,
            device=self.device,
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
        success = bool(info.get("is_success", False))
        crashed = bool(info.get("crashed", False))
        # a truncated episode that neither arrived nor crashed is a timeout.
        timeout = bool(done and not success and not crashed)
        reward = (
            driving_reward
            + SUCCESS_BONUS * success
            - CRASH_PENALTY * crashed
            - TIMEOUT_PENALTY * timeout
            - (self.query_cost if revealed else 0.0)
        )
        info.update(
            driving_reward=driving_reward,
            query_cost=self.query_cost if revealed else 0.0,
            revealed_intent=bool(revealed),
            episode_requests=self.requests,
            timeout=timeout,
            shaped_reward=reward,
        )
        return next_obs, reward, done, info

    def close(self):
        self.drive_env.close()
