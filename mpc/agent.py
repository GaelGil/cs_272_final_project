from __future__ import annotations

from dataclasses import dataclass

import torch
from pytorchrl.agent.actors import ModelBasedPlannerActor
from pytorchrl.agent.algorithms.model_based.mpc_cem import MPC_CEM
from pytorchrl.agent.env import VecEnv
from pytorchrl.agent.storages import MBReplayBuffer

from env import HighwayMPCEnv, IntentHighwayMPCEnv


@dataclass
class AgentConfig:
    seed: int = 0
    traffic: bool = False
    horizon: int = 8
    n_planner: int = 16
    k_best: int = 4
    iter_update_steps: int = 3
    start_steps: int = 500
    update_every: int = 250
    mb_epochs: int = 10
    mini_batch_size: int = 64
    buffer_size: int = 20_000
    dynamics_lr: float = 3e-4
    action_noise: float = 0.1
    epsilon: float = 1e-3
    update_alpha: float = 0.0
    max_grad_norm: float = 0.5
    intent_mode: str = "none"
    scenario: str = "default"


def make_vec_env(
    seed: int,
    traffic: bool,
    log_dir: str | None = None,
    intent_mode: str = "none",
    scenario: str = "default",
):
    """create a single-environment pytorchrl VecEnv and its old gym spaces."""
    env_cls = IntentHighwayMPCEnv if intent_mode != "none" else HighwayMPCEnv
    env_kwargs = {"seed": seed, "traffic": traffic, "scenario": scenario}
    if intent_mode != "none":
        env_kwargs["intent_mode"] = intent_mode
    # the factory returns (make_vec_env, action_space, observation_space).
    factory, action_space, observation_space = VecEnv.create_factory(
        env_fn=env_cls,
        env_kwargs=env_kwargs,
        vec_env_size=1,
        log_dir=log_dir,
    )
    return factory(), observation_space, action_space


def build_actor(observation_space, action_space, cfg: AgentConfig, device):
    actor_factory = ModelBasedPlannerActor.create_factory(
        input_space=observation_space,
        action_space=action_space,
        algorithm_name="MPC_CEM",
        horizon=cfg.horizon,
        n_planner=cfg.n_planner,
    )
    return actor_factory(device)


def build_algorithm(envs, actor, cfg: AgentConfig, device):
    algorithm_factory, algorithm_name = MPC_CEM.create_factory(
        lr=cfg.dynamics_lr,
        start_steps=cfg.start_steps,
        update_every=cfg.update_every,
        mb_epochs=cfg.mb_epochs,
        action_noise=cfg.action_noise,
        mini_batch_size=cfg.mini_batch_size,
        ub=1.0,
        lb=-1.0,
        k_best=cfg.k_best,
        epsilon=cfg.epsilon,
        update_alpha=cfg.update_alpha,
        max_grad_norm=cfg.max_grad_norm,
        iter_update_steps=cfg.iter_update_steps,
        test_every=10,
        num_test_episodes=1,
    )
    return algorithm_factory(device, actor, envs), algorithm_name


def build_buffer(cfg: AgentConfig, device, actor, algorithm, envs):
    buffer_factory = MBReplayBuffer.create_factory(cfg.buffer_size)
    return buffer_factory(device, actor, algorithm, envs)


def build_runtime(cfg: AgentConfig, device, log_dir: str | None = None):
    envs, observation_space, action_space = make_vec_env(
        seed=cfg.seed,
        traffic=cfg.traffic,
        log_dir=log_dir,
        intent_mode=cfg.intent_mode,
        scenario=cfg.scenario,
    )
    actor = build_actor(observation_space, action_space, cfg, device)
    algorithm, algorithm_name = build_algorithm(envs, actor, cfg, device)
    return envs, actor, algorithm, algorithm_name


def save_checkpoint(actor, path: str):
    torch.save(actor.state_dict(), path)


def load_checkpoint(actor, path: str, device):
    state = torch.load(path, map_location=device, weights_only=True)
    actor.load_state_dict(state)
    return actor
