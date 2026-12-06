"""pytorchrl DDQN wiring for intent-query actions."""

from __future__ import annotations

import torch
from pytorchrl.agent.actors.off_policy_actor import OffPolicyActor
from pytorchrl.agent.algorithms.off_policy.ddqn import DDQN
from pytorchrl.agent.storages import ReplayBuffer


class ProjectDDQN(DDQN):
    """Compatibility shim for pytorchrl 3.2.15's incomplete DDQN ABC wiring."""

    @property
    def gamma(self): return self._gamma

    @property
    def start_steps(self): return self._start_steps

    @property
    def num_epochs(self): return self._num_epochs

    @property
    def update_every(self): return self._update_every

    @property
    def num_mini_batch(self): return self._num_mini_batch

    @property
    def mini_batch_size(self): return self._mini_batch_size

    @property
    def test_every(self): return self._test_every

    @property
    def num_test_episodes(self): return self._num_test_episodes

    def update_algorithm_parameter(self, parameter_name, new_parameter_value, *args):
        return self.update_algo_parameter(parameter_name, new_parameter_value)


def build_query_dqn(observation_space, action_space, device, lr: float = 1e-4):
    actor_factory = OffPolicyActor.create_factory(
        input_space=observation_space,
        action_space=action_space,
        algorithm_name="DDQN",
        num_critics=1,
    )
    actor = actor_factory(device)
    algorithm_factory, _ = ProjectDDQN.create_factory(
        lr=lr, start_steps=1_000, update_every=4, num_updates=1,
        mini_batch_size=64, initial_epsilon=1.0, epsilon_decay=0.9995,
        target_update_interval=1,
    )
    algorithm = algorithm_factory(device, actor, None)
    buffer = ReplayBuffer.create_factory(50_000)(device, actor, algorithm, None)
    return actor, algorithm, buffer


def greedy_query_action(actor, observation: torch.Tensor, done: torch.Tensor) -> int:
    with torch.no_grad():
        scores = actor.get_q_scores(observation, {}, done)["q1"]
    return int(torch.argmax(scores, dim=1).item())
