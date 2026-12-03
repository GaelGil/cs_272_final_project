"""https://docs.jaxstack.ai/en/latest/JAX_time_series_classification.html"""

from typing import Any

import embodied.jax.nets as nn
from gymnasium import spaces
import jax
import jax.numpy as jnp
from flax import nnx
import optax

import numpy as np
import matplotlib.pyplot as plt


class QNetwork(nnx.Module):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_dim: int,
        net_arch: list[int] | None = None,
        normalize_images: bool = True,
        rngs: nnx.Rngs,
        nnx.Module,
    ):


        self.conv_1 = nnx.Conv(
                    in_features=1, out_features=64, kernel_size=3, padding="SAME", rngs=rngs
                )
        self.layer_norm_1 = nnx.LayerNorm(num_features=64, epsilon=0.001, rngs=rngs)

        self.conv_2 = nnx.Conv(
                    in_features=64, out_features=64, kernel_size=3, padding="SAME", rngs=rngs
                )
        self.layer_norm_2 = nnx.LayerNorm(num_features=64, epsilon=0.001, rngs=rngs)

        self.conv_3 = nnx.Conv(
                    in_features=64, out_features=64, kernel_size=3, padding="SAME", rngs=rngs
                )
        self.layer_norm_3 = nnx.LayerNorm(num_features=64, epsilon=0.001, rngs=rngs)

        self.linear = nnx.Linear(in_features=512, out_features=actions, rngs=rngs)

    def __call__(self, observation: jax.Array):
        x = self.conv_1(observation)
        x = self.layer_norm_1(x)
        x = jax.nn.relu(x)

        x = self.conv_2(x)
        x = self.layer_norm_2(x)
        x = jax.nn.relu(x)

        x = self.conv_3(x)
        x = self.layer_norm_3(x)
        x = jax.nn.relu(x)

        x = jnp.mean(x, axis=(1,))
        x = self.linear(x)
        x = jax.nn.softmax(x)
        return x


    def _predict(self, observation):
        action  = self(observation)
        return action

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_arch,
                features_dim=self.features_dim,
                activation_fn=self.activation_fn,
                features_extractor=self.features_extractor,
            )
        )
        return data


class DQNNetwork:
    def __init__(
        self,
        qnetwork: QNetwork,
        qnetwork_target: QNetwork,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: float,
        net_arch: list[int] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        features_extractor_class=FlattenExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        normalize_images: bool = True,
        optimizer_class: type[nn.optim.Optimizer] = nn.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
    ) -> None:

        self.q_net = qnetwork
        self.q_net_target = qnetwork_target
        self.q_net_target.load_state_dict(self.q_net.state_dict())
        self.q_net_target.set_training_mode(False)

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(  # type: ignore[call-arg]
            self.q_net.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )



    def forward(self, obs, deterministic: bool = True):
        return self._predict(obs, deterministic=deterministic)

    def _predict(self, obs, deterministic: bool = True):
        return self.q_net._predict(obs, deterministic=deterministic)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()

        data.update(
            dict(
                net_arch=self.net_args["net_arch"],
                activation_fn=self.net_args["activation_fn"],
                lr_schedule=self._dummy_schedule,  # dummy lr schedule, not needed for loading policy alone
                optimizer_class=self.optimizer_class,
                optimizer_kwargs=self.optimizer_kwargs,
                features_extractor_class=self.features_extractor_class,
                features_extractor_kwargs=self.features_extractor_kwargs,
            )
        )
        return data
