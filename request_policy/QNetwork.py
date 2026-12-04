import jax
import jax.numpy as jnp
from flax import nnx
from gymnasium import spaces


class QNetwork(nnx.Module):
    """Standard CNN with some layer norm"""

    def __init__(self, action_space: spaces.Discrete, rngs: nnx.Rngs):
        self.conv_1 = nnx.Conv(3, 64, kernel_size=(3, 3), strides=2, rngs=rngs)
        self.layer_norm_1 = nnx.LayerNorm(64, epsilon=0.001, rngs=rngs)
        self.conv_2 = nnx.Conv(64, 64, kernel_size=(3, 3), rngs=rngs)
        self.layer_norm_2 = nnx.LayerNorm(64, epsilon=0.001, rngs=rngs)
        self.conv_3 = nnx.Conv(64, 64, kernel_size=(3, 3), rngs=rngs)
        self.layer_norm_3 = nnx.LayerNorm(64, epsilon=0.001, rngs=rngs)
        self.linear = nnx.Linear(64, int(action_space.n), rngs=rngs)

    def __call__(self, observation: jax.Array):
        """forward bassically"""
        x = observation.astype(jnp.float32) / 255.0
        x = jax.nn.relu(self.layer_norm_1(self.conv_1(x)))
        x = jax.nn.relu(self.layer_norm_2(self.conv_2(x)))
        x = jax.nn.relu(self.layer_norm_3(self.conv_3(x)))
        return self.linear(jnp.mean(x, axis=(-3, -2)))
