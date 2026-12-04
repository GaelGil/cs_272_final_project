from collections import deque

import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from gymnasium import spaces
from PIL import Image

from .QNetwork import QNetwork


def _frame(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("expected a RGB image with shape (height, width, 3)")
    return np.asarray(
        Image.fromarray(image).resize((84, 84), Image.Resampling.BILINEAR)
    )


@nnx.jit
def _greedy_action(q_net, frame):
    return jnp.argmax(q_net(frame))


@nnx.jit
def _train_batch(
    optimizer, q_net_target, images, actions, rewards, next_images, terminated, gamma
):
    next_q_values = q_net_target(next_images).max(axis=1)
    target_q_values = jnp.where(terminated, rewards, rewards + gamma * next_q_values)

    def loss_fn(q_net):
        current_q_values = q_net(images)
        chosen_q_values = jnp.take_along_axis(
            current_q_values, actions[:, None], axis=1
        )[:, 0]
        return optax.huber_loss(chosen_q_values, target_q_values).mean()

    loss, grads = nnx.value_and_grad(loss_fn)(optimizer.model)
    optimizer.update(grads)
    return loss


class DQN:
    """request policy DQN
    implemented from https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/dqn/dqn.py
    to flax nnx

    """

    def __init__(
        self,
        request_action_space: spaces.Discrete,
        learning_rate: float = 1e-4,
        buffer_size: int = 4096,
        learning_starts: int = 100,
        batch_size: int = 32,
        tau: float = 1.0,
        gamma: float = 0.99,
        train_freq: int = 4,
        gradient_steps: int = 1,
        target_update_interval: int = 10000,
        total_timesteps: int = 100000,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        max_grad_norm: float = 10,
        seed: int | None = None,
    ):
        if (
            not isinstance(request_action_space, spaces.Discrete)
            or request_action_space.start != 0
        ):
            raise ValueError("Pass the zero-based Discrete request action space")
        if not 1 <= batch_size <= buffer_size or learning_starts < 0:
            raise ValueError(
                "Require 1 <= batch_size <= buffer_size and learning_starts >= 0"
            )
        if min(train_freq, gradient_steps, target_update_interval, total_timesteps) < 1:
            raise ValueError("Training intervals and total_timesteps must be positive")
        if not 0 <= exploration_final_eps <= exploration_initial_eps <= 1:
            raise ValueError(
                "Require 0 <= exploration_final_eps <= exploration_initial_eps <= 1"
            )
        if (
            not 0 <= exploration_fraction <= 1
            or not 0 <= gamma <= 1
            or not 0 <= tau <= 1
        ):
            raise ValueError(
                "exploration_fraction, gamma and tau must be between 0 and 1"
            )

        self.action_space = request_action_space
        self.rng = np.random.default_rng(seed)
        self.replay_buffer = deque(maxlen=buffer_size)
        self.learning_rate = learning_rate
        self.learning_starts = learning_starts
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.target_update_interval = target_update_interval
        self.max_grad_norm = max_grad_norm
        self.exploration_initial_eps = exploration_initial_eps
        self.exploration_final_eps = exploration_final_eps
        self.exploration_steps = total_timesteps * exploration_fraction
        self.exploration_rate = (
            exploration_initial_eps if self.exploration_steps else exploration_final_eps
        )
        self._n_calls = 0
        self._n_updates = 0
        self._setup_model()

    def _setup_model(self):
        rngs = nnx.Rngs(int(self.rng.integers(2**31)))
        self.q_net = QNetwork(self.action_space, rngs)
        self.q_net_target = nnx.clone(self.q_net)
        updates = optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            optax.adam(self.learning_rate),
        )
        self.optimizer = nnx.Optimizer(self.q_net, updates)

    def _on_step(self):
        """Update exploration and the target network once per observed transition."""
        self._n_calls += 1
        if self._n_calls % self.target_update_interval == 0:
            online = nnx.state(self.q_net, nnx.Param)
            target = nnx.state(self.q_net_target, nnx.Param)
            nnx.update(
                self.q_net_target, optax.incremental_update(online, target, self.tau)
            )

        if self.exploration_steps:
            self.exploration_rate = float(
                np.interp(
                    self._n_calls,
                    [0, self.exploration_steps],
                    [self.exploration_initial_eps, self.exploration_final_eps],
                )
            )

    def train(self, gradient_steps: int, batch_size: int | None = None) -> float:
        """sample replay and train the online network. Return the mean Huber loss."""
        if batch_size is None:
            batch_size = self.batch_size
        if gradient_steps < 1 or batch_size < 1 or not self.replay_buffer:
            raise ValueError(
                "Training needs replay data and positive gradient_steps and batch_size"
            )

        losses = []
        for _ in range(gradient_steps):
            indices = self.rng.integers(len(self.replay_buffer), size=batch_size)
            transitions = [self.replay_buffer[i] for i in indices]
            batch = [np.stack(field) for field in zip(*transitions)]
            loss = _train_batch(self.optimizer, self.q_net_target, *batch, self.gamma)
            losses.append(float(loss))
            self._n_updates += 1
        return float(np.mean(losses))

    def predict(
        self,
        observation: np.ndarray,
        state=None,
        episode_start=None,
        deterministic: bool = False,
    ):
        """return (request action, state) for one arrow free RGB observation."""
        if not deterministic and self.rng.random() < self.exploration_rate:
            action = self.rng.integers(self.action_space.n)
        else:
            action = _greedy_action(self.q_net, _frame(observation))
        return int(action), state

    def observe(
        self, image, action, net_reward, next_image, terminated, truncated
    ) -> float | None:
        if not self.action_space.contains(action):
            raise ValueError(f"invalid request action: {action}")
        transition = (
            _frame(image),
            np.int32(action),
            np.float32(net_reward),
            _frame(next_image),
            bool(terminated),
        )

        self.replay_buffer.append(transition)
        self._on_step()
        if (
            self._n_calls >= self.learning_starts
            and len(self.replay_buffer) >= self.batch_size
            and self._n_calls % self.train_freq == 0
        ):
            return self.train(self.gradient_steps, self.batch_size)
        return None
