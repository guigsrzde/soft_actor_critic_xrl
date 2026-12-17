"""Port of third_party/sac/sac/replay_buffers/simple_replay_buffer.py (numpy, unchanged logic)."""
import numpy as np


class SimpleReplayBuffer:
    def __init__(self, env_spec, max_replay_buffer_size):
        max_replay_buffer_size = int(max_replay_buffer_size)
        self._max_buffer_size = max_replay_buffer_size
        Do, Da = env_spec.observation_dim, env_spec.action_dim
        self._observations = np.zeros((max_replay_buffer_size, Do), dtype=np.float32)
        self._next_obs = np.zeros((max_replay_buffer_size, Do), dtype=np.float32)
        self._actions = np.zeros((max_replay_buffer_size, Da), dtype=np.float32)
        self._rewards = np.zeros(max_replay_buffer_size, dtype=np.float32)
        self._terminals = np.zeros(max_replay_buffer_size, dtype=np.uint8)
        self._top = 0
        self._size = 0

    def add_sample(self, observation, action, reward, terminal, next_observation, **kwargs):
        self._observations[self._top] = observation
        self._actions[self._top] = action
        self._rewards[self._top] = reward
        self._terminals[self._top] = terminal
        self._next_obs[self._top] = next_observation
        self._advance()

    def _advance(self):
        self._top = (self._top + 1) % self._max_buffer_size
        if self._size < self._max_buffer_size:
            self._size += 1

    def random_batch(self, batch_size):
        indices = np.random.randint(0, self._size, batch_size)  # sampling with replacement, as in the original
        return dict(
            observations=self._observations[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            terminals=self._terminals[indices],
            next_observations=self._next_obs[indices],
        )

    @property
    def size(self):
        return self._size
