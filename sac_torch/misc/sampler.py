"""Port of third_party/sac/sac/misc/sampler.py (rollout, rollouts, SimpleSampler)."""
import numpy as np


def rollout(env, policy, path_length):
    observation = env.reset()
    policy.reset()
    rewards, terminals = [], []
    for t in range(path_length):
        action, _ = policy.get_action(observation)
        observation, reward, terminal, info = env.step(action)
        rewards.append(reward)
        terminals.append(terminal)
        if terminal or info.get("truncated", False):
            break
    return {"rewards": np.array(rewards), "terminals": np.array(terminals)}


def rollouts(env, policy, path_length, n_paths):
    return [rollout(env, policy, path_length) for _ in range(n_paths)]


class Sampler:
    def __init__(self, max_path_length, min_pool_size, batch_size):
        self._max_path_length = max_path_length
        self._min_pool_size = min_pool_size
        self._batch_size = batch_size
        self.env = self.policy = self.pool = None

    def initialize(self, env, policy, pool):
        self.env, self.policy, self.pool = env, policy, pool

    def set_policy(self, policy):
        self.policy = policy

    def batch_ready(self):
        return self.pool.size >= self._min_pool_size

    def random_batch(self):
        return self.pool.random_batch(self._batch_size)

    def terminate(self):
        self.env.terminate()

    def log_diagnostics(self, logger):
        logger.record_tabular("pool-size", self.pool.size)


class SimpleSampler(Sampler):
    """One environment step per call to `sample()`."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._path_length = 0
        self._path_return = 0
        self._last_path_return = 0
        self._max_path_return = -np.inf
        self._n_episodes = 0
        self._current_observation = None
        self._total_samples = 0

    def sample(self):
        if self._current_observation is None:
            self._current_observation = self.env.reset()

        action, _ = self.policy.get_action(self._current_observation)
        next_observation, reward, terminal, info = self.env.step(action)
        self._path_length += 1
        self._path_return += reward
        self._total_samples += 1

        self.pool.add_sample(observation=self._current_observation, action=action,
                             reward=reward, terminal=terminal,
                             next_observation=next_observation)

        if terminal or info.get("truncated", False) or self._path_length >= self._max_path_length:
            self.policy.reset()
            self._current_observation = self.env.reset()
            self._path_length = 0
            self._max_path_return = max(self._max_path_return, self._path_return)
            self._last_path_return = self._path_return
            self._path_return = 0
            self._n_episodes += 1
        else:
            self._current_observation = next_observation

    def log_diagnostics(self, logger):
        super().log_diagnostics(logger)
        logger.record_tabular("max-path-return", self._max_path_return)
        logger.record_tabular("last-path-return", self._last_path_return)
        logger.record_tabular("episodes", self._n_episodes)
        logger.record_tabular("total-samples", self._total_samples)
