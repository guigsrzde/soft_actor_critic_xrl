"""Port of third_party/sac/sac/policies/uniform_policy.py."""
from contextlib import contextmanager

import numpy as np


class UniformPolicy:
    """Uniform actions in [-1, 1]^Da, used for the initial exploration period."""

    def __init__(self, env_spec):
        self._Da = env_spec.action_dim

    def get_action(self, observation):
        return np.random.uniform(-1.0, 1.0, self._Da), None

    def reset(self):
        pass

    @contextmanager
    def deterministic(self, set_deterministic=True):
        yield
