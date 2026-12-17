"""PyTorch port of third_party/sac/sac/value_functions/value_function.py."""
from sac_torch.misc.mlp import MLPFunction


class NNVFunction(MLPFunction):
    """Soft state-value function V_psi(s)."""

    def __init__(self, env_spec, hidden_layer_sizes=(100, 100)):
        super().__init__(env_spec.observation_dim, hidden_layer_sizes)


class NNQFunction(MLPFunction):
    """Soft Q-function Q_theta(s, a)."""

    def __init__(self, env_spec, hidden_layer_sizes=(100, 100)):
        super().__init__(env_spec.observation_dim + env_spec.action_dim,
                         hidden_layer_sizes)
