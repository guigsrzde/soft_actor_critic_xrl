"""Port of third_party/sac/sac/policies/gaussian_policy.py and
third_party/sac/sac/distributions/normal.py.

pi_phi(a|s) = tanh(u), u ~ N(mu_phi(s), diag(exp(log_sig_phi(s)))^2)
log pi(a|s) = log N(u) - sum_i log(1 - tanh(u_i)^2 + EPS)     (paper, Appendix C)
"""
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from sac_torch.misc.mlp import mlp

EPS = 1e-6
LOG_SIG_CAP_MAX = 2
LOG_SIG_CAP_MIN = -20


class GaussianPolicy(nn.Module):
    def __init__(self, env_spec, hidden_layer_sizes=(100, 100), reg=1e-3,
                 squash=True, reparameterize=True):
        super().__init__()
        self._Da = env_spec.action_dim
        self._squash = squash
        self._reparameterize = reparameterize
        self._reg = reg
        self._is_deterministic = False
        # One MLP outputs [mu, log_sig] (Normal._layer_sizes = hidden + [2 * Dx]).
        self._net = mlp(env_spec.observation_dim, list(hidden_layer_sizes) + [2 * self._Da])

    def _distribution(self, observations):
        out = self._net(observations)
        mu, log_sig = out[..., :self._Da], out[..., self._Da:]
        log_sig = torch.clamp(log_sig, LOG_SIG_CAP_MIN, LOG_SIG_CAP_MAX)
        return mu, log_sig, Normal(mu, log_sig.exp())

    def actions_for(self, observations, with_log_pis=False):
        """Differentiable sample used inside the losses (original `actions_for`)."""
        mu, log_sig, dist = self._distribution(observations)
        raw_actions = dist.rsample() if self._reparameterize else dist.sample()
        actions = torch.tanh(raw_actions) if self._squash else raw_actions
        if not with_log_pis:
            return actions
        log_pis = dist.log_prob(raw_actions).sum(-1)  # MultivariateNormalDiag.log_prob
        if self._squash:
            log_pis = log_pis - self._squash_correction(raw_actions)
        return actions, log_pis

    def regularization_loss(self, observations):
        """Normal.reg_loss_t. NOTE: in the original code this tensor is computed but
        never added to tf.GraphKeys.REGULARIZATION_LOSSES, so `reg` has no effect for
        the Gaussian policy. SAC therefore only uses it if `use_policy_reg=True`."""
        mu, log_sig, _ = self._distribution(observations)
        return self._reg * 0.5 * (log_sig.pow(2).mean() + mu.pow(2).mean())

    @staticmethod
    def _squash_correction(raw_actions):
        return torch.log(1 - torch.tanh(raw_actions).pow(2) + EPS).sum(-1)

    @torch.no_grad()
    def get_actions(self, observations):
        device = next(self.parameters()).device
        obs = torch.as_tensor(observations, dtype=torch.float32, device=device)
        mu, _, dist = self._distribution(obs)
        raw = mu if self._is_deterministic else dist.sample()  # deterministic eval = tanh(mu)
        actions = torch.tanh(raw) if self._squash else raw
        return actions.cpu().numpy()

    def get_action(self, observation):
        return self.get_actions(np.asarray(observation)[None])[0], {}

    def reset(self):
        pass

    @contextmanager
    def deterministic(self, set_deterministic=True):
        was_deterministic = self._is_deterministic
        self._is_deterministic = set_deterministic
        try:
            yield
        finally:
            self._is_deterministic = was_deterministic

    @torch.no_grad()
    def log_diagnostics(self, logger, batch):
        device = next(self.parameters()).device
        obs = torch.as_tensor(batch["observations"], device=device)
        mu, log_sig, _ = self._distribution(obs)
        _, log_pi = self.actions_for(obs, with_log_pis=True)
        for name, x in (("policy-mus", mu), ("log-sigs", log_sig), ("log-pi", log_pi)):
            x = x.cpu().numpy()
            logger.record_tabular(f"{name}-mean", np.mean(x))
            logger.record_tabular(f"{name}-std", np.std(x))
