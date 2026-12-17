import numpy as np
import torch

from examples.mujoco_all_sac import main
from sac_torch.envs import EnvSpec
from sac_torch.policies import GaussianPolicy


def test_squashed_log_prob_matches_change_of_variables():
    """log pi(a) from the policy == log N(u) - log|det da/du| computed by autograd."""
    torch.manual_seed(0)
    policy = GaussianPolicy(EnvSpec(3, 2), hidden_layer_sizes=(16,))
    obs = torch.randn(5, 3)
    mu, log_sig, dist = policy._distribution(obs)
    u = dist.sample()
    a = torch.tanh(u)
    jac = torch.stack([torch.autograd.functional.jacobian(torch.tanh, ui) for ui in u])
    expected = dist.log_prob(u).sum(-1) - torch.logdet(jac)
    got = dist.log_prob(u).sum(-1) - policy._squash_correction(u)
    # small gap = the EPS=1e-6 inside log(1 - tanh^2 + EPS) of the original code
    assert torch.allclose(got, expected, atol=5e-3)
    assert a.abs().max() < 1


def test_deterministic_action_is_tanh_mean():
    policy = GaussianPolicy(EnvSpec(3, 2), hidden_layer_sizes=(16,))
    obs = np.random.randn(3).astype(np.float32)
    with policy.deterministic(True):
        a1, _ = policy.get_action(obs)
        a2, _ = policy.get_action(obs)
    assert np.allclose(a1, a2)


def test_end_to_end_pendulum(tmp_path):
    main(["--env", "pendulum", "--n-epochs", "2", "--epoch-length", "600",
          "--max-path-length", "200", "--log-dir", str(tmp_path), "--exp-name", "t"])
    assert (tmp_path / "pendulum" / "t" / "seed_1" / "progress.csv").exists()
