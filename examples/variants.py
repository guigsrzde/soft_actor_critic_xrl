"""Hyper-parameters copied from third_party/sac/examples/variants.py (Gaussian policy).

These are the values behind the paper's Table 1 / Appendix D
(lr 3e-4, batch 256, 2x256 hidden, gamma 0.99, tau 0.005, buffer 1e6,
reward scale per task).
"""
import copy

M = 256
REPARAMETERIZE = True

POLICY_PARAMS = {"type": "gaussian", "reg": 1e-3, "action_prior": "uniform",
                 "reparameterize": REPARAMETERIZE}

VALUE_FUNCTION_PARAMS = {"layer_size": M}

ALGORITHM_PARAMS_BASE = {
    "lr": 3e-4,
    "discount": 0.99,
    "target_update_interval": 1,
    "tau": 0.005,
    "reparameterize": REPARAMETERIZE,
    "base_kwargs": {
        "epoch_length": 1000,
        "n_train_repeat": 1,
        "n_initial_exploration_steps": 1000,
        "eval_n_episodes": 1,
        "eval_deterministic": True,
    },
}

# scale_reward and n_epochs (x1000 env steps) per domain, from the original file.
ALGORITHM_PARAMS = {
    "swimmer-gym": {"scale_reward": 25, "base_kwargs": {"n_epochs": 1e3}},
    "hopper": {"scale_reward": 5, "base_kwargs": {"n_epochs": 1e3}},
    "half-cheetah": {"scale_reward": 5, "base_kwargs": {"n_epochs": 3e3, "n_initial_exploration_steps": 10000}},
    "walker": {"scale_reward": 5, "base_kwargs": {"n_epochs": 1e3}},
    "ant": {"scale_reward": 5, "base_kwargs": {"n_epochs": 3e3, "n_initial_exploration_steps": 10000}},
    "humanoid-gym": {"scale_reward": 20, "base_kwargs": {"n_epochs": 1e4}},
    "humanoid-standup-gym": {"scale_reward": 100, "base_kwargs": {"n_epochs": 1e4}},
    # Not in the paper -- quick CPU sanity checks.
    "pendulum": {"scale_reward": 5, "base_kwargs": {"n_epochs": 20}},
    "inverted-pendulum": {"scale_reward": 5, "base_kwargs": {"n_epochs": 20}},
}

REPLAY_BUFFER_PARAMS = {"max_replay_buffer_size": 1e6}

SAMPLER_PARAMS = {"max_path_length": 1000, "min_pool_size": 1000, "batch_size": 256}

RUN_PARAMS = {"seeds": [1, 2, 3, 4, 5], "snapshot_gap": 100}


def deep_update(d, u):
    for k, v in u.items():
        d[k] = deep_update(d.get(k, {}), v) if isinstance(v, dict) else v
    return d


def get_variant(domain):
    algorithm_params = deep_update(copy.deepcopy(ALGORITHM_PARAMS_BASE),
                                   copy.deepcopy(ALGORITHM_PARAMS[domain]))
    sampler_params = dict(SAMPLER_PARAMS)
    if domain == "pendulum":
        sampler_params["max_path_length"] = 200
    return {
        "domain": domain,
        "policy_params": dict(POLICY_PARAMS),
        "value_fn_params": dict(VALUE_FUNCTION_PARAMS),
        "algorithm_params": algorithm_params,
        "replay_buffer_params": dict(REPLAY_BUFFER_PARAMS),
        "sampler_params": sampler_params,
        "run_params": dict(RUN_PARAMS),
    }
