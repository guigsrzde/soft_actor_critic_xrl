"""Port of third_party/sac/examples/mujoco_all_sac.py (Gaussian-policy path).

Usage (from the repo root):
    uv run python -m examples.mujoco_all_sac --env hopper --seed 1
    uv run python -m examples.mujoco_all_sac --env pendulum --n-epochs 10   # quick check
Ablations from the paper (Sec. 5.2 / Fig. 3):
    --scale-reward 1 / 3 / 10 / 30 ...    (reward scale = inverse temperature)
    --tau 0.0001 ... 1                    (target smoothing)
    --eval-stochastic                     (stochastic vs deterministic evaluation)
"""
import argparse
import os
import random
import time

import numpy as np
import torch

from examples.variants import ALGORITHM_PARAMS, deep_update, get_variant
from sac_torch.algos import SAC
from sac_torch.envs import ENVIRONMENTS, GymEnv
from sac_torch.misc.logger import Logger
from sac_torch.misc.sampler import SimpleSampler
from sac_torch.policies import GaussianPolicy, UniformPolicy
from sac_torch.replay_buffers import SimpleReplayBuffer
from sac_torch.value_functions import NNQFunction, NNVFunction


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="hopper", choices=sorted(ALGORITHM_PARAMS))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--exp-name", default=None)
    p.add_argument("--log-dir", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Optional overrides of the variant (None = keep the original value).
    p.add_argument("--n-epochs", type=float)
    p.add_argument("--epoch-length", type=int)
    p.add_argument("--scale-reward", type=float)
    p.add_argument("--tau", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--no-reparameterize", action="store_true",
                   help="likelihood-ratio policy gradient instead of the reparam. trick")
    p.add_argument("--eval-stochastic", action="store_true")
    p.add_argument("--eval-n-episodes", type=int)
    p.add_argument("--max-path-length", type=int)
    return p.parse_args(argv)


def apply_overrides(variant, args):
    a = variant["algorithm_params"]
    over = {"scale_reward": args.scale_reward, "tau": args.tau, "lr": args.lr}
    a.update({k: v for k, v in over.items() if v is not None})
    bk = {"n_epochs": args.n_epochs, "epoch_length": args.epoch_length,
          "eval_n_episodes": args.eval_n_episodes}
    deep_update(a, {"base_kwargs": {k: v for k, v in bk.items() if v is not None}})
    if args.eval_stochastic:
        a["base_kwargs"]["eval_deterministic"] = False
    if args.no_reparameterize:
        a["reparameterize"] = variant["policy_params"]["reparameterize"] = False
    if args.max_path_length:
        variant["sampler_params"]["max_path_length"] = args.max_path_length
    variant["seed"] = args.seed
    variant["device"] = args.device
    return variant


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_experiment(variant, log_dir=None):
    set_seed(variant["seed"])
    policy_params = variant["policy_params"]
    algorithm_params = variant["algorithm_params"]
    domain = variant["domain"]

    env = GymEnv(ENVIRONMENTS[domain], seed=variant["seed"])
    eval_env = GymEnv(ENVIRONMENTS[domain], seed=variant["seed"] + 10_000)
    pool = SimpleReplayBuffer(env_spec=env.spec, **variant["replay_buffer_params"])
    sampler = SimpleSampler(**variant["sampler_params"])
    base_kwargs = dict(algorithm_params["base_kwargs"], sampler=sampler)

    M = variant["value_fn_params"]["layer_size"]
    qf1 = NNQFunction(env_spec=env.spec, hidden_layer_sizes=(M, M))
    qf2 = NNQFunction(env_spec=env.spec, hidden_layer_sizes=(M, M))
    vf = NNVFunction(env_spec=env.spec, hidden_layer_sizes=(M, M))
    vf_target = NNVFunction(env_spec=env.spec, hidden_layer_sizes=(M, M))  # scope 'target' in TF

    initial_exploration_policy = UniformPolicy(env_spec=env.spec)
    policy = GaussianPolicy(env_spec=env.spec, hidden_layer_sizes=(M, M),
                            reparameterize=policy_params["reparameterize"],
                            reg=policy_params["reg"])

    logger = Logger(log_dir)
    logger.log_variant(variant)
    algorithm = SAC(
        base_kwargs=base_kwargs, env=env, eval_env=eval_env, policy=policy,
        initial_exploration_policy=initial_exploration_policy, pool=pool,
        qf1=qf1, qf2=qf2, vf=vf, vf_target=vf_target,
        lr=algorithm_params["lr"], scale_reward=algorithm_params["scale_reward"],
        discount=algorithm_params["discount"], tau=algorithm_params["tau"],
        reparameterize=algorithm_params["reparameterize"],
        target_update_interval=algorithm_params["target_update_interval"],
        action_prior=policy_params["action_prior"], device=variant["device"],
        logger=logger, snapshot_gap=variant["run_params"]["snapshot_gap"],
    )
    algorithm.train()
    logger.close()
    return algorithm


def main(argv=None):
    args = parse_args(argv)
    variant = apply_overrides(get_variant(args.env), args)
    exp_name = args.exp_name or time.strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(args.log_dir, args.env, exp_name, f"seed_{args.seed}")
    print(f"Logging to {log_dir}")
    run_experiment(variant, log_dir)


if __name__ == "__main__":
    main()
