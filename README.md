# Soft Actor-Critic: reproduction and experiments

RL course final project on **Haarnoja, Zhou, Abbeel, Levine (2018), _Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor_** ([arXiv:1801.01290](https://arxiv.org/abs/1801.01290)).

## What's in here

| Path | What |
|---|---|
| `third_party/sac/` | The authors' **original code** ([haarnoja/sac](https://github.com/haarnoja/sac), commit `8258e33`), kept unmodified as a git submodule. Reference only: it needs Python 3.5, TensorFlow 1.x, rllab and MuJoCo 1.31, and none of these install today. |
| `sac_torch/` | A **line-by-line PyTorch port** of that code. It keeps the original module, class and method names (`SAC._do_training`, `SimpleSampler.sample`, `SimpleReplayBuffer.random_batch`, `GaussianPolicy.actions_for`, ...), so you can read it next to the original. |
| `examples/variants.py` | The original hyperparameters (Gaussian policy), copied as is. |
| `examples/mujoco_all_sac.py` | Experiment runner, a port of the original script of the same name. |
| `scripts/plot_progress.py` | Learning curves (mean ± std over seeds). |
| `tests/` | Checks the tanh log-prob correction and runs a short end-to-end training. |

Original file → port: `sac/algos/sac.py` → `sac_torch/algos/sac.py`, `sac/algos/base.py` → `sac_torch/algos/base.py`, `sac/policies/gaussian_policy.py` + `sac/distributions/normal.py` → `sac_torch/policies/gaussian_policy.py`, `sac/value_functions/value_function.py`, `sac/replay_buffers/simple_replay_buffer.py`, `sac/misc/sampler.py`, `sac/misc/mlp.py` → same paths under `sac_torch/`.

## Setup

```powershell
git clone --recurse-submodules git@github.com:guigsrzde/soft_actor_critic_xrl.git
cd soft_actor_critic_xrl
uv sync
uv run pytest
```

## Running

```powershell
uv run python -m examples.mujoco_all_sac --env pendulum --n-epochs 10       # ~minutes on CPU
uv run python -m examples.mujoco_all_sac --env hopper --seed 1               # paper setting, 1M steps
uv run python scripts/plot_progress.py data/hopper/<exp_name> -o hopper.png
```

Domains: `hopper`, `half-cheetah`, `walker`, `ant`, `humanoid-gym`, `swimmer-gym`, `humanoid-standup-gym`, plus `pendulum` and `inverted-pendulum` for debugging.
One epoch is 1000 environment steps. Logs go to `data/<env>/<exp_name>/seed_<k>/progress.csv`, using the original column names (`return-average`, `qf1-avg`, `log-pi-mean`, ...).

Ablations from the paper (Sec. 5.2, Fig. 3) map to CLI flags:

| Paper ablation | Flag |
|---|---|
| Reward scale (= inverse temperature 1/α) | `--scale-reward 1 3 10 30 ...` |
| Target smoothing coefficient | `--tau 0.0001 ... 1` |
| Stochastic vs deterministic evaluation | `--eval-stochastic` |
| Likelihood-ratio vs reparameterised policy gradient | `--no-reparameterize` |

**Compute:** this laptop has no GPU. A 1M-step MuJoCo run takes many hours on CPU, so run the long jobs on Colab (`--device cuda`; it auto-detects).

## Things to know for the Q&A

These are implementation details of the original code that a quick read of the paper won't tell you:

1. **Policy loss uses `Q1` only**, while the V target uses `min(Q1, Q2)` (`sac.py`, `_init_actor_update`).
2. **Reward scale replaces the temperature.** Rewards are multiplied by `scale_reward` (5 for Hopper/Walker/HalfCheetah/Ant, 20 for Humanoid) and the entropy term has weight 1, which is equivalent to α = 1/scale. Automatic α tuning only arrived in the follow-up paper ([arXiv:1812.05905](https://arxiv.org/abs/1812.05905)).
3. **All four networks update simultaneously.** TF runs all training ops in one `sess.run`, so every gradient is taken at the same parameters. The port reproduces this with `torch.autograd.grad`.
4. **Target V is initialised independently**, not copied from V. It is only Polyak-averaged towards V with τ = 0.005.
5. **The `reg=1e-3` policy regulariser does nothing.** `normal.py` computes it but never adds it to TF's regularisation collection. The port keeps it off (`use_policy_reg=False`).
6. **Exploration and timeouts.** The first 1000 steps (10k for HalfCheetah/Ant) use uniform random actions. Time-limit truncations are *not* treated as terminal: the original strips gym's `TimeLimit` wrapper.
7. **Evaluation** uses one deterministic episode (`tanh(mu)`) per epoch.

## Deviations from the original

- PyTorch instead of TF1. Gymnasium `-v5` MuJoCo tasks (official `mujoco` bindings) instead of gym `-v1` on mujoco-py/MuJoCo 1.31. The dynamics are close but not identical, so absolute returns can differ from the paper's.
- The rllab-only Swimmer and Humanoid tasks are not available (`swimmer-gym` stands in for Swimmer).
- GMM and latent-space (real-NVP) policies, and the DIAYN code, are not ported.

## Possible extensions (bonus credit)

- Baselines from the paper (DDPG, TD3, PPO; SQL is the authors' earlier work) via `stable-baselines3`, on the same envs and seeds.
- SAC v2: drop V, use twin target Qs and learn α automatically. Compare it with v1.
- New scenarios: noisy observations or actions, sparse rewards, different action bounds, robustness to dynamics changes.
