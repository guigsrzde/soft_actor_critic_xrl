"""Replacement for third_party/sac/sac/envs/gym_env.py + rllab's `normalize`.

* rllab `normalize(env)` rescales the action space to [-1, 1]; we use
  gymnasium's RescaleAction for the same effect.
* The original GymEnv strips gym's TimeLimit so that time-outs are NOT stored
  as terminals (the sampler cuts paths at `max_path_length` instead). With
  gymnasium we get that for free: only `terminated` is returned as terminal,
  `truncated` is reported in `info`.
* The paper used gym `-v1` MuJoCo tasks (mujoco-py, MuJoCo 1.31). Those are not
  installable any more; we use the `-v5` versions (official `mujoco` bindings).
  Dynamics/rewards are close but not identical -> say so on the slides.
"""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np


@dataclass
class EnvSpec:
    observation_dim: int
    action_dim: int


class GymEnv:
    def __init__(self, env_name, seed=None, **make_kwargs):
        env = gym.make(env_name, **make_kwargs)
        env = gym.wrappers.RescaleAction(env, min_action=-1.0, max_action=1.0)
        self.env = env
        self.env_name = env_name
        assert len(env.observation_space.shape) == 1 and len(env.action_space.shape) == 1
        self.spec = EnvSpec(env.observation_space.shape[0], env.action_space.shape[0])
        self._seed = seed

    @property
    def horizon(self):
        return self.env.spec.max_episode_steps

    def reset(self):
        obs, _ = self.env.reset(seed=self._seed)
        self._seed = None  # seed only the first reset; afterwards the RNG keeps going
        return obs

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(np.asarray(action))
        info = dict(info, truncated=truncated)
        return next_obs, float(reward), bool(terminated), info

    def terminate(self):
        self.env.close()


# Paper domain name -> gymnasium id (examples/mujoco_all_sac.py: ENVIRONMENTS).
ENVIRONMENTS = {
    "hopper": "Hopper-v5",
    "half-cheetah": "HalfCheetah-v5",
    "walker": "Walker2d-v5",
    "ant": "Ant-v5",
    "humanoid-gym": "Humanoid-v5",
    "swimmer-gym": "Swimmer-v5",          # paper uses the rllab swimmer (not available)
    "humanoid-standup-gym": "HumanoidStandup-v5",
    # Cheap tasks for debugging on a laptop CPU (not in the paper):
    "pendulum": "Pendulum-v1",
    "inverted-pendulum": "InvertedPendulum-v5",
}
