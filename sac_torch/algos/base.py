"""Port of third_party/sac/sac/algos/base.py (RLAlgorithm._train / _evaluate)."""
import abc
import time

import numpy as np

from sac_torch.misc.sampler import rollouts


class RLAlgorithm(abc.ABC):
    def __init__(self, sampler, n_epochs=1000, n_train_repeat=1,
                 n_initial_exploration_steps=10000, epoch_length=1000,
                 eval_n_episodes=10, eval_deterministic=True, eval_render=False,
                 control_interval=1):
        self.sampler = sampler
        self._n_epochs = int(n_epochs)
        self._n_train_repeat = n_train_repeat
        self._epoch_length = epoch_length
        self._n_initial_exploration_steps = n_initial_exploration_steps
        self._eval_n_episodes = eval_n_episodes
        self._eval_deterministic = eval_deterministic

    def _train(self, env, policy, initial_exploration_policy, pool):
        self._init_training(env, policy, pool)
        if initial_exploration_policy is None:
            self.sampler.initialize(env, policy, pool)
            initial_exploration_done = True
        else:
            self.sampler.initialize(env, initial_exploration_policy, pool)
            initial_exploration_done = False

        t0 = time.time()
        for epoch in range(self._n_epochs + 1):
            t_sample = t_train = 0.0
            for t in range(self._epoch_length):
                # Same (epoch-granular) switch as the original.
                if not initial_exploration_done:
                    if self._epoch_length * epoch >= self._n_initial_exploration_steps:
                        self.sampler.set_policy(policy)
                        initial_exploration_done = True
                ts = time.time()
                self.sampler.sample()
                t_sample += time.time() - ts
                if not self.sampler.batch_ready():
                    continue
                ts = time.time()
                for _ in range(self._n_train_repeat):
                    self._do_training(iteration=t + epoch * self._epoch_length,
                                      batch=self.sampler.random_batch())
                t_train += time.time() - ts

            ts = time.time()
            self._evaluate(epoch)
            self.save_snapshot(epoch)
            lg = self.logger
            lg.record_tabular("time-train", t_train)
            lg.record_tabular("time-eval", time.time() - ts)
            lg.record_tabular("time-sample", t_sample)
            lg.record_tabular("time-total", time.time() - t0)
            lg.record_tabular("epoch", epoch)
            self.sampler.log_diagnostics(lg)
            lg.dump_tabular()

        self.sampler.terminate()
        self._eval_env.terminate()

    def _evaluate(self, epoch):
        if self._eval_n_episodes < 1:
            return
        with self._policy.deterministic(self._eval_deterministic):
            paths = rollouts(self._eval_env, self._policy,
                             self.sampler._max_path_length, self._eval_n_episodes)
        total_returns = [p["rewards"].sum() for p in paths]
        lengths = [len(p["rewards"]) for p in paths]
        lg = self.logger
        lg.record_tabular("return-average", np.mean(total_returns))
        lg.record_tabular("return-min", np.min(total_returns))
        lg.record_tabular("return-max", np.max(total_returns))
        lg.record_tabular("return-std", np.std(total_returns))
        lg.record_tabular("episode-length-avg", np.mean(lengths))
        if self.sampler.batch_ready():
            self.log_diagnostics(epoch * self._epoch_length, self.sampler.random_batch())

    @abc.abstractmethod
    def _init_training(self, env, policy, pool): ...

    @abc.abstractmethod
    def _do_training(self, iteration, batch): ...

    @abc.abstractmethod
    def log_diagnostics(self, iteration, batch): ...

    def save_snapshot(self, epoch):
        pass
