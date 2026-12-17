"""PyTorch port of third_party/sac/sac/algos/sac.py  (SAC "v1", arXiv 1801.01290).

Networks: policy pi_phi, two soft Q-functions Q_theta1/2, soft value V_psi and a
target value V_psibar (Polyak-averaged). All losses below map 1:1 to the TF graph
built in `_init_actor_update` / `_init_critic_update` of the original.

Details of the original code that differ from a naive reading of the paper
(good material for the Q&A):
  * the POLICY loss uses Q1 only, while the V target uses min(Q1, Q2);
  * TF runs all training ops in ONE `sess.run`, i.e. every gradient is computed
    from the same (pre-update) parameters -> we use `torch.autograd.grad` per loss
    and only then step the optimizers;
  * the target V network is a separately initialised network that is only
    Polyak-averaged towards V (it is NOT hard-copied at the start);
  * `scale_reward` plays the role of 1/alpha (temperature): rewards are scaled
    and the entropy term has weight 1;
  * the Gaussian policy's `reg` loss is never added to the TF regularisation
    collection, so it is effectively zero (kept off by default here too).
"""
import os

import numpy as np
import torch

from sac_torch.algos.base import RLAlgorithm
from sac_torch.misc.logger import Logger


class SAC(RLAlgorithm):
    def __init__(self, base_kwargs, env, eval_env, policy, initial_exploration_policy,
                 qf1, qf2, vf, vf_target, pool, lr=3e-3, scale_reward=1, discount=0.99,
                 tau=0.01, target_update_interval=1, action_prior="uniform",
                 reparameterize=False, use_policy_reg=False, device="cpu",
                 logger=None, snapshot_gap=0):
        super().__init__(**base_kwargs)
        self._env, self._eval_env = env, eval_env
        self._policy = policy
        self._initial_exploration_policy = initial_exploration_policy
        self._qf1, self._qf2, self._vf, self._vf_target = qf1, qf2, vf, vf_target
        self._pool = pool
        self._scale_reward = scale_reward
        self._discount = discount
        self._tau = tau
        self._target_update_interval = target_update_interval
        self._action_prior = action_prior
        assert reparameterize == policy._reparameterize
        self._reparameterize = reparameterize
        self._use_policy_reg = use_policy_reg
        self._device = torch.device(device)
        self.logger = logger or Logger()
        self._snapshot_gap = snapshot_gap

        for net in (policy, qf1, qf2, vf, vf_target):
            net.to(self._device)
        for p in vf_target.parameters():
            p.requires_grad_(False)

        # Four Adam optimisers with the same learning rate, as in the original.
        self._policy_optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        self._qf1_optimizer = torch.optim.Adam(qf1.parameters(), lr=lr)
        self._qf2_optimizer = torch.optim.Adam(qf2.parameters(), lr=lr)
        self._vf_optimizer = torch.optim.Adam(vf.parameters(), lr=lr)

    def train(self):
        self._train(self._env, self._policy, self._initial_exploration_policy, self._pool)

    # ------------------------------------------------------------------ helpers
    def scale_reward(self, iteration):
        return self._scale_reward(iteration) if callable(self._scale_reward) else self._scale_reward

    def _to_torch(self, batch):
        return {k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=self._device)
                for k, v in batch.items()}

    def _policy_prior_log_probs(self, actions):
        if self._action_prior == "normal":
            return torch.distributions.Normal(0.0, 1.0).log_prob(actions).sum(-1)
        return 0.0  # 'uniform'

    # ------------------------------------------------------------------- losses
    def _critic_losses(self, b, iteration):
        """`_init_critic_update`: J_Q(theta) = 1/2 E[(Q(s,a) - Q_hat(s,a))^2], with
        Q_hat = scale_reward * r + gamma * (1 - d) * V_target(s')      (paper Eq. 7-8)."""
        qf1_t = self._qf1(b["observations"], b["actions"])
        qf2_t = self._qf2(b["observations"], b["actions"])
        with torch.no_grad():
            vf_next_target_t = self._vf_target(b["next_observations"])
            ys = (self.scale_reward(iteration) * b["rewards"]
                  + (1 - b["terminals"]) * self._discount * vf_next_target_t)
        td_loss1 = 0.5 * ((ys - qf1_t) ** 2).mean()
        td_loss2 = 0.5 * ((ys - qf2_t) ** 2).mean()
        return td_loss1, td_loss2, qf1_t, qf2_t

    def _actor_losses(self, b):
        """`_init_actor_update`:
        J_V(psi)  = 1/2 E[(V(s) - (min_i Q_i(s, a~pi) - log pi(a|s)))^2]   (Eq. 5)
        J_pi(phi) = E[log pi(f_phi(eps; s)|s) - Q1(s, f_phi(eps; s))]      (Eq. 12, reparam.)
        or, without reparameterisation, the likelihood-ratio estimator."""
        obs = b["observations"]
        actions, log_pi = self._policy.actions_for(obs, with_log_pis=True)
        vf_t = self._vf(obs)
        prior = self._policy_prior_log_probs(actions)

        log_target1 = self._qf1(obs, actions)
        log_target2 = self._qf2(obs, actions)
        min_log_target = torch.min(log_target1, log_target2)

        if self._reparameterize:
            policy_kl_loss = (log_pi - log_target1).mean()
        else:
            policy_kl_loss = (log_pi * (log_pi - log_target1 + vf_t - prior).detach()).mean()
        policy_loss = policy_kl_loss
        if self._use_policy_reg:
            policy_loss = policy_loss + self._policy.regularization_loss(obs)

        vf_loss = 0.5 * ((vf_t - (min_log_target - log_pi + prior).detach()) ** 2).mean()
        return policy_loss, vf_loss, vf_t

    # ----------------------------------------------------------------- training
    def _init_training(self, env, policy, pool):
        self._update_target()  # original runs the (soft) target op once here

    @torch.no_grad()
    def _update_target(self):
        for target, source in zip(self._vf_target.parameters(), self._vf.parameters()):
            target.mul_(1 - self._tau).add_(self._tau * source)

    def _do_training(self, iteration, batch):
        b = self._to_torch(batch)
        td_loss1, td_loss2, _, _ = self._critic_losses(b, iteration)
        policy_loss, vf_loss, _ = self._actor_losses(b)

        # Equivalent of sess.run(self._training_ops): grads w.r.t. the same params.
        updates = (
            (self._qf1_optimizer, td_loss1, self._qf1),
            (self._qf2_optimizer, td_loss2, self._qf2),
            (self._policy_optimizer, policy_loss, self._policy),
            (self._vf_optimizer, vf_loss, self._vf),
        )
        grads = [torch.autograd.grad(loss, list(net.parameters())) for _, loss, net in updates]
        for (opt, _, net), g in zip(updates, grads):
            for p, gp in zip(net.parameters(), g):
                p.grad = gp
            opt.step()

        if iteration % self._target_update_interval == 0:
            self._update_target()

    @torch.no_grad()
    def log_diagnostics(self, iteration, batch):
        b = self._to_torch(batch)
        td1, td2, qf1, qf2 = self._critic_losses(b, iteration)
        vf = self._vf(b["observations"])
        lg = self.logger
        lg.record_tabular("qf1-avg", qf1.mean())
        lg.record_tabular("qf2-avg", qf2.mean())
        lg.record_tabular("mean-qf-diff", (qf1 - qf2).abs().mean())
        lg.record_tabular("vf-avg", vf.mean())
        lg.record_tabular("mean-sq-bellman-error1", td1)
        lg.record_tabular("mean-sq-bellman-error2", td2)
        self._policy.log_diagnostics(lg, batch)

    def save_snapshot(self, epoch):
        if not (self._snapshot_gap and self.logger.log_dir) or epoch % self._snapshot_gap:
            return
        torch.save({"epoch": epoch,
                    "policy": self._policy.state_dict(),
                    "qf1": self._qf1.state_dict(), "qf2": self._qf2.state_dict(),
                    "vf": self._vf.state_dict(), "vf_target": self._vf_target.state_dict()},
                   os.path.join(self.logger.log_dir, f"itr_{epoch}.pt"))
