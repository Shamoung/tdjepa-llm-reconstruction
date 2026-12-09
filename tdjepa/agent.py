"""TD-JEPA agent (Algorithm 1 + App. E of the paper), reconstructed from the paper only.

Losses (Alg. 1):
  L_TD(phi, T_phi, psi) = 1/(2B) sum_i || T_phi(phi(s_i), a_i, z_i) - psi^-(s'_i) - g T_phi^-(phi^-(s'_i), a'_i, z_i) ||^2
  L_TD(psi, T_psi, phi) = 1/(2B) sum_i || T_psi(psi(s_i), a_i, z_i) - phi^-(s'_i) - g T_psi^-(psi^-(s'_i), a'_i, z_i) ||^2
  L_REG(x) = 1/(2B(B-1)) sum_{i!=j} (x_i^T x_j)^2 - 1/B sum_i x_i^T x_i
  L_actor(pi) = -1/B sum_i T_phi(phi(s_i), a_hat_i, z_i)^T z_i,   a_hat ~ pi(phi(s_i), z_i)
  a' ~ pi(phi^-(s'), z);  targets/values = mean of twin predictors;  EMA target networks.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .networks import Encoder, FlowBC, GaussianActor, OneStepActor, TwinPredictor


@dataclass
class TDJEPAConfig:
    # architecture (Tab. 4)
    phi_dim: int = 256
    phi_hidden: int = 256
    phi_layers: int = 0
    psi_dim: int = 50
    psi_hidden: int = 256
    psi_layers: int = 2
    pred_hidden: int = 1024
    pred_layers: int = 3
    actor_hidden: int = 256
    actor_layers: int = 3
    actor_std: float = 0.2
    # training (Tab. 4 / App. E.4-E.5)
    discount: float = 0.98
    batch_size: int = 1024
    lr: float = 1e-4
    lr_psi: float = 1e-4          # swept over [1e-4, 1e-5] in the paper (task-encoder lr)
    ortho_coef: float = 1.0       # lambda
    ema: float = 0.001            # target update coefficient tau
    p_goal: float = 0.5
    # OGBench offline correction (App. E.6)
    flow_bc: bool = False
    bc_alpha: float = 0.3         # 0.3 navigation, 3 manipulation
    flow_steps: int = 10
    # Post-hoc diagnostic (NOT part of the paper-only reconstruction): "sum" = Alg. 1 (default),
    # "mean" = Listing 1's `mse` (mean over batch AND latent dims, no 1/2 factor).
    td_reduction: str = "sum"


def ortho_loss(x: torch.Tensor) -> torch.Tensor:
    """Orthonormality regulariser of Alg. 1 (identical to Listing 1, line 20)."""
    cov = x @ x.T
    b = x.shape[0]
    off = ~torch.eye(b, dtype=torch.bool, device=x.device)
    return 0.5 * cov[off].pow(2).mean() - cov.diagonal().mean()


def td_jepa_loss(pred: torch.Tensor, target: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    """1/(2B) sum_i ||pred_i - target_i||^2, summed over the two twin heads.

    AMBIGUITY: Alg. 1 sums over latent dimensions (||.||^2) while Listing 1 uses `mse`, which in
    PyTorch averages over dimensions too. The two differ by a factor d (256 or 50), which changes
    the relative weight of the regulariser lambda. We follow Alg. 1 (sum over dimensions).
    AMBIGUITY: how the twin heads enter the loss is unspecified; each head regresses the same
    (mean-of-twins) target and the head losses are summed.
    """
    err = (pred - target.unsqueeze(0)).pow(2)
    if reduction == "mean":
        return err.mean(dim=(-2, -1)).sum()           # torch mse per twin head, summed over heads
    return 0.5 * err.sum(-1).mean(-1).sum()


class TDJEPA:
    def __init__(self, obs_dim: int, action_dim: int, cfg: TDJEPAConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim
        c = cfg
        self.phi = Encoder(obs_dim, c.phi_hidden, c.phi_layers, c.phi_dim).to(device)
        self.psi = Encoder(obs_dim, c.psi_hidden, c.psi_layers, c.psi_dim).to(device)
        # T_phi: R^{d_phi} x A x Z -> R^{d_psi};  T_psi: R^{d_psi} x A x Z -> R^{d_phi};  Z subset R^{d_psi}
        self.T_phi = TwinPredictor(c.phi_dim, action_dim, c.psi_dim, c.psi_dim, c.pred_hidden, c.pred_layers).to(device)
        self.T_psi = TwinPredictor(c.psi_dim, action_dim, c.psi_dim, c.phi_dim, c.pred_hidden, c.pred_layers).to(device)
        if c.flow_bc:
            # App. E.6: policy acts on raw states, regularised towards a flow BC model.
            self.actor = OneStepActor(obs_dim, c.psi_dim, action_dim, c.actor_hidden, c.actor_layers).to(device)
            self.flow = FlowBC(obs_dim, action_dim, c.actor_hidden, c.actor_layers).to(device)
            self.flow_opt = torch.optim.Adam(self.flow.parameters(), lr=c.lr)
        else:
            self.actor = GaussianActor(c.phi_dim, c.psi_dim, action_dim, c.actor_hidden, c.actor_layers, std=c.actor_std).to(device)
            self.flow = None

        self.phi_t = copy.deepcopy(self.phi).requires_grad_(False)
        self.psi_t = copy.deepcopy(self.psi).requires_grad_(False)
        self.T_phi_t = copy.deepcopy(self.T_phi).requires_grad_(False)
        self.T_psi_t = copy.deepcopy(self.T_psi).requires_grad_(False)

        # Separate optimisers implement the three "Update ... to minimize ..." lines of Alg. 1.
        # AMBIGUITY: Listing 1 instead sums all losses and uses ONE optimizer, which would let the
        # actor loss also update T_phi. We follow Alg. 1 (actor loss only updates pi).
        self.phi_opt = torch.optim.Adam(list(self.phi.parameters()) + list(self.T_phi.parameters()), lr=c.lr)
        # Task-encoder learning rate is a separately swept hyper-parameter (App. E.5).
        self.psi_opt = torch.optim.Adam([
            {"params": self.psi.parameters(), "lr": c.lr_psi},
            {"params": self.T_psi.parameters(), "lr": c.lr},
        ])
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)

    # ------------------------------------------------------------------ helpers
    def modules(self) -> dict:
        m = dict(phi=self.phi, psi=self.psi, T_phi=self.T_phi, T_psi=self.T_psi, actor=self.actor,
                 phi_t=self.phi_t, psi_t=self.psi_t, T_phi_t=self.T_phi_t, T_psi_t=self.T_psi_t)
        if self.flow is not None:
            m["flow"] = self.flow
        return m

    def state_dict(self) -> dict:
        return {k: v.state_dict() for k, v in self.modules().items()}

    def load_state_dict(self, sd: dict):
        for k, v in self.modules().items():
            v.load_state_dict(sd[k])

    def sample_z(self, goal_obs: torch.Tensor) -> torch.Tensor:
        """z = psi(s_goal) for a uniformly random dataset state w.p. p_goal, else uniform on the sphere.

        AMBIGUITY: sphere radius sqrt(d_psi) (matches the encoder normalisation); whether psi or its
        target network embeds the goal is unspecified (we use the online psi without gradient).
        """
        b, d = goal_obs.shape[0], self.cfg.psi_dim
        z = math.sqrt(d) * F.normalize(torch.randn(b, d, device=self.device), dim=-1)
        with torch.no_grad():
            zg = self.psi(goal_obs)
        mask = (torch.rand(b, 1, device=self.device) < self.cfg.p_goal)
        return torch.where(mask, zg, z)

    def _policy_input(self, obs, phi_obs):
        return obs if self.cfg.flow_bc else phi_obs

    @torch.no_grad()
    def act(self, obs: torch.Tensor, z: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        if self.cfg.flow_bc:
            # AMBIGUITY: eval noise for the one-step policy unspecified; we always sample eps.
            return self.actor.act(obs, z, deterministic=False)
        return self.actor.act(self.phi(obs), z, deterministic=deterministic)

    @torch.no_grad()
    def infer_z(self, obs: torch.Tensor, reward: torch.Tensor, chunk: int = 65536, project: bool = True) -> torch.Tensor:
        """z_r = E[psi psi^T]^{-1} E[psi r]  (Sec. 3.3), projected onto the sphere of radius sqrt(d).

        AMBIGUITY: the paper does not say whether z_r is re-normalised before conditioning the
        policy. Policies are only trained on z of norm sqrt(d), so we project (FB convention).
        A tiny ridge term is added for numerical stability.
        """
        d = self.cfg.psi_dim
        cov = torch.zeros(d, d, device=self.device)
        xr = torch.zeros(d, device=self.device)
        n = obs.shape[0]
        for i in range(0, n, chunk):
            p = self.psi(obs[i:i + chunk].to(self.device))
            r = reward[i:i + chunk].to(self.device).float().view(-1)
            cov += p.T @ p
            xr += p.T @ r
        cov /= n
        xr /= n
        z = torch.linalg.solve(cov + 1e-6 * torch.eye(d, device=self.device), xr)
        return math.sqrt(d) * F.normalize(z, dim=0) if project else z

    @torch.no_grad()
    def _ema(self):
        tau = self.cfg.ema
        for net, tgt in ((self.phi, self.phi_t), (self.psi, self.psi_t),
                         (self.T_phi, self.T_phi_t), (self.T_psi, self.T_psi_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.lerp_(p, tau)

    # ------------------------------------------------------------------ losses
    def _targets(self, next_obs, z):
        with torch.no_grad():
            nphi = self.phi_t(next_obs)
            npsi = self.psi_t(next_obs)
            na = self.actor.sample(self._policy_input(next_obs, nphi), z)   # a' ~ pi(phi^-(s'), z)
            tgt_phi = npsi + self.cfg.discount * self.T_phi_t(nphi, na, z).mean(0)
            tgt_psi = nphi + self.cfg.discount * self.T_psi_t(npsi, na, z).mean(0)
        return tgt_phi, tgt_psi

    @torch.no_grad()
    def evaluate_losses(self, obs, action, next_obs, goal_obs) -> dict:
        """TD-JEPA losses on a (held-out) batch, for validation curves."""
        z = self.sample_z(goal_obs)
        tgt_phi, tgt_psi = self._targets(next_obs, z)
        phi, psi = self.phi(obs), self.psi(obs)
        return {
            "td_phi": td_jepa_loss(self.T_phi(phi, action, z), tgt_phi, self.cfg.td_reduction).item(),
            "td_psi": td_jepa_loss(self.T_psi(psi, action, z), tgt_psi, self.cfg.td_reduction).item(),
            "ortho_phi": ortho_loss(phi).item(),
            "ortho_psi": ortho_loss(psi).item(),
        }

    def update(self, obs, action, next_obs, goal_obs) -> dict:
        c = self.cfg
        z = self.sample_z(goal_obs)
        tgt_phi, tgt_psi = self._targets(next_obs, z)

        # --- representation + predictor updates
        phi = self.phi(obs)
        psi = self.psi(obs)
        l_td_phi = td_jepa_loss(self.T_phi(phi, action, z), tgt_phi, self.cfg.td_reduction)
        l_td_psi = td_jepa_loss(self.T_psi(psi, action, z), tgt_psi, self.cfg.td_reduction)
        l_reg_phi = ortho_loss(phi)
        l_reg_psi = ortho_loss(psi)
        # The two objectives have disjoint parameter sets, so one backward pass is equivalent to
        # two separate minimisations.
        self.phi_opt.zero_grad(set_to_none=True)
        self.psi_opt.zero_grad(set_to_none=True)
        (l_td_phi + c.ortho_coef * l_reg_phi + l_td_psi + c.ortho_coef * l_reg_psi).backward()
        self.phi_opt.step()
        self.psi_opt.step()

        # --- actor update (uses phi(s) detached; only pi's parameters are stepped)
        phi_d = phi.detach()
        info = {}
        if c.flow_bc:
            l_flow = self.flow.loss(obs, action)
            self.flow_opt.zero_grad(set_to_none=True)
            l_flow.backward()
            self.flow_opt.step()
            noise = torch.randn_like(action)
            a_raw = self.actor(obs, z, noise)
            a_hat = a_raw.clamp(-1.0, 1.0)
            q = (self.T_phi(phi_d, a_hat, z).mean(0) * z).sum(-1)
            a_flow = self.flow.sample(obs, noise, steps=c.flow_steps)
            distill = (a_raw - a_flow).pow(2).mean()
            # "The resulting behavior cloning loss term is normalized by the mean absolute Q-value
            #  in the batch, and scaled by a regularization coefficient alpha" (App. E.6).
            l_actor = -q.mean() + c.bc_alpha * q.abs().mean().detach() * distill
            info.update(flow_loss=l_flow.detach(), distill=distill.detach())
        else:
            a_hat = self.actor.sample(phi_d, z)
            q = (self.T_phi(phi_d, a_hat, z).mean(0) * z).sum(-1)
            # NOTE: Listing 1 writes actor_loss = (actor_pred * z).sum(-1).mean() without a minus sign;
            # Alg. 1 has the minus sign (maximise Q). We follow Alg. 1.
            l_actor = -q.mean()
        self.actor_opt.zero_grad(set_to_none=True)
        l_actor.backward()
        self.actor_opt.step()
        # grads that leaked into T_phi via the actor loss are discarded at the next zero_grad.

        self._ema()
        # detached tensors (no GPU sync); the training loop calls .item() only when logging.
        info.update(td_phi=l_td_phi.detach(), td_psi=l_td_psi.detach(), ortho_phi=l_reg_phi.detach(),
                    ortho_psi=l_reg_psi.detach(), actor_loss=l_actor.detach(), q=q.mean().detach())
        return info
