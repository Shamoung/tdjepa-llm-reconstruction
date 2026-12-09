"""Network architectures for TD-JEPA, reconstructed from App. E.3, Fig. 9 and Tab. 4 of the paper.

Paper statements used:
  * "(i) successor feature estimators, predictors and F-networks are MLPs with two layer-normalized
    embedding layers, (ii) state/task encoders and B-networks are standard MLPs with L2-normalized
    output and (iii) actor networks are Gaussian MLPs with a similar architecture to predictors,
    and fixed standard deviation of 0.2. All networks use ReLU activations, except for embedding
    layers, which use TanH."
  * Fig. 9: Input Embedding = Linear -> LayerNorm+TanH -> Linear+ReLU;
            Task encoder = Linear -> LayerNorm+TanH -> Linear+ReLU -> Linear+Norm;
            State encoder (0 hidden layers) = Linear+Norm;
            Predictor = [InputEmb(phi(s), z), InputEmb(phi(s), a)] -> Linear+ReLU -> Linear;
            Actor     = [InputEmb(phi(s), z), InputEmb(phi(s))]    -> Linear+ReLU -> Linear.
  * "TD-targets and value estimates ... are computed as the mean of twin networks".

Interpretation choices that are NOT pinned down by the paper are marked with `# AMBIGUITY`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, hidden: int, n_hidden: int, out_dim: int) -> nn.Sequential:
    """MLP whose first hidden layer is Linear+LayerNorm+Tanh and remaining hidden layers Linear+ReLU.

    With n_hidden == 0 this is a single Linear layer (the shallow state encoder of Tab. 4).
    """
    layers: list[nn.Module] = []
    d = in_dim
    for i in range(n_hidden):
        layers.append(nn.Linear(d, hidden))
        if i == 0:
            layers += [nn.LayerNorm(hidden), nn.Tanh()]
        else:
            layers.append(nn.ReLU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """State encoder phi or task encoder psi: MLP with L2-normalised output.

    AMBIGUITY: the paper says "L2-normalized output" but not the radius. We scale to sqrt(d) so that
    an encoder with identity covariance E[phi phi^T] = I (the target of the orthonormality
    regulariser) is consistent with the norm constraint (E||phi||^2 = d). This is the convention
    of the FB line of work the paper says it follows (Touati et al., 2023).
    """

    def __init__(self, in_dim: int, hidden: int, n_hidden: int, out_dim: int):
        super().__init__()
        self.net = _mlp(in_dim, hidden, n_hidden, out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return math.sqrt(self.out_dim) * F.normalize(self.net(x), dim=-1)


class InputEmbedding(nn.Module):
    """Fig. 9 'Input Embedding': Linear -> LayerNorm + Tanh -> Linear + ReLU."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoEmbeddingMLP(nn.Module):
    """Shared trunk for predictors / actors: two input embeddings, concatenated, then an MLP head.

    AMBIGUITY: Fig. 9 joins the two embeddings with a symbol that is not explained; we concatenate.
    AMBIGUITY: "hidden layers" in Tab. 4 is interpreted as the depth of every input->output path:
    the 2 embedding layers count as hidden layers, the remaining (n_hidden - 2) Linear+ReLU layers
    are in the trunk after concatenation (min. 1, as drawn in Fig. 9).
    """

    def __init__(self, in1: int, in2: int, hidden: int, n_hidden: int, out_dim: int):
        super().__init__()
        self.emb1 = InputEmbedding(in1, hidden)
        self.emb2 = InputEmbedding(in2, hidden)
        trunk: list[nn.Module] = []
        d = 2 * hidden
        for _ in range(max(1, n_hidden - 2)):
            trunk += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        trunk.append(nn.Linear(d, out_dim))
        self.trunk = nn.Sequential(*trunk)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([self.emb1(x1), self.emb2(x2)], dim=-1))


class Predictor(nn.Module):
    """Policy-conditioned predictor T(e(s), a, z) -> R^{out_dim}, embeddings of [e, z] and [e, a]."""

    def __init__(self, emb_dim: int, action_dim: int, z_dim: int, out_dim: int, hidden: int, n_hidden: int):
        super().__init__()
        self.net = TwoEmbeddingMLP(emb_dim + z_dim, emb_dim + action_dim, hidden, n_hidden, out_dim)

    def forward(self, e: torch.Tensor, a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([e, z], -1), torch.cat([e, a], -1))


class TwinPredictor(nn.Module):
    """Two independent predictors; returns a stacked tensor of shape (2, B, out_dim)."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.heads = nn.ModuleList([Predictor(*args, **kwargs) for _ in range(2)])

    def forward(self, e, a, z) -> torch.Tensor:
        return torch.stack([h(e, a, z) for h in self.heads], 0)


class GaussianActor(nn.Module):
    """Gaussian actor pi(e(s), z) with tanh-squashed mean and fixed std (0.2 in the paper).

    AMBIGUITY: the paper only says "Gaussian MLPs ... fixed standard deviation of 0.2". We bound the
    mean with tanh and sample with clipped noise (clip 0.3), then clamp to the [-1, 1] action box
    (DrQ-v2/FB-style truncated normal). The paper does not specify squashing or clipping.
    """

    def __init__(self, emb_dim: int, z_dim: int, action_dim: int, hidden: int, n_hidden: int,
                 std: float = 0.2, noise_clip: float = 0.3):
        super().__init__()
        self.net = TwoEmbeddingMLP(emb_dim + z_dim, emb_dim, hidden, n_hidden, action_dim)
        self.std = std
        self.noise_clip = noise_clip

    def mean(self, e, z):
        return torch.tanh(self.net(torch.cat([e, z], -1), e))

    def sample(self, e, z):
        mu = self.mean(e, z)
        noise = (torch.randn_like(mu) * self.std).clamp(-self.noise_clip, self.noise_clip)
        return (mu + noise).clamp(-1.0, 1.0)

    def act(self, e, z, deterministic: bool = True):
        return self.mean(e, z) if deterministic else self.sample(e, z)


# --------------------------------------------------------------------------------------------
# OGBench "offline correction" (App. E.6): FlowQ-style behaviour regularisation.
# --------------------------------------------------------------------------------------------
class FlowBC(nn.Module):
    """Flow-matching model of the behaviour policy v(s, a_t, t) (unconditional on z).

    AMBIGUITY: the flow architecture is only described as "instantiated with the architectural
    hyperparameters described for pi in Table 4". We use a plain MLP on [s, a_t, t] with the
    first layer LayerNorm+Tanh, consistent with the rest of the code base.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden: int, n_hidden: int):
        super().__init__()
        self.net = _mlp(obs_dim + action_dim + 1, hidden, n_hidden, action_dim)
        self.action_dim = action_dim

    def velocity(self, s, a_t, t):
        return self.net(torch.cat([s, a_t, t], -1))

    def loss(self, s, a):
        x0 = torch.randn_like(a)
        t = torch.rand(a.shape[0], 1, device=a.device)
        x_t = (1 - t) * x0 + t * a
        return ((self.velocity(s, x_t, t) - (a - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, s, noise, steps: int = 10):
        """Euler integration of the flow ODE from `noise` (10 steps, as in App. E.6)."""
        a = noise
        for i in range(steps):
            t = torch.full((s.shape[0], 1), i / steps, device=s.device)
            a = a + self.velocity(s, a, t) / steps
        return a.clamp(-1.0, 1.0)


class OneStepActor(nn.Module):
    """Noise-conditioned one-step policy mu(s, z, eps) acting directly on raw states (App. E.6).

    AMBIGUITY: architecture unspecified beyond "hyperparameters described for pi". We reuse the
    two-embedding structure with embeddings of [s, z] and [s, eps]. Output is clipped to [-1, 1]
    when used (FQL convention), not tanh-squashed.
    """

    def __init__(self, obs_dim: int, z_dim: int, action_dim: int, hidden: int, n_hidden: int):
        super().__init__()
        self.net = TwoEmbeddingMLP(obs_dim + z_dim, obs_dim + action_dim, hidden, n_hidden, action_dim)
        self.action_dim = action_dim

    def forward(self, s, z, noise):
        return self.net(torch.cat([s, z], -1), torch.cat([s, noise], -1))

    def sample(self, s, z):
        noise = torch.randn(s.shape[0], self.action_dim, device=s.device)
        return self.forward(s, z, noise).clamp(-1.0, 1.0)

    def act(self, s, z, deterministic: bool = False):
        # AMBIGUITY: whether evaluation uses eps=0 or a sampled eps is unspecified; default samples.
        if deterministic:
            noise = torch.zeros(s.shape[0], self.action_dim, device=s.device)
            return self.forward(s, z, noise).clamp(-1.0, 1.0)
        return self.sample(s, z)
