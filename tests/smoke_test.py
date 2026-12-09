"""Shape/gradient smoke test on synthetic data (no datasets or simulators needed).

    python tests/smoke_test.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdjepa.agent import TDJEPA, TDJEPAConfig, ortho_loss  # noqa: E402
from train import PRESETS  # noqa: E402


def run(suite, obs_dim, act_dim, steps=20):
    cfg = TDJEPAConfig(**{**PRESETS[suite], "batch_size": 64})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = TDJEPA(obs_dim, act_dim, cfg, dev)
    before = [p.clone() for p in agent.phi_t.parameters()]
    for _ in range(steps):
        obs = torch.randn(64, obs_dim, device=dev)
        act = torch.rand(64, act_dim, device=dev) * 2 - 1
        info = agent.update(obs, act, obs + 0.1 * torch.randn_like(obs), torch.randn(64, obs_dim, device=dev))
    info = {k: float(v) for k, v in info.items()}
    assert all(torch.isfinite(torch.tensor(v)) for v in info.values()), info
    # targets moved by EMA
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.phi_t.parameters()))
    # encoder output norm == sqrt(d)
    e = agent.psi(torch.randn(8, obs_dim, device=dev))
    assert torch.allclose(e.norm(dim=-1), torch.full((8,), cfg.psi_dim ** 0.5, device=dev), atol=1e-4)
    z = agent.infer_z(torch.randn(1000, obs_dim), torch.rand(1000))
    assert z.shape == (cfg.psi_dim,)
    a = agent.act(torch.randn(3, obs_dim, device=dev), z.expand(3, -1))
    assert a.shape == (3, act_dim) and a.abs().max() <= 1
    # orthonormality loss is minimised by orthonormal-ish features: check sign/scale sanity
    x = torch.eye(16) * 1.0
    assert abs(float(ortho_loss(x)) - (-1.0)) < 1e-6
    print(suite, "OK", {k: round(v, 3) for k, v in info.items()})


if __name__ == "__main__":
    run("dmc", 24, 6)       # walker: 24-d obs, 6-d action
    run("ogbench", 29, 8)   # ant: 29-d obs (assumed), 8-d action
