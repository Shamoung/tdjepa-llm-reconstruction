"""Offline datasets (reward-free) for ExoRL/DMC and OGBench.

The paper gives NO details on data loading. Formats below follow the public dataset layouts as
known to the implementer (from background knowledge, not from the paper or the official repo):

* ExoRL: one ``*.npz`` file per episode with keys ``observation`` (T+1, D), ``action`` (T+1, A) and
  ``physics`` (T+1, P). ``action[t+1]`` is the action taken in ``observation[t]`` (the first action is
  a dummy). Physics states are only used to relabel rewards for zero-shot *inference*.
* OGBench: a single ``<dataset>.npz`` (+ ``<dataset>-val.npz``) with ``observations``, ``actions``,
  ``terminals`` and optionally ``next_observations`` / ``valids``.

No rewards are used for representation learning; only the inference step uses rewards.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch


class TransitionBuffer:
    """Stores states once and indexes transitions (i -> next_idx[i])."""

    def __init__(self, obs: np.ndarray, act: np.ndarray, src_idx: np.ndarray, next_idx: np.ndarray,
                 device: torch.device, aux: np.ndarray | None = None, on_device: bool = True):
        store_dev = device if on_device else torch.device("cpu")
        self.obs = torch.as_tensor(obs, dtype=torch.float32, device=store_dev)
        self.act = torch.as_tensor(act, dtype=torch.float32, device=store_dev)
        self.src = torch.as_tensor(src_idx, dtype=torch.long, device=store_dev)
        self.nxt = torch.as_tensor(next_idx, dtype=torch.long, device=store_dev)
        self.aux = aux            # per-state auxiliary info (physics / xy) for reward relabelling, CPU numpy
        self.device = device
        self.store_dev = store_dev

    def __len__(self):
        return self.src.shape[0]

    @property
    def obs_dim(self):
        return self.obs.shape[1]

    @property
    def action_dim(self):
        return self.act.shape[1]

    def sample(self, batch_size: int, generator: torch.Generator | None = None):
        j = torch.randint(0, len(self), (batch_size,), device=self.store_dev, generator=generator)
        i, n = self.src[j], self.nxt[j]
        # uniformly random dataset states, used to build goal-based z = psi(s_goal)
        g = self.src[torch.randint(0, len(self), (batch_size,), device=self.store_dev, generator=generator)]
        out = (self.obs[i], self.act[i], self.obs[n], self.obs[g])
        return tuple(x.to(self.device, non_blocking=True) for x in out)

    def states_subset(self, n: int, rng: np.random.Generator):
        """Random subset of transition source states (for reward inference). Returns (obs tensor, state ids)."""
        n = min(n, len(self))
        ids = rng.choice(len(self), size=n, replace=False)
        sid = self.src.cpu().numpy()[ids]
        return self.obs[torch.as_tensor(sid, device=self.store_dev)], sid


# ----------------------------------------------------------------------------------------- ExoRL
def _exorl_files(path: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(path, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No ExoRL episode .npz files found under {path}")
    return files


def load_exorl(path: str, device, val_frac: float = 0.05, max_episodes: int | None = None,
               seed: int = 0, on_device: bool = True, keep_physics: bool = True):
    """Returns (train_buffer, val_buffer). Split is by episode (no leakage across splits)."""
    files = _exorl_files(path)
    if max_episodes is not None:
        files = files[:max_episodes]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(files))
    n_val = max(1, int(round(val_frac * len(files)))) if val_frac > 0 else 0
    split = {"val": [files[k] for k in sorted(perm[:n_val])], "train": [files[k] for k in sorted(perm[n_val:])]}
    out = {}
    for name, fl in split.items():
        if not fl:
            out[name] = None
            continue
        obs, act, phys, src, nxt = [], [], [], [], []
        offset = 0
        for f in fl:
            ep = np.load(f)
            o = ep["observation"].astype(np.float32)
            a = ep["action"].astype(np.float32)
            T = o.shape[0] - 1
            # transition t: (o[t], a[t+1], o[t+1]);  store a[t+1] at state index t
            a_aligned = np.concatenate([a[1:], np.zeros_like(a[:1])], 0)
            obs.append(o)
            act.append(a_aligned)
            if keep_physics and "physics" in ep:
                phys.append(ep["physics"].astype(np.float64))
            src.append(offset + np.arange(T))
            nxt.append(offset + np.arange(1, T + 1))
            offset += T + 1
        aux = np.concatenate(phys, 0) if phys else None
        out[name] = TransitionBuffer(np.concatenate(obs), np.concatenate(act), np.concatenate(src),
                                     np.concatenate(nxt), device, aux=aux, on_device=on_device)
    return out["train"], out["val"]


# --------------------------------------------------------------------------------------- OGBench
def _ogbench_buffer(path: str, device, on_device: bool, xy_dims: int = 2) -> TransitionBuffer:
    d = np.load(path)
    obs = d["observations"].astype(np.float32)
    act = d["actions"].astype(np.float32)
    n = obs.shape[0]
    if "next_observations" in d:
        nobs = d["next_observations"].astype(np.float32)
        states = np.concatenate([obs, nobs], 0)
        acts = np.concatenate([act, np.zeros_like(act)], 0)
        src, nxt = np.arange(n), n + np.arange(n)
    else:
        if "valids" in d:
            # compact format (assumed semantics): valids[i] == 1 iff observations[i+1] is the successor of i
            ok = d["valids"][:-1].astype(bool)
        else:
            # terminals[i] == 1 marks the last state of a trajectory (no successor in the file)
            ok = ~d["terminals"][:-1].astype(bool)
        src = np.nonzero(ok)[0]
        nxt = src + 1
        states, acts = obs, act
    aux = states[:, :xy_dims].astype(np.float64)   # agent xy (used for goal-reaching reward relabelling)
    return TransitionBuffer(states, acts, src, nxt, device, aux=aux, on_device=on_device)


def load_ogbench(path: str, device, val_path: str | None = None, on_device: bool = True):
    """OGBench ships separate train / val files; use them as the train/val split."""
    if val_path is None:
        cand = path.replace(".npz", "-val.npz")
        val_path = cand if os.path.exists(cand) else None
    train = _ogbench_buffer(path, device, on_device)
    val = _ogbench_buffer(val_path, device, on_device) if val_path else None
    return train, val
