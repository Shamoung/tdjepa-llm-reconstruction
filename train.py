"""Train + zero-shot evaluate TD-JEPA (paper-only reconstruction).

Examples
--------
DMC walker (ExoRL RND data, proprioceptive):
    python train.py --suite dmc --domain walker --data /path/to/exorl/walker/rnd --seed 0

OGBench antmaze-medium-navigate (proprioceptive):
    python train.py --suite ogbench --ogbench_name antmaze-medium-navigate-v0 \
        --data /path/to/antmaze-medium-navigate-v0.npz --seed 0

Quick smoke test (tiny budget):
    python train.py --suite dmc --domain walker --data ... --steps 2000 --eval_every 1000 \
        --eval_episodes 1 --final_eval_episodes 1 --max_episodes 20 --n_inference 5000
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import random
import time

os.environ.setdefault("MUJOCO_GL", "egl")  # headless (no rendering is needed for state-based runs)

import numpy as np
import torch

from tdjepa.agent import TDJEPA, TDJEPAConfig
from tdjepa import data as D
from tdjepa import envs as E

# Tab. 4 of the paper (proprioceptive columns).
PRESETS = {
    "dmc": dict(phi_dim=256, phi_hidden=256, phi_layers=0, psi_dim=50, psi_hidden=256, psi_layers=2,
                pred_hidden=1024, pred_layers=3, actor_hidden=256, actor_layers=3, discount=0.98,
                batch_size=1024, lr=1e-4, lr_psi=1e-4, ortho_coef=1.0, ema=0.001, p_goal=0.5,
                flow_bc=False),
    "ogbench": dict(phi_dim=256, phi_hidden=512, phi_layers=4, psi_dim=50, psi_hidden=512, psi_layers=4,
                    pred_hidden=512, pred_layers=4, actor_hidden=512, actor_layers=4, discount=0.99,
                    batch_size=256, lr=1e-4, lr_psi=1e-4, ortho_coef=1.0, ema=0.005, p_goal=0.5,
                    flow_bc=True, bc_alpha=0.3),
}
DEFAULT_STEPS = {"dmc": 2_000_000, "ogbench": 1_000_000}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["dmc", "ogbench"], required=True)
    p.add_argument("--data", required=True, help="ExoRL dataset dir (dmc) or OGBench .npz file (ogbench)")
    p.add_argument("--val_data", default=None, help="OGBench validation .npz (default: <data>-val.npz)")
    p.add_argument("--domain", default="walker", help="DMC domain")
    p.add_argument("--tasks", default=None, help="comma-separated DMC tasks (default: all known for domain)")
    p.add_argument("--ogbench_name", default="antmaze-medium-navigate-v0")
    p.add_argument("--ogbench_tasks", default="1,2,3,4,5")
    p.add_argument("--goal_tol", type=float, default=0.5, help="UNVERIFIED goal tolerance for reward relabelling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--val_every", type=int, default=10_000)
    p.add_argument("--eval_every", type=int, default=100_000)
    p.add_argument("--eval_episodes", type=int, default=None, help="episodes per task for intermediate evals")
    p.add_argument("--final_eval_episodes", type=int, default=None, help="default: 20 (DMC) / 10 (OGBench)")
    p.add_argument("--ckpt_every", type=int, default=100_000)
    p.add_argument("--n_inference", type=int, default=None,
                   help="#reward-labelled states for z inference (default 100k DMC, all train states OGBench)")
    p.add_argument("--max_episodes", type=int, default=None, help="ExoRL: use only the first N episode files")
    p.add_argument("--val_frac", type=float, default=0.05, help="ExoRL: fraction of episodes held out")
    p.add_argument("--data_on_cpu", action="store_true", help="keep dataset in CPU memory")
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--tag", default="tdjepa")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. ortho_coef=0.1 lr_psi=1e-5")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_config(args) -> TDJEPAConfig:
    cfg = dict(PRESETS[args.suite])
    defaults = TDJEPAConfig()
    for kv in args.set:
        k, v = kv.split("=", 1)
        if not hasattr(defaults, k):
            raise KeyError(f"unknown config key {k}")
        cur = getattr(defaults, k)
        if isinstance(cur, str):
            cfg[k] = v
        elif isinstance(cur, bool):
            cfg[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int):
            cfg[k] = int(float(v))
        else:
            cfg[k] = float(v)
    return TDJEPAConfig(**cfg)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def log(self, kind, step, **kw):
        rec = {"kind": kind, "step": step, "time": time.time(), **kw}
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        print(json.dumps(rec), flush=True)


def main():
    args = parse()
    set_seed(args.seed)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = build_config(args)
    steps = args.steps or DEFAULT_STEPS[args.suite]
    final_eps = args.final_eval_episodes or (20 if args.suite == "dmc" else 10)
    eval_eps = args.eval_episodes or max(1, final_eps // 4)
    name = args.domain if args.suite == "dmc" else args.ogbench_name
    run_dir = os.path.join(args.out_dir, f"{args.tag}_{args.suite}_{name}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    logger = Logger(os.path.join(run_dir, "log.jsonl"))
    meta = dict(args=vars(args), config=dataclasses.asdict(cfg), steps=steps, torch=torch.__version__,
                python=platform.python_version(), host=platform.node(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---------------------------------------------------------------- data
    t0 = time.time()
    if args.suite == "dmc":
        train_buf, val_buf = D.load_exorl(args.data, device, val_frac=args.val_frac, max_episodes=args.max_episodes,
                                          seed=args.seed, on_device=not args.data_on_cpu)
    else:
        train_buf, val_buf = D.load_ogbench(args.data, device, val_path=args.val_data, on_device=not args.data_on_cpu)
    logger.log("data", 0, n_train=len(train_buf), n_val=len(val_buf) if val_buf else 0,
               obs_dim=train_buf.obs_dim, action_dim=train_buf.action_dim, load_sec=time.time() - t0)

    agent = TDJEPA(train_buf.obs_dim, train_buf.action_dim, cfg, device)

    # ---------------------------------------------------------------- inference data (rewards only here)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    if args.suite == "dmc":
        tasks = args.tasks.split(",") if args.tasks else E.DMC_TASKS[args.domain]
        n_inf = args.n_inference or 100_000
        inf_obs, sid = train_buf.states_subset(n_inf, rng)
        if train_buf.aux is None:
            raise RuntimeError("ExoRL files have no 'physics' key: cannot relabel rewards")
        inf_rew = {t: torch.as_tensor(E.relabel_dmc(args.domain, t, train_buf.aux[sid])) for t in tasks}
        eval_env = None
    else:
        eval_env = E.make_ogbench(args.ogbench_name)
        tasks = [int(t) for t in args.ogbench_tasks.split(",")]
        n_inf = args.n_inference or len(train_buf)
        inf_obs, sid = train_buf.states_subset(n_inf, rng)
        inf_rew = {}
        for t in tasks:
            gxy = E.ogbench_goal_xy(eval_env, t)
            inf_rew[t] = torch.as_tensor(E.relabel_ogbench_nav(train_buf.aux[sid], gxy, args.goal_tol))
    logger.log("inference_data", 0, n=len(sid), sec=time.time() - t0,
               reward_mean={str(k): float(v.mean()) for k, v in inf_rew.items()},
               reward_nonzero={str(k): int((v != 0).sum()) for k, v in inf_rew.items()})

    def evaluate(step, episodes, final=False):
        t0 = time.time()
        res = {}
        for i, t in enumerate(tasks):
            z = agent.infer_z(inf_obs, inf_rew[t])
            if args.suite == "dmc":
                scores = E.eval_dmc(agent, args.domain, t, z, episodes, seed=args.seed * 1000 + i + step)
            else:
                scores = E.eval_ogbench(agent, eval_env, t, z, episodes)
            res[str(t)] = scores
        means = {k: float(np.mean(v)) for k, v in res.items()}
        logger.log("eval_final" if final else "eval", step, episodes=episodes, per_task=means,
                   avg=float(np.mean(list(means.values()))), raw=res, sec=time.time() - t0)

    # ---------------------------------------------------------------- resume
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    start = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        agent.load_state_dict(ck["agent"])
        for k in ("phi_opt", "psi_opt", "actor_opt", "flow_opt"):
            if k in ck:
                getattr(agent, k).load_state_dict(ck[k])
        start = ck["step"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        logger.log("resume", start)

    def save(step):
        ck = {"agent": agent.state_dict(), "step": step, "torch_rng": torch.get_rng_state(), "config": dataclasses.asdict(cfg)}
        for k in ("phi_opt", "psi_opt", "actor_opt", "flow_opt"):
            if hasattr(agent, k):
                ck[k] = getattr(agent, k).state_dict()
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    # ---------------------------------------------------------------- train
    acc, n_acc, t_last = {}, 0, time.time()
    for step in range(start + 1, steps + 1):
        obs, act, nobs, goal = train_buf.sample(cfg.batch_size)
        info = agent.update(obs, act, nobs, goal)
        for k, v in info.items():
            acc[k] = acc.get(k, 0.0) + v
        n_acc += 1
        if step % args.log_every == 0:
            ups = n_acc / (time.time() - t_last)
            logger.log("train", step, ups=ups, **{k: float(v) / n_acc for k, v in acc.items()})
            acc, n_acc, t_last = {}, 0, time.time()
        if val_buf is not None and step % args.val_every == 0:
            vals = [agent.evaluate_losses(*val_buf.sample(cfg.batch_size)) for _ in range(5)]
            trs = [agent.evaluate_losses(*train_buf.sample(cfg.batch_size)) for _ in range(5)]
            logger.log("val", step, **{f"val_{k}": float(np.mean([v[k] for v in vals])) for k in vals[0]},
                       **{f"train_{k}": float(np.mean([v[k] for v in trs])) for k in trs[0]})
        if step % args.eval_every == 0 and step != steps:
            t_eval = time.time()
            evaluate(step, eval_eps)
            t_last += time.time() - t_eval   # exclude eval time from the updates/s measurement
        if step % args.ckpt_every == 0:
            save(step)
    save(steps)
    torch.save(agent.state_dict(), os.path.join(run_dir, "final_model.pt"))
    evaluate(steps, final_eps, final=True)


if __name__ == "__main__":
    main()
