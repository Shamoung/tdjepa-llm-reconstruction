"""Post-hoc diagnostic: re-evaluate trained DMC models under different TEST-TIME choices the paper
leaves open (no retraining). Not part of the paper-only reconstruction.

Variants (all with the same evaluation env seeds, i.e. common random numbers across variants):
  baseline   : same 100k inference states as in training, z_r projected to the sqrt(d) sphere, deterministic actor
  no_proj    : z_r NOT projected (raw least-squares solution)
  inf1M      : 1M inference states (fresh random draw from the training split), projected
  stochastic : baseline z_r, actor samples actions (std 0.2, clipped noise)

    python analysis/reevaluate.py RUN_DIR --data /path/exorl/walker/buffer --out results/reeval
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tdjepa import data as D  # noqa: E402
from tdjepa import envs as E  # noqa: E402
from tdjepa.agent import TDJEPA, TDJEPAConfig  # noqa: E402


class _StochasticWrapper:
    """Exposes act() with deterministic=False for eval_dmc."""

    def __init__(self, agent):
        self.agent, self.device = agent, agent.device

    def act(self, obs, z, deterministic=True):
        return self.agent.act(obs, z, deterministic=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results/reeval")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    meta = json.load(open(os.path.join(a.run_dir, "config.json")))
    args, cfg = meta["args"], TDJEPAConfig(**meta["config"])
    seed, domain = args["seed"], args["domain"]
    tasks = args["tasks"].split(",") if args.get("tasks") else E.DMC_TASKS[domain]

    t0 = time.time()
    train_buf, _ = D.load_exorl(args["data"] if a.data is None else a.data, dev, val_frac=args["val_frac"],
                                max_episodes=args["max_episodes"], seed=seed, on_device=False)
    agent = TDJEPA(train_buf.obs_dim, train_buf.action_dim, cfg, dev)
    agent.load_state_dict(torch.load(os.path.join(a.run_dir, "final_model.pt"), map_location=dev))

    # identical inference set as during training: same rng seed, same first call
    rng = np.random.default_rng(seed)
    inf_obs, sid = train_buf.states_subset(args["n_inference"] or 100_000, rng)
    rew = {t: torch.as_tensor(E.relabel_dmc(domain, t, train_buf.aux[sid])) for t in tasks}
    inf_obs_1m, sid_1m = train_buf.states_subset(1_000_000, np.random.default_rng(seed + 12345))
    rew_1m = {t: torch.as_tensor(E.relabel_dmc(domain, t, train_buf.aux[sid_1m])) for t in tasks}
    print(f"[{a.run_dir}] data+relabel {time.time() - t0:.0f}s", flush=True)

    variants = {
        "baseline": (agent, lambda t: agent.infer_z(inf_obs, rew[t])),
        "no_proj": (agent, lambda t: agent.infer_z(inf_obs, rew[t], project=False)),
        "inf1M": (agent, lambda t: agent.infer_z(inf_obs_1m, rew_1m[t])),
        "stochastic": (_StochasticWrapper(agent), lambda t: agent.infer_z(inf_obs, rew[t])),
    }
    out = {"run": a.run_dir, "episodes": a.episodes, "variants": {}}
    for name, (actor, zfn) in variants.items():
        res = {}
        for i, t in enumerate(tasks):
            z = zfn(t)
            scores = E.eval_dmc(actor, domain, t, z, a.episodes, seed=10_000 + 100 * i)  # same seeds for all variants
            res[t] = {"mean": float(np.mean(scores)), "raw": scores, "z_norm": float(z.norm())}
        res["avg"] = float(np.mean([res[t]["mean"] for t in tasks]))
        out["variants"][name] = res
        print(f"[{os.path.basename(a.run_dir)}] {name}: avg {res['avg']:.1f} "
              + " ".join(f"{t}={res[t]['mean']:.0f}" for t in tasks), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, os.path.basename(a.run_dir.rstrip('/')) + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
