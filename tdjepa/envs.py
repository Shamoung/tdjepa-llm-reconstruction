"""Evaluation environments, reward relabelling and zero-shot evaluation loops.

Paper statements used (App. E.1, E.7):
  * DMC domains/tasks follow Touati et al. (2023); walker tasks are stand / walk / run / flip.
  * OGBench: five default tasks per domain, evaluated *through reward inference* (not goal-conditioning);
    "During inference, we shift each reward by +1".
  * 20 evaluation episodes per task in DMC, 10 in OGBench.

Everything else (APIs, flip reward, goal tolerance) comes from the implementer's background
knowledge and is marked UNVERIFIED.
"""
from __future__ import annotations

import numpy as np
import torch

# =============================================================================================== DMC
DMC_TASKS = {
    "walker": ["stand", "walk", "run", "flip"],
    # Other domains used in the paper rely on custom (URLB) tasks that are not implemented here.
}


def _make_walker_flip(seed: int):
    """Walker 'flip' task (from URLB, not part of stock dm_control).

    UNVERIFIED: reward reconstructed from memory of the URLB implementation:
      stand_reward = (3 * standing + upright) / 4
      move_reward  = tolerance(angular momentum of torso about y, bounds=(5, inf), margin=5, linear)
      reward       = stand_reward * (5 * move_reward + 1) / 6
    """
    from dm_control.rl import control
    from dm_control.suite import walker
    from dm_control.utils import rewards

    spin_speed = 5.0

    class Flip(walker.PlanarWalker):
        def get_reward(self, physics):
            standing = rewards.tolerance(physics.torso_height(), bounds=(walker._STAND_HEIGHT, float("inf")),
                                         margin=walker._STAND_HEIGHT / 2)
            upright = (1 + physics.torso_upright()) / 2
            stand_reward = (3 * standing + upright) / 4
            angmom = physics.named.data.subtree_angmom["torso"][1]
            move_reward = rewards.tolerance(angmom, bounds=(spin_speed, float("inf")), margin=spin_speed,
                                            value_at_margin=0, sigmoid="linear")
            return stand_reward * (5 * move_reward + 1) / 6

    physics = walker.Physics.from_xml_string(*walker.get_model_and_assets())
    task = Flip(move_speed=0, random=seed)
    return control.Environment(physics, task, time_limit=walker._DEFAULT_TIME_LIMIT,
                               control_timestep=walker._CONTROL_TIMESTEP)


def make_dmc(domain: str, task: str, seed: int = 0):
    if domain == "walker" and task == "flip":
        return _make_walker_flip(seed)
    from dm_control import suite
    return suite.load(domain, task, task_kwargs={"random": seed})


def flat_obs(ts) -> np.ndarray:
    # Same ordering as the observation spec (ExoRL flattens the observation dict in this order).
    return np.concatenate([np.asarray(v, dtype=np.float32).ravel() for v in ts.observation.values()])


def relabel_dmc(domain: str, task: str, physics_states: np.ndarray) -> np.ndarray:
    """Task reward r(s) for stored physics states (used ONLY for zero-shot inference of z_r)."""
    env = make_dmc(domain, task)
    out = np.empty(len(physics_states), dtype=np.float32)
    for k, st in enumerate(physics_states):
        with env.physics.reset_context():
            env.physics.set_state(st)
        out[k] = env.task.get_reward(env.physics)
    return out


@torch.no_grad()
def eval_dmc(agent, domain: str, task: str, z: torch.Tensor, episodes: int, seed: int) -> list[float]:
    env = make_dmc(domain, task, seed=seed)
    returns = []
    for _ in range(episodes):
        ts = env.reset()
        ret = 0.0
        while not ts.last():
            o = torch.as_tensor(flat_obs(ts), device=agent.device).unsqueeze(0)
            a = agent.act(o, z.unsqueeze(0), deterministic=True)[0].cpu().numpy()
            ts = env.step(a)
            ret += float(ts.reward or 0.0)
        returns.append(ret)
    return returns


# =========================================================================================== OGBench
def make_ogbench(name: str):
    """UNVERIFIED API: ogbench.make_env_and_datasets(name, env_only=True)."""
    import ogbench
    return ogbench.make_env_and_datasets(name, env_only=True)


def ogbench_goal_xy(env, task_id: int) -> np.ndarray:
    _, info = env.reset(options=dict(task_id=task_id, render_goal=False))
    return np.asarray(info["goal"], dtype=np.float64)[:2]


def relabel_ogbench_nav(xy: np.ndarray, goal_xy: np.ndarray, goal_tol: float) -> np.ndarray:
    """Sparse goal-reaching reward in OGBench convention (0 at goal, -1 elsewhere) shifted by +1,
    i.e. r(s) = 1[ ||xy(s) - xy_goal|| <= goal_tol ].

    UNVERIFIED: goal tolerance (default 0.5) and that the agent's xy are the first two observation dims.
    """
    r = -1.0 + (np.linalg.norm(xy - goal_xy[None], axis=-1) <= goal_tol).astype(np.float32)
    return (r + 1.0).astype(np.float32)


@torch.no_grad()
def eval_ogbench(agent, env, task_id: int, z: torch.Tensor, episodes: int) -> list[float]:
    succ = []
    for _ in range(episodes):
        ob, info = env.reset(options=dict(task_id=task_id, render_goal=False))
        done = False
        while not done:
            o = torch.as_tensor(np.asarray(ob, dtype=np.float32), device=agent.device).unsqueeze(0)
            a = agent.act(o, z.unsqueeze(0))[0].cpu().numpy()
            ob, _, terminated, truncated, info = env.step(a)
            done = terminated or truncated
        succ.append(float(info.get("success", 0.0)))
    return succ
