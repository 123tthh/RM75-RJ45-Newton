"""Train or evaluate joint-feedback probing on Newton MJWarp."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cycle_rl import Learner
from isaaclab.app import add_launcher_args, launch_simulation
from rj45_newton.tasks.rj45_insert.joint_cycle import JointCycle, cycle_config
from rj45_newton.tasks.rj45_insert.rj45_insert_env_cfg import Rj45InsertEnvCfg


@torch.no_grad()
def evaluate(env, learner, o):
    # Use independent evaluation RNG, reset all worlds and collect the first
    # complete episode per index, including terminal values before auto-reset.
    torch.manual_seed(o.eval_seed)
    obs, _ = env.reset()
    env.results.clear()
    env.episode_ids.clear()
    start = (env._plug_pose_w()[0] - env._cavity_entrance_center_w) * 1000
    direction = env.dir.clone()
    if o.record:
        env.trace = []
    learner.actor.eval()
    lag = learner.lag
    history = torch.zeros(
        env.num_envs, 1 + (learner.window - 1) * o.stride, 30, device=env.device
    )
    for _ in range(env.max_episode_length - 1):
        history = history.roll(-1, dims=1)
        history[:, -1] = obs["policy"]
        if o.no_history:
            history[:, :-1] = 0
        if o.actor_mask:
            # Keep the trigger and timing; mask only tau, estimated loads and event memory.
            history[:, -1, 9:28] = 0
        raw, _ = learner.actor.sample(history[:, lag - 1], det=True)
        if o.feed_only:
            raw.zero_()
        obs, _, term, trunc, _ = env.step(raw.tanh())
        history[term | trunc] = 0
    first = {}
    for i, row in zip(env.episode_ids, env.results, strict=True):
        first.setdefault(i, row)
    rows = np.array([first[i] for i in range(o.envs)])
    assert np.isfinite(rows).all()
    ok = rows[:, 1].astype(bool)
    assert (rows[:, 1:5].sum(1) == 1).all()
    assert np.all(
        (rows[ok, 0] == 1) & (rows[ok, 10] < -2) & (rows[ok, 12] < rows[ok, 13])
    )
    summary = dict(
        zip(env.columns[:5], rows[:, :5].sum(0).astype(int).tolist(), strict=True)
    )
    summary.update(
        probed=int((rows[:, 5] > 0).sum()),
        after_probe=int((ok & (rows[:, 5] > 0)).sum()),
        mean_peak_N=rows[:, 6].mean(),
        mean_peak_cable_N=rows[:, 7].mean(),
        mean_peak_tau_Nm=rows[:, 8].mean(),
    )
    if o.record:
        arrays = {
            k: torch.stack([frame[k] for frame in env.trace]).cpu().numpy()
            for k in env.trace[0]
        }
        np.savez_compressed(
            o.out / "cycle.npz", bodies=np.array(env.robot.body_names), **arrays
        )
        env.trace = None
    print("EVAL", summary)
    (o.out / "eval.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "columns": env.columns,
                "episodes": rows.tolist(),
                "reset_mm": start.tolist(),
                "anchor_delta_m": direction.tolist(),
            },
            allow_nan=False,
        )
    )


def train_grid(env, obs, o):
    """Pack independent PPO runs into one physics step. Evaluate separately on identical resets."""
    cases = [
        {"name": "transformer", "net": "transformer", "window": 16, "stride": 4},
        {"name": "symmetric", "symmetric": True},
        {"name": "direct", "direct": True},
        {"name": "admittance", "mode": "admittance"},
        {"name": "pd", "mode": "pd"},
    ]
    agents = []
    env.direct_mask = torch.zeros(
        (env.num_envs, 1), device=env.device, dtype=torch.bool
    )
    env.admittance_mask = torch.zeros_like(env.direct_mask)
    env._joint_kp_runtime_scale = torch.ones((env.num_envs, 1), device=env.device)

    def batch(x, sl):
        return {key: value[sl] for key, value in x.items()}

    for k, item in enumerate(cases):
        case = argparse.Namespace(**(vars(o) | item))
        case.out = o.out / case.name
        case.out.mkdir()
        (case.out / "config.json").write_text(
            json.dumps(vars(case), default=str, indent=2)
        )
        sl = slice(o.envs * k, o.envs * (k + 1))
        env.direct_mask[sl] = case.direct
        env.admittance_mask[sl] = case.mode == "admittance"
        env._joint_kp_runtime_scale[sl] = 0.8 if case.mode == "impedance" else 1.0
        torch.manual_seed(case.seed)
        agent = Learner(case, env.device)
        agent.record(0, batch(obs, sl))
        agents.append((agent, sl))
    env._joint_kd_runtime_scale = env._joint_kp_runtime_scale.sqrt()
    for t in range(o.steps * o.iterations):
        a = torch.cat([agent.act(t) for agent, _ in agents])
        obs, r, term, trunc, _ = env.step(a)
        for agent, sl in agents:
            agent.observe(t, batch(obs, sl), r[sl], term[sl], trunc[sl])
            if (t + 1) % o.steps == 0:
                agent.ppo(t + 1)
        if (t + 1) % o.steps == 0:
            print("grid step", t + 1, "episodes", len(env.results))
    for agent, _ in agents:
        assert torch.isfinite(agent.r).all()
        assert all(torch.isfinite(p).all() for p in agent.actor.parameters())
        torch.save(agent.actor.state_dict(), agent.o.out / "actor.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--iterations", type=int, default=64)
    p.add_argument("--net", choices=["mlp", "lstm", "transformer"], default="mlp")
    p.add_argument("--algo", choices=["sac", "ppo"], default="ppo")
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument(
        "--mode", choices=["pd", "impedance", "admittance"], default="impedance"
    )
    p.add_argument("--cable", type=float, default=1.0)
    p.add_argument("--offset-mm", type=float, default=1.2)
    p.add_argument("--moment-gain", type=float, default=0.0)
    p.add_argument(
        "--actor-mask",
        action="store_true",
        help="Evaluation only. Keep controller feedback",
    )
    p.add_argument(
        "--no-history",
        action="store_true",
        help="Evaluation only. Keep the current frame",
    )
    p.add_argument("--compensate", action="store_true")
    p.add_argument("--mask", action="store_true")
    p.add_argument("--symmetric", action="store_true")
    p.add_argument("--direct", action="store_true")
    p.add_argument("--feed-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--suite", type=Path, help="JSON list of named evaluation overrides")
    p.add_argument(
        "--grid",
        action="store_true",
        help="Train five PPO controls in independent world groups",
    )
    p.add_argument(
        "--latch",
        choices=["press", "blocked"],
        help="Evaluation only. Enable reduced latch interlock",
    )
    p.add_argument(
        "--record", action="store_true", help="Record pre-reset latch cycle states"
    )
    add_launcher_args(p)
    o = p.parse_args()
    if (
        min(o.envs, o.iterations, o.steps, o.stride, o.window, o.batch) < 1
        or o.offset_mm < 0
        or o.cable < 0
    ):
        p.error("Expected positive counts and nonnegative offset and cable scale")
    if o.steps * o.envs < 8 and not (o.checkpoint or o.suite or o.feed_only):
        p.error("Training uses eight minibatches, increase envs or steps")
    if (
        o.algo == "sac"
        and o.iterations < 2
        and not (o.checkpoint or o.suite or o.feed_only)
    ):
        p.error("SAC needs at least two iterations including random exploration")
    if o.record and not o.latch:
        p.error("--record requires --latch press or blocked")
    if o.latch and (not o.checkpoint or o.grid or o.direct or o.suite):
        p.error("Use --latch only with a single residual policy checkpoint")
    o.out.mkdir(parents=True, exist_ok=False)
    (o.out / "config.json").write_text(json.dumps(vars(o), default=str, indent=2))
    if o.grid and (
        o.suite
        or o.checkpoint
        or o.feed_only
        or o.direct
        or o.symmetric
        or o.algo != "ppo"
        or o.net != "mlp"
        or o.mode != "impedance"
    ):
        p.error("--grid requires the default PPO architecture and controller")
    cfg = cycle_config(Rj45InsertEnvCfg(), o.envs * (5 if o.grid else 1), o.seed)
    cfg.sim.device = o.device
    with launch_simulation(cfg, o):
        if o.latch:
            from rj45_newton.tasks.rj45_insert.latch_cycle import LatchCycle

            env = LatchCycle(cfg, o.offset_mm, o.mode, o.cable, o.mask, not o.direct)
            env.press_enabled = o.latch == "press"
        else:
            env = JointCycle(cfg, o.offset_mm, o.mode, o.cable, o.mask, not o.direct)
        try:
            env.compensate = o.compensate
            env.moment_gain = o.moment_gain
            env.calibrate()
            obs, _ = env.reset()
            torch.manual_seed(o.seed)
            if o.grid:
                train_grid(env, obs, o)
                return
            if o.suite:
                for item in json.loads(o.suite.read_text()):
                    name = item.pop("name")
                    if not name.isidentifier() or not item.keys() <= {
                        "algo",
                        "net",
                        "window",
                        "stride",
                        "mode",
                        "moment_gain",
                        "compensate",
                        "no_history",
                        "cable",
                        "mask",
                        "actor_mask",
                        "feed_only",
                        "checkpoint",
                        "eval_seed",
                        "offset_mm",
                        "direct",
                    }:
                        raise ValueError(item)
                    case = argparse.Namespace(**(vars(o) | item))
                    if not case.checkpoint and not case.feed_only:
                        raise ValueError("Need a checkpoint or feed_only for " + name)
                    case.out = o.out / name
                    case.out.mkdir()
                    (case.out / "config.json").write_text(
                        json.dumps(vars(case), default=str, indent=2)
                    )
                    env.mode = case.mode
                    env.compensate = case.compensate
                    env.moment_gain = case.moment_gain
                    env.cable = case.cable
                    env.mask = case.mask
                    env.offset_mm = case.offset_mm
                    env.residual = not case.direct
                    env._joint_kp_runtime_scale = (
                        0.8 if case.mode == "impedance" else 1.0
                    )
                    env._joint_kd_runtime_scale = env._joint_kp_runtime_scale**0.5
                    agent = Learner(case, env.device)
                    if case.checkpoint:
                        agent.actor.load_state_dict(
                            torch.load(
                                case.checkpoint,
                                map_location=env.device,
                                weights_only=True,
                            )
                        )
                    print("CASE", name)
                    evaluate(env, agent, case)
                return
            agent = Learner(o, env.device)
            if o.checkpoint:
                agent.actor.load_state_dict(
                    torch.load(o.checkpoint, map_location=env.device, weights_only=True)
                )
            elif not o.feed_only:
                agent.train(env, obs)
                torch.save(agent.actor.state_dict(), o.out / "actor.pt")
            evaluate(env, agent, o)
        finally:
            env.close()


if __name__ == "__main__":
    main()
