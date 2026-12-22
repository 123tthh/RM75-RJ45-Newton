"""Train/evaluate a tactile residual controller with Isaac Lab and RSL-RL."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from rj45_newton.tasks.rj45_insert.agents.rsl_rl_ppo_cfg import Rj45InsertPPORunnerCfg
from rj45_newton.tasks.rj45_insert.rj45_insert_env_cfg import Rj45InsertEnvCfg
from rj45_newton.tasks.rj45_insert.touch_env import ProbeEnv, TouchEnv, touch_config
from rsl_rl.runners import OnPolicyRunner


def summarize(rows):
    if not rows:
        return {"episodes": 0}
    touch, lip, ok, force, bottom, timeout, peak, depth, length = np.array(rows).T
    return {
        "episodes": len(rows),
        "contact": int(touch.sum()),
        "lip": int(lip.sum()),
        "success": int(ok.sum()),
        "success_after_lip": int((lip * ok).sum()),
        "over_force": int(force.sum()),
        "bottom": int(bottom.sum()),
        "timeout": int(timeout.sum()),
        "peak_N": float(peak.max()),
        "mean_best_mm": float(depth.mean()),
        "mean_length": float(length.mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offset-mm", type=float, default=1.2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--feed-only", action="store_true")
    add_launcher_args(p)
    opt = p.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    cfg = touch_config(Rj45InsertEnvCfg(), opt.envs, opt.seed)
    cfg.sim.device = opt.device
    with launch_simulation(cfg, opt):
        env = (ProbeEnv if opt.probe else TouchEnv)(cfg, opt.offset_mm, opt.blind)
        try:
            env.calibrate()
            vec = RslRlVecEnvWrapper(env)
            agent = Rj45InsertPPORunnerCfg()
            agent.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
            agent.actor.hidden_dims = [128, 64]
            agent.critic.hidden_dims = [128, 64]
            agent.actor.distribution_cfg.init_std = 0.55
            agent.num_steps_per_env = opt.steps
            agent.save_interval = 10
            agent.device = opt.device
            agent.seed = opt.seed
            agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
            runner = OnPolicyRunner(
                vec, agent.to_dict(), log_dir=str(opt.out), device=opt.device
            )
            if opt.checkpoint:
                runner.load(str(opt.checkpoint))
            start = env._plug_pose_w()[0] - env._cavity_entrance_center_w
            print("Reset mean / std (mm)", start.mean(0) * 1000, start.std(0) * 1000)
            if opt.evaluate:
                env.trace = []
                policy = runner.get_inference_policy(device=opt.device)
                obs = vec.get_observations()
                with torch.inference_mode():
                    for _ in range(env.max_episode_length - 1):
                        command = policy(obs)
                        obs, _rew, _done, _extras = vec.step(
                            torch.zeros_like(command) if opt.feed_only else command
                        )
            else:
                before = (
                    torch.nn.utils.parameters_to_vector(
                        runner.alg.get_policy().parameters()
                    )
                    .detach()
                    .clone()
                )
                runner.learn(opt.iterations)
                after = torch.nn.utils.parameters_to_vector(
                    runner.alg.get_policy().parameters()
                ).detach()
                assert torch.isfinite(after).all() and not torch.equal(before, after)
                print("Policy weight change L2", (after - before).norm().item())
            if opt.evaluate:
                np.savez_compressed(
                    opt.out / "rollouts.npz",
                    steps=torch.stack(env.trace).cpu().numpy(),
                    bodies=np.array(env.robot.body_names),
                )
                first = {}
                for idx, result in zip(env.episode_ids, env.results, strict=True):
                    first.setdefault(idx, result)
                if len(first) != opt.envs:
                    raise RuntimeError(
                        f"Incomplete evaluation: {len(first)} of {opt.envs}"
                    )
                env.results = [first[i] for i in range(opt.envs)]
            summary = summarize(env.results)
            if opt.probe:
                print("Loaded pressure samples", env.pad_count.sum().item())
            print(json.dumps(summary))
            (opt.out / "results.json").write_text(
                json.dumps(
                    {
                        "args": vars(opt),
                        "summary": summary,
                        "reset_mm": (start * 1000).cpu().tolist(),
                        "episodes": env.results,
                    },
                    default=str,
                    indent=2,
                )
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
