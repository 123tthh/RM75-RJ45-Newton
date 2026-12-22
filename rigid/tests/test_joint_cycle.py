import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from rj45_newton.tasks.rj45_insert.joint_cycle import JointCycle, estimate, tension

spec = importlib.util.spec_from_file_location(
    "cycle_rl", Path(__file__).parents[1] / "scripts" / "cycle_rl.py"
)
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)


def test_reaction_reconstruction():
    j = torch.cat([torch.eye(6), torch.ones(6, 1)], 1)[None]
    w = torch.tensor([[0.02, -0.07, 0.15, 0.001, 0.002, -0.001]])
    tau = (j.mT @ w.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(estimate(j, tau), w)
    assert torch.isfinite(estimate(j * 0, tau)).all()


def test_cable_only_pulls_in_tension():
    r = torch.tensor([[0.09, 0.0, 0.0], [0.11, 0.0, 0.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(
        tension(r, r * 0),
        torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    assert tension(r, -r * 10).abs().sum() == 0


def test_no_privileged_leak():
    z = torch.zeros(3, 3)
    truth = torch.ones(3, 2)
    fake = SimpleNamespace(
        _plug_pose_w=lambda: (z, None),
        episode_length_buf=torch.ones(3),
        origin=z.clone(),
        prev_pos=z.clone(),
        tail_prev=z.clone(),
        attachment=z,
        mid=z.clone(),
        dir=z,
        anchor=z.clone(),
        command=z,
        tau=torch.zeros(3, 7),
        load=torch.zeros(3, 6),
        event=torch.zeros(3, 6),
        phase=z[:, 0],
        dwell=z[:, 0],
        seated=z[:, 0],
        _compute_cavity_terms=lambda *_: {
            "lateral_components": truth,
            "insertion_depth": truth[:, 0],
            "align_rad": truth[:, 1],
        },
    )
    a = JointCycle._get_observations(fake)
    truth.mul_(2)
    b = JointCycle._get_observations(fake)
    assert a["policy"].shape == (3, 30) and a["critic"].shape == (3, 35)
    assert torch.equal(a["policy"], b["policy"]) and not torch.equal(
        a["critic"], b["critic"]
    )
    assert not JointCycle.use_plug_sensor


def test_history_padding_cross_reset_and_future():
    x = torch.arange(1.0, 13.0).view(6, 2, 1)
    ep = torch.tensor([[0, 0], [0, 0], [1, 0], [1, 0], [1, 1], [1, 1]])
    h = rl.histories(
        x, ep, torch.tensor([1, 3, 5]), torch.tensor([0, 0, 1]), torch.arange(-3, 1)
    )
    assert h.squeeze(-1).tolist() == [
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 5.0, 7.0],
        [0.0, 0.0, 10.0, 12.0],
    ]


def test_squash_density_and_gradient():
    for kind in ["mlp", "lstm", "transformer"]:
        for sac in (True, False):
            actor = rl.Actor(kind, sac, 4)
            h = torch.randn(2, 4, 30)
            raw, logp = actor.sample(h)
            assert torch.isfinite(logp).all()
            _, again = actor.sample(h, raw.detach())
            torch.testing.assert_close(logp, again)
            (raw.tanh().mean() + logp.mean()).backward()
            assert all(torch.isfinite(p.grad).all() for p in actor.parameters())


def test_stable_insert_before_clearance():

    z = torch.zeros(2)
    xyz = torch.zeros(2, 3)
    state = SimpleNamespace(
        origin=xyz,
        _plug_pose_w=lambda: (xyz, None),
        dwell=z.clone(),
        load=torch.zeros(2, 6),
        phase=z.clone(),
        event=torch.zeros(2, 6),
        probes=z.clone(),
        _last_over_force=z.bool(),
        _last_through_bottom=z.bool(),
        _last_success=z.bool(),
        advance=z.clone(),
        seated=z.clone(),
        episode_length_buf=torch.tensor([50, 50]),
        _last_insertion_depth=z.clone(),
        clear=z.clone(),
        _last_timeout=z.bool(),
    )
    state._last_success[0] = True
    assert not JointCycle._finish_cycle(state, z.bool())[0].any()
    state._last_insertion_depth.fill_(-0.003)
    for _ in range(2):
        assert not JointCycle._finish_cycle(state, z.bool())[0].any()
    assert JointCycle._finish_cycle(state, z.bool())[0].tolist() == [True, False]


def test_small_learning_updates_on_cpu():
    class Sim:
        results = ()

        def step(self, a):
            assert (a.abs() <= 1).all()
            x = torch.randn(8, 35)
            return (
                {"policy": x[:, :30], "critic": x},
                -a.square().sum(1),
                torch.rand(8) < 0.1,
                torch.zeros(8, dtype=torch.bool),
                {},
            )

    opts = SimpleNamespace(
        net="lstm",
        envs=8,
        steps=4,
        iterations=2,
        batch=8,
        window=3,
        stride=1,
        symmetric=False,
    )
    env = Sim()
    for opts.algo in ("ppo", "sac"):
        learner = rl.Learner(opts, "cpu")
        learner.train(env, env.step(torch.zeros(8, 3))[0])


def test_drag_estimate_freezes_on_impact():
    # Identical J in two worlds, one low external load and one large impulse.
    j = torch.eye(6, 7).expand(2, -1, -1)
    z = torch.zeros(2)
    state = SimpleNamespace(
        tau=torch.zeros(2, 7),
        reaction=torch.zeros(2, 7),
        pull=torch.zeros(2, 7),
        _ee_jacobian=lambda: j,
        _contact_force_norm=z.clone(),
        peak=z.clone(),
        peak_tau=z.clone(),
        bias=torch.zeros(2, 6),
        episode_length_buf=torch.tensor([20, 20]),
        load=torch.zeros(2, 6),
        compensate=True,
        mask=False,
        drag=torch.zeros(2, 7),
        moment_gain=0.0,
    )
    state.pull[:, 0] = 0.015
    state.reaction[1, 2] = 0.1
    JointCycle._update_wrench_buffers(state)
    torch.testing.assert_close(state.drag[:, 0], torch.tensor([0.0048, 0.0]))
    assert state.drag[1].abs().sum() == 0
    assert state.load[1, 2] > 0.09
    state.mask = True
    JointCycle._update_wrench_buffers(state)
    assert state.tau.abs().sum() == state.load.abs().sum() == 0
    assert state.peak[1] > 0.09
