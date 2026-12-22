"""Finite-history actors, clipped PPO and replay-based twin-Q SAC."""

import copy
import math

import torch
from torch import nn


def mlp(n, out):
    return nn.Sequential(
        nn.Linear(n, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, out)
    )


class Actor(nn.Module):
    def __init__(self, kind, sac, window):
        super().__init__()
        self.kind = kind
        self.sac = sac
        if kind == "lstm":
            self.encoder = nn.LSTM(30, 48, batch_first=True)
        if kind == "transformer":
            self.project = nn.Linear(30, 48)
            self.position = nn.Parameter(torch.randn(window, 48) * 0.02)
            self.encoder = nn.TransformerEncoderLayer(
                48, 4, 96, dropout=0.0, batch_first=True
            )
        self.head = mlp(30 if kind == "mlp" else 78, 6 if sac else 3)
        self.head[-1].weight.data.mul_(0.1)
        self.head[-1].bias.data.zero_()
        if not sac:
            self.log_std = nn.Parameter(torch.full((3,), -0.55))

    def forward(self, h):
        x = h[:, -1]
        if self.kind == "lstm":
            x = torch.cat((x, self.encoder(h)[0][:, -1]), 1)
        if self.kind == "transformer":
            x = torch.cat((x, self.encoder(self.project(h) + self.position)[:, -1]), 1)
        out = self.head(x)
        if self.sac:
            mu, scale = out.chunk(2, 1)
            return mu, (scale - 0.5).clamp(-4, 1)
        return out, self.log_std.clamp(-3, 0)

    def sample(self, h, raw=None, det=False):
        mu, ls = self(h)
        if raw is None:
            raw = mu if det else mu + ls.exp() * torch.randn_like(mu)
        lp = -0.5 * ((raw - mu) / ls.exp()).square() - ls - 0.5 * math.log(2 * math.pi)
        # Stable log determinant for the tanh transformation.
        lp -= 2 * (math.log(2) - raw - nn.functional.softplus(-2 * raw))
        return raw, lp.sum(1)


def histories(x, episode, t, i, lag):
    # Each entry contains only frames from the current episode. Leading zeros
    # are padding; no observation from the next transition is used.
    k = t[:, None] + lag
    j = i[:, None]
    idx = k.clamp_min(0)
    valid = (k >= 0) & (episode[idx, j] == episode[t, i, None])
    return x[idx, j] * valid[:, :, None]


def optimize(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0)
    opt.step()


class Learner:
    def __init__(self, opt, device):
        self.o = opt
        self.d = device
        self.sac = opt.algo == "sac"
        self.window = 1 if opt.net == "mlp" else opt.window
        self.actor = Actor(opt.net, self.sac, self.window).to(device)
        self.pi = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.n = opt.envs
        self.m = 30 if opt.symmetric else 35
        self.ids = torch.arange(self.n, device=device)
        self.lag = torch.arange(1 - self.window, 1, device=device) * opt.stride
        self.end = opt.steps * opt.iterations

        def buf(*shape):
            return torch.zeros((self.end + 1, self.n, *shape), device=device)

        self.x = buf(30)
        self.s = buf(self.m)
        self.ep = buf()
        self.done = buf()
        self.a = buf(3)
        self.r = buf()
        self.lp = buf()
        if self.sac:
            self.q = nn.ModuleList([mlp(self.m + 3, 1) for _ in range(2)]).to(device)
            self.target = copy.deepcopy(self.q).requires_grad_(False)
            self.qopt = torch.optim.Adam(self.q.parameters(), lr=5e-4)
        else:
            self.v = mlp(self.m, 1).to(device)
            self.vopt = torch.optim.Adam(self.v.parameters(), lr=0.001)

    def record(self, t, obs):
        self.x[t] = obs["policy"]
        self.s[t] = obs["critic"][:, : self.m]

    def get(self, t, i):
        return histories(self.x, self.ep, t, i, self.lag)

    @torch.no_grad()
    def act(self, t):
        h = self.get(torch.full_like(self.ids, t), self.ids)
        raw, self.lp[t] = self.actor.sample(h)
        if self.sac and t < self.o.steps:
            self.a[t].uniform_(-1, 1)
        else:
            self.a[t] = raw.tanh() if self.sac else raw
        return self.a[t] if self.sac else self.a[t].tanh()

    @torch.no_grad()
    def observe(self, t, obs, r, term, trunc):
        self.r[t] = r * 0.2
        self.done[t] = (term | trunc).float()
        self.ep[t + 1] = self.ep[t] + self.done[t]
        self.record(t + 1, obs)

    def ppo(self, end):
        b = self.o.steps
        start = end - b
        with torch.no_grad():
            val = self.v(self.s[start : end + 1]).squeeze(-1)
            cont = 0.99 * (1 - self.done[start:end])
            delta = self.r[start:end] + cont * val[1:] - val[:-1]
            adv = delta.clone()
            for k in reversed(range(b - 1)):
                adv[k] += 0.95 * cont[k] * adv[k + 1]
            ret = adv + val[:-1]
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(5):
            for idx in torch.randperm(self.n * b, device=self.d).chunk(8):
                k, i = idx // self.n, idx % self.n
                t = start + k
                _, lp = self.actor.sample(self.get(t, i), self.a[t, i])
                ratio = (lp - self.lp[t, i]).exp()
                gains = adv[k, i]
                loss = (
                    -torch.minimum(ratio * gains, ratio.clamp(0.8, 1.2) * gains).mean()
                    - 0.003 * self.actor.log_std.sum()
                )
                optimize(self.pi, loss)
                optimize(
                    self.vopt,
                    (self.v(self.s[t, i]).flatten() - ret[k, i]).square().mean(),
                )

    def replay(self, end):
        # Uniform across all collected transitions. Truncation is terminal for
        # this finite-horizon objective, so no value leaks across auto-resets.
        idx = torch.randint(end * self.n, (self.o.batch,), device=self.d)
        t, i = idx // self.n, idx % self.n
        with torch.no_grad():
            raw, logp = self.actor.sample(self.get(t + 1, i))
            sa = torch.cat((self.s[t + 1, i], raw.tanh()), 1)
            future = (
                torch.minimum(*[q(sa).flatten() for q in self.target]) - 0.035 * logp
            )
            y = self.r[t, i] + 0.99 * (1 - self.done[t, i]) * future
        sa = torch.cat((self.s[t, i], self.a[t, i]), 1)
        optimize(self.qopt, sum((q(sa).flatten() - y).square().mean() for q in self.q))
        self.q.requires_grad_(False)
        raw, logp = self.actor.sample(self.get(t, i))
        sa = torch.cat((self.s[t, i], raw.tanh()), 1)
        optimize(
            self.pi,
            (0.035 * logp - torch.minimum(*[q(sa).flatten() for q in self.q])).mean(),
        )
        self.q.requires_grad_(True)
        with torch.no_grad():
            for dst, src in zip(
                self.target.parameters(), self.q.parameters(), strict=True
            ):
                dst.lerp_(src, 0.01)

    def train(self, env, obs):
        self.record(0, obs)
        initial = (
            torch.nn.utils.parameters_to_vector(self.actor.parameters())
            .detach()
            .clone()
        )
        for t in range(self.end):
            self.observe(t, *env.step(self.act(t))[:4])
            if self.sac and t >= self.o.steps:
                self.replay(t + 1)
            if (t + 1) % self.o.steps == 0:
                if not self.sac:
                    self.ppo(t + 1)
                change = (
                    (
                        torch.nn.utils.parameters_to_vector(
                            self.actor.parameters()
                        ).detach()
                        - initial
                    )
                    .norm()
                    .item()
                )
                if (
                    not math.isfinite(change)
                    or not torch.isfinite(self.r[t + 1 - self.o.steps : t + 1]).all()
                ):
                    raise RuntimeError("Nonfinite training")
                print(
                    "step",
                    t + 1,
                    "actor change",
                    round(change, 4),
                    "episodes",
                    len(env.results),
                    "last 128 cycles",
                    sum(row[1] for row in env.results[-128:]),
                )
        assert change > 0
