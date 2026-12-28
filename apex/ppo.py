"""Proximal Policy Optimization (PPO), written out in full.

usage: python -m apex.ppo --seed 1 --steps 12000000
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import ACTIONS, BEAMS, OBS, TUNE, Fleet

ROOT = Path(__file__).parent.parent


def mlp(outputs, last_scale):
    net = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, 2**0.5)
            nn.init.zeros_(layer.bias)
    with torch.no_grad():
        net[-1].weight *= last_scale / 2**0.5
    return net


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(ACTIONS, 0.01)      # the average action
        self.critic = mlp(1, 1.0)            # how much reward is still to come
        self.log_std = nn.Parameter(torch.full((ACTIONS,), -0.5))   # how much to explore
        # Average and spread of each input. Scaled inputs all have a similar
        # size. Without this, 2 m from a wall (0.03) looks almost like 5 m (0.08).
        self.register_buffer("mean", torch.zeros(OBS))
        self.register_buffer("std", torch.ones(OBS))

    def scale(self, obs):
        return (obs - self.mean) / self.std

    def update_scale(self, obs, weight):
        """Moves the average and spread a little towards those of new data."""
        self.mean.lerp_(obs.mean(0), weight)
        self.std.lerp_(obs.std(0).clamp(min=1e-3), weight)

    def action(self, obs):
        return self.actor(self.scale(obs))

    def policy(self, obs):
        return torch.distributions.Normal(self.action(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(self.scale(obs)).squeeze(-1)


def load(path):
    agent = Agent()
    agent.load_state_dict(torch.load(path, weights_only=True))
    return as_driver(agent)


def as_driver(agent):
    """A function from observations to actions, without exploration."""

    @torch.no_grad()
    def act(obs):
        return agent.action(torch.as_tensor(obs)).clamp(-1, 1).numpy()

    return act


def mirror(obs, action):
    """The same moment seen in a mirror: left and right swap places."""
    beams = obs[:, :BEAMS].flip(1)
    speed, steer, turn = obs[:, BEAMS : BEAMS + 1], obs[:, BEAMS + 1 : BEAMS + 2], obs[:, BEAMS + 2 :]
    return torch.cat([beams, speed, -steer, -turn], 1), action * torch.tensor([-1.0, 1.0])


def advantages(rewards, values, next_values, ended, gamma, lam):
    """Generalized Advantage Estimation: how much better was each action than
    expected? next_values must be 0 after a crash, but not after a time-out."""
    out = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        surprise = rewards[t] + gamma * next_values[t] - values[t]
        running = surprise + gamma * lam * (1 - ended[t]) * running
        out[t] = running
    return out


def validate(agent):
    """Scores the agent without random actions, on the tuning tracks. Same score
    as for the rule-based driver. The test tracks are never used here."""
    from .evaluate import drive
    from .tune_rules import score

    result = drive(as_driver(agent), range(TUNE[0], TUNE[0] + TUNE[1]))
    return score(result), result


def train(seed, total_steps, name=None, cars=256, horizon=128, epochs=6, batch=8192, lr=3e-4, gamma=0.995, lam=0.95,
          clip=0.2, entropy_bonus=0.001, crash_cost=10.0,
          noise=(0.6, 0.15)):
    torch.manual_seed(seed)
    fleet = Fleet(cars)
    agent = Agent()
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    obs = torch.from_numpy(fleet.reset().copy())
    updates = total_steps // (cars * horizon)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    log = csv.writer(open(out / f"train_{name or seed}.csv", "w"), lineterminator="\n")
    log.writerow(["steps", "metres_per_second", "crashes_per_1000_steps", "seconds"])
    start = time.time()
    best = -1.0

    S = lambda *shape: torch.zeros(horizon, cars, *shape)
    all_obs, all_actions, all_logp = S(OBS), S(ACTIONS), S()
    rewards, values, next_values, ended = S(), S(), S(), S()

    for update in range(updates):
        for group in optimizer.param_groups:
            group["lr"] = lr * (1 - update / updates)

        # Random actions are how the agent discovers things, but a driver that
        # twitches must leave a safety margin. So the noise limit shrinks.
        with torch.no_grad():
            limit = noise[0] * (noise[1] / noise[0]) ** min(1.0, update / (0.8 * updates))
            agent.log_std.clamp_(max=float(np.log(limit)))

        # 1. Drive with the current policy and remember everything.
        crashes = metres = 0
        with torch.no_grad():
            for t in range(horizon):
                dist = agent.policy(obs)
                action = dist.sample()
                all_obs[t], all_actions[t] = obs, action
                all_logp[t], values[t] = dist.log_prob(action).sum(-1), agent.value(obs)
                obs = torch.from_numpy(fleet.step(action.numpy()).copy())
                crashed = torch.from_numpy(fleet.crashed.astype(np.float32))
                rewards[t] = torch.from_numpy(fleet.reward) - crash_cost * crashed
                ended[t] = crashed + torch.from_numpy(fleet.timeout.astype(np.float32))
                # A time-out is not the car's fault: the road went on, so the
                # value of the last position still counts. After a crash it is 0.
                next_values[t] = agent.value(torch.from_numpy(fleet.final_obs)) * (1 - crashed)
                crashes += crashed.sum().item()
                metres += fleet.reward.sum() * 10            # the reward is 0.1 per metre

        adv = advantages(rewards, values, next_values, ended, gamma, lam)
        returns = adv + values
        data = [x.flatten(0, 1) for x in (all_obs, all_actions, all_logp, adv, returns)]

        # Every left bend is also a right bend, so each moment is used twice.
        with torch.no_grad():
            m_obs, m_action = mirror(data[0], data[1])
            m_logp = agent.policy(m_obs).log_prob(m_action).sum(-1)
        data = [torch.cat(pair) for pair in zip(data, (m_obs, m_action, m_logp, data[3], data[4]))]

        # 2. Improve the policy, but never move far from the one that drove.
        for _ in range(epochs):
            for idx in torch.randperm(len(data[0])).split(batch):
                o, a, old_logp, ad, ret = (x[idx] for x in data)
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                dist = agent.policy(o)
                ratio = (dist.log_prob(a).sum(-1) - old_logp).exp()
                policy_loss = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                value_loss = (agent.value(o) - ret).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - entropy_bonus * dist.entropy().sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                # Separate limits: a crash causes large critic errors, and with one
                # shared limit those would also shrink the actor's step.
                nn.utils.clip_grad_norm_([*agent.actor.parameters(), agent.log_std], 0.5)
                nn.utils.clip_grad_norm_(agent.critic.parameters(), 0.5)
                optimizer.step()

        steps = (update + 1) * cars * horizon
        row = [steps, round(float(metres) / (cars * horizon * 0.05), 2), round(1000 * crashes / (cars * horizon), 3), round(time.time() - start, 1)]
        log.writerow(row)
        if update % 20 == 0 or update == updates - 1:
            score, result = validate(agent)
            if score > best:
                best = score
                torch.save(agent.state_dict(), out / f"agent_{name or seed}.pt")
            print(f"seed {seed}  steps {row[0]:>9}  speed {row[1]:.1f}  crashes {row[2]:.2f}  {row[3]:.0f}s  "
                  f"tuning tracks: {result['clean_runs']:.0%} clean, {result['mean_speed']:.1f} m/s", flush=True)
        # Between updates only, so old and new probabilities stay comparable.
        # Later updates count less and less, so the scale settles down.
        with torch.no_grad():
            agent.update_scale(data[0], 1 / (update + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=12_000_000)
    args = ap.parse_args()
    train(args.seed, args.steps)
