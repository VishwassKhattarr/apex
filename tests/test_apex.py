"""Run with: python -m pytest tests"""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from apex.env import OBS, Car, Fleet
from apex.ppo import advantages
from apex.rules import ANGLES, DEFAULT, RuleDriver

ROOT = Path(__file__).parent.parent


def test_threads_do_not_change_the_result():
    actions = np.random.default_rng(0).uniform(-1, 1, (300, 64, 2)).astype(np.float32)
    actions[..., 1] = 1                               # full throttle, so cars crash and restart
    runs = []
    for threads in (1, 3):
        fleet = Fleet(64, threads)
        fleet.reset()
        runs.append([(fleet.step(a).copy(), fleet.reward.copy(), fleet.crashed.copy()) for a in actions])
    for a, b in zip(*runs):
        for x, y in zip(a, b):
            assert np.array_equal(x, y)
    assert sum(r[2].sum() for r in runs[0]) > 0


def test_tracks_are_closed_and_wide_enough():
    for seed in range(300):
        left, right = Car(seed).walls()
        assert np.allclose(np.linalg.norm(left - right, axis=1), 9, atol=1e-3)
        gaps = np.linalg.norm(np.roll(left, -1, 0) - left, axis=1)
        assert gaps.max() < 8                         # no jump, also not at the end


def test_beams_match_an_exact_calculation():
    """Checks the fast sensor code against testing every wall in Python."""
    for seed in range(25):
        car, driver = Car(seed), RuleDriver(DEFAULT)
        for step in range(120):
            obs = car.observe()
            if step % 40 == 0:
                s, walls = car.state(), car.walls()
                for k, seen in enumerate(obs[:11]):
                    a = s["heading"] + ANGLES[k]
                    d, best = np.array([np.cos(a), np.sin(a)]), 60.0
                    for w in walls:
                        p, e = w - [s["x"], s["y"]], np.roll(w, -1, 0) - w
                        cross = d[0] * e[:, 1] - d[1] * e[:, 0]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            t = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) / cross
                            u = (p[:, 0] * d[1] - p[:, 1] * d[0]) / cross
                        hits = t[(t >= 0) & (u >= 0) & (u <= 1)]
                        best = min(best, hits.min(initial=60.0))
                    assert seen * 60 == pytest.approx(best, abs=0.05)
            if car.step(*map(float, driver(obs[None])[0])) != "driving":
                break


def test_car_runs_wide_when_too_fast():
    def turning_circle(speed):
        car = Car(0)
        while car.state()["speed"] < speed:
            if car.step(0, 1) != "driving":
                break
        for _ in range(6):
            car.step(1, 0)
        s = car.state()
        return s["speed"] / max(abs(car.observe()[-1]), 1e-6)

    assert turning_circle(15) > 2 * turning_circle(5)


def test_advantages_by_hand():
    one = lambda *v: torch.tensor(v).unsqueeze(1)
    # Step 1 ends in a crash, so nothing from step 2 may leak into it.
    adv = advantages(one(1.0, 2.0, 3.0), one(0.5, 0.5, 0.5), one(0.5, 0.0, 0.5), one(0.0, 1.0, 0.0), 0.9, 0.5)
    d0, d1, d2 = 1 + 0.45 - 0.5, 2 - 0.5, 3 + 0.45 - 0.5
    assert adv.squeeze().tolist() == pytest.approx([d0 + 0.45 * d1, d1, d2])


@pytest.mark.skipif(not (ROOT / "results/agent_1.bin").exists(), reason="no exported agent")
def test_cpp_policy_matches_pytorch():
    from apex.ppo import load

    obs = np.random.default_rng(1).uniform(-1, 1, (200, OBS)).astype(np.float32)
    text = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in obs)
    out = subprocess.run([ROOT / "build/drive", ROOT / "results/agent_1.bin", "--stdin"], input=text,
                         capture_output=True, text=True, check=True).stdout
    assert np.allclose(np.loadtxt(out.splitlines()), load(ROOT / "results/agent_1.pt")(obs), atol=1e-5)
