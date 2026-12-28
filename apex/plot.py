"""Draws the results: learning curves and one lap of each driver."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .env import TEST, Car
from .ppo import load
from .rules import RuleDriver

ROOT = Path(__file__).parent.parent


def lap(policy, seed):
    car, points = Car(seed), []
    while True:
        s = car.state()
        points.append((s["x"], s["y"], s["speed"]))
        if s["travelled"] >= s["length"]:
            return car, np.array(points), f"{len(points) * 0.05 - 0.05:.1f} s"
        if car.step(*map(float, policy(car.observe()[None])[0])) != "driving":
            return car, np.array(points), "did not finish"


def main(seed=TEST[0] + 3):
    drivers = {"Rules": RuleDriver(), "Learned": load(ROOT / "results" / "agent_1.pt")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, (name, policy) in zip(axes, drivers.items()):
        car, p, result = lap(policy, seed)
        for wall in car.walls():
            ax.plot(*np.vstack([wall, wall[:1]]).T, color="#555", lw=1)
        line = LineCollection(np.stack([p[:-1, :2], p[1:, :2]], 1), array=p[1:, 2], cmap="viridis", lw=3, clim=(5, 30))
        ax.add_collection(line)
        ax.set_title(f"{name}: {result}")
        ax.set_aspect("equal")
        ax.axis("off")
    fig.colorbar(line, ax=axes, label="speed (m/s)", shrink=0.7)
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "lap.png", dpi=110)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for path in sorted((ROOT / "results").glob("train_[0-9]*.csv")):
        rows = list(csv.DictReader(open(path)))
        x = np.array([float(r["steps"]) for r in rows]) / 1e6
        for ax, key in zip(axes, ("metres_per_second", "crashes_per_1000_steps")):
            y = np.convolve([float(r[key]) for r in rows], np.ones(10) / 10, "valid")
            ax.plot(x[9:], y, label=f"seed {path.stem.split('_')[1]}")
    axes[0].set(xlabel="million steps", ylabel="speed (m/s)")
    axes[1].set(xlabel="million steps", ylabel="crashes per 1,000 steps")
    axes[0].legend()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "docs" / "training.png", dpi=110)


if __name__ == "__main__":
    main()
