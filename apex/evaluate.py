"""Drives every track in a set and reports how it went."""
import argparse
import json
from pathlib import Path

import numpy as np

from .env import TEST, Car

ROOT = Path(__file__).parent.parent


def drive(policy, seeds):
    """One attempt per track, up to 60 seconds each."""
    cars = [Car(s) for s in seeds]
    active = list(range(len(cars)))
    lap_time = np.full(len(cars), np.nan)
    crashed = np.zeros(len(cars), bool)
    metres, seconds = np.zeros(len(cars)), np.zeros(len(cars))
    step = 0
    while active:
        step += 1
        actions = policy(np.stack([cars[i].observe() for i in active]))
        still = []
        for i, (steer, throttle) in zip(active, actions):
            status = cars[i].step(float(steer), float(throttle))
            state = cars[i].state()
            metres[i], seconds[i] = state["travelled"], step * 0.05
            if np.isnan(lap_time[i]) and state["travelled"] >= state["length"]:
                lap_time[i] = seconds[i]
            crashed[i] = status == "crashed"
            if status == "driving":
                still.append(i)
        active = still
    return {
        "tracks": len(cars),
        "clean_runs": float(1 - crashed.mean()),           # a full 60 seconds without a crash
        "finished_lap": float(np.mean(~np.isnan(lap_time))),
        "mean_speed": float(metres.sum() / seconds.sum()),
        "lap_times": [None if np.isnan(t) else round(float(t), 2) for t in lap_time],
    }


def main():
    from .ppo import load
    from .rules import RuleDriver

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", type=int, default=TEST[1])
    args = ap.parse_args()
    seeds = range(TEST[0], TEST[0] + args.tracks)

    results = {"rules": drive(RuleDriver(), seeds)}
    for path in sorted((ROOT / "results").glob("agent_[0-9]*.pt")):
        results[path.stem] = drive(load(path), seeds)

    base = results["rules"]["lap_times"]
    print(f"{args.tracks} test tracks\n{'driver':<10}{'clean runs':>12}{'laps done':>11}{'m/s':>7}{'lap time vs rules':>20}")
    for name, r in results.items():
        # Lap times are compared only on tracks that both drivers finished.
        pairs = [(a, b) for a, b in zip(r["lap_times"], base) if a and b]
        r["lap_time_ratio"] = float(np.mean([a / b for a, b in pairs]))
        print(f"{name:<10}{r['clean_runs']:>12.1%}{r['finished_lap']:>11.1%}{r['mean_speed']:>7.1f}{r['lap_time_ratio'] - 1:>+20.1%}")
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
