"""Finds good settings for the rule-based driver, so the comparison is fair.

Tries random settings on the tuning tracks and keeps improving the best one.
"""
import json

import numpy as np

from .env import TUNE
from .evaluate import drive
from .rules import DEFAULT, SAVED, RuleDriver


def score(result):
    # Distance matters, but a driver that crashes is not a good baseline.
    return result["mean_speed"] * result["clean_runs"] ** 2


def main(tries=150):
    rng = np.random.default_rng(0)
    seeds = range(TUNE[0], TUNE[0] + 40)
    best, best_score = DEFAULT, score(drive(RuleDriver(DEFAULT), seeds))
    for i in range(tries):
        spread = 0.5 if i < tries // 2 else 0.15
        trial = {k: float(v * np.exp(rng.normal(0, spread))) for k, v in best.items()}
        s = score(drive(RuleDriver(trial), seeds))
        if s > best_score:
            best, best_score = trial, s
            print(f"try {i}: {s:.2f}", flush=True)
    SAVED.parent.mkdir(exist_ok=True)
    SAVED.write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
