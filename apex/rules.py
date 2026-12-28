"""A driver made of simple rules, using exactly the same sensors as the agent."""
import json
from pathlib import Path

import numpy as np

from .env import BEAMS

_u = np.linspace(-1, 1, BEAMS)
ANGLES = np.pi / 2 * _u * np.abs(_u)          # as in Simulator::observe
DEFAULT = {"sharpness": 3.0, "steer": 1.5, "center": 0.3, "brake": 5.0, "margin": 5.0, "top": 30.0, "gain": 0.5}
SAVED = Path(__file__).parent.parent / "results" / "rules.json"


class RuleDriver:
    """Steers towards open road, and drives no faster than it can stop in the
    distance it sees ahead: speed = sqrt(2 * braking * distance)."""

    def __init__(self, params=None):
        self.p = params or (json.loads(SAVED.read_text()) if SAVED.exists() else DEFAULT)

    def __call__(self, obs):
        p = self.p
        beams, speed = obs[:, :BEAMS] * 60.0, obs[:, BEAMS] * 40.0
        weight = (beams / 60 + 1e-3) ** p["sharpness"] * np.gradient(ANGLES)   # sparse beams cover more
        direction = (weight * ANGLES).sum(1) / weight.sum(1)
        left, right = beams[:, -1], beams[:, 0]
        steer = p["steer"] * direction + p["center"] * (left - right) / (left + right)
        ahead = beams[:, BEAMS // 2 - 1 : BEAMS // 2 + 2].max(1)
        target = np.minimum(np.sqrt(2 * p["brake"] * np.maximum(ahead - p["margin"], 0.5)), p["top"])
        return np.clip(np.stack([steer, p["gain"] * (target - speed)], 1), -1, 1)
