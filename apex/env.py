"""Python access to the C++ simulator."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

_path = os.environ.get("APEX_LIB", Path(__file__).parent.parent / "build" / "libapex.so")
_lib = ct.CDLL(str(_path))
_f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
_u8 = np.ctypeslib.ndpointer(np.uint8, flags="C")

for name, result, args in [
    ("apex_obs_size", ct.c_int, []),
    ("apex_beams", ct.c_int, []),
    ("fleet_new", ct.c_void_p, [ct.c_int, ct.c_int, ct.c_uint64, ct.c_uint64]),
    ("fleet_free", None, [ct.c_void_p]),
    ("fleet_reset", None, [ct.c_void_p, _f32]),
    ("fleet_step", None, [ct.c_void_p, _f32, _f32, _f32, _u8, _u8, _f32]),
    ("sim_new", ct.c_void_p, [ct.c_uint64]),
    ("sim_free", None, [ct.c_void_p]),
    ("sim_observe", None, [ct.c_void_p, _f32]),
    ("sim_step", ct.c_int, [ct.c_void_p, ct.c_float, ct.c_float, ct.POINTER(ct.c_float)]),
    ("sim_state", None, [ct.c_void_p, _f32]),
    ("sim_track", ct.c_int, [ct.c_void_p, ct.c_void_p, ct.c_void_p]),
]:
    fn = getattr(_lib, name)
    fn.restype, fn.argtypes = result, args

OBS = _lib.apex_obs_size()
BEAMS = _lib.apex_beams()
ACTIONS = 2

# Training, tuning and testing use different tracks. The test tracks are only
# ever used by evaluate.py.
TRAIN = (0, 1_000_000)          # first seed, number of seeds
TUNE = (10_000_000, 100)
TEST = (20_000_000, 500)


class Fleet:
    """Many cars at once. Cars that finish restart on a new track."""

    def __init__(self, cars, threads=None, seeds=TRAIN):
        self.n = cars
        self._f = _lib.fleet_new(cars, threads or os.cpu_count(), *seeds)
        self.obs = np.zeros((cars, OBS), np.float32)
        self.final_obs = np.zeros((cars, OBS), np.float32)
        self.reward = np.zeros(cars, np.float32)
        self.crashed = np.zeros(cars, np.uint8)
        self.timeout = np.zeros(cars, np.uint8)

    def reset(self):
        _lib.fleet_reset(self._f, self.obs)
        return self.obs

    def step(self, actions):
        actions = np.ascontiguousarray(actions, np.float32)
        assert actions.shape == (self.n, ACTIONS)
        _lib.fleet_step(self._f, actions, self.obs, self.reward, self.crashed, self.timeout, self.final_obs)
        return self.obs

    def __del__(self):
        if getattr(self, "_f", None):
            _lib.fleet_free(self._f)
            self._f = None


class Car:
    """One car on one track, for testing and drawing."""

    def __init__(self, seed):
        self._s = _lib.sim_new(seed)
        self._reward = ct.c_float()

    def observe(self):
        obs = np.zeros(OBS, np.float32)
        _lib.sim_observe(self._s, obs)
        return obs

    def step(self, steer, throttle):
        """Returns "driving", "crashed" or "time up"."""
        return ("driving", "crashed", "time up")[_lib.sim_step(self._s, steer, throttle, ct.byref(self._reward))]

    @property
    def reward(self):
        return self._reward.value

    def state(self):
        out = np.zeros(6, np.float32)
        _lib.sim_state(self._s, out)
        return dict(zip(("x", "y", "heading", "speed", "travelled", "length"), out.tolist()))

    def walls(self):
        n = _lib.sim_track(self._s, None, None)
        left, right = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
        _lib.sim_track(self._s, left.ctypes.data, right.ctypes.data)
        return left, right

    def __del__(self):
        if getattr(self, "_s", None):
            _lib.sim_free(self._s)
            self._s = None
