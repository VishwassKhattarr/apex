"""Writes a trained agent to a small file for the C++ program 'drive'.

usage: python -m apex.export results/agent_1.pt results/agent_1.bin
"""
import struct
import sys

import torch


def export(source, target):
    state = torch.load(source, weights_only=True)
    names = sorted(k[: -len(".weight")] for k in state if k.startswith("actor.") and k.endswith(".weight"))
    with open(target, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for n in names:
            w, b = state[n + ".weight"], state[n + ".bias"]
            if n == names[0]:   # build the input scaling into the first layer
                b = b - w @ (state["mean"] / state["std"])
                w = w / state["std"]
            f.write(struct.pack("<ii", w.shape[1], w.shape[0]))
            f.write(w.numpy().astype("<f4").tobytes())
            f.write(b.numpy().astype("<f4").tobytes())


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
