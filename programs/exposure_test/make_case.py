#!/usr/bin/env python3
"""make_case.py <out dir>: writes exposure_test's inputs, and what lib/exposure.zgal's kernels must
make of them, computed here in float64: a random render (a transmittance in .w) and dL/dI' on a
37x23 image, and three cameras' exposure states of which the middle one is used, part way through
training. Prints exposure_test's arguments. numpy's default_rng, so the same on every platform."""

import os
import sys

import numpy as np

W, H, CAMERAS, CAMERA, LR = 37, 23, 3, 1, 0.01


def main(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    render = rng.uniform(-0.05, 1.05, (W * H, 4)).astype("<f4")
    grads = rng.normal(0.02, 0.1, (W * H, 4)).astype("<f4")
    # (gain - 1, steps), offset, the gain's moments, the offset's
    state = np.zeros((CAMERAS, 6, 4), "<f4")
    state[:, 0, :3] = rng.uniform(-0.3, 0.3, (CAMERAS, 3))
    state[:, 1, :3] = rng.uniform(-0.1, 0.1, (CAMERAS, 3))
    state[:, 2::2, :3] = rng.normal(0, 5, (CAMERAS, 2, 3))
    state[:, 3::2, :3] = rng.uniform(1, 30, (CAMERAS, 2, 3))
    state[:, 0, 3] = [4, 7, 2]

    s = state[CAMERA].astype(float)
    gain, offset = 1 + s[0, :3], s[1, :3]
    x, d = render[:, :3].astype(float), grads[:, :3].astype(float)
    exposed = np.concatenate([gain * x + offset, render[:, 3:]], 1)
    back = np.concatenate([gain * d, np.zeros((W * H, 1))], 1)
    sums = np.zeros((2, 4))
    sums[0, :3] = (d * x).sum(0)  # dL/dgain, as I' = gain I + offset
    sums[1, :3] = d.sum(0)
    after = state.astype(float)
    t = s[0, 3] + 1
    for row, (p, g) in enumerate(((s[0, :3], sums[0, :3]), (s[1, :3], sums[1, :3]))):
        m = 0.9 * s[2 + 2 * row, :3] + 0.1 * g
        v = 0.999 * s[3 + 2 * row, :3] + 0.001 * g * g
        after[CAMERA, row, :3] = p - LR * (m / (1 - 0.9 ** t)) / np.sqrt(v / (1 - 0.999 ** t))
        after[CAMERA, 2 + 2 * row, :3] = m
        after[CAMERA, 3 + 2 * row, :3] = v
    after[CAMERA, 0, 3] = t
    for name, data in (("render", render), ("grads", grads), ("state", state), ("exposed", exposed),
                       ("back", back), ("sums", sums), ("after", after)):
        np.asarray(data, "<f4").tofile(os.path.join(out, name + ".bin"))
    print(" ".join([f"--{n} {out}/{n}.bin" for n in ("render", "grads", "state", "exposed", "back", "sums", "after")]
                   + [f"--pixels {W * H}", f"--cameras {CAMERAS}", f"--camera {CAMERA}", f"--lr {LR}"]))


if __name__ == "__main__":
    main(sys.argv[1])
