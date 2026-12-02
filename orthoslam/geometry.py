"""Calibrated perspective projection and world-space rays."""

import numpy as np


def hom(a):
    return np.hstack([a, np.ones((len(a), 1))])


# ----------------------------------------------------------------------------- camera
def project(K, R, C, P):
    pc = (P - C) @ R  # rows: R^T (P - C)
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def rays_world(K, R, x):
    m = hom(x) @ np.linalg.inv(K).T
    return m @ R.T  # d = R m
