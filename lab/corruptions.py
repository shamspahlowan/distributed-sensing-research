"""The 7 ModelNet-C point-cloud corruptions, ported line by line from the authors' code.

Source: Ren, Pan, Liu, "Benchmarking and Analyzing Point Cloud Classification under
Corruptions", ICML 2022. github.com/jiawei-ren/ModelNet-C, build_modelnetc/corrupt_utils.py
(Apache-2.0). OmniObject3D-C uses the same file. Occlusion and LiDAR (ModelNet40-C) need the
meshes and live in lab/raycast.py.

Each function takes one cloud (P, 3), unit-sphere normalized like lab/modelnet.py stores them,
a severity 1..5 (the original code counts 0..4) and a numpy Generator. Drop and add corruptions
change the number of points, but by a fixed amount per severity, so a corrupted set still stacks.

Deliberate differences from the original, to state in the paper:
- randomness comes from a passed Generator instead of global np.random, so every run is
  reproducible from its seed (the authors warn that self-generated sets differ from the official
  ones anyway, so numbers are never reported as "ModelNet-C").
- we also corrupt training clouds (a robot whose sensor was always faulty); the benchmark is
  test-only.
Kept as in the original: add_local's "pull inside the unit sphere" divides by the squared norm,
not the norm (points still end inside the sphere).
"""

import math

import numpy as np


def _normalize(pc):
    pc = pc - pc.mean(axis=0)
    return pc / np.sqrt((pc**2).sum(axis=1)).max()


def _shuffle(pc, rng):
    return pc[rng.permutation(len(pc))]


def _cluster_sizes(num_clusters, total, rng):
    """Split `total` points over clusters at random, as the original's _gen_random_cluster_sizes."""
    return np.bincount(rng.integers(num_clusters, size=total), minlength=num_clusters)


def _inside_unit_sphere(n, rng):
    radius = rng.uniform(0.0, 1.0, (n, 1)) ** (1 / 3)
    theta = np.arccos(rng.uniform(-1.0, 1.0, (n, 1)))
    phi = rng.uniform(0, 2 * np.pi, (n, 1))
    return np.concatenate([radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi), radius * np.cos(theta)], axis=1)


def scale(pc, severity, rng):
    """Range calibration bias: stretch each axis by its own factor in [1/s, s], renormalize."""
    s = [1.6, 1.7, 1.8, 1.9, 2.0][severity - 1]
    return _normalize(pc * rng.uniform(1.0 / s, s, size=3))


def jitter(pc, severity, rng):
    """Range noise: Gaussian noise, sigma 0.01..0.05."""
    return pc + 0.01 * severity * rng.standard_normal(pc.shape)


def rotate(pc, severity, rng):
    """Mounting tilt: random angles up to 6..30 degrees about x, y and z."""
    clip = math.pi / 6 / 5 * severity
    a = rng.uniform(-clip, clip, size=3)
    Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    Ry = np.array([[np.cos(a[1]), 0, np.sin(a[1])], [0, 1, 0], [-np.sin(a[1]), 0, np.cos(a[1])]])
    Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    return pc @ (Rz @ Ry @ Rx)


def dropout_global(pc, severity, rng):
    """Beam dropout / weak returns: remove 25..75% of points at random."""
    rate = [0.25, 0.375, 0.5, 0.625, 0.75][severity - 1]
    return _shuffle(pc, rng)[: int(len(pc) * (1 - rate))]


def dropout_local(pc, severity, rng):
    """Blind spots: remove 100..500 points in 1-7 clusters around random points."""
    n = len(pc)
    sizes = _cluster_sizes(rng.integers(1, 8), 100 * severity, rng)
    for k in sizes:
        pc = _shuffle(pc, rng)
        far_first = np.argsort(((pc - pc[:1]) ** 2).sum(axis=1), kind="stable")[::-1]
        n -= k
        pc = pc[far_first][:n]  # the k points nearest the cluster centre are cut
    return pc


def add_global(pc, severity, rng):
    """Crosstalk: 10..50 stray points anywhere inside the unit sphere."""
    return np.concatenate([pc, _inside_unit_sphere(10 * severity, rng)], axis=0)


def add_local(pc, severity, rng):
    """Spurious blobs: 100..500 extra points in 1-7 Gaussian clusters on the surface."""
    n, total = len(pc), 100 * severity
    num_clusters = rng.integers(1, 8)
    sizes = _cluster_sizes(num_clusters, total, rng)
    pc = _shuffle(pc, rng)
    add = np.zeros((total, 3))
    start = 0
    for i, k in enumerate(sizes):  # cluster i grows around the i-th (shuffled) point
        sigma = rng.uniform(0.075, 0.125)
        add[start : start + k] = pc[i] + sigma * rng.standard_normal((k, 3))
        start += k
    sq = (add**2).sum(axis=1)
    add[sq > 1] /= sq[sq > 1, None]  # as the original: squared norm, see module docstring
    return np.concatenate([pc, add], axis=0)[: n + total]


CORRUPTIONS = {f.__name__: f for f in (scale, jitter, rotate, dropout_global, dropout_local, add_global, add_local)}


def corrupt(X, name, severity, rng):
    """Corrupt every cloud of X (N, P, 3); returns float32 (N, P', 3)."""
    assert 1 <= severity <= 5, severity
    f = CORRUPTIONS[name]
    return np.stack([f(pc, severity, rng) for pc in X]).astype(np.float32)
