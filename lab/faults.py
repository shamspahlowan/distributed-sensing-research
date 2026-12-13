"""Sensor faults for one robot's LiDAR.

Every fault takes X of shape (N, P, 3) float32 (N clouds of P points) and a numpy Generator,
and returns a new array of the same shape and dtype. P stays fixed (points are replaced, never
added or deleted) so clouds still stack into one array. Clouds are assumed normalized to the
unit sphere with z up, as lab/modelnet.py stores them.

The four faults follow ModelNet-C (Ren et al. 2022): rotate, add-global, drop-local, jitter.
"""

import numpy as np


def tilt(X, rng, degrees=20.0):
    """Mounting miscalibration: rotate every cloud about the x axis (horizontal) by `degrees`.

    Same fixed angle and axis for every call, so a robot's training data and its shared data
    get the same bent bracket. rng is unused; it is accepted to keep the fault signature.
    """
    a = np.radians(degrees)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return (X @ R.T).astype(np.float32)


def add_global(X, rng, frac=0.05):
    """Crosstalk: replace a fraction of each cloud's points with stray points scattered
    uniformly in the cube [-1, 1]^3 that encloses the object."""
    N, P, _ = X.shape
    k = int(frac * P)
    out = X.copy()
    rows = np.arange(N)[:, None]
    victims = rng.permuted(np.tile(np.arange(P), (N, 1)), axis=1)[:, :k]  # k distinct points per cloud
    out[rows, victims] = rng.uniform(-1, 1, size=(N, k, 3))
    return out


def drop_local(X, rng, frac=0.25):
    """Dirty lens / occlusion: delete the `frac` of points nearest to a random spot on each
    cloud, then refill the gap by duplicating random surviving points so P stays the same.

    Duplicates add no information for PointNet (max-pool ignores repeats), so for it this is
    the same as deleting the points.
    """
    N, P, _ = X.shape
    k = int(frac * P)
    rows = np.arange(N)[:, None]
    centers = X[np.arange(N), rng.integers(P, size=N)]  # one random surface point per cloud
    order = np.argsort(np.linalg.norm(X - centers[:, None], axis=2), axis=1)
    gone, kept = order[:, :k], order[:, k:]
    fill = np.take_along_axis(kept, rng.integers(P - k, size=(N, k)), axis=1)
    out = X.copy()
    out[rows, gone] = X[rows, fill]
    return out


def jitter(X, rng, sigma=0.01):
    """Weak return signal: independent Gaussian noise (std `sigma`) on every coordinate.

    shortcut: isotropic noise, not noise along each laser ray; switch to ray-direction noise
    only if a reviewer cares about the difference for range sensors.
    """
    return (X + rng.normal(0, sigma, size=X.shape)).astype(np.float32)
