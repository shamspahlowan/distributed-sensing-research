"""Sensor faults for one robot's LiDAR. YOUR CODE.

Every fault takes X of shape (N, P, 3) float32 (N clouds of P points) and a numpy Generator,
and returns the same shape and dtype. Keep P fixed: replace points rather than adding or
deleting them, so clouds still stack into one array.

Open the same chair in CloudCompare before and after each fault to check it looks like the
hardware problem it is meant to be. Check which axis is "up" in the raw ModelNet meshes
first: tilt needs it.
"""


def tilt(X, rng, degrees=20.0):
    """Mounting miscalibration: rotate every cloud about a horizontal axis by `degrees`.

    Same angle for the whole robot (one bent bracket), not a new angle per cloud.
    """
    raise NotImplementedError("your code: rotate about a horizontal axis")


def add_global(X, rng, frac=0.05):
    """Crosstalk: replace a fraction of points with stray points scattered in the unit cube."""
    raise NotImplementedError("your code: crosstalk outliers")


def drop_local(X, rng, frac=0.25):
    """Dirty lens / occlusion: remove the points near a random spot, then refill the gap by
    duplicating surviving points so P stays the same."""
    raise NotImplementedError("your code: local dropout")


def jitter(X, rng, sigma=0.01):
    """Weak return signal: Gaussian range noise on every point."""
    raise NotImplementedError("your code: jitter")
