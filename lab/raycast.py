"""ModelNet40-C's occlusion and LiDAR corruptions, ported from the authors' code.

Source: Sun et al., "Benchmarking Robustness of 3D Point Cloud Recognition Against Common
Corruptions", 2022. github.com/jiachens/ModelNet40-C (BSD-3): data/occlusion.py (random_pose,
lidar_pose, core_occlusion, occlusion_1), data/util.py (normalize), data/generate_c.py
(simulate_lidar).

The one deliberate change: the original renders a depth image in an on-screen Open3D window,
which needs a monitor. Here the same pinhole camera (1080x720 pixels, focal length 365, the same
poses) is ray cast with Open3D's RaycastingScene, one ray through each pixel, which needs no
screen. Each hit is the point the depth image would back-project to.

"Severity" 1..5 is not a strength here: it picks one of 5 viewing sectors around the object
(azimuth 72*s degrees +- 36), as the original's own comment says.
"""

import numpy as np
import open3d as o3d

WIDTH, HEIGHT, FOCAL = 1080, 720, 365.0
K = np.array([[FOCAL, 0, WIDTH / 2 - 0.5], [0, FOCAL, HEIGHT / 2 - 0.5], [0, 0, 1]])


def normalize_bbox(points, box=None):
    """Original util.normalize: centre the bounding box of `box` (default: the points), scale
    its longest side to 2."""
    box = points if box is None else box
    lo, hi = box.min(axis=0), box.max(axis=0)
    return (points - (hi + lo) / 2) * (2.0 / (hi - lo).max())


def _rotation(angle_x, angle_z):
    Rx = np.array([[1, 0, 0], [0, np.cos(angle_x), -np.sin(angle_x)], [0, np.sin(angle_x), np.cos(angle_x)]])
    Rz = np.array([[np.cos(angle_z), -np.sin(angle_z), 0], [np.sin(angle_z), np.cos(angle_z), 0], [0, 0, 1]])
    return Rz @ Rx  # the original's Ry is the identity (angle_y = 0)


def camera_pose(kind, severity, rng):
    """World-to-camera matrix and camera centre, as random_pose / lidar_pose."""
    theta, delta = 2 * np.pi * severity / 5, np.pi / 5
    angle_z = rng.uniform(theta - delta, theta + delta)
    if kind == "occlusion":
        R, dist = _rotation(rng.uniform(2.0 / 3.0 * np.pi, 5.0 / 6.0 * np.pi), angle_z), 3.0
    else:
        R, dist = _rotation(5.0 / 8.0 * np.pi, angle_z), 5.0
    t = -R[:, 2] * dist  # camera centre in world coordinates
    world_to_cam = np.eye(4)
    world_to_cam[:3, :3], world_to_cam[:3, 3] = R.T, -R.T @ t
    return world_to_cam, t


class Scanner:
    """One mesh, normalized as the original does, ready to be scanned from any pose.

    Deviation (a fix): the box is fitted to the vertices that triangles use. The original uses
    every vertex, and 191 of the 12,311 ModelNet40 meshes carry stray unused vertices that
    shrink the real object (down to 1.6% of the box), so the camera sees a few pixels of it.
    """

    def __init__(self, vertices, faces):
        v = np.asarray(vertices, np.float64)
        mesh = o3d.t.geometry.TriangleMesh()
        mesh.vertex.positions = o3d.core.Tensor(normalize_bbox(v, box=v[np.unique(faces)]).astype(np.float32))
        mesh.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(mesh)

    def depth_points(self, world_to_cam):
        """All surface points the camera sees: one ray per pixel, first hit only."""
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(K), o3d.core.Tensor(world_to_cam), WIDTH, HEIGHT)
        t_hit = self.scene.cast_rays(rays)["t_hit"].numpy()
        rays = rays.numpy()
        hit = np.isfinite(t_hit)
        return rays[hit][:, :3] + t_hit[hit][:, None] * rays[hit][:, 3:]

    def scan(self, kind, severity, rng, n_points=1024):
        """Original occlusion_1: n_points of the visible surface (resampled if fewer are seen)."""
        world_to_cam, centre = camera_pose(kind, severity, rng)
        pts = self.depth_points(world_to_cam)
        assert len(pts) > 0, "camera sees nothing"
        if len(pts) >= n_points:  # shuffle + uniform_down_sample + [:n] == a random subset
            pts = pts[rng.permutation(len(pts))[:n_points]]
        else:
            pts = pts[rng.choice(len(pts), n_points)]
        return pts, centre


def occlusion(scanner, severity, rng):
    """Self-occlusion: only the side facing a camera 3 units away, renormalized."""
    pts, _ = scanner.scan("occlusion", severity, rng)
    return normalize_bbox(pts).astype(np.float32)


def _spherical(xyz):
    r = np.sqrt((xyz**2).sum(axis=1))
    elev = np.arctan2(np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2), xyz[:, 2])  # from the z axis down
    return np.stack([r, elev, np.arctan2(xyz[:, 1], xyz[:, 0])], axis=1)


def _cartesian(sph):
    r, elev, azim = sph.T
    return np.stack([r * np.sin(elev) * np.cos(azim), r * np.sin(elev) * np.sin(azim), r * np.cos(elev)], axis=1)


def lidar(scanner, severity, rng, n_out=768):
    """Scan pattern: keep points in 1-degree elevation rings around a sensor 5 units away,
    snap each to its ring's centre line, resample to n_out points (with repeats, as the original).
    Not renormalized, as the original."""
    pts, centre = scanner.scan("lidar", severity, rng)
    sph = _spherical(pts - centre)  # the original drops the sensor's rotation: world axes at the sensor
    delta = np.pi / 180
    lo, hi = sph[:, 1].min(), sph[:, 1].max()
    rings = []
    for cur in np.arange(lo, hi, delta):
        band = (sph[:, 1] >= cur + delta / 4) & (sph[:, 1] < cur + 3 * delta / 4)
        ring = sph[band].copy()
        ring[:, 1] = cur + delta / 2
        rings.append(ring)
    rings = np.concatenate(rings)
    assert len(rings) > 0, "no point fell inside a ring"
    out = _cartesian(rings) + centre
    return out[rng.choice(len(out), n_out)].astype(np.float32)


def build(out="data/modelnet40_raycast.npz", seed=0, limit=None):
    """Occlusion and LiDAR clouds for every ModelNet40 mesh, 5 sectors each, in cache order.

    Keys: occlusion_<split> (5, N, 1024, 3) and lidar_<split> (5, N, 768, 3), index 0 = severity 1.
    Each mesh gets its own Generator, so a mesh's scans do not depend on the order of the others.
    """
    import time

    from lab import clouds, modelnet

    arrays = {}
    for split_i, split in enumerate(("train", "test")):
        occ, lid, t0 = [], [], time.time()
        for i, (_, path) in enumerate(modelnet.meshes(split)):
            if limit is not None and i == limit:
                break
            rng = np.random.default_rng([seed, split_i, i])
            scanner = Scanner(*clouds.load_off(path))
            occ.append([occlusion(scanner, s, rng) for s in range(1, 6)])
            lid.append([lidar(scanner, s, rng) for s in range(1, 6)])
            if i % 1000 == 0:
                print(f"{split} {i} meshes, {time.time() - t0:.0f}s")
        arrays[f"occlusion_{split}"] = np.stack(occ, axis=1)
        arrays[f"lidar_{split}"] = np.stack(lid, axis=1)
        print(f"{split}: {len(occ)} meshes done in {time.time() - t0:.0f}s")
    np.savez(out, **arrays)
    return out
