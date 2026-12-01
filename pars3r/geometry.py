"""Pinhole unprojection using world-to-camera extrinsics."""

import numpy as np


def unproject(depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Unproject [V,H,W] metric depths to [V,H,W,3] world coordinates."""
    depth = np.asarray(depth)
    extrinsics = np.asarray(extrinsics)
    intrinsics = np.asarray(intrinsics)
    if depth.ndim != 3 or not all(depth.shape):
        raise ValueError("depth must have nonempty shape [V,H,W]")
    views, height, width = depth.shape
    if extrinsics.shape not in ((views, 3, 4), (views, 4, 4)):
        raise ValueError("extrinsics must have shape [V,3,4] or [V,4,4]")
    if intrinsics.shape != (views, 3, 3):
        raise ValueError("intrinsics must have shape [V,3,3]")
    if np.any(intrinsics[:, 0, 1]) or np.any(intrinsics[:, 1, 0]):
        raise ValueError("intrinsics must have zero skew")

    u = np.arange(width)
    v = np.arange(height)[:, None]
    camera = np.empty((height, width, 3), dtype=np.float32)
    world = np.empty((*depth.shape, 3), dtype=np.float64)
    for i, (z, e, k) in enumerate(zip(depth, extrinsics, intrinsics)):
        camera[..., 0] = (u - k[0, 2]) * z / k[0, 0]
        camera[..., 1] = (v - k[1, 2]) * z / k[1, 1]
        camera[..., 2] = z
        rotation = e[:3, :3]
        # Invert the pose in its native precision before promoting to the
        # reference float64 camera-to-world transform.
        translation = -(rotation.T @ e[:3, 3:4])
        np.dot(camera, rotation.astype(np.float64, copy=False), out=world[i])
        world[i] += translation[:, 0]
    return world
