"""CPU model-grid data shared by the live and saved-scene viewers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .inference import ScenePrediction, View


class ViewerData:
    """Geometry, colors and labels indexed by the same global (view, row, col) pixel ID."""

    def __init__(self, views: tuple[View, ...], rgb: np.ndarray, points: np.ndarray,
                 extrinsics: np.ndarray, intrinsics: np.ndarray, masks: dict[float, np.ndarray],
                 confidence: np.ndarray):
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be a uint8 [V,H,W,3] array")
        grid = rgb.shape[:3]
        n, height, width = grid
        if not all(grid) or n != len(views):
            raise ValueError("views must match a nonempty RGB grid")
        if points.shape != rgb.shape or confidence.shape != grid:
            raise ValueError("world_points and depth_conf must match the RGB grid")
        if extrinsics.shape == (n, 4, 4):
            extrinsics = extrinsics[:, :3, :]
        if extrinsics.shape != (n, 3, 4) or intrinsics.shape != (n, 3, 3):
            raise ValueError("expected one set of extrinsics and intrinsics per view")
        for ratio, labels in masks.items():
            if labels.shape != grid or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError(f"mask for ratio {ratio} must be an integer array on the RGB grid")
        self.views = views
        # The GUI flattens these arrays on each redraw; make reshape a view even for strided inputs.
        self.rgb = np.ascontiguousarray(rgb)
        self.points = np.ascontiguousarray(points)
        self.extrinsics = extrinsics
        self.intrinsics = intrinsics
        self.masks = {r: np.ascontiguousarray(masks[r]) for r in sorted(masks, reverse=True)}

        valid = np.isfinite(confidence) & (confidence > 0)
        for i, view in enumerate(views):
            w, h = view.resized_size
            if not (0 < w <= width and 0 < h <= height):
                raise ValueError(f"view {i} resized_size {view.resized_size} is outside the RGB grid")
            valid[i, h:] = False
            valid[i, :h, w:] = False
            valid[i, :h, :w] &= np.isfinite(points[i, :h, :w]).all(axis=-1)
        ids = np.flatnonzero(valid)
        scores = confidence[valid]
        del valid
        # Within each frame, keep eligible IDs in ascending confidence order. Every slider
        # position then selects one contiguous suffix per frame, without scanning the grid.
        bounds = ids.searchsorted(np.arange(n + 1) * (height * width))
        starts = np.zeros((101, n), dtype=np.intp)
        if ids.size:
            thresholds = np.percentile(scores, np.arange(101))
            for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
                frame_scores = scores[lo:hi]
                order = np.argsort(frame_scores, kind="stable")
                ids[lo:hi] = ids[lo:hi][order]
                starts[:, i] = lo + frame_scores.searchsorted(thresholds, sorter=order)
        self._ids = ids
        self._starts = starts
        self._ends = bounds[1:]

    @classmethod
    def from_prediction(cls, prediction: ScenePrediction) -> ViewerData:
        """Take only display data; do not keep the prediction or its device tensors alive."""
        def cpu(tensor: torch.Tensor) -> np.ndarray:
            return tensor.detach().to(device="cpu", dtype=torch.float32).numpy()

        return cls(prediction.views, prediction.rgb, prediction.world_points, cpu(prediction.extrinsics),
                   cpu(prediction.intrinsics), prediction.masks, cpu(prediction.depth_conf))

    @classmethod
    def load(cls, directory: Path) -> ViewerData:
        """Open a ParS3R export without accessing source images, depth, or part features."""
        directory = Path(directory)
        path = directory / "predictions.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; export the scene with --save-predictions to view it.")
        manifest = json.loads((directory / "scene.json").read_text(encoding="utf-8"))
        views = tuple(View(v["source"], tuple(v["original_size"]), tuple(v["resized_size"]))
                      for v in manifest["views"])
        width, height = manifest["grid_size"]
        with np.load(path, allow_pickle=False) as arrays:
            rgb = arrays["rgb"]
            if rgb.shape != (len(views), height, width, 3) or not views:
                raise ValueError("scene.json views and grid_size must match the RGB grid in predictions.npz")
            points, confidence = arrays["world_points"], arrays["depth_conf"]
            extrinsics, intrinsics = arrays["extrinsics"], arrays["intrinsics"]
        masks = {}
        for level in manifest["levels"]:
            ratio = float(level["ratio"])
            folder = directory / level["directory"]
            for i in range(len(views)):
                path = folder / f"mask_{i:04d}.npy"
                labels = np.load(path, allow_pickle=False)
                if labels.shape != (height, width) or not np.issubdtype(labels.dtype, np.integer):
                    raise ValueError(f"{path} must contain integer labels on the {(height, width)} RGB grid")
                if i == 0:
                    masks[ratio] = np.empty(rgb.shape[:3], dtype=labels.dtype)
                np.copyto(masks[ratio][i], labels, casting="safe")
        return cls(views, rgb, points, extrinsics, intrinsics, masks, confidence)

    def indices(self, view: int | None, percentile: int, max_points: int) -> np.ndarray:
        """Select pixel IDs at or above the global eligible-confidence percentile, then cap."""
        if not 0 <= percentile <= 100 or max_points < 1:
            raise ValueError("percentile must be in [0,100] and max_points must be positive")
        starts = self._starts[percentile]
        if view is not None:
            if not 0 <= view < len(self.views):
                raise IndexError(f"view index out of range: {view}")
            ids = self._ids[starts[view]:self._ends[view]]
            if len(ids) <= max_points:
                return ids
            return ids[np.arange(max_points) * len(ids) // max_points]

        # Treat the per-frame suffixes as one sequence. Map only the requested sample
        # ranks back to it, rather than allocating all qualifying IDs before capping.
        ends = np.cumsum(self._ends - starts)
        count = ends[-1]
        if count <= max_points:
            if count == len(self._ids):
                return self._ids
            return np.concatenate([self._ids[a:b] for a, b in zip(starts, self._ends)])
        ranks = np.arange(max_points) * count // max_points
        frames = ends.searchsorted(ranks, side="right")
        return self._ids[ranks + (self._ends - ends)[frames]]
