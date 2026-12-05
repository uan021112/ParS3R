"""On-disk scene layout for the ParS3R CLI."""

from colorsys import hsv_to_rgb
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .inference import ScenePrediction


def label_palette(count: int) -> np.ndarray:
    """Shared RGB colors for part IDs, with a final gray entry for label -1."""
    colors = [hsv_to_rgb((label * 0.618034) % 1, 0.72, 0.95) for label in range(count)]
    colors.append((0.5, 0.5, 0.5))  # Also handles an all-noise scene (count == 0).
    return (np.asarray(colors) * 255).astype(np.uint8)


def _write_ply(path: Path, points: np.ndarray, rgb: np.ndarray) -> None:
    # Binary RGB PLY, skipping non-finite points without changing (view, row, column) order.
    valid = [np.isfinite(view).all(axis=-1) for view in points]
    vertex = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    with path.open("wb") as stream:
        stream.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {sum(np.count_nonzero(mask) for mask in valid)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii"))
        for xyz, color, keep in zip(points, rgb, valid):
            if keep.all():
                xyz, color = xyz.reshape(-1, 3), color.reshape(-1, 3)
            else:
                xyz, color = xyz[keep], color[keep]
            buffer = np.empty(len(xyz), dtype=vertex)
            np.copyto(buffer["xyz"], xyz)
            np.copyto(buffer["rgb"], color)
            buffer.tofile(stream)


def save_scene(scene: ScenePrediction, output: Path, *, save_predictions: bool) -> None:
    """Write into an empty output directory. scene.json maps every level and view."""
    levels = []
    output.mkdir(parents=True, exist_ok=True)
    for index, (ratio, masks) in enumerate(scene.masks.items()):
        directory = f"hierarchical_masks/level_{index:02d}"
        dest = output / directory
        dest.mkdir(parents=True)
        count = int(masks.max()) + 1  # Global labels are consecutive across the joint set of views.
        palette = label_palette(count)
        for view, labels in enumerate(masks):
            np.save(dest / f"mask_{view:04d}.npy", labels, allow_pickle=False)
            Image.fromarray(palette[labels]).save(dest / f"mask_colored_{view:04d}.png")
        levels.append({"ratio": ratio, "cluster_count": count, "directory": directory})
    _write_ply(output / "point_cloud.ply", scene.world_points, scene.rgb)
    if save_predictions:
        np.savez(
            output / "predictions.npz", rgb=scene.rgb, world_points=scene.world_points,
            depth=scene.depth.float().cpu().numpy(), depth_conf=scene.depth_conf.float().cpu().numpy(),
            intrinsics=scene.intrinsics.float().cpu().numpy(), extrinsics=scene.extrinsics.float().cpu().numpy(),
            part_features=scene.part_features.float().cpu().numpy(),
        )
    height, width = scene.rgb.shape[1:3]
    manifest = {
        "grid_size": [width, height], "size_order": "width,height", "padding": "right,bottom",
        "extrinsics_convention": "world_to_camera_opencv", "views": [asdict(v) for v in scene.views], "levels": levels,
    }
    (output / "scene.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
