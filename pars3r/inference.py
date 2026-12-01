"""Multi-view RGB inference on the same pixel grid as the native ParS3R demo."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .geometry import unproject
from .hierarchy import segment_parts

DEFAULT_RATIOS = (1.0, 0.5, 0.1)
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class View:
    """Source image and its valid (unpadded) rectangle; sizes are (width, height)."""

    source: str
    original_size: tuple[int, int]
    resized_size: tuple[int, int]


@dataclass
class ScenePrediction:
    """Dense tensors stay on the model device; decoded geometry and labels are CPU arrays.

    All outputs share the preprocessed image grid: depth[v,y,x], part_features[v,y,x,:],
    world_points[v,y,x,:], rgb[v,y,x,:] and masks[ratio][v,y,x] refer to the same pixel.
    Extrinsics transform world to OpenCV camera coordinates; intrinsics use this grid.
    The part features are raw, not the normalized/voxel-smoothed clustering input.
    """

    views: tuple[View, ...]
    rgb: np.ndarray
    depth: torch.Tensor
    depth_conf: torch.Tensor
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    part_features: torch.Tensor
    world_points: np.ndarray
    masks: dict[float, np.ndarray]


def _image_paths(images: str | Path | Sequence[str | Path]) -> list[Path]:
    paths = [Path(images)] if isinstance(images, (str, Path)) else [Path(p) for p in images]
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(p for p in paths[0].iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file())
    if not paths:
        raise ValueError("No input images; supply an image directory or an ordered list of files.")
    return paths


def _load_views(images: str | Path | Sequence[str | Path], target_size: int) -> tuple[np.ndarray, tuple[View, ...]]:
    if target_size < 14:
        raise ValueError("target_size must be at least one 14-pixel patch.")
    views = []
    resized = []
    for path in _image_paths(images):
        with Image.open(path) as image:
            original = image.size
            scale = target_size / max(original)
            w, h = original
            size = (max(1, round(w * scale / 14)) * 14, max(1, round(h * scale / 14)) * 14)
            if image.mode == "RGBA":
                image = Image.alpha_composite(Image.new("RGBA", original, "white"), image)
            resized.append(np.asarray(image.convert("RGB").resize(size, Image.Resampling.BICUBIC)))
            views.append(View(str(path), original, size))

    height = max(a.shape[0] for a in resized)
    width = max(a.shape[1] for a in resized)
    rgb = np.empty((len(views), height, width, 3), dtype=np.uint8)
    for dest, src in zip(rgb, resized):
        h, w = src.shape[:2]
        dest[:h, :w] = src
        dest[h:] = 255
        dest[:h, w:] = 255
    return rgb, tuple(views)


@torch.inference_mode()
def predict_scene(
    model: torch.nn.Module,
    images: str | Path | Sequence[str | Path],
    *,
    target_size: int = 504,
    cluster_ratios: Sequence[float] = DEFAULT_RATIOS,
) -> ScenePrediction:
    """Infer all views jointly. Directories use filename order; explicit paths keep caller order.

    Use `load_model` once and reuse it for multiple scenes. Mask keys are the retained
    fractions of initial clusters, fine to coarse; cuts with equal cluster counts coincide.
    """
    rgb, views = _load_views(images, target_size)
    device = next(model.parameters()).device
    batch = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    batch = batch.div_(255).unsqueeze(0).to(device)
    amp = nullcontext()
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        amp = torch.autocast("cuda", dtype=dtype)
    with amp:
        pred = model(batch)

    depth = pred["depth"][0]
    extrinsics = pred["extrinsics"][0]
    intrinsics = pred["intrinsics"][0]
    points = unproject(depth.float().cpu().numpy(), extrinsics.float().cpu().numpy(), intrinsics.float().cpu().numpy())
    features = pred["part_feat"][0].permute(0, 2, 3, 1)
    unit_features = F.normalize(features.float(), dim=-1).cpu().numpy()
    masks = segment_parts(points, unit_features, ratios=cluster_ratios)
    return ScenePrediction(views, rgb, depth, pred["depth_conf"][0], extrinsics, intrinsics, features, points, masks)
