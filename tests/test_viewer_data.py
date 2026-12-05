import json

import numpy as np
import pytest
import torch
from PIL import Image

from pars3r.export import save_scene
from pars3r.inference import ScenePrediction, View
from pars3r.viewer_data import ViewerData


def _prediction():
    grid = (2, 3, 4)
    pixel = np.arange(np.prod(grid)).reshape(grid)
    points = np.repeat(pixel[..., None], 3, axis=-1).astype(np.float32)
    points[0, 1, 3, 1] = np.nan
    confidence = np.full(grid, 1000.0, dtype=np.float32)  # High-confidence padding must not count.
    confidence[0, :2] = [[3, 0, np.inf, 1], [2, np.nan, -1, 10]]
    confidence[1, :, :2] = [[4, 7], [6, 5], [9, 8]]
    return ScenePrediction(
        views=(View("wide.jpg", (40, 20), (4, 2)), View("tall.jpg", (20, 30), (2, 3))),
        rgb=np.repeat(pixel[..., None], 3, axis=-1).astype(np.uint8),
        depth=torch.ones(grid), depth_conf=torch.from_numpy(confidence),
        extrinsics=torch.eye(4).repeat(2, 1, 1), intrinsics=torch.eye(3).repeat(2, 1, 1),
        part_features=torch.zeros((*grid, 16)), world_points=points, masks={0.75: pixel, 0.2: pixel // 8},
    )


def test_filter_uses_valid_rectangles_and_one_global_percentile_before_capping():
    data = ViewerData.from_prediction(_prediction())
    np.testing.assert_array_equal(np.sort(data.indices(None, 0, 100)), [0, 3, 4, 12, 13, 16, 17, 20, 21])
    # Nine eligible scores (1..9): median 5. One entire frame falls below the global cutoff.
    assert data.indices(0, 50, 100).size == 0
    survivors = [13, 16, 17, 20, 21]
    for view in (None, 1):
        np.testing.assert_array_equal(np.sort(data.indices(view, 50, 100)), survivors)
        ids = data.indices(view, 50, 4)
        assert len(ids) == len(np.unique(ids)) == 4 and set(ids) <= set(survivors)
        np.testing.assert_array_equal(ids, data.indices(view, 50, 4))
        np.testing.assert_array_equal(data.points.reshape(-1, 3)[ids, 0], ids)
        np.testing.assert_array_equal(data.rgb.reshape(-1, 3)[ids, 0], ids)
        np.testing.assert_array_equal(data.masks[0.2].ravel()[ids], ids // 8)
    np.testing.assert_array_equal(data.indices(None, 100, 100), [20])


def test_saved_scene_recovers_live_geometry_levels_and_selections(tmp_path):
    prediction = _prediction()
    save_scene(prediction, tmp_path, save_predictions=True)
    live = ViewerData.from_prediction(prediction)
    loaded = ViewerData.load(tmp_path)
    assert loaded.views == prediction.views
    assert list(loaded.masks) == [0.75, 0.2]
    for ratio in loaded.masks:
        np.testing.assert_array_equal(loaded.masks[ratio], live.masks[ratio])
    for name in ("rgb", "points", "extrinsics", "intrinsics"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(live, name))
    np.testing.assert_array_equal(loaded.extrinsics, prediction.extrinsics[:, :3].numpy())
    for view in (None, 0, 1):
        np.testing.assert_array_equal(loaded.indices(view, 25, 2), live.indices(view, 25, 2))


@pytest.mark.parametrize("all_noise", [False, True])
def test_saved_scene_preserves_noise_labels_and_uses_gray_previews(tmp_path, all_noise):
    prediction = _prediction()
    labels = np.full(prediction.rgb.shape[:3], -1, np.int64)
    if not all_noise:
        labels[0, :2] = np.arange(8).reshape(2, 4) % 2
    prediction.masks = {0.75: labels}
    save_scene(prediction, tmp_path, save_predictions=True)
    np.testing.assert_array_equal(ViewerData.load(tmp_path).masks[0.75], labels)
    manifest = json.loads((tmp_path / "scene.json").read_text())
    assert manifest["levels"][0]["cluster_count"] == (0 if all_noise else 2)
    for view, mask in enumerate(labels):
        path = tmp_path / f"hierarchical_masks/level_00/mask_colored_{view:04d}.png"
        with Image.open(path) as image:
            colors = np.asarray(image)
        noise = mask == -1
        np.testing.assert_array_equal(colors[noise], np.full((noise.sum(), 3), 127, np.uint8))
        assert (np.ptp(colors[~noise], axis=-1) > 0).all()


def test_saved_scene_rejects_transposed_mask_with_same_pixel_count(tmp_path):
    prediction = _prediction()
    save_scene(prediction, tmp_path, save_predictions=True)
    path = tmp_path / "hierarchical_masks/level_00/mask_0001.npy"
    np.save(path, prediction.masks[0.75][1].T)
    with pytest.raises(ValueError, match=r"mask_0001\.npy.*grid"):
        ViewerData.load(tmp_path)


def test_export_without_predictions_explains_how_to_open_it(tmp_path):
    save_scene(_prediction(), tmp_path, save_predictions=False)
    with pytest.raises(FileNotFoundError, match="--save-predictions"):
        ViewerData.load(tmp_path)
