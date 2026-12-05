import numpy as np
import pytest
from PIL import Image

from pars3r import hierarchy
from pars3r.geometry import unproject
from pars3r.hierarchy import segment_parts
from pars3r.inference import _load_views


def test_mixed_aspect_views_keep_their_valid_rectangle_and_order(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (14, 28), (0, 0, 255)).save(a)
    Image.new("RGBA", (28, 14), (255, 0, 0, 128)).save(b)
    rgb, views = _load_views([b, a], 28)
    assert [v.source for v in views] == [str(b), str(a)]
    assert [v.resized_size for v in views] == [(28, 14), (14, 28)]
    np.testing.assert_array_equal(rgb[0, 13, 27], [255, 127, 127])
    np.testing.assert_array_equal(rgb[1, 27, 13], [0, 0, 255])
    assert (rgb[0, 14:] == 255).all() and (rgb[1, :, 14:] == 255).all()
    sorted_rgb, sorted_views = _load_views(tmp_path, 28)
    assert sorted_views == views[::-1]
    np.testing.assert_array_equal(sorted_rgb, rgb[::-1])


def test_unprojection_inverts_world_to_camera():
    depth = np.full((1, 1, 2), 2.0, dtype=np.float32)
    extrinsic = np.array([[0, -1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 2], [0, 0, 0, 1]], np.float32)
    intrinsic = np.diag([2.0, 4.0, 1.0]).astype(np.float32)
    for rows in (3, 4):
        xyz = unproject(depth, extrinsic[None, :rows], intrinsic[None])
        np.testing.assert_allclose(xyz[0, 0], [[-1, 0, 0], [-1, -1, 0]])


def test_joint_tree_shares_labels_and_deduplicates_equivalent_cuts():
    n = 300  # Each cluster has 600 points across views, above min_cluster_size=500.
    rng = np.random.default_rng(42)
    pixels = np.repeat(np.eye(3, 16, dtype=np.float32), n, axis=0)
    pixels += rng.normal(0, 0.001, pixels.shape).astype(np.float32)
    pixels /= np.linalg.norm(pixels, axis=-1, keepdims=True)
    features = np.broadcast_to(pixels, (2, 1, 3*n, 16))
    xyz = np.zeros((2, 1, 3*n, 3), np.float32)
    xyz[:, 0, :, 0] = np.arange(3*n)
    levels = segment_parts(xyz, features, ratios=(0.1, 0.6, 1.0, 0.62))
    assert list(levels) == [1.0, 0.62, 0.1]
    fine, middle, coarse = levels.values()
    for masks, count in zip((fine, middle, coarse), (3, 2, 1)):
        assert len(np.unique(masks)) == count
        np.testing.assert_array_equal(masks[0], masks[1])
    for leaf in np.unique(fine):
        assert len(np.unique(middle[fine == leaf])) == 1
    assert not np.any(coarse)


@pytest.mark.parametrize("ratios, counts", [((1.0, 0.5, 0.1), (3, 2, 1)), ((0.5, 0.1), (2, 1))])
def test_noise_is_excluded_from_prototypes_and_stays_unlabeled(monkeypatch, ratios, counts):
    raw_labels = np.array([-1, 4, 4, 7, 7, 12, 12, -1])
    pixels = np.eye(4, 16, dtype=np.float32)[[3, 0, 0, 1, 1, 2, 2, 3]]
    features = np.broadcast_to(pixels, (2, 1, 8, 16))
    xyz = np.zeros((2, 1, 8, 3), np.float32)
    xyz[:, 0, :, 0] = np.arange(8)

    def fit_hdbscan(self, features):
        self.labels_ = np.tile(raw_labels, 2)
        return self

    fit_tree = hierarchy.AgglomerativeClustering.fit
    prototypes = []

    def check_prototypes(self, centroids):
        prototypes.append(centroids.copy())
        return fit_tree(self, centroids)

    monkeypatch.setattr(hierarchy.HDBSCAN, "fit", fit_hdbscan)
    monkeypatch.setattr(hierarchy.AgglomerativeClustering, "fit", check_prototypes)
    levels = segment_parts(xyz, features, ratios=ratios)
    assert len(prototypes) == 1
    np.testing.assert_array_equal(prototypes[0], np.eye(3, 16, dtype=np.float32))
    assert list(levels) == list(ratios)
    noise = np.broadcast_to(raw_labels == -1, (2, 1, 8))
    for masks, count in zip(levels.values(), counts):
        np.testing.assert_array_equal(masks == -1, noise)
        np.testing.assert_array_equal(np.unique(masks[~noise]), np.arange(count))
        np.testing.assert_array_equal(masks[0], masks[1])
        for label in (4, 7, 12):
            assert np.unique(masks[:, 0, raw_labels == label]).size == 1


def test_single_cluster_keeps_noise_unlabeled(monkeypatch):
    def fit_hdbscan(self, features):
        self.labels_ = np.array([-1, 3, 3, -1])
        return self

    monkeypatch.setattr(hierarchy.HDBSCAN, "fit", fit_hdbscan)
    xyz = np.zeros((1, 1, 4, 3), np.float32)
    features = np.zeros((1, 1, 4, 16), np.float32)
    features[..., 0] = 1
    levels = segment_parts(xyz, features, ratios=(0.2, 0.7))
    assert list(levels) == [0.7]
    np.testing.assert_array_equal(levels[0.7], [[[-1, 0, 0, -1]]])


def test_all_noise_emits_one_unlabeled_mask_for_the_highest_requested_ratio():
    xyz = np.zeros((1, 14, 14, 3), np.float32)
    features = np.zeros((1, 14, 14, 16), np.float32)
    features[..., 0] = 1
    levels = segment_parts(xyz, features, ratios=(0.2, 0.7))
    assert list(levels) == [0.7]
    np.testing.assert_array_equal(levels[0.7], np.full((1, 14, 14), -1, np.int64))
