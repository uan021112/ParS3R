"""CPU part segmentation on a shared multi-view feature hierarchy."""

from numbers import Real

import numpy as np
from hdbscan import HDBSCAN
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph


def _smooth_view(points, features, out):
    voxels = np.floor(np.asarray(points, dtype=np.float64).reshape(-1, 3) / 0.002).astype(np.int64)
    _, inverse, counts = np.unique(voxels, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    # Accumulate repeated indices in raster order and round only after division.
    means = np.zeros((len(counts), features.shape[-1]), dtype=np.float64)
    np.add.at(means, inverse, features.reshape(-1, features.shape[-1]))
    means /= counts[:, None]
    np.take(means.astype(np.float32), inverse, axis=0, out=out, mode="clip")


def _leaf_labels(features):
    labels = HDBSCAN(cluster_selection_epsilon=0.005, min_samples=50,
                     min_cluster_size=500, allow_single_cluster=False).fit(features).labels_
    assigned = labels >= 0
    unique, inverse = np.unique(labels[assigned], return_inverse=True)
    leaf = np.full(labels.shape, -1, dtype=np.int64)
    leaf[assigned] = inverse
    return leaf, len(unique)


def _merge_tree(features, leaf, count):
    # Noise (label -1) never contributes to the cluster prototypes.
    centroids = np.stack([features[leaf == i].mean(axis=0) for i in range(count)])
    graph = kneighbors_graph(centroids, n_neighbors=min(10, count - 1), mode="connectivity",
                             include_self=False)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=0, linkage="average",
                                   connectivity=graph.maximum(graph.T),
                                   compute_full_tree=True).fit(centroids).children_


class _DisjointSets:
    """Preserve the reference union order and rank ties: roots determine mask IDs."""

    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, node):
        while node != self.parent[node]:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def segment_parts(world_points: np.ndarray, unit_features: np.ndarray,
                  ratios=(1.0, 0.5, 0.1)) -> dict[float, np.ndarray]:
    """Return integer model-grid masks, finest first, for distinct requested cuts.

    Features must already be unit-normalized, with 16 channels last. Voxel
    averaging is independent per view; all subsequent clustering is joint.
    HDBSCAN noise remains unlabeled (-1) at every cut and is not a cluster.
    """
    try:
        ratios = tuple(ratios)
    except TypeError as exc:
        raise ValueError("ratios must be a nonempty sequence of values in (0, 1]") from exc
    if not ratios or any(not isinstance(r, Real) or not 0 < r <= 1 for r in ratios):
        raise ValueError("ratios must be a nonempty sequence of values in (0, 1]")
    features = np.asarray(unit_features)
    points = np.asarray(world_points)
    if features.ndim != 4 or features.shape[-1] != 16 or not all(features.shape):
        raise ValueError("unit_features must have nonempty shape [V,H,W,16]")
    grid = features.shape[:-1]
    if points.shape != (*grid, 3):
        raise ValueError("world_points must match the feature grid with shape [V,H,W,3]")
    smoothed = np.empty((grid[0], grid[1] * grid[2], 16), dtype=np.float32)
    for p, f, out in zip(points, features, smoothed):
        _smooth_view(p, f, out)
    flat = smoothed.reshape(-1, 16)
    leaf, count = _leaf_labels(flat)
    cuts = {}
    for ratio in sorted(map(float, ratios), reverse=True):
        cuts.setdefault(int(np.ceil(count * ratio)), ratio)

    masks = {}
    if count in cuts:
        masks[cuts[count]] = leaf.reshape(grid).astype(np.int64, copy=False)
    if min(cuts) == count:
        return masks
    assigned = leaf >= 0
    sets = _DisjointSets(2 * count - 1)
    for i, (left, right) in enumerate(_merge_tree(flat, leaf, count)):
        node = count + i
        sets.union(int(left), node)
        sets.union(int(right), node)
        remaining = count - i - 1
        if remaining in cuts:
            roots = [sets.find(j) for j in range(count)]
            _, labels = np.unique(roots, return_inverse=True)
            merged = np.full_like(leaf, -1)
            merged[assigned] = labels[leaf[assigned]]
            masks[cuts[remaining]] = merged.reshape(grid)
            if len(masks) == len(cuts):
                break
    return masks
