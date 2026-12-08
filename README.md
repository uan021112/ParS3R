<div align="center">
<h1>ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction</h1>
<p>
  <a href="https://arxiv.org/abs/2612.09524">Paper</a> |
  <a href="https://uan021112.github.io/ParS3R/">Project Page</a> |
  <a href="demo_viser.py">Demo</a> |
  <a href="https://huggingface.co/Luan1112/ParS3R">Checkpoints</a>
</p>
</div>

## Overview

Given RGB images of the same scene, ParS3R reconstructs a colored point cloud and groups its points into parts at several levels of detail. No input camera poses or per-scene optimization are required.

The network jointly predicts **depth, camera intrinsics and extrinsics, and a 16-dimensional part feature for each pixel**. Depth and cameras place the pixels in 3D; a separate clustering step turns the features into nested regions. At each level, region labels are shared across views. They are not object class names.

## Quick Start

Use Python 3.10 or newer and install PyTorch for your CPU or CUDA device. From the directory containing `pyproject.toml`, install the inference package:

```bash
python -m pip install .
```

Download the [16-D Giant checkpoint](https://huggingface.co/Luan1112/ParS3R/resolve/main/pars3r-giant-16d.safetensors) to `checkpoints/pars3r-giant-16d.safetensors` ([SHA-256](https://huggingface.co/Luan1112/ParS3R/raw/main/pars3r-giant-16d.safetensors.sha256)). Weights are not downloaded automatically. The loader also accepts complete 16-D DA3Part Giant `.bin` or `.pt` files, but not 32-D checkpoints or standard DA3 checkpoints without the part head.

Replace the checkpoint and image paths below with your own. Load the model once and reuse it across scenes:

```python
import torch
from pars3r import load_model, predict_scene

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("checkpoints/pars3r-giant-16d.safetensors", device=device)
scene = predict_scene(model, "scene/images")

points = scene.world_points                  # [views, height, width, 3]
finest = next(iter(scene.masks.values()))    # [views, height, width]
```

## Detailed Usage

<details>
<summary><b>Input images and pixel coordinates</b></summary>

Pass a directory to process images in filename order, or pass a list of paths to specify the order explicitly. By default, `predict_scene` resizes each image to a long edge of 504 pixels, rounds both dimensions to multiples of 14, and pads the right and bottom edges to a common grid. Set `target_size` in Python or `--target-size` on the command line to change the resolution.

Depth, RGB, points and labels share that grid. For example, continuing from the quick start, look up the 3D point and its part assignments at the center of the first image:

```python
w, h = scene.views[0].resized_size           # valid area, before padding
y, x = h // 2, w // 2
xyz = points[0, y, x]
part_at_each_level = {ratio: int(mask[0, y, x]) for ratio, mask in scene.masks.items()}
```

To overlay labels on an original image, crop the mask to `mask[v, :h, :w]` using **that view's** resized dimensions, then resize it to `original_size` with nearest-neighbor interpolation. Both sizes are stored as `(width, height)`.

</details>

<details>
<summary><b>Prediction fields and hierarchy levels</b></summary>

| `ScenePrediction` field | Shape | Meaning |
| --- | --- | --- |
| `depth`, `depth_conf` | `[V, H, W]` | Depth and its confidence |
| `extrinsics` | `[V, 3, 4]` | World-to-camera transforms (OpenCV convention) |
| `intrinsics` | `[V, 3, 3]` | Camera intrinsics on the inference grid |
| `part_features` | `[V, H, W, 16]` | Raw part features before normalization or smoothing |
| `world_points`, `rgb` | `[V, H, W, 3]` | World coordinates and corresponding RGB colors |
| `masks[ratio]` | `[V, H, W]` | Integer part labels at one cut of the hierarchy; `-1` means unlabeled noise |

`V` is the number of views. The depth, camera and feature tensors stay on the model device. Points, RGB and masks are NumPy arrays on the CPU. If you only need the network outputs, call `model(x)` with float32 RGB in `[0, 1]`, shaped `[B, V, 3, H, W]` with `H` and `W` divisible by 14. This skips clustering; the raw `part_feat` output is **channel-first**, `[B, V, 16, H, W]`.

The decoder normalizes the features, averages them within 3D voxels per view, clusters all views together with HDBSCAN (`min_cluster_size=500`), and merges neighboring feature clusters. HDBSCAN noise points are excluded from cluster prototypes and remain unlabeled (`-1`) at every hierarchy level; they appear gray in color previews and the 3D viewer. The default `cluster_ratios=(1.0, 0.5, 0.1)` asks for 100%, 50% and 10% of the initial non-noise cluster count, **not confidence thresholds**. Masks are ordered fine to coarse. Cuts yielding the same number of clusters appear only once; an all-noise result yields one all-`-1` mask at the highest requested ratio, with zero clusters.

</details>

## Interactive Demo

### Viser 3D Viewer

From the repository root, install the viewer dependency and launch the demo on your images:

```bash
python -m pip install '.[demo]'
python demo_viser.py --checkpoint checkpoints/pars3r-giant-16d.safetensors --images scene/images
```

Open the address printed by the server (default `http://127.0.0.1:8080`). Drag to orbit, scroll to zoom, or click a camera frustum to see its captured viewpoint. Use **Color by** to switch between RGB and part levels, **Frame** to isolate a view, and **Confidence percentile** to filter points. These controls do not rerun inference. `--max-points` caps only the number of points sent to the browser.

<details>
<summary>Preview the interactive part viewer</summary>

![ParS3R Viser demo showing a room reconstruction colored by its finest part labels, with one input view selected](assets/viser-demo.webp)

</details>

To reopen a [saved scene](#exporting-predictions) without a checkpoint, the original images, or a GPU, run `python demo_viser.py --scene runs/room`. After installation, `pars3r-demo` accepts the same arguments from any directory. The server binds to loopback by default; for a remote machine, forward the port with `ssh -L 8080:127.0.0.1:8080 user@server`.

## Exporting Predictions

Run the exporter with a **new or empty** output directory. Include `--save-predictions` for viewer replay or offline access to dense arrays; omit it if you only need the point cloud and masks.

```bash
python -m pars3r --checkpoint checkpoints/pars3r-giant-16d.safetensors \
    --images scene/images --output runs/room \
    --cluster-ratios 1 .5 .1 --save-predictions
```

```text
runs/room/
├── scene.json                        # View order, original/resized sizes and exported levels
├── point_cloud.ply                   # Binary RGB point cloud in world coordinates
├── hierarchical_masks/
│   └── level_00/                     # Finest exported level; other cuts follow
│       ├── mask_0000.npy             # Integer labels for view 0
│       └── mask_colored_0000.png     # Color preview of the same labels
└── predictions.npz                   # Only with --save-predictions
```

`predictions.npz` contains `rgb`, `depth`, `depth_conf`, `extrinsics`, `intrinsics`, `part_features`, and `world_points`. Use the `.npy` masks for analysis and `scene.json` to associate each view and level with its files.

## Citation

If you use ParS3R or PartScene in your research, please cite:

```bibtex
@misc{luan2026pars3r,
  title={ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction},
  author={Tianchi Luan and Yuze Wang and Yue Qi},
  year={2026},
  eprint={2612.09524},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.09524},
}
```

[Download BibTeX](pars3r.bib).

## Acknowledgements

The model builds on [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and [DINOv2](https://github.com/facebookresearch/dinov2). The interactive demo uses [Viser](https://github.com/viser-project/viser) and follows the point-cloud and camera interactions of [VGGT](https://github.com/facebookresearch/vggt).

## License

The DA3- and DINOv2-derived model code retains its upstream copyright notices. See [LICENSE-DA3](LICENSE-DA3) for the Apache 2.0 terms covering those files. No model weights are included in this package.
