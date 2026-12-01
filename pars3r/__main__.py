import argparse
from pathlib import Path

from ._cli import add_inference_options, predict_from_args
from .export import save_scene


def main() -> None:
    parser = argparse.ArgumentParser(description="ParS3R: reconstruct a scene and segment its parts from multi-view RGB images.")
    add_inference_options(parser, require_inputs=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory for the RGB point cloud, masks and scene.json")
    parser.add_argument("--save-predictions", action="store_true", help="Also write dense model-grid arrays, raw part features and camera matrices to predictions.npz")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory; refusing to mix results from different runs")
    scene = predict_from_args(parser, args)
    save_scene(scene, args.output, save_predictions=args.save_predictions)
    print(f"{len(scene.views)} views, {len(scene.masks)} mask levels: {args.output / 'scene.json'}")


if __name__ == "__main__":
    main()
